from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import GeometryCollection, LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union

from design.design_model import VectorEngravingDesign, new_design_id
from design.design_normalizer import UNIT_TO_MM


class SvgLoadError(ValueError):
    pass


_TOKEN = re.compile(r"[AaCcHhLlMmQqSsTtVvZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_LENGTH = re.compile(r"^\s*([-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?)\s*([a-zA-Z%]*)\s*$")
_TRANSFORM = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")


def _length_mm(value: str, *, default_unit: str = "px") -> float:
    match = _LENGTH.match(value)
    if not match or match.group(2) == "%":
        raise SvgLoadError(f"SVG length không hỗ trợ hoặc cần physical_size_mm: {value!r}")
    number, unit = match.groups()
    unit = (unit or default_unit).lower()
    if unit not in UNIT_TO_MM:
        raise SvgLoadError(f"Đơn vị SVG không được hỗ trợ: {unit!r}.")
    return float(number) * UNIT_TO_MM[unit]


def _matrix_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return left @ right


def _parse_transform(value: str | None) -> np.ndarray:
    result = np.eye(3)
    if not value:
        return result
    for name, raw_args in _TRANSFORM.findall(value):
        args = [float(token) for token in re.findall(
            r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", raw_args
        )]
        matrix = np.eye(3)
        lower = name.lower()
        if lower == "matrix" and len(args) == 6:
            a, b, c, d, e, f = args
            matrix = np.array([[a, c, e], [b, d, f], [0, 0, 1]], dtype=float)
        elif lower == "translate" and len(args) in (1, 2):
            matrix[0, 2] = args[0]
            matrix[1, 2] = args[1] if len(args) == 2 else 0
        elif lower == "scale" and len(args) in (1, 2):
            matrix[0, 0] = args[0]
            matrix[1, 1] = args[1] if len(args) == 2 else args[0]
        elif lower == "rotate" and len(args) in (1, 3):
            angle = math.radians(args[0])
            rotation = np.array([
                [math.cos(angle), -math.sin(angle), 0],
                [math.sin(angle), math.cos(angle), 0], [0, 0, 1],
            ])
            if len(args) == 3:
                cx, cy = args[1:]
                to_origin = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
                from_origin = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]])
                matrix = from_origin @ rotation @ to_origin
            else:
                matrix = rotation
        elif lower == "skewx" and len(args) == 1:
            matrix[0, 1] = math.tan(math.radians(args[0]))
        elif lower == "skewy" and len(args) == 1:
            matrix[1, 0] = math.tan(math.radians(args[0]))
        else:
            raise SvgLoadError(f"SVG transform không hợp lệ/không hỗ trợ: {name}({raw_args}).")
        result = _matrix_multiply(result, matrix)
    return result


def _curve_steps(points: list[tuple[float, float]], tolerance: float) -> int:
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    return max(4, min(128, int(math.ceil(length / max(tolerance * 2, 0.25)))))


def _arc_points(
    start: tuple[float, float],
    rx: float,
    ry: float,
    rotation_deg: float,
    large_arc: bool,
    sweep: bool,
    end: tuple[float, float],
    tolerance: float,
) -> list[tuple[float, float]]:
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0 or start == end:
        return [end]
    phi = math.radians(rotation_deg % 360)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (start[0] - end[0]) / 2, (start[1] - end[1]) / 2
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    scale_factor = x1p**2 / rx**2 + y1p**2 / ry**2
    if scale_factor > 1:
        root = math.sqrt(scale_factor)
        rx *= root
        ry *= root
    numerator = max(0.0, rx**2 * ry**2 - rx**2 * y1p**2 - ry**2 * x1p**2)
    denominator = rx**2 * y1p**2 + ry**2 * x1p**2
    coefficient = 0.0 if denominator == 0 else math.sqrt(numerator / denominator)
    if large_arc == sweep:
        coefficient = -coefficient
    cxp = coefficient * (rx * y1p / ry)
    cyp = coefficient * (-ry * x1p / rx)
    cx = cp * cxp - sp * cyp + (start[0] + end[0]) / 2
    cy = sp * cxp + cp * cyp + (start[1] + end[1]) / 2

    def vector_angle(u, v):
        return math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])

    u = ((x1p - cxp) / rx, (y1p - cyp) / ry)
    v = ((-x1p - cxp) / rx, (-y1p - cyp) / ry)
    theta = vector_angle((1, 0), u)
    delta = vector_angle(u, v)
    if not sweep and delta > 0:
        delta -= 2 * math.pi
    elif sweep and delta < 0:
        delta += 2 * math.pi
    count = max(4, min(256, int(math.ceil(abs(delta) * max(rx, ry) / max(tolerance * 2, 0.25)))))
    points = []
    for index in range(1, count + 1):
        angle = theta + delta * index / count
        x = rx * math.cos(angle)
        y = ry * math.sin(angle)
        points.append((cp * x - sp * y + cx, sp * x + cp * y + cy))
    points[-1] = end
    return points


def _parse_path_data(data: str, tolerance: float) -> list[tuple[list[tuple[float, float]], bool]]:
    tokens = _TOKEN.findall(data.replace(",", " "))
    if re.sub(r"[\s,]", "", data) != "".join(tokens):
        raise SvgLoadError("SVG path chứa cú pháp hoặc command chưa hỗ trợ.")
    result = []
    points: list[tuple[float, float]] = []
    current = (0.0, 0.0)
    start = current
    command = None
    previous_command = None
    last_cubic = None
    last_quad = None
    index = 0

    def finish(closed: bool):
        nonlocal points
        if len(points) >= 2:
            result.append((points, closed))
        points = []

    def number() -> float:
        nonlocal index
        if index >= len(tokens) or tokens[index].isalpha():
            raise SvgLoadError("SVG path thiếu tham số.")
        value = float(tokens[index])
        index += 1
        return value

    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
        if command is None:
            raise SvgLoadError("SVG path bắt đầu thiếu command.")
        upper = command.upper()
        relative = command.islower()
        if upper == "Z":
            if points and points[-1] != start:
                points.append(start)
            finish(True)
            current = start
            previous_command = command
            command = None
            last_cubic = last_quad = None
            continue

        arity = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4,
                 "Q": 4, "T": 2, "A": 7}.get(upper)
        if arity is None:
            raise SvgLoadError(f"SVG path command chưa hỗ trợ: {command}")
        first_for_move = upper == "M"
        found = False
        while index < len(tokens) and not tokens[index].isalpha():
            if index + arity > len(tokens) or any(
                token.isalpha() for token in tokens[index:index + arity]
            ):
                raise SvgLoadError(f"Tham số command {command} không đầy đủ.")
            values = [number() for _ in range(arity)]
            found = True

            def point(x, y):
                return (current[0] + x, current[1] + y) if relative else (x, y)

            if upper in {"M", "L"}:
                target = point(values[0], values[1])
                if upper == "M" and first_for_move:
                    finish(False)
                    start = target
                    points = [target]
                    first_for_move = False
                else:
                    if not points:
                        start = current
                        points = [current]
                    points.append(target)
                current = target
                last_cubic = last_quad = None
            elif upper == "H":
                target = (current[0] + values[0], current[1]) if relative else (values[0], current[1])
                points.append(target)
                current = target
                last_cubic = last_quad = None
            elif upper == "V":
                target = (current[0], current[1] + values[0]) if relative else (current[0], values[0])
                points.append(target)
                current = target
                last_cubic = last_quad = None
            elif upper in {"C", "S"}:
                if upper == "C":
                    c1 = point(values[0], values[1])
                    c2 = point(values[2], values[3])
                    target = point(values[4], values[5])
                else:
                    c1 = (
                        (2 * current[0] - last_cubic[0], 2 * current[1] - last_cubic[1])
                        if previous_command and previous_command.upper() in {"C", "S"} and last_cubic
                        else current
                    )
                    c2 = point(values[0], values[1])
                    target = point(values[2], values[3])
                count = _curve_steps([current, c1, c2, target], tolerance)
                p0 = np.array(current)
                p1, p2, p3 = map(np.array, [c1, c2, target])
                for step in range(1, count + 1):
                    t = step / count
                    q = (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*p3
                    points.append((float(q[0]), float(q[1])))
                current, last_cubic, last_quad = target, c2, None
            elif upper in {"Q", "T"}:
                if upper == "Q":
                    control = point(values[0], values[1])
                    target = point(values[2], values[3])
                else:
                    control = (
                        (2 * current[0] - last_quad[0], 2 * current[1] - last_quad[1])
                        if previous_command and previous_command.upper() in {"Q", "T"} and last_quad
                        else current
                    )
                    target = point(values[0], values[1])
                count = _curve_steps([current, control, target], tolerance)
                p0, p1, p2 = map(np.array, [current, control, target])
                for step in range(1, count + 1):
                    t = step / count
                    q = (1-t)**2*p0 + 2*(1-t)*t*p1 + t**2*p2
                    points.append((float(q[0]), float(q[1])))
                current, last_quad, last_cubic = target, control, None
            elif upper == "A":
                target = point(values[5], values[6])
                points.extend(_arc_points(
                    current, values[0], values[1], values[2],
                    bool(values[3]), bool(values[4]), target, tolerance,
                ))
                current = target
                last_cubic = last_quad = None
            previous_command = command
        if not found:
            raise SvgLoadError(f"SVG path command {command} thiếu tham số.")
        if upper == "M":
            command = "l" if relative else "L"
    finish(False)
    return result


def _rings_to_geometry(
    subpaths: list[tuple[list[tuple[float, float]], bool]],
    fill_rule: str,
) -> BaseGeometry:
    closed_rings = []
    open_lines = []
    for points, closed in subpaths:
        if closed and len(points) >= 4:
            closed_rings.append(LineString(points))
        elif len(points) >= 2:
            open_lines.append(LineString(points))
    areas = []
    if closed_rings:
        faces = list(polygonize(unary_union(closed_rings)))
        rule = fill_rule.strip().lower()
        for face in faces:
            point = face.representative_point()
            winding = 0
            crossings = 0
            px, py = point.x, point.y
            for ring in closed_rings:
                coordinates = list(ring.coords)
                local_winding = 0
                for first, second in zip(coordinates, coordinates[1:]):
                    if first[1] <= py < second[1]:
                        if (second[0] - first[0]) * (py - first[1]) - (px - first[0]) * (second[1] - first[1]) > 0:
                            local_winding += 1
                    elif second[1] <= py < first[1]:
                        if (second[0] - first[0]) * (py - first[1]) - (px - first[0]) * (second[1] - first[1]) < 0:
                            local_winding -= 1
                winding += local_winding
                if local_winding:
                    crossings += 1
            filled = (crossings % 2 == 1) if rule == "evenodd" else winding != 0
            if filled:
                areas.append(face)
    geometries: list[BaseGeometry] = []
    if areas:
        geometries.append(unary_union(areas))
    geometries.extend(open_lines)
    if not geometries:
        return GeometryCollection()
    return unary_union(geometries) if len(geometries) > 1 else geometries[0]


def _circle_points(cx: float, cy: float, rx: float, ry: float, tolerance: float):
    count = max(16, min(512, int(math.ceil(2 * math.pi * max(rx, ry) / max(tolerance * 2, 0.25)))))
    return [
        (cx + rx * math.cos(2 * math.pi * i / count),
         cy + ry * math.sin(2 * math.pi * i / count))
        for i in range(count)
    ]


def _user_length(value: str, *, axis_mm_per_user: float) -> float:
    match = _LENGTH.match(value)
    if not match or match.group(2) == "%":
        raise SvgLoadError(f"SVG shape length chưa hỗ trợ: {value!r}")
    number, unit = match.groups()
    if not unit:
        return float(number)
    return _length_mm(value) / axis_mm_per_user


def _element_geometry(
    element: ET.Element,
    tolerance: float,
    axis_mm_per_user: tuple[float, float],
) -> BaseGeometry:
    tag = element.tag.rsplit("}", 1)[-1].lower()
    attr = element.attrib
    x_length = lambda key, default=0.0: _user_length(
        attr.get(key, str(default)), axis_mm_per_user=axis_mm_per_user[0]
    )
    y_length = lambda key, default=0.0: _user_length(
        attr.get(key, str(default)), axis_mm_per_user=axis_mm_per_user[1]
    )
    if tag == "path":
        return _rings_to_geometry(
            _parse_path_data(attr.get("d", ""), tolerance),
            attr.get("fill-rule", attr.get("style", "").split("fill-rule:")[-1].split(";")[0] if "fill-rule:" in attr.get("style", "") else "nonzero"),
        )
    if tag == "line":
        return LineString([(x_length("x1"), y_length("y1")),
                           (x_length("x2"), y_length("y2"))])
    if tag in {"polyline", "polygon"}:
        values = [float(value) for value in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", attr.get("points", ""))]
        if len(values) < 4 or len(values) % 2:
            return GeometryCollection()
        points = list(zip(values[::2], values[1::2]))
        return Polygon(points) if tag == "polygon" else LineString(points)
    if tag == "rect":
        x, y = x_length("x"), y_length("y")
        width, height = x_length("width"), y_length("height")
        if width <= 0 or height <= 0:
            return GeometryCollection()
        return box(x, y, x + width, y + height)
    if tag in {"circle", "ellipse"}:
        cx, cy = x_length("cx"), y_length("cy")
        rx = x_length("r") if tag == "circle" else x_length("rx")
        ry = rx if tag == "circle" else y_length("ry")
        if rx <= 0 or ry <= 0:
            return GeometryCollection()
        return Polygon(_circle_points(cx, cy, rx, ry, tolerance))
    return GeometryCollection()


def _iter_geometry(
    element: ET.Element,
    parent_matrix: np.ndarray,
    tolerance: float,
    axis_mm_per_user: tuple[float, float],
):
    tag = element.tag.rsplit("}", 1)[-1].lower()
    if tag in {"defs", "clipPath", "mask", "metadata", "title", "desc", "style"}:
        return
    matrix = parent_matrix @ _parse_transform(element.attrib.get("transform"))
    geometry = _element_geometry(element, tolerance, axis_mm_per_user)
    if not geometry.is_empty:
        yield affine_transform(
            geometry,
            [matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1],
             matrix[0, 2], matrix[1, 2]],
        )
    for child in list(element):
        yield from _iter_geometry(child, matrix, tolerance, axis_mm_per_user)


def load_svg(
    path: str | Path,
    *,
    physical_size_mm: tuple[float, float] | None = None,
    curve_tolerance_mm: float = 0.1,
) -> VectorEngravingDesign:
    """Load SVG paths and basic shapes, flattening curves within the requested tolerance."""
    source = Path(path)
    if curve_tolerance_mm <= 0:
        raise ValueError("curve_tolerance_mm phải lớn hơn 0.")
    try:
        root = ET.parse(source).getroot()
    except (OSError, ET.ParseError) as exc:
        raise SvgLoadError(f"Không đọc được SVG {source}: {exc}") from exc
    view_box_text = root.attrib.get("viewBox")
    if view_box_text:
        view_values = [float(v) for v in re.split(r"[\s,]+", view_box_text.strip())]
        if len(view_values) != 4 or view_values[2] <= 0 or view_values[3] <= 0:
            raise SvgLoadError("viewBox phải gồm x, y, width, height hợp lệ.")
        if not np.isfinite(view_values).all():
            raise SvgLoadError("viewBox phải chứa số hữu hạn.")
        vx, vy, view_width, view_height = view_values
    else:
        width_value = root.attrib.get("width")
        height_value = root.attrib.get("height")
        if not width_value or not height_value:
            raise SvgLoadError("SVG cần viewBox hoặc width/height để xác định tỷ lệ.")
        view_width = _length_mm(width_value) / UNIT_TO_MM["px"]
        view_height = _length_mm(height_value) / UNIT_TO_MM["px"]
        vx = vy = 0.0

    if physical_size_mm is None:
        width_attr, height_attr = root.attrib.get("width"), root.attrib.get("height")
        if width_attr and height_attr:
            viewport_width = _length_mm(width_attr)
            viewport_height = _length_mm(height_attr)
        else:
            viewport_width = view_width * UNIT_TO_MM["px"]
            viewport_height = view_height * UNIT_TO_MM["px"]
    else:
        viewport_width, viewport_height = map(float, physical_size_mm)
        if (
            not np.isfinite([viewport_width, viewport_height]).all()
            or viewport_width <= 0 or viewport_height <= 0
        ):
            raise SvgLoadError("physical_size_mm phải gồm hai giá trị dương.")

    aspect = root.attrib.get("preserveAspectRatio", "xMidYMid meet").strip().split()
    mode = aspect[-1] if aspect else "meet"
    if mode == "none":
        sx, sy = viewport_width / view_width, viewport_height / view_height
        offset_x = offset_y = 0.0
    else:
        factor = (
            max(viewport_width / view_width, viewport_height / view_height)
            if mode == "slice"
            else min(viewport_width / view_width, viewport_height / view_height)
        )
        sx = sy = factor
        align = aspect[0] if aspect and aspect[0] != mode else "xMidYMid"
        spare_x, spare_y = viewport_width - view_width * factor, viewport_height - view_height * factor
        offset_x = 0 if "xMin" in align else spare_x if "xMax" in align else spare_x / 2
        offset_y = 0 if "YMin" in align else spare_y if "YMax" in align else spare_y / 2
    viewport_matrix = np.array([
        [sx, 0, offset_x - sx * vx],
        [0, -sy, offset_y + view_height * sy + sy * vy],
        [0, 0, 1],
    ])
    tolerance_source = curve_tolerance_mm / max(sx, sy)
    geometries = list(
        _iter_geometry(root, viewport_matrix, tolerance_source, (sx, sy))
    )
    if not geometries:
        raise SvgLoadError(f"Không tìm thấy path/shape vector được hỗ trợ trong {source.name}.")
    geometry = unary_union(geometries) if len(geometries) > 1 else geometries[0]
    return VectorEngravingDesign(
        design_id=new_design_id(),
        name=source.stem,
        geometry=geometry,
        source_path=str(source),
        source_units="svg-user-units",
        metadata={
            "format": "svg",
            "view_box": (vx, vy, view_width, view_height),
            "viewport_size_mm": (viewport_width, viewport_height),
            "curve_tolerance_mm": float(curve_tolerance_mm),
            "units_normalized_to": "mm",
        },
    )
