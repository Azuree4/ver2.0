from __future__ import annotations

from pathlib import Path

import ezdxf
from ezdxf import units as dxf_units
from ezdxf.path import make_path
from shapely.geometry import GeometryCollection, LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from design.design_model import VectorEngravingDesign, new_design_id
from design.design_normalizer import UNIT_TO_MM, normalize_vector_design


class DesignLoadError(ValueError):
    pass


_DXF_UNIT_NAMES = {
    dxf_units.IN: "in",
    dxf_units.FT: "ft",
    dxf_units.MI: "mi",
    dxf_units.MM: "mm",
    dxf_units.CM: "cm",
    dxf_units.M: "m",
}


def _unit_factor_mm(code: int, explicit_units: str | None) -> tuple[float, str]:
    if explicit_units is not None:
        name = explicit_units.strip().lower()
        if name not in UNIT_TO_MM:
            raise DesignLoadError(f"Đơn vị DXF override không được hỗ trợ: {explicit_units!r}.")
        return UNIT_TO_MM[name], name
    name = _DXF_UNIT_NAMES.get(code)
    if name is not None:
        return UNIT_TO_MM[name], name
    if code == 0:
        raise DesignLoadError(
            "DXF không khai báo đơn vị hoặc dùng đơn vị chưa hỗ trợ; truyền units rõ ràng."
        )
    try:
        factor = float(dxf_units.conversion_factor(code, dxf_units.MM))
        name = dxf_units.unit_name(code).lower()
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise DesignLoadError(
            f"Mã đơn vị DXF {code} chưa được hỗ trợ; truyền units rõ ràng."
        ) from exc
    if factor <= 0:
        raise DesignLoadError(f"Mã đơn vị DXF {code} không hợp lệ.")
    return factor, name


def _entity_points(entity, tolerance: float) -> list[tuple[float, float]]:
    if entity.dxftype() in {"ARC", "CIRCLE", "SPLINE"}:
        points = list(entity.flattening(tolerance))
    else:
        points = list(make_path(entity).flattening(tolerance))
    result = [(float(point.x), float(point.y)) for point in points]
    if len(result) > 1 and result[0] == result[-1]:
        result.pop()
    return result


def _entity_geometry(entity, tolerance: float) -> BaseGeometry | None:
    kind = entity.dxftype()
    if kind == "LINE":
        start, end = entity.dxf.start, entity.dxf.end
        return LineString([(start.x, start.y), (end.x, end.y)])
    if kind in {"ARC", "CIRCLE", "POLYLINE", "LWPOLYLINE", "SPLINE"}:
        points = _entity_points(entity, tolerance)
        if len(points) < 2:
            return None
        closed = kind == "CIRCLE" or bool(getattr(entity, "closed", False))
        if kind == "LWPOLYLINE":
            closed = bool(entity.closed)
        if kind == "POLYLINE":
            closed = bool(entity.is_closed)
        if kind == "SPLINE":
            closed = bool(entity.closed)
        if closed and len(points) >= 3:
            return Polygon(points)
        if kind == "CIRCLE":
            return Polygon(points)
        return LineString(points)
    return None


def load_dxf(
    path: str | Path,
    *,
    units: str | None = None,
    curve_tolerance_mm: float = 0.1,
) -> VectorEngravingDesign:
    """Load supported modelspace entities and flatten curves to an mm tolerance."""
    source = Path(path)
    if curve_tolerance_mm <= 0:
        raise ValueError("curve_tolerance_mm phải lớn hơn 0.")
    try:
        document = ezdxf.readfile(source)
    except (OSError, ezdxf.DXFError) as exc:
        raise DesignLoadError(f"Không đọc được DXF {source}: {exc}") from exc
    factor, unit_name = _unit_factor_mm(int(document.units), units)
    tolerance_source = float(curve_tolerance_mm) / factor
    geometries = []
    ignored: dict[str, int] = {}
    modelspace = document.modelspace()
    for entity in modelspace:
        if entity.dxftype() not in {
            "LINE", "ARC", "CIRCLE", "POLYLINE", "LWPOLYLINE", "SPLINE"
        }:
            ignored[entity.dxftype()] = ignored.get(entity.dxftype(), 0) + 1
            continue
        try:
            geometry = _entity_geometry(entity, tolerance_source)
        except (ValueError, TypeError, AttributeError, ezdxf.DXFError) as exc:
            raise DesignLoadError(
                f"Không xử lý được entity {entity.dxftype()} trong {source.name}: {exc}"
            ) from exc
        if geometry is not None and not geometry.is_empty:
            geometries.append(geometry)
    if not geometries:
        raise DesignLoadError(f"Không tìm thấy entity vector được hỗ trợ trong {source.name}.")
    geometry = unary_union(geometries) if len(geometries) > 1 else geometries[0]
    return normalize_vector_design(
        new_design_id(),
        source.stem,
        geometry,
        source_units=unit_name,
        source_path=str(source),
        metadata={
            "format": "dxf",
            "dxf_units_code": int(document.units),
            "curve_tolerance_mm": float(curve_tolerance_mm),
            "ignored_entity_types": ignored,
            "entity_count": len(geometries),
        },
    )
