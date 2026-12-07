from __future__ import annotations

from collections.abc import Iterable

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid


class GeometryProcessingError(ValueError):
    """Raised when input cannot safely be used for engraving geometry."""


def polygonal_parts(geometry: BaseGeometry) -> list[Polygon]:
    """Return non-empty Polygon parts, including polygons nested in collections."""
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        return [part for item in geometry.geoms for part in polygonal_parts(item)]
    return []


def make_valid_polygonal(geometry: BaseGeometry, *, allow_empty: bool = False) -> BaseGeometry:
    """Repair topology and retain only polygonal area; reject collapsed geometry."""
    if geometry.is_empty:
        if allow_empty:
            return GeometryCollection()
        raise GeometryProcessingError("Geometry đầu vào rỗng.")
    repaired = geometry if geometry.is_valid else make_valid(geometry)
    parts = polygonal_parts(repaired)
    if not parts:
        if allow_empty:
            return GeometryCollection()
        raise GeometryProcessingError("Geometry không tạo được vùng polygon có diện tích.")
    result: BaseGeometry = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    if not result.is_valid:
        result = unary_union(parts)
    if result.is_empty and not allow_empty:
        raise GeometryProcessingError("Polygon sau xử lý bị rỗng.")
    if not result.is_valid:
        raise GeometryProcessingError("Không thể sửa polygon thành geometry hợp lệ.")
    return result


def polygon_from_rings(
    exterior: Iterable[tuple[float, float]],
    holes: Iterable[Iterable[tuple[float, float]]] = (),
) -> BaseGeometry:
    """Build a valid polygon from machine-coordinate rings."""
    try:
        polygon = Polygon(exterior, holes)
    except (TypeError, ValueError) as exc:
        raise GeometryProcessingError(f"Không tạo được polygon từ contour: {exc}") from exc
    if polygon.is_empty or polygon.area <= 0:
        raise GeometryProcessingError("Contour tạo polygon rỗng hoặc không có diện tích.")
    return make_valid_polygonal(polygon)


def inward_buffer(geometry: BaseGeometry, margin_mm: float) -> BaseGeometry:
    """Move a polygon boundary inward by a non-negative millimetre margin."""
    if margin_mm < 0:
        raise ValueError("safety_margin_mm không thể âm.")
    valid = make_valid_polygonal(geometry)
    result = valid.buffer(-float(margin_mm), join_style="mitre")
    return make_valid_polygonal(result, allow_empty=True)


def safe_difference(
    subject: BaseGeometry,
    subtractors: Iterable[BaseGeometry],
    *,
    allow_empty: bool = True,
) -> BaseGeometry:
    """Perform a topology-checked Boolean difference between polygonal regions."""
    result = make_valid_polygonal(subject)
    for subtractor in subtractors:
        if subtractor is None or subtractor.is_empty:
            continue
        cut = make_valid_polygonal(subtractor)
        result = result.difference(cut)
        if result.is_empty:
            if allow_empty:
                return GeometryCollection()
            raise GeometryProcessingError("Boolean Difference tạo geometry rỗng.")
        result = make_valid_polygonal(result, allow_empty=allow_empty)
    return result

