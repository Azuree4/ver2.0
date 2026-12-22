from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from shapely import make_valid
from shapely import transform as shapely_transform
from shapely.affinity import rotate, scale, translate
from shapely.geometry.base import BaseGeometry

from geometry.polygon_operations import GeometryProcessingError, make_valid_polygonal

if TYPE_CHECKING:
    from calibration.coordinate_transform import CoordinateTransformer


def transform_design_geometry(
    geometry: BaseGeometry,
    *,
    scale_factor: float = 1.0,
    rotation_deg: float = 0.0,
    position_xy_mm: tuple[float, float] | None = None,
    translation_xy_mm: tuple[float, float] = (0.0, 0.0),
) -> BaseGeometry:
    """Uniformly scale/rotate a vector design around its bbox center, then place it."""
    if geometry is None or geometry.is_empty:
        raise ValueError("Không thể biến đổi geometry thiết kế rỗng.")
    if len(translation_xy_mm) != 2:
        raise ValueError("translation_xy_mm cần đúng hai tọa độ.")
    values = [scale_factor, rotation_deg, *translation_xy_mm]
    if position_xy_mm is not None:
        if len(position_xy_mm) != 2:
            raise ValueError("position_xy_mm cần đúng hai tọa độ.")
        values.extend(position_xy_mm)
    if not np.isfinite(values).all() or scale_factor <= 0:
        raise ValueError("Scale phải dương và các tọa độ/góc phải hữu hạn.")
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    min_x, min_y, max_x, max_y = geometry.bounds
    center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
    result = scale(geometry, xfact=scale_factor, yfact=scale_factor, origin=center)
    result = rotate(result, rotation_deg, origin=center, use_radians=False)
    if position_xy_mm is not None:
        offset_x = position_xy_mm[0] - center[0] + translation_xy_mm[0]
        offset_y = position_xy_mm[1] - center[1] + translation_xy_mm[1]
    else:
        offset_x, offset_y = translation_xy_mm
    return translate(result, xoff=offset_x, yoff=offset_y)


def pixel_geometry_to_mm(
    geometry: BaseGeometry,
    transformer: CoordinateTransformer,
    *,
    image_size: tuple[int, int] | None = None,
) -> BaseGeometry:
    """Project every vertex, including polygon holes, through calibrated camera mapping."""
    if geometry is None or geometry.is_empty:
        raise GeometryProcessingError("Không thể đổi geometry rỗng sang mm.")
    if not transformer.enabled:
        raise GeometryProcessingError("Cần bật calibration trước khi tạo geometry theo mm.")

    def map_xy(coordinates):
        return transformer.transform_points(
            np.asarray(coordinates, dtype=float), image_size=image_size
        )

    try:
        result = shapely_transform(geometry, map_xy)
    except Exception as exc:
        raise GeometryProcessingError(f"Không đổi được contour pixel sang mm: {exc}") from exc
    return make_valid_polygonal(result)


def machine_geometry_to_pixel(
    geometry: BaseGeometry,
    transformer: CoordinateTransformer,
    *,
    image_size: tuple[int, int] | None = None,
) -> BaseGeometry:
    """Invert the calibrated planar mapping for Workspace preview in camera pixels."""
    if geometry is None or geometry.is_empty:
        raise GeometryProcessingError("Không thể preview geometry rỗng.")
    if not transformer.enabled or transformer.homography is None:
        raise GeometryProcessingError("Cần homography đang bật để preview geometry lên ảnh.")
    homography = transformer.homography
    if homography.pixel_space != "raw":
        raise GeometryProcessingError(
            "Preview ngược chỉ hỗ trợ homography raw; ảnh đã méo cần phép distortion ngược riêng."
        )
    if homography.image_size is not None and image_size is None:
        raise GeometryProcessingError("Cần image_size=(width, height) cho preview.")
    if image_size is not None and homography.image_size is not None and tuple(image_size) != homography.image_size:
        raise GeometryProcessingError("Kích thước ảnh không khớp homography.")
    inverse = np.linalg.inv(homography.matrix)

    def map_xy(coordinates):
        points = np.asarray(coordinates, dtype=float)
        from calibration.homography import apply_homography

        return apply_homography(points, inverse)

    try:
        result = shapely_transform(geometry, map_xy)
    except Exception as exc:
        raise GeometryProcessingError(f"Không chiếu được geometry mm lên ảnh: {exc}") from exc
    return make_valid_polygonal(result)

