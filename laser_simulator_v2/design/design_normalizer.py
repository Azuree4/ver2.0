from __future__ import annotations

from dataclasses import replace
from math import cos, radians, sin

import numpy as np
from shapely import make_valid
from shapely import transform as shapely_transform
from shapely.affinity import rotate, scale, translate
from shapely.geometry.base import BaseGeometry

from design.design_model import RasterEngravingDesign, VectorEngravingDesign


UNIT_TO_MM = {
    "mm": 1.0,
    "millimeter": 1.0,
    "millimeters": 1.0,
    "cm": 10.0,
    "centimeter": 10.0,
    "m": 1000.0,
    "meter": 1000.0,
    "meters": 1000.0,
    "km": 1000000.0,
    "kilometer": 1000000.0,
    "kilometers": 1000000.0,
    "dm": 100.0,
    "um": 0.001,
    "micron": 0.001,
    "microns": 0.001,
    "in": 25.4,
    "inch": 25.4,
    "inches": 25.4,
    "ft": 304.8,
    "foot": 304.8,
    "feet": 304.8,
    "yd": 914.4,
    "yard": 914.4,
    "yards": 914.4,
    "mil": 0.0254,
    "pt": 25.4 / 72.0,
    "point": 25.4 / 72.0,
    "pc": 25.4 / 6.0,
    "pica": 25.4 / 6.0,
    "q": 25.4 / 101.6,
    "px": 25.4 / 96.0,
    "pixel": 25.4 / 96.0,
    "mi": 1609344.0,
    "mile": 1609344.0,
}


class DesignNormalizationError(ValueError):
    pass


def convert_geometry_to_mm(
    geometry: BaseGeometry, units: str
) -> BaseGeometry:
    """Scale all vector coordinates uniformly from a declared source unit to mm."""
    if geometry is None or geometry.is_empty:
        raise DesignNormalizationError("Geometry thiết kế rỗng.")
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    key = units.strip().lower()
    if key not in UNIT_TO_MM:
        raise DesignNormalizationError(
            f"Không biết đơn vị {units!r}; không thể đoán tỷ lệ sang mm."
        )
    factor = UNIT_TO_MM[key]
    if not np.isfinite(factor) or factor <= 0:
        raise DesignNormalizationError("Hệ số đổi đơn vị không hợp lệ.")
    if factor == 1.0:
        return geometry

    def map_coordinates(coordinates):
        return np.asarray(coordinates, dtype=np.float64) * factor

    return shapely_transform(geometry, map_coordinates)


def normalize_vector_design(
    design_id: str,
    name: str,
    geometry: BaseGeometry,
    *,
    source_units: str,
    source_path: str | None = None,
    metadata: dict | None = None,
) -> VectorEngravingDesign:
    converted = convert_geometry_to_mm(geometry, source_units)
    return VectorEngravingDesign(
        design_id=design_id,
        name=name,
        geometry=converted,
        source_path=source_path,
        source_units=source_units,
        metadata={
            **(metadata or {}),
            "units_normalized_to": "mm",
            "source_bbox": tuple(float(v) for v in geometry.bounds),
        },
    )


def transform_vector_design(
    design: VectorEngravingDesign,
    *,
    scale_x: float = 1.0,
    scale_y: float | None = None,
    rotation_deg: float = 0.0,
    translation_xy_mm: tuple[float, float] = (0.0, 0.0),
) -> VectorEngravingDesign:
    """Scale, rotate around the geometry center, then translate in machine mm."""
    if design.geometry is None or design.geometry.is_empty:
        raise DesignNormalizationError("Không thể biến đổi vector design rỗng.")
    if len(translation_xy_mm) != 2:
        raise DesignNormalizationError("translation_xy_mm cần đúng hai tọa độ.")
    sy = scale_x if scale_y is None else scale_y
    values = [scale_x, sy, rotation_deg, *translation_xy_mm]
    if not np.isfinite(values).all() or scale_x <= 0 or sy <= 0:
        raise DesignNormalizationError("Scale phải dương và mọi phép biến đổi phải hữu hạn.")
    geometry = scale(design.geometry, xfact=scale_x, yfact=sy, origin="center")
    geometry = rotate(geometry, rotation_deg, origin="center", use_radians=False)
    geometry = translate(geometry, xoff=translation_xy_mm[0], yoff=translation_xy_mm[1])
    return replace(
        design,
        geometry=geometry,
        metadata={
            **design.metadata,
            "last_transform": {
                "scale_x": float(scale_x),
                "scale_y": float(sy),
                "rotation_deg": float(rotation_deg),
                "translation_xy_mm": tuple(map(float, translation_xy_mm)),
            },
        },
    )


def _affine6(matrix: np.ndarray) -> tuple[float, float, float, float, float, float]:
    return (
        float(matrix[0, 0]), float(matrix[0, 1]),
        float(matrix[1, 0]), float(matrix[1, 1]),
        float(matrix[0, 2]), float(matrix[1, 2]),
    )


def transform_raster_design(
    design: RasterEngravingDesign,
    *,
    scale_x: float = 1.0,
    scale_y: float | None = None,
    rotation_deg: float = 0.0,
    translation_xy_mm: tuple[float, float] = (0.0, 0.0),
) -> RasterEngravingDesign:
    """Record a non-destructive raster placement transform in machine millimetres."""
    if len(translation_xy_mm) != 2:
        raise DesignNormalizationError("translation_xy_mm cần đúng hai tọa độ.")
    sy = scale_x if scale_y is None else scale_y
    values = [scale_x, sy, rotation_deg, *translation_xy_mm]
    if not np.isfinite(values).all() or scale_x <= 0 or sy <= 0:
        raise DesignNormalizationError("Scale phải dương và mọi phép biến đổi phải hữu hạn.")

    min_x, min_y, max_x, max_y = design.bbox_xyxy_mm
    center_x, center_y = (min_x + max_x) / 2, (min_y + max_y) / 2
    angle = radians(rotation_deg)
    rotation_scale = np.array([
        [cos(angle) * scale_x, -sin(angle) * sy, 0.0],
        [sin(angle) * scale_x, cos(angle) * sy, 0.0],
        [0.0, 0.0, 1.0],
    ])
    operation = (
        np.array([[1, 0, center_x + translation_xy_mm[0]],
                  [0, 1, center_y + translation_xy_mm[1]], [0, 0, 1]])
        @ rotation_scale
        @ np.array([[1, 0, -center_x], [0, 1, -center_y], [0, 0, 1]])
    )
    a, b, d, e, xoff, yoff = design.transform_matrix
    current = np.array([[a, b, xoff], [d, e, yoff], [0, 0, 1]], dtype=float)
    result = operation @ current
    return replace(
        design,
        transform_matrix=_affine6(result),
        metadata={
            **design.metadata,
            "last_transform": {
                "scale_x": float(scale_x), "scale_y": float(sy),
                "rotation_deg": float(rotation_deg),
                "translation_xy_mm": tuple(map(float, translation_xy_mm)),
            },
        },
    )

