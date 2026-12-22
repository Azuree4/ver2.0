from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from calibration.coordinate_transform import CoordinateTransformer
from geometry.geometry_transform import machine_geometry_to_pixel
from geometry.safe_region import SafeRegionResult


def _polygons(geometry: BaseGeometry) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if hasattr(geometry, "geoms"):
        return [polygon for item in geometry.geoms for polygon in _polygons(item)]
    return []


def _draw_geometry(
    image: np.ndarray,
    geometry: BaseGeometry,
    transformer: CoordinateTransformer,
    image_size: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    *,
    fill: bool = False,
) -> None:
    pixel_geometry = machine_geometry_to_pixel(
        geometry, transformer, image_size=image_size
    )
    for polygon in _polygons(pixel_geometry):
        exterior = np.rint(np.asarray(polygon.exterior.coords)).astype(np.int32)
        interiors = [
            np.rint(np.asarray(ring.coords)).astype(np.int32)
            for ring in polygon.interiors
        ]
        if fill:
            layer = image.copy()
            cv2.fillPoly(layer, [exterior, *interiors], color)
            image[:] = cv2.addWeighted(layer, 0.22, image, 0.78, 0)
        cv2.polylines(image, [exterior], True, color, thickness, cv2.LINE_AA)
        for points in interiors:
            cv2.polylines(image, [points], True, (0, 80, 255), thickness, cv2.LINE_AA)


def draw_safe_region_preview(
    image: np.ndarray,
    result: SafeRegionResult,
    transformer: CoordinateTransformer,
) -> np.ndarray:
    """Render outer/inner contours and safe region over the camera image (BGR)."""
    if image is None or image.ndim < 2 or image.size == 0:
        raise ValueError("Ảnh preview rỗng hoặc không hợp lệ.")
    height, width = image.shape[:2]
    image_size = (width, height)
    canvas = image.copy()
    _draw_geometry(canvas, result.outer_contour, transformer, image_size, (255, 210, 0), 2)
    for inner in result.inner_contours:
        _draw_geometry(canvas, inner, transformer, image_size, (0, 80, 255), 2)
    if not result.safe_region.is_empty:
        _draw_geometry(
            canvas, result.safe_region, transformer, image_size, (40, 220, 40), 2,
            fill=True,
        )
    return canvas
