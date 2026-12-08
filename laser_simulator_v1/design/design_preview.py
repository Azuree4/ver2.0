from __future__ import annotations

from collections.abc import Iterable
from io import BytesIO

import cv2
import numpy as np
from shapely import transform as shapely_transform
from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from design.design_model import Design, RasterEngravingDesign, VectorEngravingDesign


def _vector_geometries(geometry: BaseGeometry) -> Iterable[BaseGeometry]:
    if geometry.is_empty:
        return
    if isinstance(geometry, (Polygon, LineString, MultiPolygon, MultiLineString)):
        if isinstance(geometry, (MultiPolygon, MultiLineString)):
            for part in geometry.geoms:
                yield from _vector_geometries(part)
        else:
            yield geometry
    elif isinstance(geometry, GeometryCollection):
        for part in geometry.geoms:
            yield from _vector_geometries(part)


def _draw_vector(image, geometry, bounds, scale, padding, color):
    min_x, min_y, max_x, max_y = bounds
    pad_x, pad_y = padding

    def to_pixel(coordinates):
        points = np.asarray(coordinates, dtype=np.float64).copy()
        points[:, 0] = pad_x + (points[:, 0] - min_x) * scale
        points[:, 1] = pad_y + (max_y - points[:, 1]) * scale
        return points

    pixels = shapely_transform(geometry, to_pixel)
    geometries = list(_vector_geometries(pixels))
    for item in geometries:
        if isinstance(item, Polygon):
            exterior = np.rint(np.asarray(item.exterior.coords)).astype(np.int32)
            cv2.polylines(image, [exterior], True, color, 2, cv2.LINE_AA)
            for ring in item.interiors:
                points = np.rint(np.asarray(ring.coords)).astype(np.int32)
                cv2.polylines(image, [points], True, (0, 0, 220), 1, cv2.LINE_AA)
        elif isinstance(item, LineString):
            points = np.rint(np.asarray(item.coords)).astype(np.int32)
            if len(points) >= 2:
                cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)


def _raster_bgr(raster: RasterEngravingDesign) -> np.ndarray:
    from PIL import Image

    data = raster.raster_data
    try:
        source = (
            Image.open(BytesIO(raster.source_data))
            if raster.source_data is not None
            else Image.fromarray(data, mode=raster.image_mode)
        )
        rgba = np.asarray(source.convert("RGBA")).copy()
    except (TypeError, ValueError):
        if data.ndim == 2:
            rgba = np.repeat(data[:, :, None], 4, axis=2)
            rgba[:, :, 3] = 255
        else:
            raise ValueError(f"Không preview được raster mode {raster.image_mode!r}.")
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def render_design_preview(
    designs: Design | Iterable[Design],
    *,
    canvas_size: tuple[int, int] = (900, 650),
    padding_px: int = 30,
) -> np.ndarray:
    """Render vector outlines and source raster pixels in a proportionally scaled mm view."""
    items = [designs] if isinstance(designs, (VectorEngravingDesign, RasterEngravingDesign)) else list(designs)
    if not items:
        raise ValueError("Không có design để preview.")
    width_px, height_px = map(int, canvas_size)
    if width_px <= 2 * padding_px or height_px <= 2 * padding_px:
        raise ValueError("Canvas quá nhỏ so với padding.")
    bounds = [design.bbox_xyxy_mm for design in items]
    min_x = min(bound[0] for bound in bounds)
    min_y = min(bound[1] for bound in bounds)
    max_x = max(bound[2] for bound in bounds)
    max_y = max(bound[3] for bound in bounds)
    physical_width = max(max_x - min_x, 1e-9)
    physical_height = max(max_y - min_y, 1e-9)
    scale_factor = min(
        (width_px - 2 * padding_px) / physical_width,
        (height_px - 2 * padding_px) / physical_height,
    )
    used_width, used_height = physical_width * scale_factor, physical_height * scale_factor
    pad_x = int(round((width_px - used_width) / 2))
    pad_y = int(round((height_px - used_height) / 2))
    # A separate horizontal/vertical screen offset preserves the design aspect ratio.
    image = np.full((height_px, width_px, 3), 250, dtype=np.uint8)

    for design in items:
        if isinstance(design, VectorEngravingDesign):
            _draw_vector(
                image, design.geometry, (min_x, min_y, max_x, max_y),
                scale_factor, (pad_x, pad_y), (30, 30, 220),
            )
        else:
            raster = _raster_bgr(design)
            source_h, source_w = raster.shape[:2]
            a, b, d, e, xoff, yoff = design.transform_matrix
            physical_w, physical_h = design.physical_size_mm
            matrix = np.array([
                [
                    scale_factor * a * physical_w / source_w,
                    -scale_factor * b * physical_h / source_h,
                    pad_x + scale_factor * (xoff - a * physical_w / 2 + b * physical_h / 2 - min_x),
                ],
                [
                    -scale_factor * d * physical_w / source_w,
                    scale_factor * e * physical_h / source_h,
                    pad_y + scale_factor * (max_y + d * physical_w / 2 - e * physical_h / 2 - yoff),
                ],
            ], dtype=np.float64)
            warped = cv2.warpAffine(
                raster, matrix, (width_px, height_px),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                borderValue=(250, 250, 250),
            )
            source_mask = np.asarray(_raster_alpha_mask(design), dtype=np.uint8)
            mask = cv2.warpAffine(
                source_mask, matrix,
                (width_px, height_px), flags=cv2.INTER_NEAREST,
            )
            image[mask > 0] = warped[mask > 0]
    return image


def _raster_alpha_mask(raster: RasterEngravingDesign) -> np.ndarray:
    from PIL import Image

    try:
        source = (
            Image.open(BytesIO(raster.source_data))
            if raster.source_data is not None
            else Image.fromarray(raster.raster_data, mode=raster.image_mode)
        )
        return np.asarray(
            source.convert("RGBA")
        )[:, :, 3]
    except (TypeError, ValueError):
        return np.full(raster.raster_data.shape[:2], 255, dtype=np.uint8)
