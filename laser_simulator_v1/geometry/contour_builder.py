from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from calibration.coordinate_transform import CoordinateTransformer
from geometry.geometry_transform import pixel_geometry_to_mm
from geometry.polygon_operations import GeometryProcessingError, make_valid_polygonal, polygonal_parts
from workpiece.models import Workpiece


@dataclass(slots=True)
class WorkpieceGeometry:
    instance_id: str
    class_name: str
    outer_contour_mm: BaseGeometry
    inner_contours_mm: tuple[BaseGeometry, ...]
    complete_geometry_mm: BaseGeometry
    units: str = "mm"


class ContourBuilder:
    """Build polygonal Workpiece geometry from vision masks and calibrated coordinates."""

    def __init__(self, transformer: CoordinateTransformer) -> None:
        self.transformer = transformer

    def build(
        self,
        workpiece: Workpiece,
        *,
        image_size: tuple[int, int] | None = None,
        inner_contours_px: Iterable[np.ndarray] | None = None,
    ) -> WorkpieceGeometry:
        if workpiece.contour is None:
            raise GeometryProcessingError(f"{workpiece.instance_id}: thiếu outer contour.")
        outer_points = self._points(workpiece.contour, "outer contour")
        if image_size is None:
            image_size = workpiece.metadata.get("image_size_px")
        outer_px: BaseGeometry = make_valid_polygonal(Polygon(outer_points))
        holes_px = list(inner_contours_px) if inner_contours_px is not None else self._mask_holes(workpiece)
        inner_geometries_px: list[BaseGeometry] = []
        for contour in holes_px:
            points = self._points(contour, "inner contour")
            inner_geometries_px.append(make_valid_polygonal(Polygon(points)))

        source_geometry = outer_px
        if inner_geometries_px:
            holes = [
                list(polygon.exterior.coords)
                for geometry in inner_geometries_px
                for polygon in polygonal_parts(geometry)
            ]
            source_geometry = make_valid_polygonal(Polygon(outer_points, holes))

        outer_mm = pixel_geometry_to_mm(outer_px, self.transformer, image_size=image_size)
        inner_mm = tuple(
            pixel_geometry_to_mm(geometry, self.transformer, image_size=image_size)
            for geometry in inner_geometries_px
        )
        source_mm = pixel_geometry_to_mm(source_geometry, self.transformer, image_size=image_size)
        if any(not outer_mm.covers(inner) for inner in inner_mm):
            raise GeometryProcessingError(
                f"{workpiece.instance_id}: inner contour nằm ngoài outer contour."
            )
        return WorkpieceGeometry(
            instance_id=workpiece.instance_id,
            class_name=workpiece.class_name,
            outer_contour_mm=outer_mm,
            inner_contours_mm=inner_mm,
            complete_geometry_mm=source_mm,
        )

    @staticmethod
    def _points(contour: np.ndarray, label: str) -> np.ndarray:
        points = np.asarray(contour, dtype=np.float64)
        if points.size == 0 or points.shape[-1] != 2 or not np.isfinite(points).all():
            raise GeometryProcessingError(f"{label} rỗng hoặc tọa độ không hợp lệ.")
        points = points.reshape(-1, 2)
        if len(points) < 3:
            raise GeometryProcessingError(f"{label} cần ít nhất ba điểm.")
        return points

    @staticmethod
    def _mask_holes(workpiece: Workpiece) -> list[np.ndarray]:
        verified = workpiece.metadata.get("inner_contours_px")
        if verified is not None:
            return [np.asarray(contour).copy() for contour in verified]
        mask = workpiece.mask
        bbox = workpiece.bbox_xyxy_px
        if mask is None or np.asarray(mask).ndim != 2 or np.asarray(mask).size == 0 or bbox is None:
            return []
        binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return []
        x1, y1, _, _ = bbox
        holes = []
        for index, relation in enumerate(hierarchy[0]):
            if int(relation[3]) >= 0 and cv2.contourArea(contours[index]) > 0:
                contour = contours[index].astype(np.float64)
                contour[:, 0, 0] += float(x1)
                contour[:, 0, 1] += float(y1)
                holes.append(contour)
        return holes

