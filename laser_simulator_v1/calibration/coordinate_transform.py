from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees
from typing import Mapping, Any

import numpy as np
from shapely.geometry import MultiPoint, box

from calibration.camera_calibration import CameraCalibration
from calibration.distortion import undistort_points
from calibration.homography import HomographyCalibration
from geometry.models import ValidationResult
from workpiece.models import Workpiece


MACHINE_BED_WIDTH_MM = 300.0
MACHINE_BED_HEIGHT_MM = 300.0


class CalibrationNotAvailableError(RuntimeError):
    pass


@dataclass(slots=True)
class CoordinateTransformResult:
    instance_id: str
    center_xy: tuple[float, float] | None
    contour_xy: np.ndarray | None
    direction_vector_xy: tuple[float, float] | None
    angle_deg: float | None
    angle_convention: str
    units: str
    coordinate_frame: str
    calibration_applied: bool
    within_machine_bed: bool | None
    validation: ValidationResult | None


class CoordinateTransformer:
    """Map Workpiece image geometry into the calibrated 300×300 mm bed frame."""

    def __init__(
        self,
        homography: HomographyCalibration | None = None,
        camera_calibration: CameraCalibration | None = None,
        *,
        enabled: bool = False,
        bed_width_mm: float = MACHINE_BED_WIDTH_MM,
        bed_height_mm: float = MACHINE_BED_HEIGHT_MM,
        bounds_tolerance_mm: float = 1e-6,
    ) -> None:
        if bed_width_mm <= 0 or bed_height_mm <= 0:
            raise ValueError("Kích thước bàn máy phải lớn hơn 0.")
        if bounds_tolerance_mm < 0:
            raise ValueError("Dung sai kiểm tra biên không thể âm.")
        self.homography = homography
        self.camera_calibration = camera_calibration
        self.enabled = bool(enabled)
        self.bed_width_mm = float(bed_width_mm)
        self.bed_height_mm = float(bed_height_mm)
        self.bounds_tolerance_mm = float(bounds_tolerance_mm)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        homography: HomographyCalibration | None = None,
        camera_calibration: CameraCalibration | None = None,
    ) -> CoordinateTransformer:
        """Create transformer from app_config.yaml data; calibration stays off by default."""
        machine = config.get("machine", {})
        calibration = config.get("calibration", {})
        if machine.get("origin", "bottom_left") != "bottom_left":
            raise ValueError("CoordinateTransformer yêu cầu gốc bàn máy dưới-trái.")
        if machine.get("x_positive", "right") != "right" or machine.get("y_positive", "up") != "up":
            raise ValueError("CoordinateTransformer yêu cầu X sang phải và Y hướng lên.")
        if machine.get("units", "mm") != "mm":
            raise ValueError("Kích thước bàn máy phải dùng đơn vị mm.")
        enabled = bool(calibration.get("enabled", False))
        if enabled and homography is None:
            raise CalibrationNotAvailableError(
                "calibration.enabled=true nhưng chưa nạp homography đã hiệu chuẩn."
            )
        configured_pixel_space = calibration.get("homography_pixel_space")
        if (enabled and homography is not None and configured_pixel_space is not None
                and configured_pixel_space != homography.pixel_space):
            raise ValueError("homography_pixel_space trong cấu hình không khớp file homography.")
        if enabled and homography is not None and homography.pixel_space == "undistorted" \
                and camera_calibration is None:
            raise CalibrationNotAvailableError(
                "Homography yêu cầu camera calibration để khử méo các điểm đầu vào."
            )
        return cls(
            homography=homography,
            camera_calibration=camera_calibration,
            enabled=enabled,
            bed_width_mm=float(machine.get("bed_width_mm", MACHINE_BED_WIDTH_MM)),
            bed_height_mm=float(machine.get("bed_height_mm", MACHINE_BED_HEIGHT_MM)),
        )

    def set_enabled(self, enabled: bool) -> None:
        """Toggle calibrated machine output versus raw pixel-space comparison."""
        self.enabled = bool(enabled)

    def _to_homography_space(
        self, points_px: np.ndarray, image_size: tuple[int, int] | None = None
    ) -> np.ndarray:
        if self.homography is None:
            raise CalibrationNotAvailableError("Chưa nạp homography đã hiệu chuẩn.")
        if self.homography.image_size is not None and image_size is None:
            raise ValueError("Cần truyền image_size=(width, height) của ảnh đang biến đổi.")
        if image_size is not None and self.homography.image_size is not None:
            if tuple(map(int, image_size)) != self.homography.image_size:
                raise ValueError("Kích thước ảnh khác kích thước dùng khi hiệu chuẩn homography.")
        points = np.asarray(points_px, dtype=np.float64)
        if self.homography.pixel_space == "undistorted":
            if self.camera_calibration is None:
                raise CalibrationNotAvailableError(
                    "Homography được fit trên pixel đã khử méo; cần camera calibration tương ứng."
                )
            if image_size is not None:
                self.camera_calibration.validate_image_size(image_size)
            return undistort_points(
                points, self.camera_calibration, image_size=image_size
            )
        return points

    def transform_points(
        self, points_px: np.ndarray, *, image_size: tuple[int, int] | None = None
    ) -> np.ndarray:
        """Transform any point or full contour; when disabled, return unchanged pixels."""
        points = np.asarray(points_px, dtype=np.float64)
        if points.size == 0 or points.shape[-1:] != (2,) or not np.isfinite(points).all():
            raise ValueError("Điểm phải có dạng (..., 2) và chứa số hữu hạn.")
        if not self.enabled:
            return points.copy()
        if self.homography is None:
            raise CalibrationNotAvailableError("Không thể bật chuyển đổi khi chưa có homography.")
        return self.homography.transform_points(self._to_homography_space(points, image_size))

    def transform_vector(
        self,
        origin_xy_px: tuple[float, float],
        vector_xy_px: tuple[float, float],
        *,
        image_size: tuple[int, int] | None = None,
    ) -> tuple[float, float]:
        """Transform a local direction by mapping its origin and endpoint."""
        origin = np.asarray(origin_xy_px, dtype=np.float64)
        vector = np.asarray(vector_xy_px, dtype=np.float64)
        if origin.shape != (2,) or vector.shape != (2,) or not np.isfinite([*origin, *vector]).all():
            raise ValueError("Origin và vector phải là cặp tọa độ hữu hạn.")
        if not self.enabled:
            return float(vector[0]), float(vector[1])
        endpoints = self.transform_points(
            np.vstack((origin, origin + vector)), image_size=image_size
        )
        delta = endpoints[1] - endpoints[0]
        if not np.isfinite(delta).all() or np.linalg.norm(delta) < 1e-12:
            raise ValueError("Vector định hướng suy biến sau biến đổi.")
        return float(delta[0]), float(delta[1])

    def transform_workpiece(
        self, workpiece: Workpiece, *, image_size: tuple[int, int] | None = None
    ) -> CoordinateTransformResult:
        """Transform center, every contour vertex and pose direction without mutating source."""
        contour_px = self._contour_points(workpiece.contour)
        if not self.enabled:
            return CoordinateTransformResult(
                instance_id=workpiece.instance_id,
                center_xy=None if workpiece.center_xy_px is None else tuple(map(float, workpiece.center_xy_px)),
                contour_xy=contour_px,
                direction_vector_xy=self._raw_vector(workpiece.axis_endpoints_xy_px),
                angle_deg=workpiece.angle_deg,
                angle_convention="legacy_bottom_left_ccw",
                units="px",
                coordinate_frame="camera_image_top_left",
                calibration_applied=False,
                within_machine_bed=None,
                validation=None,
            )

        if self.homography is None:
            raise CalibrationNotAvailableError("Không thể bật chuyển đổi khi chưa có homography.")
        if image_size is None:
            stored_size = workpiece.metadata.get("image_size_px")
            if stored_size is not None:
                image_size = tuple(stored_size)
        if self.homography.image_size is not None and image_size is None:
            raise ValueError(
                "Workpiece thiếu image_size_px; truyền image_size để xác minh đúng kích thước ảnh calibration."
            )
        center_machine = None
        if workpiece.center_xy_px is not None:
            center_machine = self.transform_points(
                np.asarray(workpiece.center_xy_px, dtype=np.float64), image_size=image_size
            ).reshape(2)
        contour_machine = None
        if contour_px is not None:
            contour_machine = self.transform_points(contour_px, image_size=image_size).reshape(-1, 2)

        vector_machine = None
        angle_machine = None
        if workpiece.axis_endpoints_xy_px is not None:
            start, end = workpiece.axis_endpoints_xy_px
            vector_px = (end[0] - start[0], end[1] - start[1])
            vector_machine = self.transform_vector(start, vector_px, image_size=image_size)
            if np.linalg.norm(vector_machine) < 1e-12:
                raise ValueError("Vector pose bị suy biến trong hệ tọa độ máy.")
            angle_machine = degrees(atan2(vector_machine[1], vector_machine[0]))

        validation, within = self._validate_bounds(center_machine, contour_machine)
        return CoordinateTransformResult(
            instance_id=workpiece.instance_id,
            center_xy=None if center_machine is None else tuple(map(float, center_machine)),
            contour_xy=contour_machine,
            direction_vector_xy=vector_machine,
            angle_deg=None if angle_machine is None else float(angle_machine),
            angle_convention="machine_x_ccw",
            units="mm",
            coordinate_frame="machine_bottom_left",
            calibration_applied=True,
            within_machine_bed=within,
            validation=validation,
        )

    @staticmethod
    def _contour_points(contour: np.ndarray | None) -> np.ndarray | None:
        if contour is None:
            return None
        points = np.asarray(contour, dtype=np.float64)
        if points.size == 0 or points.shape[-1] != 2 or not np.isfinite(points).all():
            raise ValueError("Contour rỗng hoặc không có tọa độ hợp lệ.")
        return points.reshape(-1, 2).copy()

    @staticmethod
    def _raw_vector(
        endpoints: tuple[tuple[float, float], tuple[float, float]] | None,
    ) -> tuple[float, float] | None:
        if endpoints is None:
            return None
        start, end = endpoints
        return float(end[0] - start[0]), float(end[1] - start[1])

    def _validate_bounds(
        self, center: np.ndarray | None, contour: np.ndarray | None
    ) -> tuple[ValidationResult | None, bool | None]:
        parts = []
        if center is not None:
            parts.append(np.asarray(center).reshape(1, 2))
        if contour is not None and len(contour):
            parts.append(np.asarray(contour).reshape(-1, 2))
        if not parts:
            return None, None
        points = np.vstack(parts)
        epsilon = self.bounds_tolerance_mm
        machine_bed = box(
            -epsilon, -epsilon,
            self.bed_width_mm + epsilon, self.bed_height_mm + epsilon,
        )
        inside = bool(machine_bed.covers(MultiPoint(points.tolist())))
        errors = () if inside else ("Tâm hoặc contour nằm ngoài bàn máy.",)
        validation = ValidationResult(
            valid=inside,
            errors=errors,
            details={
                "min_x_mm": float(points[:, 0].min()),
                "min_y_mm": float(points[:, 1].min()),
                "max_x_mm": float(points[:, 0].max()),
                "max_y_mm": float(points[:, 1].max()),
                "bed_width_mm": self.bed_width_mm,
                "bed_height_mm": self.bed_height_mm,
                "floating_point_tolerance_mm": self.bounds_tolerance_mm,
            },
        )
        return validation, inside
