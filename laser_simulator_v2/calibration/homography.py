from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from calibration.camera_calibration import CameraCalibration
from calibration.distortion import undistort_points


@dataclass(slots=True)
class HomographyCalibration:
    matrix: np.ndarray
    pixel_space: str
    reprojection_rms_mm: float
    max_reprojection_error_mm: float
    inlier_count: int
    point_errors_mm: tuple[float, ...]
    image_size: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        self.matrix = np.asarray(self.matrix, dtype=np.float64).reshape(3, 3)
        if not np.isfinite(self.matrix).all() or abs(np.linalg.det(self.matrix)) < 1e-12:
            raise ValueError("Ma trận homography không hữu hạn hoặc suy biến.")
        if self.pixel_space not in {"raw", "undistorted"}:
            raise ValueError("pixel_space phải là 'raw' hoặc 'undistorted'.")
        if (not np.isfinite(self.reprojection_rms_mm) or self.reprojection_rms_mm < 0
                or not np.isfinite(self.max_reprojection_error_mm)
                or self.max_reprojection_error_mm < 0):
            raise ValueError("Sai số homography không hợp lệ.")
        if self.image_size is not None:
            self.image_size = tuple(map(int, self.image_size))

    def transform_points(self, points: np.ndarray | tuple[float, float]) -> np.ndarray:
        return apply_homography(points, self.matrix)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "matrix": self.matrix.tolist(),
            "pixel_space": self.pixel_space,
            "reprojection_rms_mm": float(self.reprojection_rms_mm),
            "max_reprojection_error_mm": float(self.max_reprojection_error_mm),
            "inlier_count": int(self.inlier_count),
            "point_errors_mm": list(self.point_errors_mm),
            "image_size": None if self.image_size is None else list(self.image_size),
            "target_frame": "machine_mm_bottom_left",
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> HomographyCalibration:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("target_frame", "machine_mm_bottom_left") != "machine_mm_bottom_left":
            raise ValueError("Homography không trỏ tới hệ tọa độ máy gốc dưới-trái.")
        image_size = payload.get("image_size")
        return cls(
            matrix=payload["matrix"], pixel_space=payload["pixel_space"],
            reprojection_rms_mm=payload["reprojection_rms_mm"],
            max_reprojection_error_mm=payload["max_reprojection_error_mm"],
            inlier_count=payload["inlier_count"],
            point_errors_mm=tuple(payload["point_errors_mm"]),
            image_size=None if image_size is None else tuple(image_size),
        )


def apply_homography(
    points: np.ndarray | tuple[float, float], matrix: np.ndarray
) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float64)
    original_shape = points_array.shape
    if points_array.size == 0 or original_shape[-1:] != (2,) or not np.isfinite(points_array).all():
        raise ValueError("Điểm cần chiếu phải có dạng (..., 2) và hữu hạn.")
    hmat = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    flat = points_array.reshape(-1, 2)
    homogeneous = np.column_stack((flat, np.ones(len(flat))))
    projected = (hmat @ homogeneous.T).T
    denominator = projected[:, 2]
    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError("Có điểm được chiếu ra vô cực bởi homography.")
    output = projected[:, :2] / denominator[:, None]
    if not np.isfinite(output).all():
        raise ValueError("Homography tạo tọa độ không hữu hạn.")
    return output.reshape(original_shape)


def fit_homography(
    image_points_px: np.ndarray,
    machine_points_mm: np.ndarray,
    *,
    camera_calibration: CameraCalibration | None = None,
    image_size: tuple[int, int] | None = None,
    method: str = "ransac",
    ransac_threshold_mm: float = 2.0,
) -> HomographyCalibration:
    """Fit a camera-plane to machine-plane mapping from >=4 measured pairs."""
    source = np.asarray(image_points_px, dtype=np.float64)
    target = np.asarray(machine_points_mm, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 2 or target.shape != source.shape:
        raise ValueError("Hai tập điểm phải cùng dạng N×2.")
    if len(source) < 4 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Homography cần ít nhất 4 cặp điểm hữu hạn.")
    if np.linalg.matrix_rank(source - source.mean(axis=0)) < 2:
        raise ValueError("Các điểm pixel gần thẳng hàng; không đủ xác định homography.")
    if np.linalg.matrix_rank(target - target.mean(axis=0)) < 2:
        raise ValueError("Các điểm bàn máy gần thẳng hàng; không đủ xác định homography.")
    if ransac_threshold_mm <= 0:
        raise ValueError("Ngưỡng RANSAC phải lớn hơn 0 mm.")
    if camera_calibration is not None:
        if image_size is not None:
            camera_calibration.validate_image_size(image_size)
        else:
            image_size = camera_calibration.image_size
        fit_source = undistort_points(
            source, camera_calibration, image_size=image_size
        ).reshape(-1, 2)
        pixel_space = "undistorted"
    else:
        fit_source = source
        pixel_space = "raw"

    method_code = {"ransac": cv2.RANSAC, "direct": 0}.get(method.lower())
    if method_code is None:
        raise ValueError("method chỉ nhận 'ransac' hoặc 'direct'.")
    matrix, inlier_mask = cv2.findHomography(
        fit_source, target, method_code, ransacReprojThreshold=float(ransac_threshold_mm)
    )
    if matrix is None or inlier_mask is None:
        raise ValueError("Không xác định được homography từ các điểm chuẩn.")
    inliers = inlier_mask.reshape(-1).astype(bool)
    if int(inliers.sum()) < 4:
        raise ValueError(f"Chỉ còn {int(inliers.sum())} điểm inlier; cần ít nhất 4.")
    predicted = apply_homography(fit_source, matrix)
    errors = np.linalg.norm(predicted - target, axis=1)
    inlier_errors = errors[inliers]
    return HomographyCalibration(
        matrix=matrix, pixel_space=pixel_space,
        reprojection_rms_mm=float(np.sqrt(np.mean(inlier_errors ** 2))),
        max_reprojection_error_mm=float(np.max(inlier_errors)),
        inlier_count=int(inliers.sum()),
        point_errors_mm=tuple(float(v) for v in errors),
        image_size=image_size,
    )
