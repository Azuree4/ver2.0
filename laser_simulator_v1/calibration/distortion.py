from __future__ import annotations

import cv2
import numpy as np

from calibration.camera_calibration import CameraCalibration


def undistort_image(image: np.ndarray, calibration: CameraCalibration) -> np.ndarray:
    """Undistort into the same pixel grid using K as the output camera matrix."""
    if image is None or image.ndim not in (2, 3):
        raise ValueError("Ảnh đầu vào không hợp lệ.")
    height, width = image.shape[:2]
    calibration.validate_image_size((width, height))
    return cv2.undistort(
        image, calibration.camera_matrix, calibration.dist_coeffs,
        None, calibration.camera_matrix,
    )


def undistort_points(
    points_px: np.ndarray | tuple[float, float],
    calibration: CameraCalibration,
    *,
    image_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Map raw camera pixels to undistorted pixels in the original K pixel grid."""
    points = np.asarray(points_px, dtype=np.float64)
    original_shape = points.shape
    if points.size == 0 or original_shape[-1:] != (2,) or not np.isfinite(points).all():
        raise ValueError("Điểm pixel phải có dạng (..., 2) và chứa số hữu hạn.")
    if image_size is not None:
        calibration.validate_image_size(image_size)
    corrected = cv2.undistortPoints(
        points.reshape(-1, 1, 2), calibration.camera_matrix,
        calibration.dist_coeffs, P=calibration.camera_matrix,
    )
    return corrected.reshape(original_shape)
