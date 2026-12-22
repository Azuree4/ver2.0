from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(slots=True)
class CameraCalibration:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]  # width, height
    reprojection_error_px: float
    image_count: int = 0
    pattern_size: tuple[int, int] | None = None
    square_size_mm: float | None = None

    def __post_init__(self) -> None:
        self.camera_matrix = np.asarray(self.camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        if not np.isfinite(self.camera_matrix).all() or not np.isfinite(self.dist_coeffs).all():
            raise ValueError("Thông số camera chứa giá trị không hữu hạn.")
        if self.dist_coeffs.size not in {4, 5, 8, 12, 14}:
            raise ValueError("dist_coeffs phải có 4, 5, 8, 12 hoặc 14 hệ số OpenCV.")
        if self.camera_matrix[0, 0] <= 0 or self.camera_matrix[1, 1] <= 0:
            raise ValueError("Tiêu cự fx và fy phải lớn hơn 0.")
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError("Kích thước ảnh calibration phải lớn hơn 0.")
        if not np.isfinite(self.reprojection_error_px) or self.reprojection_error_px < 0:
            raise ValueError("Sai số reprojection camera không hợp lệ.")

    def validate_image_size(self, image_size: tuple[int, int]) -> None:
        if tuple(map(int, image_size)) != self.image_size:
            raise ValueError(
                f"Kích thước ảnh {image_size} khác kích thước calibration {self.image_size}."
            )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "image_size": list(self.image_size),
            "reprojection_error_px": float(self.reprojection_error_px),
            "image_count": int(self.image_count),
            "pattern_size": None if self.pattern_size is None else list(self.pattern_size),
            "square_size_mm": self.square_size_mm,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> CameraCalibration:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            camera_matrix=payload["camera_matrix"],
            dist_coeffs=payload["dist_coeffs"],
            image_size=tuple(payload["image_size"]),
            reprojection_error_px=payload["reprojection_error_px"],
            image_count=payload.get("image_count", 0),
            pattern_size=None if payload.get("pattern_size") is None else tuple(payload["pattern_size"]),
            square_size_mm=payload.get("square_size_mm"),
        )


def calibrate_camera_from_chessboards(
    image_paths: Iterable[str | Path],
    pattern_size: tuple[int, int],
    square_size_mm: float,
    *,
    minimum_views: int = 5,
) -> CameraCalibration:
    """Calibrate intrinsics from chessboard images; pattern_size counts inner corners."""
    columns, rows = map(int, pattern_size)
    if columns < 2 or rows < 2:
        raise ValueError("Bàn cờ phải có ít nhất 2×2 giao điểm trong.")
    if square_size_mm <= 0 or not np.isfinite(square_size_mm):
        raise ValueError("Kích thước ô bàn cờ phải lớn hơn 0 mm.")
    if minimum_views < 3:
        raise ValueError("Cần ít nhất 3 góc nhìn để hiệu chỉnh camera.")

    object_grid = np.zeros((rows * columns, 3), dtype=np.float32)
    object_grid[:, :2] = (
        np.mgrid[0:columns, 0:rows].T.reshape(-1, 2).astype(np.float32) * square_size_mm
    )
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)

    for image_path in image_paths:
        path = Path(image_path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Không đọc được ảnh calibration: {path}")
        height, width = image.shape[:2]
        current_size = (width, height)
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise ValueError("Các ảnh bàn cờ phải cùng kích thước.")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, (columns, rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not found:
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        object_points.append(object_grid.copy())
        image_points.append(refined)

    if image_size is None:
        raise ValueError("Không có ảnh calibration để xử lý.")
    if len(object_points) < minimum_views:
        raise ValueError(
            f"Chỉ tìm thấy bàn cờ ở {len(object_points)} ảnh; cần ít nhất {minimum_views} góc nhìn."
        )

    rms, camera_matrix, dist_coeffs, rotations, translations = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    squared_errors = []
    total_points = 0
    for obj, observed, rotation, translation in zip(
        object_points, image_points, rotations, translations
    ):
        projected, _ = cv2.projectPoints(obj, rotation, translation, camera_matrix, dist_coeffs)
        residual = projected.reshape(-1, 2) - observed.reshape(-1, 2)
        squared_errors.extend(np.sum(residual * residual, axis=1).tolist())
        total_points += len(residual)
    reprojection_error = float(np.sqrt(np.sum(squared_errors) / max(total_points, 1)))
    if not np.isfinite(rms) or not np.isfinite(reprojection_error):
        raise RuntimeError("Hiệu chỉnh camera không hội tụ thành thông số hữu hạn.")
    return CameraCalibration(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=image_size,
        reprojection_error_px=reprojection_error,
        image_count=len(object_points),
        pattern_size=(columns, rows),
        square_size_mm=float(square_size_mm),
    )
