from __future__ import annotations

import math
from dataclasses import dataclass
from types import ModuleType

import numpy as np

from vision.detector import load_legacy_pipeline


@dataclass(slots=True)
class PoseEstimate:
    center_xy_px: tuple[float, float]
    center_xy_px_bottom_left: tuple[float, float]
    angle_deg: float
    axis_endpoints_xy_px: tuple[tuple[float, float], tuple[float, float]]
    locator_xy_px: tuple[float, float] | None = None


class PoseEstimator:
    """Dispatches to the original per-class pose functions in 12_03.py."""

    def __init__(self, legacy: ModuleType | None = None) -> None:
        self.legacy = legacy or load_legacy_pipeline()

    def estimate(self, image_height: int, detection: dict) -> PoseEstimate:
        class_name = detection["class_name"]
        roi_image = detection["roi_image"]
        mask = detection["mask"]
        if class_name == "vanh_khuyen":
            pose = self.legacy.process_ring(roi_image, mask)
        elif class_name == "mo_bia":
            pose = self.legacy.process_tab(roi_image, mask)
        elif class_name == "hinh_chu_nhat":
            pose = self.legacy.process_rectangle(roi_image, mask)
        else:
            raise ValueError(f"Class chưa được hỗ trợ: {class_name}")

        x1, y1, x2, y2 = detection["bbox"]
        local_center = pose["center"]
        center = (float(local_center[0] + x1), float(local_center[1] + y1))
        center_bl = self.legacy.image_to_bottom_left(center, image_height)
        theta_bl = self.legacy.image_angle_to_bottom_left(pose.get("theta"))
        if theta_bl is None:
            raise ValueError("Thuật toán không trả góc pose.")
        angle_deg = math.degrees(theta_bl)
        if not np.isfinite((*center, *center_bl, angle_deg)).all():
            raise ValueError("Pose có tọa độ hoặc góc không hữu hạn.")

        theta_image = float(pose["theta"])
        length = max(30.0, min(100.0, math.hypot(x2 - x1, y2 - y1) * 0.35))
        end = (center[0] + length * math.cos(theta_image),
               center[1] + length * math.sin(theta_image))
        locator = pose.get("hole_center")
        locator_global = None if locator is None else (
            float(locator[0] + x1), float(locator[1] + y1)
        )
        return PoseEstimate(
            center_xy_px=center,
            center_xy_px_bottom_left=(float(center_bl[0]), float(center_bl[1])),
            angle_deg=float(angle_deg),
            axis_endpoints_xy_px=(center, (float(end[0]), float(end[1]))),
            locator_xy_px=locator_global,
        )
