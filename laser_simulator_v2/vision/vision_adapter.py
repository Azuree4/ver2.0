from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np

from workpiece.models import Workpiece


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KHU_SHADE_V3 = PROJECT_ROOT / "khu_shade" / "v3"
PIPELINE_PATH = KHU_SHADE_V3 / "do_bien_dang_v3.py"


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("khu_shade_pipeline_v3", PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Không nạp được lõi khu_shade v3: {PIPELINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VisionAdapter:
    """Adapt the khu_shade/v3 detector to the simulator Workpiece workflow."""

    def __init__(self, compensate_parallax: bool = True) -> None:
        self.pipeline = _load_pipeline()
        self.K, self.D, self.H, self.expected_size, self.camera_center = self.pipeline.load_calibration()
        self.compensate_parallax = bool(compensate_parallax)

    def process_image(self, image: np.ndarray) -> list[Workpiece]:
        if image is None or image.size == 0:
            raise ValueError("Ảnh đầu vào rỗng.")
        height, width = image.shape[:2]
        if (width, height) != tuple(self.expected_size):
            raise ValueError(f"Ảnh có kích thước {(width, height)}, calibration khu_shade yêu cầu {self.expected_size}.")
        parts, otsu = self.pipeline.measure(
            image, self.K, self.D, self.H, self.camera_center,
            compensate_parallax=self.compensate_parallax,
        )
        return [self._to_workpiece(i, part, width, height, otsu) for i, part in enumerate(parts, 1)]

    def pixel_to_machine(self, pixels, *, thickness_mm=0.0):
        base = self.pipeline.transform_points(np.asarray(pixels), self.K, self.D, self.H)
        center = np.asarray(self.camera_center)
        return center[:2] + (base - center[:2]) * (1 - thickness_mm / center[2])

    def machine_to_pixel(self, points_mm: np.ndarray, *, thickness_mm: float = 0.0) -> np.ndarray:
        """Project machine coordinates on a part's top plane back to raw camera pixels."""
        points = np.asarray(points_mm, dtype=np.float64).reshape(-1, 2)
        camera_xy = np.asarray(self.camera_center[:2], dtype=np.float64)
        factor = (float(self.camera_center[2]) - float(thickness_mm)) / float(self.camera_center[2])
        base_xy = camera_xy + (points - camera_xy) / factor
        undistorted = cv2.perspectiveTransform(
            base_xy.reshape(-1, 1, 2), np.linalg.inv(self.H)
        )
        normalized = cv2.undistortPoints(undistorted, self.K, None).reshape(-1, 2)
        rays = np.column_stack((normalized, np.ones(len(normalized)))).reshape(-1, 1, 3)
        pixels, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), self.K, self.D)
        return pixels.reshape(-1, 2)

    @staticmethod
    def _to_workpiece(index: int, part: dict, width: int, height: int, otsu: float) -> Workpiece:
        contours = [np.rint(c).astype(np.int32).reshape(-1, 1, 2) for c in part["contours"]]
        outer = contours[0]
        x, y, w, h = cv2.boundingRect(outer)
        class_name = {"tron_dac": "tron_dac", "chu_nhat": "hinh_chu_nhat"}.get(part["loai"], part["loai"])
        center = (float(part["x_px"]), float(part["y_px"]))
        angle = part.get("goc_cuc_bo_do")
        endpoints = None
        if angle is not None:
            rad = np.radians(float(angle))
            endpoints = (center, (center[0] + 25 * np.cos(rad), center[1] - 25 * np.sin(rad)))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [outer], -1, 255, cv2.FILLED)
        if len(contours) > 1:
            cv2.drawContours(mask, contours[1:], -1, 0, cv2.FILLED)
        holes = contours[1:]
        if part["loai"] == "vanh_khuyen":
            holes = [hole for hole in holes if cv2.contourArea(hole) > 2000.0]
        locator_points = []
        for contour in contours[1:]:
            if 10.0 <= cv2.contourArea(contour) < 150.0:
                moments = cv2.moments(contour)
                if moments["m00"] > 0:
                    locator_points.append((
                        float(moments["m10"] / moments["m00"]),
                        float(moments["m01"] / moments["m00"]),
                    ))
        annular_contours = {}
        if part["loai"] in {"vanh_khuyen", "mo_bia"} and part.get("fi") is not None:
            def circle_points(fit):
                angles = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
                return np.column_stack((
                    fit[0] + fit[2] * np.cos(angles),
                    fit[1] + fit[2] * np.sin(angles),
                )).reshape(-1, 1, 2)
            annular_contours = {
                "annular_outer_contour_px": circle_points(part["fo"]),
                "annular_inner_contour_px": circle_points(part["fi"]),
            }
        wp = Workpiece(
            instance_id=f"WP-{index:03d}", class_name=class_name,
            confidence=None, bbox_xyxy_px=(float(x), float(y), float(x + w), float(y + h)),
            center_xy_px=center, angle_deg=None if angle is None else float(angle),
            contour=outer, mask=mask, axis_endpoints_xy_px=endpoints, status="OK",
            metadata={
                "image_size_px": (width, height),
                "detector": "khu_shade/v3",
                "detection_confidence_source": "not_provided_by_classical_pipeline",
                "hole_boundary_verified": class_name not in {"vanh_khuyen", "mo_bia"} or bool(holes),
                "inner_contours_px": holes,
                "hole_count_in_mask": len(holes),
                "locator_points_px": locator_points,
                **annular_contours,
                "machine_pose": {"center_xy_mm": (float(part["x_mm"]), float(part["y_mm"])),
                                 "angle_deg": part.get("goc_may_do")},
                "measurements": {k: part.get(k) for k in (
                    "d_ngoai_mm", "d_trong_mm", "chieu_dai_mm", "chieu_rong_mm",
                    "chieu_day_danh_dinh_mm", "rms_px", "nguong", "goc_cuc_bo_do")},
                "otsu_threshold": otsu,
                "parallax_compensated": True,
            },
        )
        return wp
