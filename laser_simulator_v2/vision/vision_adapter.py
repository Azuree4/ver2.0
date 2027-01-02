from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np

from workpiece.models import Workpiece


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V4_ROOT = PROJECT_ROOT / "khu_shade" / "v4"


@lru_cache(maxsize=1)
def _load_pipeline():
    # V4 imports its sibling modules and adds the shared V3 helpers to sys.path.
    original = sys.path[:]
    try:
        sys.path.insert(0, str(V4_ROOT))
        import do_bien_dang_v4
        return do_bien_dang_v4
    finally:
        sys.path[:] = original


class VisionAdapter:
    """Adapt the khu_shade/v4 detector to the simulator Workpiece workflow."""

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
        pipeline = self.pipeline
        corners = pipeline.plate_corners(pipeline.plate_samples(image))
        reference = pipeline.read_json(V4_ROOT / "homography_machine.json")["registration"]["plate_corners_raw_px"]
        drift = np.linalg.norm(corners - reference, axis=1).max()
        calibration = "H9"
        K, D, H, _, center = pipeline.load_calibration()
        if drift > pipeline.SETUP_TOL_PX:
            # Same matched-control route as V4's --matched-control for historical images.
            from do_bien_dang_v3 import load_calibration
            background = cv2.imdecode(np.fromfile(V4_ROOT.parent / "raw" / "nen.jpg", np.uint8), cv2.IMREAD_COLOR)
            control = pipeline.plate_corners(pipeline.plate_samples(background))
            control_drift = np.linalg.norm(corners - control, axis=1).max()
            if control_drift > pipeline.SETUP_TOL_PX:
                raise ValueError(f"V4: plate drift H9 {drift:.2f} px, H3 {control_drift:.2f} px exceeds {pipeline.SETUP_TOL_PX} px")
            calibration = "H3_control"
            K, D, H, _, center = load_calibration()
        marker = pipeline.marker_origin(image, corners[3])
        self.K, self.D, self.H, self.camera_center = pipeline.register_origin((K, D, H, center), marker)
        parts, otsu = pipeline.measure(image, self.K, self.D, self.H, self.camera_center,
                                       compensate_parallax=self.compensate_parallax)
        result = []
        for index, (record, overlay) in enumerate(parts, 1):
            if record["status"] != "ok":
                result.append(Workpiece(f"WP-{index:03d}", record["loai"], status="ERROR",
                                        error=record["status"], contour=np.rint(overlay["contours"][0]).astype(np.int32)))
                continue
            wp = self._to_workpiece(index, record, overlay, width, height, otsu)
            wp.metadata.update(calibration_mode=calibration, homography=self.H, camera_center=self.camera_center,
                               parallax_compensated=self.compensate_parallax)
            if wp.class_name in {"vanh_khuyen", "mo_bia"}:
                angles = np.linspace(0, 2*np.pi, 360, endpoint=False)
                unit = np.column_stack((np.cos(angles), np.sin(angles)))
                for side, field in (("outer", "d_ngoai_mm"), ("inner", "d_trong_mm")):
                    circle = np.asarray(wp.origin_xy_mm) + unit * record[field] / 2
                    wp.metadata[f"annular_{side}_contour_px"] = self.machine_to_pixel(
                        circle, thickness_mm=record["z_mm"])
            result.append(wp)
        return result

    def pixel_to_machine(self, pixels, *, thickness_mm=0.0):
        return self.pipeline.project_to_top_plane(pixels, self.K, self.D, self.H, self.camera_center, thickness_mm)

    def machine_to_pixel(self, points_mm, *, thickness_mm=0.0):
        return self.pipeline.plane_to_pixels(points_mm, self.K, self.D, self.H, self.camera_center, thickness_mm)

    @staticmethod
    def _to_workpiece(index: int, part: dict, overlay: dict, width: int, height: int, otsu: float) -> Workpiece:
        contours = [np.rint(c).astype(np.int32).reshape(-1, 1, 2) for c in overlay["contours"]]
        outer = contours[0]
        x, y, w, h = cv2.boundingRect(outer)
        class_name = {"tron_dac": "tron_dac", "chu_nhat": "hinh_chu_nhat"}.get(part["loai"], part["loai"])
        center = (float(part["tam_x_px"]), float(part["tam_y_px"]))
        angle = part.get("goc_cuc_bo_do")
        endpoints = None
        if angle is not None:
            endpoints = (center, tuple(overlay["axes"][1]))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [outer], -1, 255, cv2.FILLED)
        if len(contours) > 1:
            cv2.drawContours(mask, contours[1:], -1, 0, cv2.FILLED)
        holes = contours[1:]
        if part["loai"] == "vanh_khuyen":
            holes = [hole for hole in holes if cv2.contourArea(hole) > 2000.0]
        locator_contours = []
        locator_points = []
        for contour in contours[1:]:
            if 10.0 <= cv2.contourArea(contour) < 150.0:
                moments = cv2.moments(contour)
                if moments["m00"] > 0:
                    locator_contours.append(contour)
                    locator_points.append((
                        float(moments["m10"] / moments["m00"]),
                        float(moments["m01"] / moments["m00"]),
                    ))
        wp = Workpiece(
            instance_id=f"WP-{index:03d}", class_name=class_name,
            confidence=None, bbox_xyxy_px=(float(x), float(y), float(x + w), float(y + h)),
            center_xy_px=center, angle_deg=None if angle is None else float(angle),
            origin_xy_mm=(part["tam_x_may_mm"], part["tam_y_may_mm"]),
            contour=outer, mask=mask, axis_endpoints_xy_px=endpoints, status="OK",
            metadata={
                "image_size_px": (width, height),
                "detector": "khu_shade/v4",
                "detection_confidence_source": "not_provided_by_classical_pipeline",
                "hole_boundary_verified": class_name not in {"vanh_khuyen", "mo_bia"} or bool(holes),
                "inner_contours_px": holes,
                "hole_count_in_mask": len(holes),
                "locator_points_px": locator_points,
                "locator_contours_px": locator_contours,
                "v4_record": part,
                "machine_pose": {"center_xy_mm": (float(part["tam_x_may_mm"]), float(part["tam_y_may_mm"])),
                                 "angle_deg": part.get("goc_may_do")},
                "measurements": {k: part.get(k) for k in (
                    "d_ngoai_mm", "d_trong_mm", "chieu_dai_mm", "chieu_rong_mm",
                    "chieu_day_danh_dinh_mm", "rms_mm", "nguong_cuc_bo", "goc_cuc_bo_do")},
                "otsu_threshold": otsu,
                "parallax_compensated": True,
            },
        )
        return wp
