from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vision.detector import YoloSegDetector
from vision.pose_estimator import PoseEstimator
from workpiece.models import Workpiece


class VisionAdapter:
    """Converts the unchanged 12_03 detection and pose pipeline into Workpieces."""

    SUPPORTED_CLASSES = {"vanh_khuyen", "mo_bia", "hinh_chu_nhat"}

    def __init__(
        self,
        detector: YoloSegDetector | None = None,
        pose_estimator: PoseEstimator | None = None,
        min_confidence: float | None = None,
    ) -> None:
        self.detector = detector or YoloSegDetector()
        self.pose_estimator = pose_estimator or PoseEstimator(self.detector.legacy)
        default_threshold = float(self.detector.legacy.CONFIDENCE)
        self.min_confidence = default_threshold if min_confidence is None else float(min_confidence)

    def process_image(self, image: np.ndarray) -> list[Workpiece]:
        """Return one Workpiece per detection; failed poses remain unset with an error status."""
        if image is None or image.size == 0:
            raise ValueError("Ảnh đầu vào rỗng.")
        detections = self.detector.detect(image)
        height, width = image.shape[:2]
        workpieces: list[Workpiece] = []
        for index, detection in enumerate(detections, start=1):
            workpiece = self._make_workpiece(index, detection, height, width)
            workpieces.append(workpiece)
        return workpieces

    def _make_workpiece(
        self, index: int, detection: dict, image_height: int, image_width: int
    ) -> Workpiece:
        class_name = str(detection.get("class_name", "unknown"))
        confidence = float(detection.get("confidence", 0.0))
        bbox = tuple(float(value) for value in detection["bbox"])
        x1, y1, x2, y2 = (int(value) for value in bbox)
        raw_mask = detection.get("mask")
        mask = (np.empty((0, 0), dtype=np.uint8) if raw_mask is None
                else np.asarray(raw_mask, dtype=np.uint8).copy())
        workpiece = Workpiece(
            instance_id=f"WP-{index:03d}",
            class_name=class_name,
            confidence=confidence,
            bbox_xyxy_px=bbox,
            mask=mask,
            metadata={
                "detection_index": index,
                "image_size_px": (image_width, image_height),
                "pose_confidence_source": None,
            },
        )

        contour, error = self._outer_contour(workpiece.mask, x1, y1, x2, y2,
                                             image_width, image_height)
        if contour is None:
            workpiece.status = "INVALID_CONTOUR"
            workpiece.error = error
            return workpiece
        workpiece.contour = contour
        workpiece.metadata["contour_area_px2"] = float(cv2.contourArea(contour))

        if not np.isfinite(confidence) or confidence < self.min_confidence:
            workpiece.status = "LOW_CONFIDENCE"
            workpiece.error = (f"Confidence không hữu hạn: {confidence}." if not np.isfinite(confidence)
                               else f"Confidence {confidence:.3f} thấp hơn ngưỡng {self.min_confidence:.3f}.")
            return workpiece
        if class_name not in self.SUPPORTED_CLASSES:
            workpiece.status = "UNSUPPORTED_CLASS"
            workpiece.error = f"Class chưa được hỗ trợ: {class_name}"
            return workpiece

        try:
            pose = self.pose_estimator.estimate(image_height, detection)
        except Exception as exc:
            workpiece.status = "POSE_FAILED"
            workpiece.error = str(exc)
            return workpiece

        workpiece.center_xy_px = pose.center_xy_px
        workpiece.angle_deg = pose.angle_deg
        workpiece.axis_endpoints_xy_px = pose.axis_endpoints_xy_px
        workpiece.status = "OK"
        workpiece.metadata.update({
            "center_xy_px_bottom_left": pose.center_xy_px_bottom_left,
            "locator_xy_px": pose.locator_xy_px,
            # 12_03.py does not calculate a separate pose confidence.
            "pose_confidence_source": "not_provided_by_legacy_pipeline",
        })
        return workpiece

    @staticmethod
    def _outer_contour(
        mask: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        image_width: int,
        image_height: int,
    ) -> tuple[np.ndarray | None, str]:
        if mask.ndim != 2 or mask.size == 0:
            return None, "Mask rỗng hoặc không phải ảnh nhị phân hai chiều."
        if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > image_width or y2 > image_height:
            return None, "Bounding box không hợp lệ hoặc vượt kích thước ảnh."
        if mask.shape != (y2 - y1, x2 - x1):
            return None, "Kích thước mask không khớp bounding box."
        try:
            contours, _ = cv2.findContours(
                (mask > 0).astype(np.uint8) * 255,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
        except cv2.error as exc:
            return None, f"OpenCV không trích xuất được contour: {exc}"
        if not contours:
            return None, "Không tìm thấy contour ngoài trong mask."
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 3 or cv2.contourArea(contour) <= 0:
            return None, "Contour có ít hơn ba điểm hoặc diện tích bằng không."
        global_contour = contour.copy()
        global_contour[:, 0, 0] += x1
        global_contour[:, 0, 1] += y1
        return global_contour, ""
