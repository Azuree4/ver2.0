from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from vision.pose_estimator import PoseEstimate
from vision.vision_adapter import VisionAdapter


class FakeDetector:
    def __init__(self, detections):
        self.legacy = SimpleNamespace(CONFIDENCE=0.25)
        self.detections = detections

    def detect(self, _image):
        return self.detections


class FakePoseEstimator:
    def estimate(self, image_height, detection):
        if detection["class_name"] == "mo_bia":
            raise ValueError("lỗi pose test")
        return PoseEstimate(
            center_xy_px=(5.0, 5.0),
            center_xy_px_bottom_left=(5.0, float(image_height - 6)),
            angle_deg=30.0,
            axis_endpoints_xy_px=((5.0, 5.0), (15.0, 5.0)),
        )


def detection(class_name, confidence=0.9, valid_mask=True):
    mask = np.ones((10, 10), dtype=np.uint8) if valid_mask else np.zeros((10, 10), dtype=np.uint8)
    return {
        "class_name": class_name,
        "confidence": confidence,
        "bbox": (0, 0, 10, 10),
        "mask": mask,
        "roi_image": np.zeros((10, 10, 3), dtype=np.uint8),
    }


class VisionAdapterTests(unittest.TestCase):
    def test_multiple_instances_keep_unique_ids_and_per_class_pose(self):
        adapter = VisionAdapter(
            detector=FakeDetector([
                detection("vanh_khuyen"),
                detection("hinh_chu_nhat"),
                detection("mo_bia"),
            ]),
            pose_estimator=FakePoseEstimator(),
        )

        workpieces = adapter.process_image(np.zeros((20, 20, 3), dtype=np.uint8))

        self.assertEqual([wp.instance_id for wp in workpieces], ["WP-001", "WP-002", "WP-003"])
        self.assertEqual([wp.status for wp in workpieces], ["OK", "OK", "POSE_FAILED"])
        self.assertEqual(workpieces[0].angle_deg, 30.0)
        self.assertEqual(workpieces[2].center_xy_px, None)
        self.assertEqual(workpieces[2].angle_deg, None)
        self.assertIsNotNone(workpieces[0].mask)
        self.assertIsNotNone(workpieces[0].contour)
        self.assertEqual(workpieces[0].pose_confidence, None)

    def test_low_confidence_and_invalid_contour_are_reported_without_pose(self):
        adapter = VisionAdapter(
            detector=FakeDetector([
                detection("hinh_chu_nhat", confidence=0.1),
                detection("vanh_khuyen", valid_mask=False),
            ]),
            pose_estimator=FakePoseEstimator(),
        )

        workpieces = adapter.process_image(np.zeros((20, 20, 3), dtype=np.uint8))

        self.assertEqual([wp.status for wp in workpieces], ["LOW_CONFIDENCE", "INVALID_CONTOUR"])
        self.assertTrue(all(wp.center_xy_px is None and wp.angle_deg is None for wp in workpieces))
        self.assertTrue(all(wp.error for wp in workpieces))

    def test_empty_detection_list_is_an_explicit_no_parts_result(self):
        adapter = VisionAdapter(detector=FakeDetector([]), pose_estimator=FakePoseEstimator())
        self.assertEqual(adapter.process_image(np.zeros((20, 20, 3), dtype=np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
