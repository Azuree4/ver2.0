"""Quy đổi điểm pixel ảnh gốc sang tọa độ bàn máy (mm), gốc O đã chọn."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
_cal = json.loads((ROOT / "camera_calibration_KD_reference.json").read_text(encoding="utf-8-sig"))
_hom = json.loads((ROOT / "homography_machine.json").read_text(encoding="utf-8-sig"))
K = np.asarray(_cal["camera_matrix"], dtype=np.float64)
D = np.asarray(_cal["distortion_coefficients"], dtype=np.float64)
H = np.asarray(_hom["homography_undistorted_pixel_to_machine_mm"], dtype=np.float64)


def pixel_to_machine(points_px):
    """Map (N,2) original distorted image pixels to (N,2) machine mm."""
    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(points, K, D, P=K)
    return cv2.perspectiveTransform(undistorted, H).reshape(-1, 2)


def machine_to_pixel(points_mm):
    """Inverse map machine mm to original distorted image pixels.

    The inverse homography returns pixels in the undistorted K pixel frame.
    Remove K only here; applying D to these already-undistorted pixels would
    undistort them a second time before projectPoints reapplies the lens model.
    """
    points = np.asarray(points_mm, dtype=np.float64).reshape(-1, 1, 2)
    H_inv = np.linalg.inv(H)
    undistorted = cv2.perspectiveTransform(points, H_inv)
    normalized = cv2.undistortPoints(undistorted, K, None, P=None).reshape(-1, 2)
    rays = np.column_stack([normalized, np.ones(len(normalized))]).reshape(-1, 1, 3)
    projected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)
    return projected.reshape(-1, 2)


if __name__ == "__main__":
    test = np.array([[0, 0], [22, 18], [299, 300]], dtype=float)
    px = machine_to_pixel(test)
    print("machine mm -> pixel:", np.round(px, 2))
    print("pixel -> machine mm:", np.round(pixel_to_machine(px), 3))
