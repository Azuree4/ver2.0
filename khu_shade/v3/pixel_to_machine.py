"""Convert raw image pixels to machine XY (mm) using v3 calibration."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
_calib = json.loads((ROOT / "camera_calibration_KD_reference.json").read_text(encoding="utf-8-sig"))
_hom = json.loads((ROOT / "homography_machine.json").read_text(encoding="utf-8-sig"))
K = np.asarray(_calib["camera_matrix"], dtype=np.float64)
D = np.asarray(_calib["distortion_coefficients"], dtype=np.float64)
H = np.asarray(_hom["homography_undistorted_pixel_to_machine_mm"], dtype=np.float64)


def pixel_to_machine(points_px):
    """Map raw distorted image points shaped (N,2) to machine coordinates in mm."""
    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(points, K, D, P=K)
    return cv2.perspectiveTransform(undistorted, H).reshape(-1, 2)


def machine_to_pixel(points_mm):
    """Map machine coordinates in mm to raw distorted image pixels."""
    points = np.asarray(points_mm, dtype=np.float64).reshape(-1, 1, 2)
    undistorted = cv2.perspectiveTransform(points, np.linalg.inv(H))
    normalized = cv2.undistortPoints(undistorted, K, None).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(len(normalized)))).reshape(-1, 1, 3)
    pixels, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)
    return pixels.reshape(-1, 2)


if __name__ == "__main__":
    sample = np.array([[22.0, 18.0], [22.0 + 251.5, 18.0 + 174.5]])
    raw = machine_to_pixel(sample)
    print("mm -> raw px:", np.round(raw, 2))
    print("round trip mm:", np.round(pixel_to_machine(raw), 4))
