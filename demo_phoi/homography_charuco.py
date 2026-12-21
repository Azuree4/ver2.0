#!/usr/bin/env python3
"""Tính homography từ ảnh anh_tim_H.jpg về mặt phẳng bảng ChArUco.

Chạy từ thư mục dự án:
    .venv\\Scripts\\python.exe homography_charuco.py

H được lưu trong calib_output/homography.json. H biến tọa độ ảnh đã khử méo
thành tọa độ pixel nhìn từ trên xuống của toàn bộ bảng (10 x 7 ô).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "anh_tim_H.jpg"
CALIB_PATH = ROOT / "calib_output" / "camera_calibration.json"
OUTPUT_DIR = ROOT / "calib_output"
SQUARES_X, SQUARES_Y = 10, 7
SQUARE_LENGTH_M, MARKER_LENGTH_M = 0.025, 0.018
PX_PER_SQUARE = 100


def calculate(image_path: Path, calib_path: Path, output_dir: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")
    calibration = json.loads(calib_path.read_text(encoding="utf-8"))
    height, width = image.shape[:2]
    if (width, height) != (calibration["image_width"], calibration["image_height"]):
        raise ValueError(
            f"Ảnh {width}x{height} không khớp kích thước calib "
            f"{calibration['image_width']}x{calibration['image_height']}"
        )

    camera_matrix = np.asarray(calibration["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.asarray(calibration["distortion_coefficients"], dtype=np.float64)
    undistorted = cv2.undistort(image, camera_matrix, dist_coeffs, None, camera_matrix)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_LENGTH_M, MARKER_LENGTH_M, dictionary
    )
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(undistorted)
    if ids is None or corners is None or len(ids) < 4:
        raise RuntimeError(
            f"Chỉ phát hiện được {0 if ids is None else len(ids)} góc ChArUco; cần ít nhất 4."
        )

    ids = np.asarray(ids, dtype=np.int32).reshape(-1)
    # Board inner-corner IDs đi theo từng hàng, có (SQUARES_X-1) điểm mỗi hàng.
    cols = ids % (SQUARES_X - 1)
    rows = ids // (SQUARES_X - 1)
    image_points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    board_points = np.column_stack((
        (cols + 1) * PX_PER_SQUARE,
        (rows + 1) * PX_PER_SQUARE,
    )).astype(np.float32)

    homography, inlier_mask = cv2.findHomography(image_points, board_points, cv2.RANSAC, 3.0)
    if homography is None or inlier_mask is None:
        raise RuntimeError("Không tính được homography từ các góc ChArUco.")

    inliers = inlier_mask.ravel().astype(bool)
    projected = cv2.perspectiveTransform(image_points[inliers, None, :], homography).reshape(-1, 2)
    errors = np.linalg.norm(projected - board_points[inliers], axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    warped = cv2.warpPerspective(
        undistorted, homography,
        (SQUARES_X * PX_PER_SQUARE, SQUARES_Y * PX_PER_SQUARE),
    )
    json_path = output_dir / "homography.json"
    payload = {
        "homography_image_undistorted_to_board_px": homography.tolist(),
        "source_image": image_path.name,
        "camera_calibration": str(calib_path.relative_to(ROOT)),
        "image_size": [width, height],
        "board_size_m": [SQUARES_X * SQUARE_LENGTH_M, SQUARES_Y * SQUARE_LENGTH_M],
        "output_size_px": [SQUARES_X * PX_PER_SQUARE, SQUARES_Y * PX_PER_SQUARE],
        "pixels_per_square": PX_PER_SQUARE,
        "detected_corners": int(len(ids)),
        "ransac_inliers": int(inliers.sum()),
        "mean_inlier_error_px": float(errors.mean()),
        "max_inlier_error_px": float(errors.max()),
        "coordinate_note": "H áp dụng cho điểm ảnh sau khi khử méo bằng camera_matrix làm newCameraMatrix.",
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    cv2.imwrite(str(output_dir / "homography_warped.jpg"), warped)
    print(f"Đã lưu H: {json_path}")
    print(f"Ảnh chiếu phẳng: {output_dir / 'homography_warped.jpg'}")
    print(f"Góc: {len(ids)}, inlier: {inliers.sum()}, sai số trung bình: {errors.mean():.2f} px")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=IMAGE_PATH)
    parser.add_argument("--calibration", type=Path, default=CALIB_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    calculate(args.image.resolve(), args.calibration.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
