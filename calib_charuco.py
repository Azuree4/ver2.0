#!/usr/bin/env python3
"""Calibrate a camera from the 7 x 10 ChArUco board in Anh_calib.

Board printed on the supplied target: 10 squares wide x 7 squares tall,
25 mm square length, 18 mm ArUco marker, DICT_4X4_50.

Run from the project root:
    .venv\\Scripts\\python.exe calib_charuco.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE_DIR = ROOT / "Anh_calib"
DEFAULT_OUTPUT_DIR = ROOT / "calib_output"
EXPECTED_SIZE = (1920, 1080)  # width, height
SQUARES_X = 10
SQUARES_Y = 7
SQUARE_LENGTH_M = 0.025
MARKER_LENGTH_M = 0.018
DICTIONARY_ID = cv2.aruco.DICT_4X4_50
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def make_board():
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY_ID)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_LENGTH_M, MARKER_LENGTH_M, dictionary
    )
    return board, dictionary


def calibrate(image_dir: Path, output_dir: Path, expected_size: tuple[int, int]) -> None:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {image_dir}")

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"Không có ảnh trong thư mục: {image_dir}")

    board, dictionary = make_board()
    detector = cv2.aruco.CharucoDetector(board)
    board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float32)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    used_images: list[str] = []
    rejected: list[dict[str, str]] = []
    image_size = None

    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            rejected.append({"file": path.name, "reason": "Không đọc được ảnh"})
            continue

        height, width = image.shape[:2]
        current_size = (width, height)
        if current_size != expected_size:
            rejected.append({
                "file": path.name,
                "reason": f"Kích thước {width}x{height}, yêu cầu {expected_size[0]}x{expected_size[1]}",
            })
            continue
        if image_size is None:
            image_size = current_size

        corners, ids, marker_corners, marker_ids = detector.detectBoard(image)
        if ids is None or corners is None or len(ids) < 6:
            rejected.append({
                "file": path.name,
                "reason": f"Chỉ nhận diện được {0 if ids is None else len(ids)} góc ChArUco (cần ít nhất 6)",
            })
            continue

        ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        image_points.append(np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2))
        object_points.append(board_corners[ids].reshape(-1, 1, 3))
        used_images.append(path.name)

    if len(used_images) < 3:
        details = "\n".join(f"  {x['file']}: {x['reason']}" for x in rejected)
        raise RuntimeError(
            f"Chỉ dùng được {len(used_images)} ảnh; cần ít nhất 3 ảnh hợp lệ.\n{details}"
        )

    flags = 0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-9)
    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
        flags=flags,
        criteria=criteria,
    )

    # Per-image reprojection error in pixels, useful for identifying blurred or
    # poorly framed captures without silently discarding any calibration view.
    per_view_errors = []
    for name, obj, img, rvec, tvec in zip(
        used_images, object_points, image_points, rvecs, tvecs
    ):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        error = cv2.norm(img, projected, cv2.NORM_L2) / np.sqrt(len(projected))
        per_view_errors.append({"file": name, "reprojection_error_px": float(error)})

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "camera_matrix": camera_matrix.tolist(),
        "distortion_coefficients": dist_coeffs.reshape(-1).tolist(),
        "image_width": image_size[0],
        "image_height": image_size[1],
        "rms_reprojection_error_px": float(rms),
        "board": {
            "squares_x": SQUARES_X,
            "squares_y": SQUARES_Y,
            "square_length_m": SQUARE_LENGTH_M,
            "marker_length_m": MARKER_LENGTH_M,
            "dictionary": "DICT_4X4_50",
        },
        "opencv_version": cv2.__version__,
        "images_used": used_images,
        "images_rejected": rejected,
        "per_image_reprojection_error": per_view_errors,
    }
    json_path = output_dir / "camera_calibration.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(
        output_dir / "camera_calibration.npz",
        camera_matrix=camera_matrix,
        distortion_coefficients=dist_coeffs,
        image_size=np.asarray(image_size, dtype=np.int32),
        rms_reprojection_error=np.asarray(rms),
    )

    # Save an undistorted sample with a valid crop/ROI for quick visual review.
    sample = cv2.imread(str(image_dir / used_images[0]), cv2.IMREAD_COLOR)
    new_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, image_size, 1, image_size
    )
    undistorted = cv2.undistort(sample, camera_matrix, dist_coeffs, None, new_matrix)
    x, y, w, h = map(int, roi)
    if w > 0 and h > 0:
        undistorted = undistorted[y:y + h, x:x + w]
    cv2.imwrite(str(output_dir / "undistorted_sample.jpg"), undistorted)

    print(f"Đã calib thành công với {len(used_images)}/{len(image_paths)} ảnh.")
    print(f"RMS reprojection error: {rms:.4f} px")
    print(f"Camera matrix:\n{camera_matrix}")
    print(f"Distortion coefficients: {dist_coeffs.reshape(-1)}")
    print(f"Đã lưu: {json_path}")
    print(f"Đã lưu: {output_dir / 'camera_calibration.npz'}")
    print(f"Ảnh kiểm tra: {output_dir / 'undistorted_sample.jpg'}")
    if rejected:
        print(f"Ảnh không dùng được: {len(rejected)} (xem images_rejected trong JSON)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGE_DIR,
                        help="Thư mục chứa ảnh calib (mặc định: Anh_calib)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Thư mục lưu kết quả (mặc định: calib_output)")
    parser.add_argument("--width", type=int, default=EXPECTED_SIZE[0])
    parser.add_argument("--height", type=int, default=EXPECTED_SIZE[1])
    args = parser.parse_args()
    calibrate(args.images.resolve(), args.output.resolve(), (args.width, args.height))


if __name__ == "__main__":
    main()
