from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "anh_tim_H.jpg"
BACKGROUND = ROOT.parent / "raw" / "nen.jpg"
CALIBRATION = ROOT.parent / "camera_calibration_KD_reference.json"
OUTPUT = ROOT / "homography_machine.json"

SQUARES_X, SQUARES_Y = 10, 7
SQUARE_NOMINAL_MM, MARKER_NOMINAL_MM = 25.0, 18.0
BOARD_WIDTH_MEASURED_MM = 252.0
BOARD_HEIGHT_MEASURED_MM = 175.0
PITCH_X_MM = BOARD_WIDTH_MEASURED_MM / SQUARES_X
PITCH_Y_MM = BOARD_HEIGHT_MEASURED_MM / SQUARES_Y
PAPER_CORNER_TO_BOARD_LOWER_LEFT_MM = np.array([22.0, 18.0])
CAMERA_HEIGHT_MM = 445.0


def find_table_origin_raw(K: np.ndarray, D: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the green plate's lower-left right-angle by fitting its two edges."""
    image = cv2.imread(str(BACKGROUND), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(BACKGROUND)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (60, 90, 50), (95, 255, 255))
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("Could not detect green table plate in raw/nen.jpg")
    # Keep the dense contour samples: the line fits need points along each side,
    # while convexHull would retain only four corner vertices here.
    plate = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    und = cv2.undistortPoints(plate.reshape(-1, 1, 2), K, D, P=K)
    xy = cv2.perspectiveTransform(und, H).reshape(-1, 2)
    xmin, ymin = np.min(xy, axis=0)
    xmax, ymax = np.max(xy, axis=0)
    left = xy[(np.abs(xy[:, 0] - xmin) < 8.0) & (xy[:, 1] > ymin + 40) & (xy[:, 1] < ymax - 40)]
    bottom = xy[(np.abs(xy[:, 1] - ymin) < 8.0) & (xy[:, 0] > xmin + 40) & (xy[:, 0] < xmax - 40)]
    if len(left) < 10 or len(bottom) < 10:
        raise RuntimeError(f"Insufficient edge samples for table origin: left={len(left)}, bottom={len(bottom)}")
    kl, bl = np.polyfit(left[:, 1], left[:, 0], 1)  # X = kl*Y + bl
    kb, bb = np.polyfit(bottom[:, 0], bottom[:, 1], 1)  # Y = kb*X + bb
    den = 1.0 - kl * kb
    if abs(den) < 1e-8:
        raise RuntimeError("Green plate left/bottom edge fits are nearly parallel")
    ox = (kl * bb + bl) / den
    origin_machine = np.array([ox, kb * ox + bb], dtype=np.float64)

    return origin_machine, plate, xy


def main() -> None:
    calib = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
    image = cv2.imread(str(SOURCE), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(SOURCE)
    height, width = image.shape[:2]
    if [width, height] != [calib["image_width"], calib["image_height"]]:
        raise ValueError(f"Image is {width}x{height}; calibration is for {calib['image_width']}x{calib['image_height']}")

    K = np.asarray(calib["camera_matrix"], dtype=np.float64)
    D = np.asarray(calib["distortion_coefficients"], dtype=np.float64)
    undistorted = cv2.undistort(image, K, D, None, K)

    aruco = cv2.aruco
    board = aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_NOMINAL_MM / 1000.0,
        MARKER_NOMINAL_MM / 1000.0,
        aruco.getPredefinedDictionary(aruco.DICT_4X4_50),
    )
    corners, ids, _, _ = aruco.CharucoDetector(board).detectBoard(undistorted)
    if ids is None or corners is None or len(ids) < 12:
        raise RuntimeError(f"Only {0 if ids is None else len(ids)} ChArUco corners detected")

    ids = np.asarray(ids, dtype=np.int32).reshape(-1)
    image_points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    cols = ids % (SQUARES_X - 1)
    rows = ids // (SQUARES_X - 1)

    # OpenCV ChArUco IDs run left-to-right, top-to-bottom. Their inner-corner
    # indices are 0..8 and 0..5. The board's lower-left outer corner is (22,18)
    # in machine coordinates; machine +Y points upward from the image bottom.
    x_mm = PAPER_CORNER_TO_BOARD_LOWER_LEFT_MM[0] + (cols + 1) * PITCH_X_MM
    # There are six inner-corner rows: row 0 is one pitch below the top edge,
    # and row 5 is one pitch above the lower edge. Keep that final pitch; the
    # prior v3 draft used 5-row and put the origin one full pitch too high.
    y_mm = PAPER_CORNER_TO_BOARD_LOWER_LEFT_MM[1] + (SQUARES_Y - 1 - rows) * PITCH_Y_MM
    machine_points = np.column_stack((x_mm, y_mm)).astype(np.float64)

    cv2.setRNGSeed(0)
    H, inlier_mask = cv2.findHomography(image_points, machine_points, cv2.RANSAC, 1.0)
    if H is None or inlier_mask is None:
        raise RuntimeError("Homography fit failed")
    inliers = inlier_mask.ravel().astype(bool)

    # Register the ChArUco plane to the actual table marker. This mirrors
    # demo_phoi: fit the green plate's left and bottom edges and intersect them.
    origin_before_shift, plate_raw, plate_machine = find_table_origin_raw(K, D, H)
    machine_points = machine_points - origin_before_shift
    shift = np.array([[1.0, 0.0, -origin_before_shift[0]],
                      [0.0, 1.0, -origin_before_shift[1]],
                      [0.0, 0.0, 1.0]])
    H = shift @ H
    predicted = cv2.perspectiveTransform(image_points[inliers].reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(predicted - machine_points[inliers], axis=1)

    # Recover the metric camera pose in this same machine frame for top-plane
    # parallax compensation. PnP uses the measured board coordinates and the
    # already-undistorted K-pixel observations, so D must be zero here.
    object_points = np.column_stack((machine_points, np.zeros(len(machine_points))))
    ok, rvec, tvec = cv2.solvePnP(
        object_points.astype(np.float64), image_points.astype(np.float64),
        K, np.zeros(5, dtype=np.float64), flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("Could not recover camera pose from ChArUco points")
    rotation, _ = cv2.Rodrigues(rvec)
    camera_center = -rotation.T @ tvec.reshape(3)
    camera_center[2] = CAMERA_HEIGHT_MM
    camera_center = camera_center.tolist()

    origin_undistorted = cv2.perspectiveTransform(np.array([[[0.0, 0.0]]]), np.linalg.inv(H))
    origin_ray = np.linalg.inv(K) @ np.array([origin_undistorted[0, 0, 0], origin_undistorted[0, 0, 1], 1.0])
    origin_obj = np.array([[[origin_ray[0] / origin_ray[2], origin_ray[1] / origin_ray[2], 1.0]]], dtype=np.float64)
    origin_raw, _ = cv2.projectPoints(origin_obj, np.zeros(3), np.zeros(3), K, D)
    paper_click = np.array([[[589.0, 920.0]]], dtype=np.float64)
    paper_click_undistorted = cv2.undistortPoints(paper_click, K, D, P=K)
    paper_click_machine = cv2.perspectiveTransform(paper_click_undistorted, H).reshape(2).tolist()

    result = {
        "homography_undistorted_pixel_to_machine_mm": H.tolist(),
        "source_image": SOURCE.name,
        "camera_calibration": "../camera_calibration_KD_reference.json",
        "image_size": [width, height],
        "distortion_processing": "cv2.undistort(raw, K, D, None, K); H input is the resulting K pixel frame",
        "charuco_board": {"squares_x": SQUARES_X, "squares_y": SQUARES_Y, "dictionary": "DICT_4X4_50", "detected_corners": int(len(ids)), "ransac_inliers": int(inliers.sum())},
        "physical_pitch_mm": {
            "x": PITCH_X_MM, "y": PITCH_Y_MM,
            "source": "measured full outer dimensions of the 10x7-square board",
            "measured_board_outer_size_mm": {"width_x": BOARD_WIDTH_MEASURED_MM, "height_y": BOARD_HEIGHT_MEASURED_MM},
            "derived_from_internal_span_measurements_mm": {"x_8_intervals": 201.42, "y_5_intervals": 124.85},
            "internal_span_pitch_mm_for_comparison": {"x": 201.42 / 8.0, "y": 124.85 / 5.0},
        },
        "charuco_detection_geometry": {"nominal_square_mm": SQUARE_NOMINAL_MM, "marker_mm": MARKER_NOMINAL_MM, "dictionary": "DICT_4X4_50"},
        "registration": {
            "machine_origin": "lower-left right-angle at the white triangular marker on the green machine plate",
            "board_lower_left_outer_corner_machine_mm": [22.0, 18.0],
            "machine_x": "right across board",
            "machine_y": "up from image bottom",
            "assumption": "The paper lower-left corner is machine O at the white right-angle table marker. The board lower-left outer grid corner is 22 mm right and 18 mm up from O.",
            "estimated_paper_corner_raw_px": [589.0, 920.0],
            "estimated_paper_corner_machine_mm": paper_click_machine,
            "machine_origin_inverse_projected_raw_px": origin_raw.reshape(2).tolist(),
            "origin_detection_method": "map green-plate contour in raw/nen.jpg through K,D,H; fit left and bottom edges and use their intersection (demo_phoi method)",
            "green_plate_origin_before_registration_mm": origin_before_shift.tolist(),
            "camera_height_measured_mm": CAMERA_HEIGHT_MM,
        },
        "fit_error_inlier_mm": {"mean": float(errors.mean()), "rmse": float(np.sqrt(np.mean(errors**2))), "max": float(errors.max())},
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "camera_pose_v3.json").write_text(
        json.dumps({"camera_center_C_xyz_mm": camera_center,
                    "source": "camera XY from solvePnP using the same 54 ChArUco correspondences; camera Z fixed to the user-measured 445 mm table distance",
                    "camera_height_source": "user measurement",
                    "reprojection_rmse_px": float(np.sqrt(np.mean(np.sum((cv2.projectPoints(object_points, rvec, tvec, K, np.zeros(5))[0].reshape(-1, 2) - image_points) ** 2, axis=1))))},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cv2.imwrite(str(ROOT / "charuco_z0_undistorted.png"), undistorted)
    origin_preview = cv2.imread(str(BACKGROUND), cv2.IMREAD_COLOR)
    if origin_preview is not None:
        op = tuple(np.rint(origin_raw.reshape(2)).astype(int))
        cv2.drawMarker(origin_preview, op, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 24, 3, cv2.LINE_AA)
        cv2.putText(origin_preview, "O machine (green-edge intersection)", (op[0] + 10, op[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(origin_preview, "O machine (green-edge intersection)", (op[0] + 10, op[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(ROOT / "machine_origin_v3_check.png"), origin_preview)
    print(json.dumps({"output": str(OUTPUT), "detected": len(ids), "inliers": int(inliers.sum()), "mean_error_mm": float(errors.mean()), "rmse_mm": float(np.sqrt(np.mean(errors**2))), "max_error_mm": float(errors.max()), "green_plate_origin_before_registration_mm": origin_before_shift.tolist(), "origin_raw_px": origin_raw.reshape(2).tolist(), "camera_center_mm": camera_center}, indent=2))


if __name__ == "__main__":
    main()
