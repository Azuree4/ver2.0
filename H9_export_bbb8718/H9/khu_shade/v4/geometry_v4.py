"""Geometry of the calibrated plane and visible plate edges in the V4 fixture."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
KD = ROOT.parent / "camera_calibration_KD_reference.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def undistort(points, K, D):
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, D, P=K).reshape(-1, 2)


def warp(points, H):
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def scale_at_height(camera_center, height):
    if not 0 <= height < camera_center[2]:
        raise ValueError("Z must be between the table and camera")
    return 1 - height / camera_center[2]


def project_to_top_plane(points, K, D, H, camera_center, height):
    base = warp(undistort(points, K, D), H)
    return camera_center[:2] + scale_at_height(camera_center, height) * (base - camera_center[:2])


def plane_to_pixels(points, K, D, H, camera_center, height):
    xy = np.asarray(points, np.float64).reshape(-1, 2)
    base = camera_center[:2] + (xy - camera_center[:2]) / scale_at_height(camera_center, height)
    und = warp(base, np.linalg.inv(H))
    rays = np.column_stack((und, np.ones(len(und)))) @ np.linalg.inv(K).T
    return cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def load_calibration():
    cam = read_json(KD)
    cal = read_json(ROOT / "homography_machine.json")
    settings = read_json(ROOT / "calib.json")
    center = np.array(cal["pose"]["camera_center_C_xyz_mm"], dtype=float)
    center[2] = settings["fixed_camera_height_mm"]
    if not np.isfinite(center[2]) or center[2] <= 0:
        raise ValueError("fixed_camera_height_mm must be finite and positive")
    return (np.array(cam["camera_matrix"]), np.array(cam["distortion_coefficients"]),
            np.array(cal["homography_undistorted_pixel_to_machine_mm"]), tuple(cal["image_size"]),
            center)


def plate_samples(img):
    """Sample outer green edges in broad strips inspected on the 1920x1080 fixture."""
    if img.shape[:2] != (1080, 1920):
        raise ValueError("Expected 1920x1080")
    mask = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (60, 90, 50), (95, 255, 255))
    left, right, top = [], [], []
    for y in range(235, 820, 3):
        xs = np.flatnonzero(mask[y, 540:1400]) + 540
        if len(xs) and xs[0] < 650 and xs[-1] > 1280:
            left.append((xs[0] - .5, y))
            right.append((xs[-1] + .5, y))
    for x in range(650, 1290, 3):
        ys = np.flatnonzero(mask[115:210, x]) + 115
        if len(ys):
            top.append((x, ys[0] - .5))
    # The paper hides the bottom-left marker. The exposed bottom-right tip
    # supplies its Y datum; infer the covered bottom edge parallel to the top.
    tip = []
    if right:
        xr = round(np.median(np.asarray(right)[-20:, 0]))
        for x in range(xr - 8, xr + 2):
            ys = np.flatnonzero(mask[865:950, x]) + 865
            if len(ys):
                tip.append((x, ys[-1] + .5))
    if min(map(len, [left, right, top])) < 100 or len(tip) < 4:
        raise ValueError("Insufficient visible plate edges")
    return [np.array(p, np.float64) for p in (left, right, top, tip)]


def line(points):
    vx, vy, x, y = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, .001, .001).ravel()
    normal = np.array([-vy, vx], dtype=float)
    return normal, float(normal @ [x, y])


def intersection(a, b):
    return np.linalg.solve([a[0], b[0]], [a[1], b[1]])


def plate_corners(samples):
    left, right, top = map(line, samples[:3])
    bottom = (top[0], float(np.median(samples[3] @ top[0])))
    return np.array([intersection(left, top), intersection(right, top),
                     intersection(right, bottom), intersection(left, bottom)])


def marker_origin(image, estimate):
    """Locate the outer legs of the white triangle near the estimated plate corner."""
    x, y = np.rint(estimate).astype(int)
    # The marker legs span about 38 px. Stay clear of the vertex and hypotenuse.
    patch = image[y-25:y+10, x-10:x+25]
    if patch.shape[:2] != (35, 35):
        raise ValueError("Corner marker outside image")
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(float)
    if np.median(gray[8:18, 16:24]) < 145:
        return None

    def edge_offset(strip):
        # All profiles run from the background into the white marker.
        gradient = np.median(np.diff(strip, axis=1), axis=0)
        peak = int(gradient.argmax())
        if peak == 0 or peak == len(gradient)-1 or gradient[peak] < 12:
            return None
        a, b, c = gradient[peak-1:peak+2]
        if a == b == c:
            return None
        return peak + .5 + .5*(c-a)/(2*b-a-c)

    left = edge_offset(gray[:18, :21])
    bottom = edge_offset(gray[14:, 17:].T[:, ::-1])
    if left is None or bottom is None:
        return None
    return np.array([x-10+left, y+9-bottom])


def origin_record(marker, geometry):
    origin = plane_to_pixels([[0, 0]], *geometry, 0)[0]
    return dict(nguon_O="tam_giac_trang" if marker is not None else "hieu_chuan",
                O_x_px=origin[0], O_y_px=origin[1])


def register_origin(geometry, marker):
    """Translate both the ground plane and the camera into the marker frame."""
    K, D, H, C = geometry
    if marker is None:
        return geometry
    offset = warp(undistort([marker], K, D), H)[0]
    shift = np.eye(3)
    shift[:2, 2] = -offset
    center = C.copy()
    center[:2] -= offset
    return K, D, shift @ H, center


