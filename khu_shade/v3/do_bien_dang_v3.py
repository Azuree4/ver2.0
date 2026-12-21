"""V2: locate/measure pieces with ray-plane parallax correction at top-surface Z.

Usage: python do_bien_dang.py anh1.jpg [anh2.jpg ...]
Calibration JSONs are read beside this script. Coordinates use machine X right,
Y up, with O at the lower-left white board marker.
"""
import sys
import csv
import os
import json

import cv2
import numpy as np
from skimage.measure import find_contours

MIN_AREA = 2000
HOLE_MIN = 10
LINE_TOL_PX = 1.5


def load_calibration():
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "camera_calibration_KD_reference.json"), encoding="utf-8-sig") as f:
        cam = json.load(f)
    with open(os.path.join(root, "homography_machine.json"), encoding="utf-8-sig") as f:
        hom = json.load(f)
    K = np.asarray(cam["camera_matrix"], dtype=np.float64)
    D = np.asarray(cam["distortion_coefficients"], dtype=np.float64).reshape(-1, 1)
    H = np.asarray(hom["homography_undistorted_pixel_to_machine_mm"], dtype=np.float64)
    with open(os.path.join(root, "camera_pose_v3.json"), encoding="utf-8-sig") as f:
        pose = json.load(f)
    camera_center = np.asarray(pose["camera_center_C_xyz_mm"], dtype=np.float64)
    return K, D, H, tuple(hom["image_size"]), camera_center


def board_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (60, 90, 50), (95, 255, 255))
    cs, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ValueError("Khong tim thay nen xanh trong anh")
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    mask = np.zeros(green.shape, np.uint8)
    cv2.fillPoly(mask, [hull], 255)
    return cv2.erode(mask, np.ones((7, 7), np.uint8))


def channel(img, name="R"):
    if name == "R":
        return img[..., 2].astype(np.float32)
    if name == "gray":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if name == "a":
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32)
    if name == "S":
        return 255 - cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
    raise ValueError(f"Kenh mau khong ho tro: {name}")


def fit_circle(p, tol=0.6, iters=400, seed=0):
    rng = np.random.default_rng(seed)

    def lsq(q):
        c0 = q.mean(0)
        d = q - c0
        s = np.linalg.lstsq(np.c_[2 * d, np.ones(len(d))], (d ** 2).sum(1), rcond=None)[0]
        return s[0] + c0[0], s[1] + c0[1], np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)

    if len(p) < 3:
        raise ValueError("Khong du diem de fit duong tron")
    best = None
    for _ in range(iters):
        x, y, r = lsq(p[rng.choice(len(p), 3, replace=False)])
        if not np.isfinite(r) or r > 500:
            continue
        ok = np.abs(np.hypot(p[:, 0] - x, p[:, 1] - y) - r) < tol
        if best is None or ok.sum() > best.sum():
            best = ok
    if best is None or best.sum() < 3:
        raise ValueError("Fit duong tron that bai")
    for _ in range(5):
        x, y, r = lsq(p[best])
        e = np.hypot(p[:, 0] - x, p[:, 1] - y) - r
        best = np.abs(e) < tol
    return x, y, r, float(np.sqrt((e[best] ** 2).mean())), float(best.mean())


def _line_from_points(a, b):
    d = b - a
    norm = np.linalg.norm(d)
    if norm < 1e-9:
        return None
    n = np.array([-d[1], d[0]]) / norm
    return n, float(n @ a)


def fit_line_ransac(points, tol=LINE_TOL_PX, iters=500, seed=0):
    """Fit n.x=c using RANSAC, then refine with all inliers by SVD."""
    p = np.asarray(points, np.float64)
    if len(p) < 2:
        raise ValueError("Khong du diem de fit canh")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        ids = rng.choice(len(p), 2, replace=False)
        line = _line_from_points(p[ids[0]], p[ids[1]])
        if line is None:
            continue
        n, c = line
        ok = np.abs(p @ n - c) < tol
        if best is None or ok.sum() > best.sum():
            best = ok
    if best is None or best.sum() < 2:
        raise ValueError("RANSAC fit canh that bai")
    q = p[best]
    center = q.mean(0)
    _, _, vh = np.linalg.svd(q - center, full_matrices=False)
    tangent = vh[0]
    normal = np.array([-tangent[1], tangent[0]])
    return normal, float(normal @ center), float(np.sqrt(np.mean((q @ normal - normal @ center) ** 2)))


def _intersect_lines(a, b):
    A = np.vstack((a[0], b[0]))
    if abs(np.linalg.det(A)) < 1e-8:
        raise ValueError("Hai canh gan song song, khong the lay giao diem")
    return np.linalg.solve(A, np.array([a[1], b[1]]))


def rectangle_geometry(contour):
    """Sub-pixel contour -> four RANSAC edges -> four refined intersections."""
    p = np.asarray(contour, np.float64)
    rect = cv2.minAreaRect(p.astype(np.float32))
    box = cv2.boxPoints(rect).astype(np.float64)
    center0 = box.mean(0)
    order = np.argsort(np.arctan2(box[:, 1] - center0[1], box[:, 0] - center0[0]))
    box = box[order]
    # Sort cyclic corners clockwise in image coordinates.
    side_lines = []
    side_lengths = []
    for j in range(4):
        a, b = box[j], box[(j + 1) % 4]
        base = _line_from_points(a, b)
        n, c = base
        distances = np.abs(p @ n - c)
        tangent = (b - a) / np.linalg.norm(b - a)
        proj = (p - a) @ tangent
        length = np.linalg.norm(b - a)
        eligible = (distances < max(8.0, length * 0.08)) & (proj > -8) & (proj < length + 8)
        pts = p[eligible]
        line = fit_line_ransac(pts, seed=31 + j)
        side_lines.append(line)
        side_lengths.append(length)
    corners = np.array([_intersect_lines(side_lines[j - 1], side_lines[j]) for j in range(4)])
    center = corners.mean(0)
    lengths = [np.linalg.norm(corners[(j + 1) % 4] - corners[j]) for j in range(4)]
    long_j = int(np.argmax(lengths))
    direction = corners[(long_j + 1) % 4] - corners[long_j]
    # Pick the representative of the rectangle's 180-degree axis with image dx >= 0.
    if direction[0] < 0 or (abs(direction[0]) < 1e-9 and direction[1] > 0):
        direction = -direction
    angle_image = float(np.degrees(np.arctan2(-direction[1], direction[0])))
    return center, corners, angle_image, float(np.mean([line[2] for line in side_lines]))


def transform_points(points, K, D, H):
    raw = np.asarray(points, np.float64).reshape(-1, 1, 2)
    und = cv2.undistortPoints(raw, K, D, P=K).reshape(-1, 2)
    homogeneous = np.c_[und, np.ones(len(und))] @ H.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def correct_to_top_plane(base_xy, camera_center, thickness_mm):
    """Ray from camera C through Z=0 map point to the declared top plane Z=t."""
    base_xy = np.asarray(base_xy, dtype=np.float64)
    factor = (camera_center[2] - thickness_mm) / camera_center[2]
    return camera_center[:2] + (base_xy - camera_center[:2]) * factor


def project_to_top_plane(points, K, D, H, camera_center, thickness_mm):
    base_xy = transform_points(points, K, D, H)
    return correct_to_top_plane(base_xy, camera_center, thickness_mm)


def machine_origin_raw_pixel(K, D, H):
    und_h = np.linalg.inv(H) @ np.array([0.0, 0.0, 1.0])
    und = und_h[:2] / und_h[2]
    ray = np.linalg.inv(K) @ np.array([und[0], und[1], 1.0])
    obj = np.array([[[ray[0] / ray[2], ray[1] / ray[2], 1.0]]], dtype=np.float64)
    raw, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K, D)
    return raw.reshape(2)


def angle_in_machine(center, direction_deg_image, K, D, H, camera_center, thickness_mm):
    a = np.radians(direction_deg_image)
    p0 = np.asarray(center, np.float64)
    p1 = p0 + np.array([np.cos(a), -np.sin(a)]) * 20.0
    m = project_to_top_plane([p0, p1], K, D, H, camera_center, thickness_mm)
    v = m[1] - m[0]
    return float(np.degrees(np.arctan2(v[1], v[0])))


def circle_diameter_mm(circle_fit, K, D, H, camera_center, thickness_mm, samples=360):
    """Project the fitted circular edge to the machine plane and measure diameter."""
    x, y, radius = circle_fit[:3]
    a = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    edge = np.c_[x + radius * np.cos(a), y + radius * np.sin(a)]
    edge_mm = project_to_top_plane(edge, K, D, H, camera_center, thickness_mm)
    center_mm = project_to_top_plane([[x, y]], K, D, H, camera_center, thickness_mm)[0]
    return float(2.0 * np.mean(np.linalg.norm(edge_mm - center_mm, axis=1)))


def measure(img, K, D, H, camera_center, ch="R", compensate_parallax=True):
    C = channel(img, ch)
    bm = board_mask(img)
    v = C[bm > 0].astype(np.uint8).reshape(-1, 1)
    T0, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = ((C > T0) & (bm > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    border = (bm > 0) & (cv2.erode(bm, np.ones((3, 3), np.uint8)) == 0)
    parts = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < MIN_AREA or (border & (lab == i)).any():
            continue
        corners = None
        pad = 8
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(C.shape[1], x + w + pad), min(C.shape[0], y + h + pad)
        sub = C[y0:y1, x0:x1]
        own = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        near = cv2.dilate(own, np.ones((11, 11), np.uint8)) > 0
        far = cv2.dilate(own, np.ones((7, 7), np.uint8)) == 0
        core = cv2.erode(own, np.ones((5, 5), np.uint8)) > 0
        T = (np.median(sub[core]) + np.median(sub[near & far])) / 2
        s2 = np.where(near, sub, sub.min())
        contours = []
        for c in find_contours(s2, T):
            p = c[:, ::-1] + [x0, y0]
            q = p - p[0]
            a = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
            if a >= HOLE_MIN:
                contours.append((a, p))
        if not contours:
            continue
        contours.sort(key=lambda z: -z[0])
        outer = contours[0][1]
        inner = [p for a, p in contours[1:] if a > MIN_AREA]
        small = [p for a, p in contours[1:] if HOLE_MIN <= a < 150]
        fo = fit_circle(outer)
        fi = fit_circle(inner[0]) if inner else None
        is_round = fo[4] > 0.90
        if fi is None:
            # Rectangles use sub-pixel edge points and four robust side fits.
            if is_round:
                kind, center, local_angle, rms = "tron_dac", np.array(fo[:2]), None, fo[3]
                corners = None
            else:
                center, corners, local_angle, rms = rectangle_geometry(outer)
                kind = "chu_nhat"
        elif is_round:
            kind = "vanh_khuyen"
            center = (np.array(fo[:2]) + np.array(fi[:2])) / 2.0
            local_angle = None
            rms = (fo[3] + fi[3]) / 2.0
            if small:
                m = small[0].mean(0)
                local_angle = float(np.degrees(np.arctan2(-(m[1] - center[1]), m[0] - center[0])))
        else:
            kind = "mo_bia"
            center = np.array(fi[:2])
            local_angle = None
            if small:
                m = small[0].mean(0)
                locator_angle = float(np.degrees(np.arctan2(-(m[1] - center[1]), m[0] - center[0])))
                local_angle = (locator_angle + 180.0 + 180.0) % 360.0 - 180.0
            rms = fi[3]

        thickness_mm = 2.7 if kind == "chu_nhat" else 2.0
        correction_height = thickness_mm if compensate_parallax else 0.0
        machine_center = project_to_top_plane([center], K, D, H, camera_center, correction_height)[0]
        machine_angle = angle_in_machine(center, local_angle, K, D, H, camera_center, correction_height) if local_angle is not None else None
        if kind == "chu_nhat":
            d_outer_px = d_outer_mm = d_inner_px = d_inner_mm = None
            corner_mm = project_to_top_plane(corners, K, D, H, camera_center, correction_height)
            sides_px = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
            sides_mm = np.linalg.norm(np.roll(corner_mm, -1, axis=0) - corner_mm, axis=1)
            length_px = float(np.mean(np.sort(sides_px)[-2:]))
            width_px = float(np.mean(np.sort(sides_px)[:2]))
            length_mm = float(np.mean(np.sort(sides_mm)[-2:]))
            width_mm = float(np.mean(np.sort(sides_mm)[:2]))
        else:
            d_outer_px = float(2.0 * fo[2])
            d_outer_mm = circle_diameter_mm(fo, K, D, H, camera_center, correction_height)
            d_inner_px = float(2.0 * fi[2]) if fi else None
            d_inner_mm = circle_diameter_mm(fi, K, D, H, camera_center, correction_height) if fi else None
            length_px = length_mm = width_px = width_mm = None
        parts.append(dict(loai=kind, x_px=float(center[0]), y_px=float(center[1]),
                          x_mm=float(machine_center[0]), y_mm=float(machine_center[1]),
                          d_ngoai_px=d_outer_px, d_ngoai_mm=d_outer_mm,
                          d_trong_px=d_inner_px, d_trong_mm=d_inner_mm,
                          chieu_dai_px=length_px, chieu_dai_mm=length_mm,
                          chieu_rong_px=width_px, chieu_rong_mm=width_mm,
                          chieu_day_danh_dinh_mm=thickness_mm,
                          rms_px=float(rms), goc_cuc_bo_do=local_angle, goc_may_do=machine_angle,
                          nguong=float(T), fo=fo, fi=fi, contours=[p for _, p in contours], corners=corners))
    return sorted(parts, key=lambda d: (d["y_mm"], d["x_mm"])), float(T0)


def draw(img, parts, out, origin_px=None, s=2):
    o = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    scale = lambda p: np.round(np.asarray(p) * s).astype(np.int32)
    if origin_px is not None:
        cv2.drawMarker(o, tuple(scale(origin_px)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 28, 2)
        cv2.putText(o, "O machine", tuple(scale(origin_px) + [8, -10]), 0, .7, (0, 0, 0), 2, cv2.LINE_AA)
    for d in parts:
        for c in d["contours"]:
            cv2.polylines(o, [scale(c).reshape(-1, 1, 2)], True, (0, 0, 255), 2, cv2.LINE_AA)
        c = tuple(scale([d["x_px"], d["y_px"]]))
        cv2.drawMarker(o, c, (255, 0, 0), cv2.MARKER_CROSS, 24, 2)
        if d["corners"] is not None:
            cv2.polylines(o, [scale(d["corners"]).reshape(-1, 1, 2)], True, (255, 255, 0), 2, cv2.LINE_AA)
        label = f'{d["loai"]} X={d["x_mm"]:.2f} Y={d["y_mm"]:.2f}'
        if d["loai"] == "chu_nhat":
            label += f' L={d["chieu_dai_mm"]:.2f} W={d["chieu_rong_mm"]:.2f} t=2.7 mm'
        else:
            label += f' D={d["d_ngoai_mm"]:.2f} mm t=2.0 mm'
            if d["d_trong_mm"] is not None:
                label += f' d={d["d_trong_mm"]:.2f} mm'
        if d["goc_may_do"] is not None:
            label += f' A={d["goc_may_do"]:.1f}'
        cv2.putText(o, label, (c[0] + 12, c[1] + 20), 0, .6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(out, o)


def main(files, output_dir, compensate_parallax):
    K, D, H, expected_size, camera_center = load_calibration()
    origin_px = machine_origin_raw_pixel(K, D, H)
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for path in files:
        img = cv2.imread(path)
        if img is None:
            print(f"Bo qua anh khong doc duoc: {path}")
            continue
        if (img.shape[1], img.shape[0]) != expected_size:
            raise ValueError(f"Anh {path} co kich thuoc {(img.shape[1], img.shape[0])}, calibration yeu cau {expected_size}")
        parts, T0 = measure(img, K, D, H, camera_center, compensate_parallax=compensate_parallax)
        stem = os.path.splitext(os.path.basename(path))[0]
        print(f"\n{path}: Otsu R={T0:.0f}, so phoi={len(parts)}")
        for d in parts:
            rows.append([stem, d["loai"], *[round(d[k], 4) if d[k] is not None else None for k in
                         ("x_px", "y_px", "x_mm", "y_mm", "d_ngoai_px", "d_ngoai_mm", "d_trong_px", "d_trong_mm",
                          "chieu_dai_px", "chieu_dai_mm", "chieu_rong_px", "chieu_rong_mm", "chieu_day_danh_dinh_mm",
                          "rms_px", "goc_cuc_bo_do", "goc_may_do", "nguong")]])
            print(rows[-1][1:])
        draw(img, parts, os.path.join(output_dir, stem + "_ketqua.png"), origin_px=origin_px)
    with open(os.path.join(output_dir, "ket_qua.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["anh", "loai", "tam_x_px", "tam_y_px", "tam_x_may_mm", "tam_y_may_mm",
                    "d_ngoai_px", "d_ngoai_mm", "d_trong_px", "d_trong_mm",
                    "chieu_dai_px", "chieu_dai_mm", "chieu_rong_px", "chieu_rong_mm", "chieu_day_danh_dinh_mm",
                    "rms_px", "goc_cuc_bo_do", "goc_may_do", "nguong_cuc_bo"])
        w.writerows(rows)


if __name__ == "__main__":
    import argparse
    from glob import glob
    parser = argparse.ArgumentParser(description="V3: run v2 workpiece pipeline with v3 H")
    parser.add_argument("--input", default=os.path.join(os.path.dirname(__file__), "..", "raw"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--parallax", choices=("none", "top"), required=True)
    args = parser.parse_args()
    # Windows glob is case-insensitive, so these two patterns can overlap.
    files = sorted(set(glob(os.path.join(args.input, "*.jpg")) + glob(os.path.join(args.input, "*.JPG"))))
    if not files:
        raise SystemExit(f"No JPG images found in {args.input}")
    main(files, args.output, args.parallax == "top")
