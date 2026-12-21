#!/usr/bin/env python3
"""Search color segmentation settings for the 2 mm solid circular plywood part.

Defaults are set for demo_1214. Run from any directory:
    python optimize_threshold.py

The search uses one R1 image from each of 15 positions distributed over the
5x5 bed. It reports a comparison, writes best_vision_config.json,
debug_comparison.png and optimization_results.csv. Only OpenCV and NumPy are
required.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_BG = ROOT / "phoi_tron" / "raw" / "nen.jpg"
DEFAULT_IMAGES = ROOT / "phoi_tron" / "raw"
DEFAULT_CALIB = ROOT / "camera_calibration_KD_reference.json"
DEFAULT_H = ROOT / "homography_machine.json"
DEFAULT_NOMINAL_MM = 41.9125
DELTA_Z_MM = 2.0
SAMPLE_POSITIONS = [1, 3, 5, 6, 8, 10, 11, 13, 15, 16, 18, 20, 21, 23, 25]
IMAGE_RE = re.compile(r"CIR_P(\d+)_R(\d+)\.(jpg|jpeg|png|bmp)$", re.I)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def get_first(data: dict, *keys):
    for key in keys:
        if key in data:
            return data[key]
    raise KeyError(f"Calibration is missing all expected keys: {keys}")


def resolve_homography(calib: dict, h_path: Path | None) -> np.ndarray:
    value = calib.get("H_matrix", calib.get("homography_undistorted_pixel_to_machine_mm"))
    if value is not None:
        return np.asarray(value, np.float64)
    if h_path and h_path.exists():
        hdata = load_json(h_path)
        for key in ("H_matrix", "homography_undistorted_pixel_to_machine_mm",
                    "homography_image_undistorted_to_board_px"):
            if key in hdata:
                H = np.asarray(hdata[key], np.float64)
                if key == "homography_image_undistorted_to_board_px":
                    # Legacy demo_phoi H maps to a 1000x700 board raster, 4 px/mm.
                    H = np.diag([0.25, 0.25, 1.0]) @ H
                return H
    raise KeyError("H_matrix not found in calibration or --homography file")


def camera_pose_from_h(H: np.ndarray, K: np.ndarray) -> tuple[float, tuple[float, float], float]:
    """Approximate camera height, optical-axis foot (X0,Y0), and tilt from H."""
    # H maps undistorted pixels to plane mm, so inv(H) maps plane mm to pixels.
    B = np.linalg.inv(K) @ np.linalg.inv(H)
    scale = 2.0 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    r1, r2, t = B[:, 0] * scale, B[:, 1] * scale, B[:, 2] * scale
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    u, _, vt = np.linalg.svd(R)
    R = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    C = -R.T @ t
    height = float(abs(C[2]))
    foot = (float(C[0]), float(C[1]))
    # camera optical axis in world coordinates is R.T * camera +Z.
    axis = R.T[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(abs(axis[2]), -1.0, 1.0))))
    return height, foot, tilt


def find_samples(folder: Path) -> list[tuple[int, Path]]:
    files: dict[tuple[int, int], Path] = {}
    for p in folder.iterdir():
        match = IMAGE_RE.match(p.name)
        if match:
            files[(int(match.group(1)), int(match.group(2)))] = p
    missing = [pos for pos in SAMPLE_POSITIONS if (pos, 1) not in files]
    if missing:
        raise FileNotFoundError(f"Missing R1 images for positions: {missing}")
    return [(pos, files[(pos, 1)]) for pos in SAMPLE_POSITIONS]


def board_roi(bg: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    # The static green mat is the measurement bed; ignore the surrounding floor.
    mask = cv2.inRange(hsv, np.array([35, 35, 25]), np.array([105, 255, 255]))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.full(bg.shape[:2], 255, np.uint8)
    roi = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(roi, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    roi = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    return roi


def threshold_otsu(values: np.ndarray) -> float:
    vals = np.clip(values, 0, 255).astype(np.uint8).reshape(-1, 1)
    if vals.size == 0:
        return 0.0
    return float(cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0])


def morphology(mask: np.ndarray, kernel_size: int, roi: np.ndarray) -> np.ndarray:
    mask = cv2.bitwise_and(mask, roi)
    if kernel_size > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def make_candidates() -> list[dict]:
    candidates = []
    # Pipeline A: weighted channel-wise LAB foreground/background difference.
    lab_weights = {
        "L_only": (1.0, 0.0, 0.0), "a_only": (0.0, 1.0, 0.0),
        "b_only": (0.0, 0.0, 1.0), "ab": (0.0, 0.5, 0.5),
        "lab_shadow_suppressed": (0.15, 0.55, 0.30),
    }
    for name, weights in lab_weights.items():
        for blur in (3, 5):
            for morph in (3, 5, 7):
                candidates.append({"pipeline": "A_LAB_background", "channels": name,
                                   "weights": list(weights), "blur": blur, "morph": morph,
                                   "threshold": "otsu", "scale": 1.0})
    # Pipeline B: circular-Hue-aware HSV differences, Otsu or adaptive threshold.
    hsv_weights = {"HS": (0.35, 0.65, 0.0), "S_only": (0.0, 1.0, 0.0),
                   "SV": (0.0, 0.7, 0.3)}
    for name, weights in hsv_weights.items():
        for method in ("otsu", "adaptive"):
            for blur in (3, 5):
                for morph in (3, 5):
                    candidates.append({"pipeline": "B_HSV_background", "channels": name,
                                       "weights": list(weights), "blur": blur, "morph": morph,
                                       "threshold": method, "scale": 1.0})
    # Pipeline C: direct per-image color threshold; Otsu and percentile bounds.
    for channel in ("LAB_a", "LAB_b", "HSV_H", "HSV_S"):
        for mode in ("otsu", "p55", "p65", "p75"):
            for polarity in ("above", "below"):
                for morph in (3, 5, 7):
                    candidates.append({"pipeline": "C_direct_color", "channel": channel,
                                       "mode": mode, "polarity": polarity, "morph": morph,
                                       "blur": 3})
    return candidates


def candidate_mask(candidate: dict, sample: dict) -> np.ndarray:
    roi = sample["roi"]
    blur = candidate["blur"]
    if candidate["pipeline"] == "A_LAB_background":
        diff = cv2.absdiff(sample["lab"], sample["bg_lab"])
        weights = np.asarray(candidate["weights"], np.float32)
        scalar = np.rint(np.sum(diff.astype(np.float32) * weights, axis=2)).clip(0, 255).astype(np.uint8)
        scalar = cv2.GaussianBlur(scalar, (blur, blur), 0)
        thr = threshold_otsu(scalar[roi > 0]) * candidate["scale"]
        mask = np.where(scalar > thr, 255, 0).astype(np.uint8)
    elif candidate["pipeline"] == "B_HSV_background":
        hsv = sample["hsv"].astype(np.int16)
        bg_hsv = sample["bg_hsv"].astype(np.int16)
        delta = np.abs(hsv - bg_hsv).astype(np.float32)
        delta[:, :, 0] = np.minimum(delta[:, :, 0], 180.0 - delta[:, :, 0]) * 2.0
        scalar = np.rint(np.sum(delta * np.asarray(candidate["weights"], np.float32), axis=2)).clip(0, 255).astype(np.uint8)
        scalar = cv2.GaussianBlur(scalar, (blur, blur), 0)
        if candidate["threshold"] == "otsu":
            thr = threshold_otsu(scalar[roi > 0])
            mask = np.where(scalar > thr, 255, 0).astype(np.uint8)
        else:
            block = 31
            mask = cv2.adaptiveThreshold(scalar, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, block, -3)
    else:
        channel = candidate["channel"]
        src = {"LAB_a": sample["lab"][:, :, 1], "LAB_b": sample["lab"][:, :, 2],
               "HSV_H": (sample["hsv"][:, :, 0].astype(np.uint16) * 255 // 180).astype(np.uint8),
               "HSV_S": sample["hsv"][:, :, 1]}[channel]
        src = cv2.GaussianBlur(src, (blur, blur), 0)
        values = src[roi > 0]
        mode = candidate["mode"]
        thr = threshold_otsu(values) if mode == "otsu" else float(np.percentile(values, int(mode[1:])))
        if candidate["polarity"] == "above":
            mask = np.where(src > thr, 255, 0).astype(np.uint8)
        else:
            mask = np.where(src < thr, 255, 0).astype(np.uint8)
    return morphology(mask, candidate["morph"], roi)


def circle_from_three(a, b, c):
    mat = 2.0 * np.array([b - a, c - a], np.float64)
    rhs = np.array([b @ b - a @ a, c @ c - a @ a], np.float64)
    if abs(np.linalg.det(mat)) < 1e-8:
        return None
    center = np.linalg.solve(mat, rhs)
    return center, float(np.linalg.norm(center - a))


def ransac_circle(points: np.ndarray, tolerance: float, iterations: int = 160):
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if len(pts) < 30:
        return None
    if len(pts) > 450:
        pts = pts[np.linspace(0, len(pts) - 1, 450, dtype=int)]
    rng = np.random.default_rng(20261214)
    best = None
    for _ in range(iterations):
        ids = rng.choice(len(pts), 3, replace=False)
        model = circle_from_three(*pts[ids])
        if model is None:
            continue
        center, radius = model
        if not 8.0 <= radius <= 80.0:
            continue
        residual = np.abs(np.linalg.norm(pts - center, axis=1) - radius)
        inliers = residual < tolerance
        count = int(inliers.sum())
        if best is None or count > best[0]:
            best = (count, inliers)
    if best is None or best[0] < max(25, int(0.40 * len(pts))):
        return None
    inliers = best[1]
    p = pts[inliers]
    # Algebraic least-squares refinement on RANSAC inliers.
    A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    rhs = p[:, 0] ** 2 + p[:, 1] ** 2
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    center = sol[:2]
    radii = np.linalg.norm(p - center, axis=1)
    radius = float(np.median(radii))
    return center, radius, inliers


@dataclass
class Detection:
    position: int
    path: Path
    mask: np.ndarray
    overlay: np.ndarray
    diameter_mm: float | None
    center_mm: tuple[float, float] | None
    circularity: float
    significant_contours: int
    inlier_fraction: float
    success: bool


def detect(mask: np.ndarray, sample: dict, H: np.ndarray, Hcam: float,
           optical_xy: tuple[float, float], position: int, path: Path) -> Detection:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    significant = [c for c in contours if cv2.contourArea(c) >= 0.12 * cv2.contourArea(contours[0])] if contours else []
    if not contours:
        return Detection(position, path, mask, sample["image"].copy(), None, None, 0.0, 0, 0.0, False)
    contour = contours[0]
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    circularity = float(4.0 * math.pi * area / (perimeter * perimeter)) if perimeter else 0.0
    pix = contour.reshape(-1, 2).astype(np.float32)
    # Project the detected boundary through H into the z=0 machine plane.
    # The sample image was already undistorted with new_K, and H is defined
    # in that same undistorted pixel coordinate system.
    bed = cv2.perspectiveTransform(pix.reshape(-1, 1, 2), H).reshape(-1, 2)
    # Parallax correction: recover XY at the top surface, delta_Z above the bed.
    x0, y0 = optical_xy
    part_xy = np.array([x0, y0]) + (bed - np.array([x0, y0])) * ((Hcam - DELTA_Z_MM) / Hcam)
    model = ransac_circle(part_xy, tolerance=0.75)
    overlay = sample["image"].copy()
    circle_fraction = 0.0
    diameter = None
    center_mm = None
    if model is not None:
        center, radius, inliers = model
        diameter = 2.0 * radius
        center_mm = (float(center[0]), float(center[1]))
        circle_fraction = float(inliers.mean())
        # Map fitted machine center back to undistorted image coordinates for overlay.
        uv = cv2.perspectiveTransform(np.asarray([[center]], np.float32), np.linalg.inv(H)).reshape(2)
        # Debug overlay is drawn on the already-undistorted image.
        cx, cy = np.rint(uv).astype(int)
        px_radius = max(1, int(round(radius * sample["px_per_mm"])))
        cv2.circle(overlay, (cx, cy), px_radius, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), 5, (255, 0, 0), -1, cv2.LINE_AA)
        cv2.putText(overlay, f"P{position:02d}: {diameter:.2f} mm", (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
    success = (len(significant) == 1 and circularity > 0.85 and model is not None
               and circle_fraction >= 0.50 and diameter is not None)
    cv2.putText(overlay, f"circ={circularity:.3f}, contours={len(significant)}",
                (25, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return Detection(position, path, mask, overlay, diameter, center_mm, circularity,
                     len(significant), circle_fraction, success)


def prep_sample(path: Path, position: int, bg: np.ndarray, K: np.ndarray,
                D: np.ndarray, new_K: np.ndarray, roi: np.ndarray) -> dict:
    raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if raw is None:
        raise OSError(f"Could not read image: {path}")
    img = cv2.undistort(raw, K, D, None, new_K)
    if img.shape[:2] != bg.shape[:2]:
        raise ValueError(f"Image size mismatch for {path.name}: {img.shape} vs background")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Approximate local pixel/mm used only to draw the debug circle overlay.
    # The actual diameter is computed in machine coordinates after H.
    px_per_mm = float(np.mean([K[0, 0], K[1, 1]]) / 445.0)
    return {"position": position, "path": path, "image": img,
            "lab": cv2.cvtColor(img, cv2.COLOR_BGR2LAB), "hsv": cv2.cvtColor(img, cv2.COLOR_BGR2HSV),
            "bg_lab": cv2.cvtColor(bg, cv2.COLOR_BGR2LAB), "bg_hsv": cv2.cvtColor(bg, cv2.COLOR_BGR2HSV),
            "roi": roi, "K": K, "D": D, "new_K": new_K, "px_per_mm": px_per_mm}


def evaluate_candidate(candidate: dict, samples: list[dict], H: np.ndarray,
                       Hcam: float, optical_xy: tuple[float, float], nominal: float,
                       keep_visuals: bool = False):
    detections = []
    for s in samples:
        m = candidate_mask(candidate, s)
        d = detect(m, s, H, Hcam, optical_xy, s["position"], s["path"])
        detections.append(d if keep_visuals else {
            "diameter_mm": d.diameter_mm, "success": d.success,
        })
    valid = [d["diameter_mm"] for d in detections if d["diameter_mm"] is not None] if not keep_visuals else [d.diameter_mm for d in detections if d.diameter_mm is not None]
    mae = float(np.mean(np.abs(np.asarray(valid) - nominal))) if valid else float("inf")
    std = float(np.std(valid, ddof=1)) if len(valid) > 1 else float("inf")
    successes = sum(d["success"] for d in detections) if not keep_visuals else sum(d.success for d in detections)
    return detections, successes, mae, std


def save_debug(detections: list[Detection], nominal: float, output: Path):
    corners = {1, 5, 21, 25}
    corner_dets = [d for d in detections if d.position in corners]
    corner_dets.sort(key=lambda d: abs(d.diameter_mm - nominal) if d.diameter_mm is not None else float("inf"), reverse=True)
    corner_dets = corner_dets[:4]
    if not corner_dets:
        return
    cell_w, cell_h = 480, 300
    canvas = np.full((cell_h * 2, cell_w * len(corner_dets), 3), 245, np.uint8)
    for i, d in enumerate(corner_dets):
        top = cv2.resize(d.overlay, (cell_w, cell_h - 28))
        mask = cv2.cvtColor(cv2.resize(d.mask, (cell_w, cell_h - 28)), cv2.COLOR_GRAY2BGR)
        canvas[28:cell_h, i * cell_w:(i + 1) * cell_w] = top
        canvas[cell_h + 28:2 * cell_h, i * cell_w:(i + 1) * cell_w] = mask
        title = f"P{d.position:02d} | d={d.diameter_mm:.2f} mm" if d.diameter_mm is not None else f"P{d.position:02d} | no circle"
        cv2.putText(canvas, title, (i * cell_w + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 10, 10), 2)
        cv2.putText(canvas, "Binary mask", (i * cell_w + 8, cell_h + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 10, 10), 2)
    cv2.imwrite(str(output), canvas)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--background", type=Path, default=DEFAULT_BG)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    ap.add_argument("--homography", type=Path, default=DEFAULT_H)
    ap.add_argument("--nominal-diameter-mm", type=float, default=DEFAULT_NOMINAL_MM)
    ap.add_argument("--camera-height-mm", type=float, default=None)
    ap.add_argument("--optical-center-mm", type=float, nargs=2, default=None, metavar=("X0", "Y0"))
    ap.add_argument("--output-dir", type=Path, default=ROOT)
    ap.add_argument("--debug-only", action="store_true",
                    help="Regenerate the debug grid from existing best_vision_config.json without rerunning the search")
    args = ap.parse_args()

    calib = load_json(args.calib)
    K = np.asarray(get_first(calib, "K", "camera_matrix"), np.float64)
    D = np.asarray(get_first(calib, "dist", "distortion_coefficients"), np.float64).reshape(-1)
    new_K = np.asarray(calib.get("new_K", calib.get("new_camera_matrix", K)), np.float64)
    H = resolve_homography(calib, args.homography)
    Hcam_auto, optical_auto, tilt = camera_pose_from_h(H, new_K)
    Hcam = args.camera_height_mm if args.camera_height_mm is not None else Hcam_auto
    optical_xy = tuple(args.optical_center_mm) if args.optical_center_mm else optical_auto

    bg_raw = cv2.imread(str(args.background), cv2.IMREAD_COLOR)
    if bg_raw is None:
        raise FileNotFoundError(args.background)
    bg = cv2.undistort(bg_raw, K, D, None, new_K)
    roi = board_roi(bg)
    samples = [prep_sample(path, pos, bg, K, D, new_K, roi)
               for pos, path in find_samples(args.images)]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.debug_only:
        saved = load_json(args.output_dir / "best_vision_config.json")
        candidate = saved["parameters"]
        detections, _, _, _ = evaluate_candidate(candidate, samples, H, Hcam, optical_xy,
                                                  args.nominal_diameter_mm, keep_visuals=True)
        save_debug(detections, args.nominal_diameter_mm, args.output_dir / "debug_comparison.png")
        print(f"Regenerated {args.output_dir / 'debug_comparison.png'} using saved winning parameters.")
        return

    print("Evaluating {} images: positions {}".format(
        len(samples), ", ".join("P{:02d}".format(s["position"]) for s in samples)))
    print(f"Nominal diameter={args.nominal_diameter_mm:.4f} mm; delta_Z={DELTA_Z_MM:.1f} mm")
    print(f"Camera pose from H: height={Hcam_auto:.2f} mm, optical center=({optical_auto[0]:.2f}, {optical_auto[1]:.2f}) mm, tilt={tilt:.2f} deg")
    if new_K.shape != K.shape or not np.allclose(new_K, K):
        print("WARNING: new_K differs from K. Confirm H was generated in the new_K undistorted pixel coordinate system.")

    results = []
    for cand in make_candidates():
        detections, successes, mae, std = evaluate_candidate(cand, samples, H, Hcam, optical_xy,
                                                              args.nominal_diameter_mm)
        # Rank by successful sample count first, then MAE, then diameter spread.
        results.append({"candidate": cand, "successes": successes,
                        "mae": mae, "std": std})
    results.sort(key=lambda r: (-r["successes"], r["mae"], r["std"]))
    winner = results[0]
    best_detections, _, _, _ = evaluate_candidate(winner["candidate"], samples, H, Hcam,
                                                   optical_xy, args.nominal_diameter_mm,
                                                   keep_visuals=True)

    print("\nPipeline comparison (best parameter set per family)")
    print(f"{'Pipeline':26s} {'Success':>9s} {'MAE mm':>10s} {'STD mm':>10s} {'Parameters'}")
    family_best = {}
    for row in results:
        family = row["candidate"]["pipeline"]
        if family not in family_best:
            family_best[family] = row
    for family, row in family_best.items():
        print(f"{family:26s} {row['successes']:>4d}/15 {row['mae']:>10.3f} {row['std']:>10.3f} {row['candidate']}")
    print(f"\nWinner: {winner['candidate']['pipeline']} | success {winner['successes']}/15 | MAE {winner['mae']:.3f} mm | STD {winner['std']:.3f} mm")

    config = {
        "winning_pipeline": winner["candidate"]["pipeline"],
        "parameters": winner["candidate"],
        "evaluation": {"sample_positions": [s["position"] for s in samples],
                       "sample_images": [s["path"].name for s in samples],
                       "success_count": winner["successes"], "sample_count": len(samples),
                       "success_rate_percent": 100.0 * winner["successes"] / len(samples),
                       "nominal_diameter_mm": args.nominal_diameter_mm,
                       "diameter_mae_mm": winner["mae"], "diameter_std_mm": winner["std"]},
        "camera_model": {"calibration_file": str(args.calib), "homography_file": str(args.homography),
                         "new_K_used": new_K.tolist(), "H_matrix_undistorted_pixel_to_machine_mm": H.tolist(),
                         "camera_height_mm": Hcam, "camera_height_from_H_mm": Hcam_auto,
                         "optical_center_on_bed_mm": list(optical_xy), "delta_Z_mm": DELTA_Z_MM,
                         "estimated_camera_tilt_deg": tilt},
        "note": "Grid search result selected by success count, then nominal-diameter MAE, then diameter STD. Validate on all 125 captures before deployment.",
    }
    (args.output_dir / "best_vision_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    with (args.output_dir / "optimization_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["pipeline", "position", "image", "diameter_mm", "center_x_mm", "center_y_mm",
                         "circularity", "significant_contours", "ransac_inlier_fraction", "success"])
        for d in best_detections:
            writer.writerow([winner["candidate"]["pipeline"], d.position, d.path.name, d.diameter_mm,
                             *(d.center_mm or (None, None)), d.circularity, d.significant_contours,
                             d.inlier_fraction, d.success])
    save_debug(best_detections, args.nominal_diameter_mm, args.output_dir / "debug_comparison.png")
    print(f"\nWrote: {args.output_dir / 'best_vision_config.json'}")
    print(f"Wrote: {args.output_dir / 'optimization_results.csv'}")
    print(f"Wrote: {args.output_dir / 'debug_comparison.png'}")


if __name__ == "__main__":
    main()
