"""YOLO11-seg detection followed by dedicated annular-part pose estimation.

Optional camera calibration is loaded from a JSON file (see --help). Without
calibration, coordinates and angle are reported in image pixels.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES = ROOT / "Test_Images_Adr"
DEFAULT_WEIGHTS = ROOT / "runs" / "segment" / "yolo11n_custom" / "weights" / "best.pt"
DEFAULT_OUTPUT = ROOT / "consult_vk_goc"
CLASS_ID = 2
CONFIDENCE = 0.25
IMAGE_SIZE = 640
MASK_THRESHOLD = 0.5
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def fit_ellipse(contour):
    if contour is None or len(contour) < 5:
        return None
    (x, y), (d1, d2), angle = cv2.fitEllipse(contour)
    a, b = max(d1, d2) / 2.0, min(d1, d2) / 2.0
    if a <= 0 or b <= 0:
        return None
    return {"center": np.array([x, y], dtype=np.float64), "a": a,
            "b": b, "angle": float(angle), "contour": contour}


def contour_candidates(binary, min_area=20):
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return [], None
    return [(i, fit_ellipse(c)) for i, c in enumerate(contours)
            if cv2.contourArea(c) >= min_area and fit_ellipse(c) is not None], hierarchy[0]


def find_ring_geometry(image, yolo_mask):
    """Fit both ring boundaries from color edges, falling back to YOLO outline."""
    h, w = image.shape[:2]
    mask = (yolo_mask > 0).astype(np.uint8) * 255
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    # Saturated part material; mild closing repairs isolated antialiasing gaps.
    color = cv2.inRange(sat, 22, 255)
    color = cv2.bitwise_and(color, cv2.dilate(mask, np.ones((7, 7), np.uint8)))
    color = cv2.morphologyEx(color, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    candidates, hierarchy = contour_candidates(color, min_area=80)
    outer = None
    if candidates:
        outer = max((item for _, item in candidates), key=lambda e: e["a"] * e["b"])
    if outer is None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outer = fit_ellipse(max(contours, key=cv2.contourArea)) if contours else None
    if outer is None:
        raise ValueError("Không fit được biên ngoài từ mask YOLO")

    # Detect low-saturation central opening inside the predicted part region.
    white = cv2.inRange(hsv, np.array([0, 0, 105]), np.array([179, 105, 255]))
    comps, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    inner_options = []
    for c in comps:
        e = fit_ellipse(c)
        if e is None:
            continue
        ratio = e["b"] / e["a"]
        dist = np.linalg.norm(e["center"] - outer["center"])
        if ratio > 0.55 and e["a"] < outer["a"] * 0.88 and dist < outer["a"] * 0.22:
            inner_options.append(e)
    if not inner_options:
        # Some polygon masks omit the inner opening. Recover its white boundary
        # from the source image, constrained to a central disk of the part.
        disk = np.zeros((h, w), np.uint8)
        cv2.ellipse(disk, tuple(np.rint(outer["center"]).astype(int)),
                    (max(1, round(outer["a"] * .32)), max(1, round(outer["b"] * .32))),
                    outer["angle"], 0, 360, 255, -1)
        central_white = cv2.bitwise_and(white, disk)
        cs, _ = cv2.findContours(central_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        inner_options = [e for c in cs if (e := fit_ellipse(c)) is not None
                         and e["a"] < outer["a"] * .88]
    if not inner_options:
        raise ValueError("Không tìm được biên lỗ trong của vành khuyên")
    inner = min(inner_options, key=lambda e: np.linalg.norm(e["center"] - outer["center"]))
    center = (outer["center"] + inner["center"]) / 2.0
    # Ensure geometric center pair stays inside the image.
    center[0] = np.clip(center[0], 0, w - 1)
    center[1] = np.clip(center[1], 0, h - 1)
    return outer, inner, center, hsv


def find_hole_center(hsv, yolo_mask, outer, inner, center, inset_px=2):
    """Select a white circular component in the annulus, then refine by moments."""
    h, w = yolo_mask.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    dx, dy = xx - center[0], yy - center[1]
    rad = np.sqrt(dx * dx + dy * dy)
    # Ellipse radial distance is approximated by the mean fitted semiaxis;
    # a fitted-center pair avoids relying on a possibly hole-filled YOLO mask.
    r_outer = (outer["a"] + outer["b"]) / 2.0 - inset_px
    r_inner = (inner["a"] + inner["b"]) / 2.0 + inset_px
    if r_outer <= r_inner:
        raise ValueError("Vành khăn quá hẹp sau khi thu mask 2 px")
    # Geometric annulus includes the drilled opening even when YOLO's binary
    # mask classifies that bright hole as background.
    annulus = (rad <= r_outer) & (rad >= r_inner)
    v, s = hsv[:, :, 2].astype(np.float32), hsv[:, :, 1].astype(np.float32)
    whiteness = np.clip(v - s, 0, 255)
    vals = whiteness[annulus]
    if vals.size == 0:
        raise ValueError("Annular ROI rỗng")
    # Adaptive bright/low-saturation candidate mask in the already-restricted ring.
    threshold = max(90.0, float(np.percentile(vals, 78)))
    candidate = (annulus & (v >= 125) & (s <= 105) & (whiteness >= threshold)).astype(np.uint8) * 255
    # Preserve 1–2 px bores; a 3x3 opening would erase them at this resolution.
    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    plausible = []
    nominal_radius = max(2.0, (outer["a"] + outer["b"]) * 0.035)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 1 or area > math.pi * (outer["a"] * .18) ** 2:
            continue
        m = cv2.moments(contour)
        if m["m00"] <= 0:
            continue
        x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
        radius = math.sqrt(area / math.pi)
        radial = math.hypot(x - center[0], y - center[1])
        if r_inner + radius < radial < r_outer - radius:
            # Small bright holes are preferred; reject long scratches by aspect.
            _, (ew, eh), _ = cv2.minAreaRect(contour)
            aspect = min(ew, eh) / max(ew, eh) if max(ew, eh) else 0
            if aspect >= .45:
                fraction = (radial - r_inner) / (r_outer - r_inner)
                if not .78 <= fraction <= .98:
                    continue
                score = abs(radius - nominal_radius) / nominal_radius + .22 * abs(fraction - .91)
                plausible.append((score, x, y, contour))
    # The locating bore can appear dark under oblique lighting. Add circular
    # edge candidates from grayscale so the detector is not limited to white holes.
    gray = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.1)
    min_radius = max(2, round(outer["a"] * .018))
    max_radius = max(min_radius + 1, round(outer["a"] * .12))
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2,
                               minDist=max(5, round(outer["a"] * .18)),
                               param1=80, param2=11, minRadius=min_radius,
                               maxRadius=max_radius)
    if circles is None:
        circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=max(5, round(outer["a"] * .18)),
                                   param1=80, param2=7, minRadius=min_radius,
                                   maxRadius=max_radius)
    if circles is not None:
        for x, y, radius in circles[0]:
            radial = math.hypot(x - center[0], y - center[1])
            fraction = (radial - r_inner) / (r_outer - r_inner)
            if not .78 <= fraction <= .98:
                continue
            xi, yi, ri = int(round(x)), int(round(y)), max(2, int(round(radius)))
            if xi - ri - 2 < 0 or yi - ri - 2 < 0 or xi + ri + 2 >= w or yi + ri + 2 >= h:
                continue
            yyw, xxw = np.ogrid[-ri-2:ri+3, -ri-2:ri+3]
            patch = gray[yi-ri-2:yi+ri+3, xi-ri-2:xi+ri+3]
            disk = xxw * xxw + yyw * yyw <= ri * ri
            rim = (xxw * xxw + yyw * yyw >= (ri + 1) ** 2) & (xxw * xxw + yyw * yyw <= (ri + 2) ** 2)
            if patch.shape == disk.shape and np.any(disk) and np.any(rim):
                contrast = abs(float(patch[disk].mean()) - float(patch[rim].mean())) / 255.0
                score = abs(radius - nominal_radius) / nominal_radius + .22 * abs(fraction - .91) - 2.0 * contrast
                plausible.append((score, float(x), float(y), None))
    if not plausible:
        raise ValueError("Không tìm được lỗ 2 mm trong vùng vành khăn")
    _, x, y, selected = min(plausible, key=lambda item: item[0])
    if selected is None:
        return np.array([x, y], dtype=np.float64), candidate, annulus.astype(np.uint8) * 255, None
    # Weighted centroid over a small window after subtracting its local baseline.
    x0, y0 = int(round(x)), int(round(y))
    xa, xb = max(0, x0 - 4), min(w, x0 + 5)
    ya, yb = max(0, y0 - 4), min(h, y0 + 5)
    window = whiteness[ya:yb, xa:xb].copy()
    local_mask = annulus[ya:yb, xa:xb]
    baseline = float(np.percentile(window[local_mask], 20)) if np.any(local_mask) else float(window.min())
    weights = np.where(local_mask, np.maximum(window - baseline, 0), 0).astype(np.float64)
    total = weights.sum()
    if total <= 1e-6:
        refined = np.array([x, y], dtype=np.float64)
    else:
        wy, wx = np.indices(weights.shape)
        refined = np.array([xa + (weights * wx).sum() / total,
                            ya + (weights * wy).sum() / total])
    return refined, candidate, annulus.astype(np.uint8) * 255, selected


def load_calibration(path):
    if path is None:
        return {}
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def undistort(image, calibration):
    if "camera_matrix" not in calibration or "dist_coeffs" not in calibration:
        return image
    k = np.asarray(calibration["camera_matrix"], dtype=np.float64)
    d = np.asarray(calibration["dist_coeffs"], dtype=np.float64)
    return cv2.undistort(image, k, d, None, k)


def corrected_point(point, calibration):
    p = np.asarray(point, dtype=np.float64)
    center = calibration.get("image_center_px")
    height = calibration.get("camera_height_mm")
    thickness = float(calibration.get("part_thickness_mm", 2.0))
    if center is not None and height is not None:
        height, thickness = float(height), float(thickness)
        if height <= thickness:
            raise ValueError("camera_height_mm phải lớn hơn part_thickness_mm")
        c = np.asarray(center, dtype=np.float64)
        p = c + (p - c) * ((height - thickness) / height)
    if "homography_px_to_mm" in calibration:
        hmat = np.asarray(calibration["homography_px_to_mm"], dtype=np.float64).reshape(3, 3)
        q = hmat @ np.array([p[0], p[1], 1.0])
        if abs(q[2]) < 1e-12:
            raise ValueError("Homography cho điểm ở vô cực")
        p = q[:2] / q[2]
    return p


def process_one(image, model, calibration):
    h, w = image.shape[:2]
    prediction = model.predict(source=image, imgsz=IMAGE_SIZE, conf=CONFIDENCE,
                               retina_masks=True, verbose=False)[0]
    canvas = image.copy()
    records = []
    if prediction.masks is None or prediction.boxes is None:
        return canvas, records
    masks = prediction.masks.data.cpu().numpy()
    classes = prediction.boxes.cls.cpu().numpy().astype(int)
    confidences = prediction.boxes.conf.cpu().numpy()
    boxes = prediction.boxes.xyxy.cpu().numpy()
    for raw, class_id, confidence, box in zip(masks, classes, confidences, boxes):
        if class_id != CLASS_ID:
            continue
        mask = cv2.resize((raw > MASK_THRESHOLD).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, x2 = np.clip([x1, x2], 0, w - 1)
        y1, y2 = np.clip([y1, y2], 0, h - 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(canvas, f"vanh_khuyen {confidence:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 220, 255), 2, cv2.LINE_AA)
        try:
            corrected = undistort(image, calibration)
            # Undistort the segmentation mask with matching camera geometry.
            if corrected is not image:
                k = np.asarray(calibration["camera_matrix"], dtype=np.float64)
                d = np.asarray(calibration["dist_coeffs"], dtype=np.float64)
                mask = cv2.undistort(mask, k, d, None, k)
            outer, inner, center, hsv = find_ring_geometry(corrected, mask)
            cp = tuple(np.rint(center).astype(int))
            cv2.drawContours(canvas, [outer["contour"]], -1, (0, 220, 0), 2)
            cv2.drawContours(canvas, [inner["contour"]], -1, (255, 180, 0), 2)
            cv2.drawMarker(canvas, cp, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(canvas, "C", (cp[0] + 8, cp[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2, cv2.LINE_AA)
            hole, candidate, annulus, selected = find_hole_center(hsv, mask, outer, inner, center)
            center_mm = corrected_point(center, calibration)
            hole_mm = corrected_point(hole, calibration)
            theta = math.degrees(math.atan2(hole_mm[1] - center_mm[1], hole_mm[0] - center_mm[0]))
            # Display geometric and detected points on the original image coordinate canvas.
            cp, hp = tuple(np.rint(center).astype(int)), tuple(np.rint(hole).astype(int))
            cv2.drawMarker(canvas, cp, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.circle(canvas, hp, 5, (255, 0, 255), -1)
            cv2.arrowedLine(canvas, cp, hp, (255, 0, 255), 2, tipLength=.15)
            cv2.putText(canvas, f"theta={theta:.2f} deg", (cp[0] + 8, cp[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2, cv2.LINE_AA)
            records.append({"confidence": float(confidence), "center_x_px": float(center[0]),
                            "center_y_px": float(center[1]), "hole_x_px": float(hole[0]),
                            "hole_y_px": float(hole[1]), "center_x_mm": float(center_mm[0]),
                            "center_y_mm": float(center_mm[1]), "hole_x_mm": float(hole_mm[0]),
                            "hole_y_mm": float(hole_mm[1]), "angle_deg": theta,
                            "status": "OK", "error": ""})
            # Per-detection diagnostics: edge fits, annular ROI, hole candidates.
            debug = corrected.copy()
            if selected is not None:
                cv2.drawContours(debug, [selected], -1, (0, 0, 255), 2)
            cv2.circle(debug, hp, 4, (255, 0, 255), -1)
            yield_debug = [("fitted_edges", debug), ("annular_roi", annulus),
                           ("white_candidates", candidate)]
            records[-1]["_debug"] = yield_debug
        except (ValueError, cv2.error) as exc:
            records.append({"confidence": float(confidence), "center_x_px": "", "center_y_px": "",
                            "hole_x_px": "", "hole_y_px": "", "center_x_mm": "", "center_y_mm": "",
                            "hole_x_mm": "", "hole_y_mm": "", "angle_deg": "",
                            "status": "REVIEW", "error": str(exc)})
    return canvas, records


def main():
    parser = argparse.ArgumentParser(description="YOLO11-seg + dedicated annular-part center/hole angle processing")
    parser.add_argument("--source", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--calibration", type=Path, help="JSON: camera_matrix, dist_coeffs, image_center_px, camera_height_mm, part_thickness_mm, homography_px_to_mm")
    args = parser.parse_args()
    if not args.source.exists():
        raise FileNotFoundError(args.source)
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    paths = sorted(p for p in args.source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS) if args.source.is_dir() else [args.source]
    if not paths:
        raise FileNotFoundError(f"Không có ảnh trong {args.source}")
    calibration = load_calibration(args.calibration)
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights), task="segment")
    rows = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Bỏ qua ảnh không đọc được: {path.name}")
            continue
        canvas, detections = process_one(image, model, calibration)
        for i, record in enumerate(detections, 1):
            record["image"] = path.name
            record["detection"] = i
            debug = record.pop("_debug", None)
            if debug:
                for label, debug_image in debug:
                    cv2.imwrite(str(args.output / f"{path.stem}_{i:02d}_{label}.png"), debug_image)
            rows.append(record)
            if record["status"] == "OK":
                print(f"{path.name} #{i}: center=({record['center_x_px']:.2f}, {record['center_y_px']:.2f}) px; "
                      f"hole=({record['hole_x_px']:.2f}, {record['hole_y_px']:.2f}) px; angle={record['angle_deg']:.3f} deg")
            else:
                print(f"{path.name} #{i}: REVIEW - {record['error']}")
        cv2.imwrite(str(args.output / f"{path.stem}_result.jpg"), canvas)
    fields = ["image", "detection", "confidence", "status", "error", "center_x_px", "center_y_px",
              "hole_x_px", "hole_y_px", "center_x_mm", "center_y_mm", "hole_x_mm", "hole_y_mm", "angle_deg"]
    with (args.output / "coordinates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Đã lưu kết quả vào: {args.output.resolve()}")


if __name__ == "__main__":
    main()
