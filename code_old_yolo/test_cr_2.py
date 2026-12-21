"""Refine YOLO masks with local Otsu and estimate object coordinate frames.

Outputs overlays and coordinate_frames.csv to Consult_cr_2/.
"""

import csv
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "Test_Images_Adr"
WEIGHTS = ROOT / "runs" / "segment" / "yolo11n_custom" / "weights" / "best.pt"
OUTPUT_DIR = ROOT / "Consult_cr_2"
CONFIDENCE, IMAGE_SIZE, MASK_THRESHOLD = 0.25, 640, 0.5
AXIS_LENGTH = 70
CLASS_NAMES = {0: "hinh_chu_nhat", 1: "mo_bia", 2: "vanh_khuyen"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COLORS = {"hinh_chu_nhat": (255, 80, 30), "mo_bia": (0, 200, 255), "vanh_khuyen": (80, 220, 80)}


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    return None if length < 1e-8 else vector / length


def image_to_math(point, height):
    return np.array([float(point[0]), float(height - 1 - point[1])])


def math_to_image(point, height):
    return int(round(point[0])), int(round(height - 1 - point[1]))


def angle_degrees(vector):
    return math.degrees(math.atan2(float(vector[1]), float(vector[0])))


def deterministic_direction(vector):
    vector = unit(vector)
    if vector is not None and (vector[0] < -1e-8 or (abs(vector[0]) <= 1e-8 and vector[1] < 0)):
        vector = -vector
    return vector


def prepare_mask(raw_mask, image):
    """Smooth and expand YOLO ROI, then resegment its pixels at source resolution."""
    h, w = image.shape[:2]
    mask = (raw_mask > MASK_THRESHOLD).astype(np.uint8) * 255
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    mask = (mask > 127).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return mask
    # 12 source pixels by default; scale modestly for large images.
    radius = int(np.clip(round(min(h, w) * 0.012), 10, 20))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    roi = cv2.dilate(mask, kernel)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    values = gray[roi > 0]
    if values.size < 32 or int(values.max()) - int(values.min()) < 8:
        return roi
    threshold, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Use the polarity that best agrees with the YOLO interior; this tolerates dark
    # stock and reflective areas while preserving holes revealed by local contrast.
    candidates = []
    for polarity in (gray < threshold, gray > threshold):
        candidate = (polarity & (roi > 0)).astype(np.uint8) * 255
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
        if count > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            candidate = (labels == largest).astype(np.uint8) * 255
        intersection = np.count_nonzero((candidate > 0) & (mask > 0))
        union = np.count_nonzero((candidate > 0) | (mask > 0))
        # Prefer substantial overlap, mildly penalize tiny/huge threshold fragments.
        score = intersection / max(1, union)
        candidates.append((score, candidate))
    refined = max(candidates, key=lambda item: item[0])[1]
    if np.count_nonzero(refined) < 0.35 * np.count_nonzero(mask):
        return roi
    return refined


def contours_of(mask):
    contours, hierarchy = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    return contours, None if hierarchy is None else hierarchy[0]


def ellipse_info(contour):
    if len(contour) < 5:
        return None
    (cx, cy), (da, db), angle = cv2.fitEllipse(contour)
    a, b = max(da, db) / 2, min(da, db) / 2
    if min(a, b) <= 0:
        return None
    return {"center": np.array([cx, cy], dtype=np.float64), "a": a, "b": b,
            "angle": angle, "area": abs(float(cv2.contourArea(contour))), "contour": contour}


def children_of(hierarchy, parent):
    return [i for i, item in enumerate(hierarchy) if int(item[3]) == parent]


def centroid(mask):
    m = cv2.moments(mask, binaryImage=True)
    return None if m["m00"] == 0 else np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def image_circle_candidates(image, mask):
    """Fit circles in the original image, limited to a YOLO-derived object ROI."""
    contours, _ = contours_of(mask)
    if not contours:
        return []
    outer_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(outer_contour)
    pad = max(8, int(min(w, h) * .04))
    x0, y0, x1, y1 = max(0, x-pad), max(0, y-pad), min(image.shape[1], x+w+pad), min(image.shape[0], y+h+pad)
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    scale = min(w, h)
    circles = cv2.HoughCircles(cv2.GaussianBlur(gray, (5, 5), 1.1), cv2.HOUGH_GRADIENT,
                               dp=1.2, minDist=max(8, int(scale*.15)), param1=90, param2=24,
                               minRadius=max(8, int(scale*.18)), maxRadius=max(9, int(scale*.48)))
    if circles is None:
        return []
    object_center = centroid(mask)
    found = []
    for cx, cy, radius in circles[0]:
        center = np.array([cx+x0, cy+y0], dtype=np.float64)
        if cv2.pointPolygonTest(outer_contour, tuple(center.astype(float)), False) >= -pad:
            info = {"center": center, "a": float(radius), "b": float(radius),
                    "angle": 0.0, "area": math.pi*radius*radius, "contour": None,
                    "offset": float(np.linalg.norm(center-object_center))}
            found.append(info)
    return found


def mask_outer_ellipse(mask):
    contours, _ = contours_of(mask)
    if not contours:
        return None
    return ellipse_info(max(contours, key=cv2.contourArea))


def find_rectangle_frame(mask):
    contours, _ = contours_of(mask)
    center = centroid(mask)
    if not contours or center is None:
        return None, "empty refined rectangle mask"
    outer = max(contours, key=cv2.contourArea)
    # Polygon approximation first; minAreaRect supplies a stable axis despite segmentation noise.
    perimeter = cv2.arcLength(outer, True)
    approx = cv2.approxPolyDP(outer, 0.012 * perimeter, True)
    points = approx if len(approx) == 4 else outer
    box = cv2.boxPoints(cv2.minAreaRect(points))
    edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
    edge = max(edges, key=lambda e: float(np.dot(e, e)))
    x_axis = deterministic_direction([edge[0], -edge[1]])
    if x_axis is None:
        return None, "could not estimate rectangle orientation"
    return {"center": center, "x_axis": x_axis, "y_axis": np.array([-x_axis[1], x_axis[0]]),
            "method": "local Otsu centroid + polygon/min-area rectangle"}, None


def find_ring_frame(mask, original):
    # Keep the YOLO outline intact; inspect grayscale only inside its ROI.
    outer = mask_outer_ellipse(mask)
    if outer is None:
        return None, "outer contour too small"
    inner_list = [c for c in image_circle_candidates(original, mask)
                  if c["a"] < outer["a"]*.92 and c["a"] > outer["a"]*.48
                  and c["offset"] < outer["a"]*.12]
    if not inner_list:
        return None, "could not locate round inner opening"
    inner = max(inner_list, key=lambda x: x["area"])
    hole = find_locator_hole(original, outer, inner)
    if hole is None:
        return None, "inner circle found, but locator hole was not found"
    y_axis = unit([hole["center"][0] - inner["center"][0], -(hole["center"][1] - inner["center"][1])])
    if y_axis is None:
        return None, "locator hole overlaps center"
    return {"center": inner["center"], "x_axis": np.array([y_axis[1], -y_axis[0]]),
            "y_axis": y_axis, "outer": outer, "inner": inner, "small_hole": hole,
            "method": "local Otsu ellipse fits + annular locator-hole intensity blob"}, None


def find_locator_hole(image, outer, inner):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    center = outer["center"]
    # Elliptical normalized radius handles perspective and non-circular rims.
    theta = math.radians(outer["angle"])
    dx, dy = xx - center[0], yy - center[1]
    u = dx * math.cos(theta) + dy * math.sin(theta)
    v = -dx * math.sin(theta) + dy * math.cos(theta)
    rout = np.sqrt((u / outer["a"]) ** 2 + (v / outer["b"]) ** 2)
    inner_theta = math.radians(inner["angle"])
    ix, iy = xx - inner["center"][0], yy - inner["center"][1]
    iu = ix * math.cos(inner_theta) + iy * math.sin(inner_theta)
    iv = -ix * math.sin(inner_theta) + iy * math.cos(inner_theta)
    rin = np.sqrt((iu / inner["a"]) ** 2 + (iv / inner["b"]) ** 2)
    annulus = (rout >= .82) & (rout <= .95) & (rin >= 1.05)
    vals = gray[annulus]
    if vals.size < 20:
        return None
    # Top intensity quantile is robust when Otsu is dominated by the metal/background split.
    threshold = max(float(np.percentile(vals, 94)), float(np.mean(vals) + .8 * np.std(vals)))
    bright = ((gray >= threshold) & annulus).astype(np.uint8) * 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blobs, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    minr, maxr = max(1.5, outer["a"] * .015), outer["a"] * .10
    candidates = []
    for contour in blobs:
        area = cv2.contourArea(contour)
        if area < 4:
            continue
        info = ellipse_info(contour)
        if not info or info["b"] / info["a"] < .5:
            continue
        radius = math.sqrt(area / math.pi)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * math.pi * area / max(1, perimeter * perimeter)
        if minr <= radius <= maxr and circularity >= .5:
            info["score"] = circularity * area
            candidates.append(info)
    return max(candidates, key=lambda item: item["score"]) if candidates else None


def find_cover_frame(mask, original):
    # The large opening is detected from source pixels; the handle hole is ignored.
    outer = mask_outer_ellipse(mask)
    if outer is None:
        return None, "outer YOLO contour too small"
    object_center = centroid(mask)
    choices = [c for c in image_circle_candidates(original, mask)
               if c["a"] < outer["a"]*.92 and c["a"] > outer["a"]*.48
               and c["offset"] > outer["a"]*.08]
    if not choices:
        return None, "could not locate round inner opening (area/aspect filters)"
    inner = max(choices, key=lambda item: item["area"])
    direction = unit([object_center[0] - inner["center"][0], -(object_center[1] - inner["center"][1])])
    if direction is None:
        return None, "cover centroid coincides with inner opening"
    return {"center": inner["center"], "x_axis": np.array([direction[1], -direction[0]]),
            "y_axis": direction, "inner": inner, "method": "local Otsu inner-opening ellipse; axis toward handle mass"}, None


def draw_arrow(image, origin, direction, length, color, label):
    h = image.shape[0]
    start, end = math_to_image(origin, h), math_to_image(origin + direction * length, h)
    cv2.arrowedLine(image, start, end, color, 2, cv2.LINE_AA, tipLength=.18)
    cv2.putText(image, label, (end[0] + 3, end[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)


def draw_global_axes(image):
    h, w = image.shape[:2]
    draw_arrow(image, np.array([0., 0.]), np.array([1., 0.]), min(150, w * .2), (255, 255, 255), "X")
    draw_arrow(image, np.array([0., 0.]), np.array([0., 1.]), min(150, h * .2), (255, 255, 255), "Y")
    cv2.circle(image, (0, h - 1), 5, (255, 255, 255), -1)
    cv2.putText(image, "O (0,0)", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_frame(image, frame, label, color):
    h = image.shape[0]
    center_math = image_to_math(frame["center"], h)
    center_img = math_to_image(center_math, h)
    cv2.circle(image, center_img, 5, color, -1, cv2.LINE_AA)
    draw_arrow(image, center_math, frame["x_axis"], AXIS_LENGTH, color, f"x{label}")
    draw_arrow(image, center_math, frame["y_axis"], AXIS_LENGTH, color, f"y{label}")
    cv2.putText(image, f"O{label}", (center_img[0] + 6, center_img[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
    origin = image_to_math(frame["center"], h)
    info_text = f"({origin[0]:.1f}, {origin[1]:.1f}) px  theta={angle_degrees(frame['x_axis']):.1f} deg"
    position = (center_img[0] + 8, center_img[1] + 18)
    cv2.putText(image, info_text, position, cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(image, info_text, position, cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
    for key in ("outer", "inner", "small_hole"):
        info = frame.get(key)
        if info and info.get("contour") is not None:
            cv2.drawContours(image, [info["contour"]], -1, color, 2, cv2.LINE_AA)
            if key == "small_hole":
                cv2.circle(image, tuple(np.rint(info["center"]).astype(int)), 4, (0, 0, 255), -1)


def main():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Trained weights not found: {WEIGHTS}")
    images = sorted(p for p in IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"No images found in: {IMAGE_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS), task="segment")
    rows = []
    for path in images:
        original = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if original is None:
            print(f"Skip unreadable image: {path.name}")
            continue
        h, w = original.shape[:2]
        canvas = original.copy()
        draw_global_axes(canvas)
        result = model.predict(source=original, imgsz=IMAGE_SIZE, conf=CONFIDENCE, retina_masks=True, verbose=False)[0]
        if result.masks is None or result.boxes is None:
            cv2.imwrite(str(OUTPUT_DIR / path.name), canvas)
            continue
        masks = result.masks.data.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        print(f"\n{path.name}")
        for index, (raw, cls, confidence) in enumerate(zip(masks, classes, confidences), 1):
            name = CLASS_NAMES.get(int(cls), result.names.get(int(cls), str(cls)))
            mask = (raw > MASK_THRESHOLD).astype(np.uint8) * 255
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            contours, _ = contours_of(mask)
            if contours:
                cv2.drawContours(canvas, contours, -1, COLORS.get(name, (255, 255, 255)), 1, cv2.LINE_AA)
            if name == "hinh_chu_nhat":
                frame, error = find_rectangle_frame(mask)
                label = "1"
            elif name == "vanh_khuyen":
                frame, error = find_ring_frame(mask, original)
                label = "2"
            elif name == "mo_bia":
                frame, error = find_cover_frame(mask, original)
                label = "3"
            else:
                frame, error, label = None, f"unsupported class id {cls}", "?"
            if frame is None:
                print(f"  {name} #{index} ({confidence:.3f}): REVIEW - {error}")
                rows.append([path.name, name, f"{confidence:.5f}", "REVIEW", error, "", "", "", ""])
                continue
            color = COLORS.get(name, (255, 255, 255))
            draw_frame(canvas, frame, label, color)
            center = image_to_math(frame["center"], h)
            xa, ya = angle_degrees(frame["x_axis"]), angle_degrees(frame["y_axis"])
            print(f"  {name} #{index} ({confidence:.3f}): O=({center[0]:.1f}, {center[1]:.1f}) px, theta_x={xa:.2f} deg")
            rows.append([path.name, name, f"{confidence:.5f}", "OK", frame["method"], f"{center[0]:.2f}", f"{center[1]:.2f}", f"{xa:.4f}", f"{ya:.4f}"])
        cv2.imwrite(str(OUTPUT_DIR / path.name), canvas)
    with (OUTPUT_DIR / "coordinate_frames.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "class", "confidence", "status", "method", "origin_x_px", "origin_y_px", "x_axis_angle_deg", "y_axis_angle_deg"])
        writer.writerows(rows)
    print(f"\nSaved overlays and coordinate_frames.csv in: {OUTPUT_DIR}")
    print("Angles are in image Oxy: +X right, +Y up; positive angle is counterclockwise.")


if __name__ == "__main__":
    main()
