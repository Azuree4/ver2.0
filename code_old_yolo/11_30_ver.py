"""YOLO11 segmentation and provisional part-pose extraction.

All positions are reported in image pixels. The reported coordinate origin is
the bottom-left pixel center; angles are measured from that frame's +X axis.
"""
from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "runs" / "segment" / "yolo11n_custom" / "weights" / "best.pt"
DEFAULT_OUTPUT = ROOT / "consult_11_30_ver"
CLASS_NAMES = {0: "hinh_chu_nhat", 1: "mo_bia", 2: "vanh_khuyen"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def process_image(image_path, model):
    """Return detections with full-resolution binary masks and bbox crops."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    height, width = image.shape[:2]
    prediction = model.predict(source=image, verbose=False, retina_masks=False)[0]
    detections = []
    if prediction.boxes is None:
        return detections
    boxes = prediction.boxes.xyxy.cpu().numpy()
    classes = prediction.boxes.cls.cpu().numpy().astype(int)
    confs = prediction.boxes.conf.cpu().numpy()
    masks = None if prediction.masks is None else prediction.masks.data.cpu().numpy()
    for i, (box, class_id, confidence) in enumerate(zip(boxes, classes, confs)):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 <= x1 or y2 <= y1:
            continue
        if masks is None:
            full_mask = np.zeros((height, width), dtype=np.uint8)
        else:
            # Explicit nearest-neighbor resize preserves the segmentation labels.
            full_mask = cv2.resize(masks[i].astype(np.uint8), (width, height),
                                   interpolation=cv2.INTER_NEAREST)
            full_mask = (full_mask > 0).astype(np.uint8)
        detections.append({
            "class_name": prediction.names.get(int(class_id), CLASS_NAMES.get(int(class_id), str(class_id))),
            "class_id": int(class_id), "confidence": float(confidence),
            "mask": full_mask[y1:y2, x1:x2].copy(), "bbox": (int(x1), int(y1), int(x2), int(y2)),
            "roi_image": image[y1:y2, x1:x2].copy(),
        })
    return detections


def _outer_and_hole(yolo_mask, roi_image=None):
    mask = (np.asarray(yolo_mask) > 0).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        raise ValueError("Mask has no contours")
    hierarchy = hierarchy[0]
    outer_idx = max((i for i, h in enumerate(hierarchy) if h[3] < 0),
                    key=lambda i: cv2.contourArea(contours[i]))
    holes = [i for i, h in enumerate(hierarchy) if h[3] == outer_idx]
    if holes:
        hole_idx = max(holes, key=lambda i: cv2.contourArea(contours[i]))
        return contours[outer_idx], contours[hole_idx]
    # Polygon-based YOLO masks commonly fill holes. Recover nested boundaries
    # from source-image edges, constrained to the predicted object region.
    if roi_image is not None:
        gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY) if roi_image.ndim == 3 else roi_image
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 100)
        edges = cv2.bitwise_and(edges, mask)
        edge_contours, edge_hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if edge_hierarchy is not None:
            hierarchy = edge_hierarchy[0]
            possible = [(i, cv2.contourArea(c)) for i, c in enumerate(edge_contours)
                        if hierarchy[i][3] >= 0 and cv2.contourArea(c) >= 4]
            if possible:
                # Choose the largest nested edge contour, typically the physical bore.
                hole_idx = max(possible, key=lambda item: item[1])[0]
                return contours[outer_idx], edge_contours[hole_idx]
    raise ValueError("Mask and source-image edges do not contain an interior hole")


def _as_bgr(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def process_ring(roi_image, yolo_mask, px_per_mm=1.0):
    """Find the ring center and 2 mm locator hole using contour geometry."""
    outer, inner = _outer_and_hole(yolo_mask, roi_image)
    (ox, oy), outer_r = cv2.minEnclosingCircle(outer)
    (ix, iy), inner_r = cv2.minEnclosingCircle(inner)
    h, w = yolo_mask.shape[:2]
    ring_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(ring_mask, (round(ox), round(oy)), round(outer_r), 255, -1)
    cv2.circle(ring_mask, (round(ix), round(iy)), round(inner_r), 0, -1)
    erosion_size = max(1, round(min(outer_r - inner_r, outer_r) * 0.025))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosion_size + 1, 2 * erosion_size + 1))
    ring_mask = cv2.erode(ring_mask, kernel, iterations=1)
    gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY) if roi_image.ndim == 3 else roi_image
    denoised = cv2.medianBlur(gray, 5) if min(gray.shape[:2]) >= 5 else gray
    thresholded = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY_INV, 31 if min(gray.shape[:2]) >= 31 else 11, 5)
    thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    ring_features = cv2.bitwise_and(thresholded, ring_mask)
    found, _ = cv2.findContours(ring_features, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # A 2 mm hole has nominal area pi * px_per_mm^2. Keep a practical 50–200 px²
    # floor when px_per_mm is still the uncalibrated placeholder (usually 1).
    expected_area = math.pi * max(float(px_per_mm), 0.1) ** 2
    min_area = max(50.0, expected_area * 0.45)
    max_area = max(200.0, expected_area * 2.2)
    records = []
    valid = []
    for contour in found:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 0.0 if perimeter <= 0 else 4 * math.pi * area / (perimeter * perimeter)
        ok = min_area <= area <= max_area and circularity > 0.7
        records.append((contour, area, circularity, ok))
        if ok:
            valid.append((contour, area, circularity))
    # Favor candidates away from the fitted ring boundaries and with area near
    # the nominal hole size; this rejects texture marks and clipped edges.
    def score(item):
        contour, area, _ = item
        m = cv2.moments(contour)
        x = m["m10"] / m["m00"] if m["m00"] else ox
        y = m["m01"] / m["m00"] if m["m00"] else oy
        radial = math.hypot(x - ox, y - oy)
        target_radius = (outer_r + inner_r) / 2
        return abs(area - min(max(expected_area, min_area), max_area)) + 0.2 * abs(radial - target_radius)
    best = min(valid, key=score) if valid else None
    contours_img = _as_bgr(roi_image)
    for contour, _, _, ok in records:
        cv2.drawContours(contours_img, [contour], -1, (0, 255, 0) if ok else (0, 0, 255), 2)
    hole_center = None
    theta = None
    if best is not None:
        m = cv2.moments(best[0])
        if m["m00"]:
            hole_center = (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))
            theta = math.atan2(hole_center[1] - oy, hole_center[0] - ox)
    final_result = _as_bgr(roi_image)
    cv2.circle(final_result, (round(ox), round(oy)), 5, (0, 0, 255), -1)
    if hole_center is not None:
        cv2.circle(final_result, tuple(map(round, hole_center)), 5, (0, 255, 0), -1)
        cv2.arrowedLine(final_result, (round(ox), round(oy)), tuple(map(round, hole_center)),
                        (255, 0, 255), 2, tipLength=0.2)
    debug_images = {"yolo_mask": (np.asarray(yolo_mask) > 0).astype(np.uint8) * 255,
                    "ring_mask": ring_mask, "thresholded_img": ring_features,
                    "contours_img": contours_img, "final_result": final_result}
    debug_img = cv2.hconcat([_as_bgr(debug_images["yolo_mask"]), _as_bgr(ring_mask),
                             _as_bgr(ring_features), contours_img, final_result])
    return {"center": (float(ox), float(oy)), "theta": theta,
            "center_out": (float(ox), float(oy)), "center_in": (float(ix), float(iy)),
            "hole_center": hole_center, "ring_mask": ring_mask,
            "debug_images": debug_images, "debug_img": debug_img}


def process_tab(roi_image, yolo_mask):
    """Find tab's inner-hole center and estimate the tab's directed major axis."""
    _, inner = _outer_and_hole(yolo_mask, roi_image)
    (cx, cy), _ = cv2.minEnclosingCircle(inner)
    points = np.column_stack(np.where(np.asarray(yolo_mask) > 0))[:, ::-1].astype(np.float32)
    if len(points) < 2:
        raise ValueError("Mask has too few pixels for PCA")
    mean, eigenvectors, eigenvalues = cv2.PCACompute2(points, mean=None)
    axis = eigenvectors[int(np.argmax(eigenvalues[:, 0]))].astype(float)
    # Direct the otherwise ambiguous PCA axis from the machining center toward
    # the segmented part's centroid (the protruding tab biases this centroid).
    centroid = points.mean(axis=0)
    if float(np.dot(axis, centroid - np.array([cx, cy]))) < 0:
        axis = -axis
    theta = math.atan2(float(axis[1]), float(axis[0]))
    thresholded = cv2.adaptiveThreshold(
        cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY) if roi_image.ndim == 3 else roi_image,
        255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 4)
    ring_mask = (np.asarray(yolo_mask) > 0).astype(np.uint8) * 255
    masked_threshold = cv2.bitwise_and(thresholded, ring_mask)
    contours, _ = cv2.findContours(masked_threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_img = _as_bgr(roi_image)
    cv2.drawContours(contours_img, contours, -1, (0, 0, 255), 1)
    final_result = _as_bgr(roi_image)
    cv2.circle(final_result, (round(cx), round(cy)), 5, (0, 0, 255), -1)
    end = (round(cx + 50 * axis[0]), round(cy + 50 * axis[1]))
    cv2.arrowedLine(final_result, (round(cx), round(cy)), end, (255, 0, 255), 2, tipLength=0.2)
    debug_images = {"yolo_mask": ring_mask, "ring_mask": ring_mask,
                    "thresholded_img": masked_threshold, "contours_img": contours_img,
                    "final_result": final_result}
    debug_img = cv2.hconcat([_as_bgr(debug_images["yolo_mask"]), _as_bgr(ring_mask),
                             _as_bgr(masked_threshold), contours_img, final_result])
    return {"center": (float(cx), float(cy)), "theta": theta,
            "axis": (float(axis[0]), float(axis[1])),
            "debug_images": debug_images, "debug_img": debug_img}


def process_rectangle(roi_image, yolo_mask):
    mask = (np.asarray(yolo_mask) > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Mask has no outer contour")
    (cx, cy), (width, height), angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    # OpenCV angle describes the local width edge. Construct the perpendicular
    # convention axis in the rectangle's local frame, then rotate by angle.
    local_theta = -90.0 if width > height else 0.0
    theta = math.radians(local_theta + float(angle))
    debug_img = _as_bgr(roi_image)
    box = cv2.boxPoints(((cx, cy), (width, height), angle)).astype(int)
    cv2.drawContours(debug_img, [box], 0, (0, 255, 0), 2)
    cv2.drawMarker(debug_img, (round(cx), round(cy)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    end = (round(cx + 50 * math.cos(theta)), round(cy + 50 * math.sin(theta)))
    cv2.arrowedLine(debug_img, (round(cx), round(cy)), end, (255, 0, 255), 2, tipLength=0.2)
    return {"center": (float(cx), float(cy)), "theta": theta,
            "angle_cv": float(angle), "size": (float(width), float(height)),
            "debug_img": debug_img}


def save_debug_images(step_name, img_list, output_dir=DEFAULT_OUTPUT):
    """Tile intermediate images and save one timestamped visualization."""
    if isinstance(img_list, dict):
        images = list(img_list.items())
    else:
        images = [(f"step_{i + 1}", image) for i, image in enumerate(img_list)]
    tiles = []
    for label, image in images:
        tile = _as_bgr(np.asarray(image))
        cv2.putText(tile, str(label), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return None
    target_height = max(img.shape[0] for img in tiles)
    normalized = [cv2.resize(img, (max(1, round(img.shape[1] * target_height / img.shape[0])),
                                   target_height), interpolation=cv2.INTER_NEAREST)
                  for img in tiles]
    montage = cv2.hconcat(normalized)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_dir / f"{step_name}_{timestamp}_debug.jpg"
    cv2.imwrite(str(path), montage)
    return path


def image_to_bottom_left(point, image_height):
    return float(point[0]), float(image_height - 1 - point[1])


def image_angle_to_bottom_left(theta):
    return None if theta is None else math.atan2(-math.sin(theta), math.cos(theta))


def _draw_detection(canvas, detection, pose):
    x1, y1, x2, y2 = detection["bbox"]
    color = {"vanh_khuyen": (0, 220, 255), "mo_bia": (0, 255, 0),
             "hinh_chu_nhat": (255, 160, 0)}.get(detection["class_name"], (255, 255, 255))
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    mask = detection["mask"] > 0
    overlay = canvas[y1:y2, x1:x2]
    tint = np.zeros_like(overlay)
    tint[:] = color
    overlay[mask] = cv2.addWeighted(overlay, 0.65, tint, 0.35, 0)[mask]
    cx, cy = pose["center"]
    cxg, cyg = cx + x1, cy + y1
    cv2.drawMarker(canvas, (round(cxg), round(cyg)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    theta = pose.get("theta")
    if theta is not None:
        length = max(30, min(100, round(math.sqrt((x2-x1)**2 + (y2-y1)**2) * 0.35)))
        end = (round(cxg + length * math.cos(theta)), round(cyg + length * math.sin(theta)))
        cv2.arrowedLine(canvas, (round(cxg), round(cyg)), end, (255, 0, 255), 2, tipLength=0.2)
    cv2.putText(canvas, detection["class_name"], (x1, max(20, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def main(image_path, model=None, px_per_mm=1.0, output_dir=DEFAULT_OUTPUT, show=True):
    """Run one image or all images in a folder; save overlays and a CSV report."""
    source = Path(image_path)
    if not source.exists():
        raise FileNotFoundError(source)
    if model is None:
        if not DEFAULT_WEIGHTS.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {DEFAULT_WEIGHTS}")
        model = YOLO(str(DEFAULT_WEIGHTS), task="segment")
    paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS) if source.is_dir() else [source]
    if not paths:
        raise FileNotFoundError(f"No supported images in {source}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skip unreadable image: {path}")
            continue
        h, w = image.shape[:2]
        canvas = image.copy()
        detections = process_image(path, model)
        print(f"\n{path.name}: {len(detections)} detection(s)")
        for index, det in enumerate(detections):
            name = det["class_name"]
            try:
                if name == "vanh_khuyen":
                    pose = process_ring(det["roi_image"], det["mask"], px_per_mm)
                elif name == "mo_bia":
                    pose = process_tab(det["roi_image"], det["mask"])
                elif name == "hinh_chu_nhat":
                    pose = process_rectangle(det["roi_image"], det["mask"])
                else:
                    print(f"  Unknown class {name}; skipped pose")
                    continue
                center_local = pose["center"]
                center_image = (center_local[0] + det["bbox"][0], center_local[1] + det["bbox"][1])
                x_px, y_px = image_to_bottom_left(center_image, h)
                theta_math = image_angle_to_bottom_left(pose.get("theta"))
                angle_deg = None if theta_math is None else math.degrees(theta_math)
                _draw_detection(canvas, det, pose)
                debug_images = pose.get("debug_images", {"final_result": pose["debug_img"]})
                save_debug_images(f"{path.stem}_{name}_{index + 1}", debug_images, output_dir)
                row = {"image": path.name, "class_name": name, "confidence": det["confidence"],
                       "x_px": x_px, "y_px": y_px, "angle_deg": angle_deg,
                       "bbox_x1": det["bbox"][0], "bbox_y1": det["bbox"][1],
                       "bbox_x2": det["bbox"][2], "bbox_y2": det["bbox"][3]}
                rows.append(row)
                angle_text = "n/a" if angle_deg is None else f"{angle_deg:.2f}°"
                print(f"  {name}: X={x_px:.2f} px, Y={y_px:.2f} px, angle={angle_text}")
                if name == "vanh_khuyen" and pose["hole_center"] is None:
                    print("    No contour passed the 2 mm area and circularity filters; angle unavailable")
            except (ValueError, cv2.error) as exc:
                print(f"  {name}: pose extraction failed: {exc}")
        out_path = output_dir / f"{path.stem}_result.jpg"
        cv2.imwrite(str(out_path), canvas)
        if show:
            cv2.imshow("YOLO11-seg pose", canvas)
            key = cv2.waitKey(0) & 0xFF
            if key in (27, ord("q")):
                show = False
            cv2.destroyAllWindows()
    report_path = output_dir / "coordinates.csv"
    fields = ["image", "class_name", "confidence", "x_px", "y_px", "angle_deg",
              "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nAnnotated images and coordinate report saved to: {output_dir.resolve()}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO11-seg pose extraction for test images")
    parser.add_argument("image_path", nargs="?", type=Path, default=ROOT / "Test_Images_Adr")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--px-per-mm", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    yolo = YOLO(str(args.weights), task="segment")
    main(args.image_path, yolo, px_per_mm=args.px_per_mm,
         output_dir=args.output, show=not args.no_display)
