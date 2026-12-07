"""Extract object coordinate frames from YOLO11-seg masks.

Input images: Test_Images_Adr/
Weights: runs/segment/yolo11n_custom/weights/best.pt
Output overlays and CSV: Consult_cr_1/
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
OUTPUT_DIR = ROOT / "Consult_cr_1"
CONFIDENCE = 0.25
IMAGE_SIZE = 640
MASK_THRESHOLD = 0.5
AXIS_LENGTH = 70

CLASS_NAMES = {
    0: "hinh_chu_nhat",
    1: "mo_bia",
    2: "vanh_khuyen",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COLORS = {
    "hinh_chu_nhat": (255, 80, 30),
    "mo_bia": (0, 200, 255),
    "vanh_khuyen": (80, 220, 80),
}


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length < 1e-8:
        return None
    return vector / length


def image_to_math(point, height):
    """Image pixels (y down) to image Oxy coordinates (y up), origin bottom-left."""
    return np.array([float(point[0]), float(height - 1 - point[1])], dtype=np.float64)


def math_to_image(point, height):
    return int(round(point[0])), int(round(height - 1 - point[1]))


def angle_degrees(vector):
    return math.degrees(math.atan2(float(vector[1]), float(vector[0])))


def deterministic_direction(vector):
    """Resolve the 180-degree ambiguity of an unoriented fitted axis."""
    vector = unit(vector)
    if vector is None:
        return None
    if vector[0] < -1e-8 or (abs(vector[0]) <= 1e-8 and vector[1] < 0):
        vector = -vector
    return vector


def mask_contours(mask):
    contours, hierarchy = cv2.findContours(
        mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )
    if hierarchy is None or not contours:
        return [], None
    return contours, hierarchy[0]


def ellipse_info(contour):
    """Return center, semi-axes, and ellipse angle for a contour."""
    if len(contour) < 5:
        return None
    (cx, cy), (diameter_a, diameter_b), angle = cv2.fitEllipse(contour)
    a, b = diameter_a / 2.0, diameter_b / 2.0
    if min(a, b) <= 0:
        return None
    return {
        "center": np.array([cx, cy], dtype=np.float64),
        "a": max(a, b),
        "b": min(a, b),
        "angle": float(angle),
        "area": abs(float(cv2.contourArea(contour))),
        "contour": contour,
    }


def child_contours(contours, hierarchy, parent_index):
    children = []
    for index, item in enumerate(hierarchy):
        if int(item[3]) == parent_index:
            children.append((index, contours[index]))
    return children


def mask_centroid(mask):
    moments = cv2.moments(mask, binaryImage=True)
    if abs(moments["m00"]) < 1e-8:
        return None
    return np.array([moments["m10"] / moments["m00"],
                     moments["m01"] / moments["m00"]], dtype=np.float64)


def find_rectangle_frame(mask):
    """Use mask moments for the origin and the long min-area-rectangle edge for x."""
    center = mask_centroid(mask)
    contours, _ = mask_contours(mask)
    if center is None or not contours:
        return None, "empty rectangle mask"
    outer = max(contours, key=cv2.contourArea)
    box = cv2.boxPoints(cv2.minAreaRect(outer))
    edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
    edge = max(edges, key=lambda value: float(np.dot(value, value)))
    # Convert image direction (x right, y down) into mathematical image Oxy.
    x_axis = deterministic_direction([edge[0], -edge[1]])
    if x_axis is None:
        return None, "could not estimate rectangle orientation"
    y_axis = np.array([-x_axis[1], x_axis[0]])
    return {"center": center, "x_axis": x_axis, "y_axis": y_axis,
            "method": "mask centroid + minimum-area rectangle"}, None


def find_ring_frame(mask, original_image):
    """Require an outer contour and a nearly concentric inner circular contour."""
    contours, hierarchy = mask_contours(mask)
    if hierarchy is None:
        return None, "mask has no contours"
    outer_index = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
    outer = ellipse_info(contours[outer_index])
    if outer is None:
        return None, "outer contour is too small to fit"

    children = child_contours(contours, hierarchy, outer_index)
    inner_candidates = []
    for index, contour in children:
        info = ellipse_info(contour)
        if info is None:
            continue
        radius_ratio = info["b"] / info["a"]
        center_offset = float(np.linalg.norm(info["center"] - outer["center"]))
        # The central opening should be substantial, round, and nearly concentric.
        if (info["area"] > outer["area"] * 0.08
                and radius_ratio >= 0.58
                and center_offset <= outer["b"] * 0.20
                and info["b"] < outer["b"] * 0.96):
            inner_candidates.append((index, info))
    if not inner_candidates:
        return None, "could not verify two concentric ring boundaries"
    inner_index, inner = max(inner_candidates, key=lambda pair: pair[1]["area"])

    # A small hole is normally a separate child contour of the ring mask.
    hole_candidates = []
    for index, contour in children:
        if index == inner_index:
            continue
        info = ellipse_info(contour)
        if info is None:
            continue
        circularity = info["b"] / info["a"]
        distance = float(np.linalg.norm(info["center"] - outer["center"]))
        if (circularity >= 0.55
                and info["b"] >= max(1.5, outer["b"] * 0.008)
                and info["a"] <= outer["a"] * 0.18
                and inner["b"] * 0.62 <= distance <= outer["a"] * 1.15):
            hole_candidates.append(info)

    # If the mask omitted the drilled hole, look for a small circle in the
    # original grayscale image, restricted to the predicted annular region.
    if not hole_candidates:
        hole_candidates = find_small_hole_with_hough(original_image, outer, inner)
    if not hole_candidates:
        return None, "two ring circles found, but the 2 mm locating hole was not found"

    hole = min(hole_candidates, key=lambda info: info["area"])
    center = inner["center"]
    y_axis = unit([hole["center"][0] - center[0],
                   -(hole["center"][1] - center[1])])
    if y_axis is None:
        return None, "locating hole overlaps the ring center"
    # Right-handed local frame: x cross y points out of the image plane.
    x_axis = np.array([y_axis[1], -y_axis[0]])
    return {
        "center": center,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "outer": outer,
        "inner": inner,
        "small_hole": hole,
        "method": "ellipse fits to both ring boundaries; y points to 2 mm hole",
    }, None


def find_small_hole_with_hough(image, outer, inner):
    """Fallback for a 2 mm hole omitted by segmentation, constrained to the rim."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    outer_radius = (outer["a"] + outer["b"]) / 2.0
    inner_radius = (inner["a"] + inner["b"]) / 2.0
    min_radius = max(2, int(round(outer_radius * 0.012)))
    max_radius = max(min_radius + 1, int(round(outer_radius * 0.11)))
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(4, min_radius * 2), param1=100, param2=13,
        minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is None:
        return []

    candidates = []
    for x, y, radius in circles[0]:
        center = np.array([x, y], dtype=np.float64)
        distance = float(np.linalg.norm(center - outer["center"]))
        if inner_radius * 0.70 <= distance <= outer_radius * 1.15:
            candidates.append({
                "center": center,
                "a": float(radius),
                "b": float(radius),
                "area": math.pi * float(radius) ** 2,
                "contour": None,
            })
    return candidates


def find_cover_frame(mask):
    """Find the large circular opening as origin; y points toward the handle mass."""
    contours, hierarchy = mask_contours(mask)
    if hierarchy is None:
        return None, "mask has no contours"
    outer_index = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
    outer = contours[outer_index]
    center_candidates = []
    for _, contour in child_contours(contours, hierarchy, outer_index):
        info = ellipse_info(contour)
        if info is None:
            continue
        aspect = info["b"] / info["a"]
        # The central opening is a large, approximately circular hole.
        if aspect >= 0.58 and info["area"] >= cv2.contourArea(outer) * 0.025:
            center_candidates.append(info)
    if not center_candidates:
        return None, "could not locate the inner circular opening"

    inner = max(center_candidates, key=lambda info: info["area"])
    object_center = mask_centroid(mask)
    if object_center is None:
        return None, "could not calculate the cover mask centroid"
    y_axis = unit([object_center[0] - inner["center"][0],
                   -(object_center[1] - inner["center"][1])])
    if y_axis is None:
        return None, "cover centroid coincides with inner-circle center"
    x_axis = np.array([y_axis[1], -y_axis[0]])
    return {
        "center": inner["center"],
        "x_axis": x_axis,
        "y_axis": y_axis,
        "outer_contour": outer,
        "inner": inner,
        "object_centroid": object_center,
        "method": "inner-opening ellipse center; y points toward full-mask centroid",
    }, None


def draw_arrow(image, origin, direction, length, color, label):
    height = image.shape[0]
    start = math_to_image(origin, height)
    end = math_to_image(origin + direction * length, height)
    cv2.arrowedLine(image, start, end, color, 2, cv2.LINE_AA, tipLength=0.18)
    cv2.putText(image, label, (end[0] + 3, end[1] - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def draw_global_axes(image):
    height, width = image.shape[:2]
    origin = np.array([0.0, 0.0])
    draw_arrow(image, origin, np.array([1.0, 0.0]), min(150, width * 0.20),
               (255, 255, 255), "X")
    draw_arrow(image, origin, np.array([0.0, 1.0]), min(150, height * 0.20),
               (255, 255, 255), "Y")
    cv2.circle(image, (0, height - 1), 5, (255, 255, 255), -1)
    cv2.putText(image, "O (0,0)", (12, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_mask_outline(image, mask, color):
    contours, _ = mask_contours(mask)
    if contours:
        cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)


def draw_frame(image, frame, label, color):
    height = image.shape[0]
    center_math = image_to_math(frame["center"], height)
    center_img = math_to_image(center_math, height)
    cv2.circle(image, center_img, 5, color, -1, cv2.LINE_AA)
    draw_arrow(image, center_math, frame["x_axis"], AXIS_LENGTH, color, f"x{label}")
    draw_arrow(image, center_math, frame["y_axis"], AXIS_LENGTH, color, f"y{label}")
    cv2.putText(image, f"O{label}", (center_img[0] + 6, center_img[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def frame_row(image_name, class_name, confidence, frame, height, status, reason=""):
    if frame is None:
        return [image_name, class_name, f"{confidence:.5f}", status, reason,
                "", "", "", ""]
    center = image_to_math(frame["center"], height)
    return [image_name, class_name, f"{confidence:.5f}", status, frame["method"],
            f"{center[0]:.2f}", f"{center[1]:.2f}",
            f"{angle_degrees(frame['x_axis']):.4f}",
            f"{angle_degrees(frame['y_axis']):.4f}"]


def main():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Trained weights not found: {WEIGHTS}")
    image_paths = sorted(path for path in IMAGE_DIR.iterdir()
                         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {IMAGE_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS), task="segment")
    rows = []

    for image_path in image_paths:
        original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if original is None:
            print(f"Skip unreadable image: {image_path.name}")
            continue
        canvas = original.copy()
        height, width = original.shape[:2]
        result = model.predict(source=original, imgsz=IMAGE_SIZE, conf=CONFIDENCE,
                               retina_masks=True, verbose=False)[0]
        draw_global_axes(canvas)

        if result.masks is None or result.boxes is None:
            print(f"{image_path.name}: no segmented objects")
            cv2.imwrite(str(OUTPUT_DIR / image_path.name), canvas)
            continue

        masks = result.masks.data.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        print(f"\n{image_path.name}")

        for index, (raw_mask, class_id, confidence) in enumerate(
                zip(masks, classes, confidences), start=1):
            class_name = CLASS_NAMES.get(int(class_id), result.names.get(int(class_id), str(class_id)))
            mask = (raw_mask > MASK_THRESHOLD).astype(np.uint8) * 255
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            color = COLORS.get(class_name, (255, 255, 255))
            draw_mask_outline(canvas, mask, color)

            if class_name == "hinh_chu_nhat":
                frame, error = find_rectangle_frame(mask)
                axis_label = "1"
            elif class_name == "vanh_khuyen":
                frame, error = find_ring_frame(mask, original)
                axis_label = "2"
            elif class_name == "mo_bia":
                frame, error = find_cover_frame(mask)
                axis_label = "3"
            else:
                frame, error = None, f"unsupported class id {class_id}"
                axis_label = "?"

            if frame is None:
                reason = error or "geometry could not be estimated"
                print(f"  {class_name} #{index} ({confidence:.3f}): REVIEW - {reason}")
                rows.append(frame_row(image_path.name, class_name, float(confidence),
                                      None, height, "REVIEW", reason))
                continue

            draw_frame(canvas, frame, axis_label, color)
            center = image_to_math(frame["center"], height)
            angle = angle_degrees(frame["x_axis"])
            print(f"  {class_name} #{index} ({confidence:.3f}): "
                  f"O=({center[0]:.1f}, {center[1]:.1f}) px, "
                  f"theta_x={angle:.2f} deg")
            rows.append(frame_row(image_path.name, class_name, float(confidence),
                                  frame, height, "OK"))

        cv2.imwrite(str(OUTPUT_DIR / image_path.name), canvas)

    csv_path = OUTPUT_DIR / "coordinate_frames.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "class", "confidence", "status", "method",
                         "origin_x_px", "origin_y_px", "x_axis_angle_deg",
                         "y_axis_angle_deg"])
        writer.writerows(rows)

    print(f"\nSaved overlays and coordinate_frames.csv in: {OUTPUT_DIR}")
    print("Angles are in image Oxy: +X right, +Y up; positive angle is counterclockwise.")


if __name__ == "__main__":
    main()
