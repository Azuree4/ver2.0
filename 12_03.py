"""
Integrated YOLO11-seg pose pipeline for three workpiece classes:
- vanh_khuyen: dedicated ellipse/edge fitting + 2 mm locator-hole detection
- mo_bia: inner-hole center + directed PCA axis
- hinh_chu_nhat: min-area rectangle center + orientation

Coordinates in CSV:
- *_px are full-image pixel coordinates, origin at bottom-left.
- angle_deg is measured counter-clockwise from +X in the bottom-left frame.
- For vanh_khuyen, angle is defined by the vector from ring center to the
  detected small locator hole.
- For mo_bia, angle is the directed major axis from the inner-hole center
  toward the part's centroid.
- For hinh_chu_nhat, angle follows the long-side axis; because a rectangle
  has 180-degree symmetry, its direction is not intrinsically unique.

This script combines the three-part workflow in 11_30_ver.py with the
specialized annular-part algorithm in vk_goc.py.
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
DEFAULT_SOURCE = ROOT / "Anh_test_app"
DEFAULT_WEIGHTS = ROOT / "runs" / "segment" / "yolo11n_custom" / "weights" / "best.pt"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "consult_12_03_8"
CLASS_NAMES = {0: "hinh_chu_nhat", 1: "mo_bia", 2: "vanh_khuyen"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CONFIDENCE = 0.25
IMAGE_SIZE = 640
MASK_THRESHOLD = 0.5


def as_bgr(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def fit_ellipse(contour):
    if contour is None or len(contour) < 5:
        return None
    (x, y), (d1, d2), angle = cv2.fitEllipse(contour)
    a, b = max(d1, d2) / 2.0, min(d1, d2) / 2.0
    if a <= 0 or b <= 0:
        return None
    return {
        "center": np.array([x, y], dtype=np.float64),
        "a": float(a), "b": float(b), "angle": float(angle),
        "contour": contour,
    }


def find_ring_geometry(image, yolo_mask):
    """Fit outer and inner ring boundaries; use YOLO outline as outer fallback."""
    h, w = image.shape[:2]
    mask = (yolo_mask > 0).astype(np.uint8) * 255
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Use saturated material pixels, constrained to a slightly expanded YOLO mask.
    color = cv2.inRange(hsv[:, :, 1], 22, 255)
    color = cv2.bitwise_and(color, cv2.dilate(mask, np.ones((7, 7), np.uint8)))
    color = cv2.morphologyEx(
        color, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    contours, _ = cv2.findContours(color, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    ellipses = [fit_ellipse(c) for c in contours if cv2.contourArea(c) >= 80]
    ellipses = [e for e in ellipses if e is not None]
    outer = max(ellipses, key=lambda e: e["a"] * e["b"]) if ellipses else None

    if outer is None:
        outer_contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if outer_contours:
            outer = fit_ellipse(max(outer_contours, key=cv2.contourArea))
    if outer is None:
        raise ValueError("KhÃ´ng fit Ä‘Æ°á»£c biÃªn ngoÃ i vÃ nh khuyÃªn")

    # The central opening is expected to be bright/low-saturation.
    white = cv2.inRange(
        hsv, np.array([0, 0, 105], dtype=np.uint8),
        np.array([179, 105, 255], dtype=np.uint8)
    )
    comps, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    inner_options = []
    for contour in comps:
        ellipse = fit_ellipse(contour)
        if ellipse is None:
            continue
        ratio = ellipse["b"] / ellipse["a"]
        distance = np.linalg.norm(ellipse["center"] - outer["center"])
        if (ratio > 0.55 and ellipse["a"] < outer["a"] * 0.88
                and distance < outer["a"] * 0.22):
            inner_options.append(ellipse)

    if not inner_options:
        disk = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            disk, tuple(np.rint(outer["center"]).astype(int)),
            (max(1, round(outer["a"] * 0.32)),
             max(1, round(outer["b"] * 0.32))),
            outer["angle"], 0, 360, 255, -1
        )
        central_white = cv2.bitwise_and(white, disk)
        cs, _ = cv2.findContours(
            central_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        inner_options = [
            e for c in cs if (e := fit_ellipse(c)) is not None
            and e["a"] < outer["a"] * 0.88
        ]
    if not inner_options:
        raise ValueError("KhÃ´ng tÃ¬m Ä‘Æ°á»£c biÃªn lá»— trong cá»§a vÃ nh khuyÃªn")

    inner = min(
        inner_options,
        key=lambda e: np.linalg.norm(e["center"] - outer["center"])
    )

    # Average fitted centers to reduce sensitivity to either imperfect boundary.
    center = (outer["center"] + inner["center"]) / 2.0
    center[0] = np.clip(center[0], 0, w - 1)
    center[1] = np.clip(center[1], 0, h - 1)
    return outer, inner, center, hsv


def find_ring_locator_hole(hsv, outer, inner, center):
    """Locate the small bore by its bright center and dark circular rim."""
    h, w = hsv.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    radial = np.hypot(xx - center[0], yy - center[1])

    r_outer = (outer["a"] + outer["b"]) / 2.0 - 2
    r_inner = (inner["a"] + inner["b"]) / 2.0 + 2
    ring_width = r_outer - r_inner
    if ring_width <= 0:
        raise ValueError("Vành khuyên quá hẹp sau khi thu mask")

    # The bore can sit anywhere along the ring width. Restrict the search to
    # the physical annulus, but do not assume it is close to the outer edge.
    fraction = (radial - r_inner) / ring_width
    search_area = (fraction >= 0.30) & (fraction <= 0.99)

    gray = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # A 2 mm bore appears as a small bright disk surrounded by darker metal.
    # Score the center against a circular rim; normalized contrast suppresses
    # broad specular reflections that used to win the previous ranking.
    bore_radius = max(2.0, ((outer["a"] + outer["b"]) / 2.0) * 0.025)
    support = int(math.ceil(bore_radius + 3.0))
    ky, kx = np.ogrid[-support:support + 1, -support:support + 1]
    r2 = kx * kx + ky * ky
    disk = (r2 <= bore_radius * bore_radius).astype(np.float32)
    rim = (
        (r2 >= (bore_radius + 1.0) ** 2)
        & (r2 <= (bore_radius + 3.0) ** 2)
    ).astype(np.float32)
    if disk.sum() == 0 or rim.sum() == 0:
        raise ValueError("Không tạo được kernel tìm lỗ định hướng")

    center_mean = cv2.filter2D(gray, cv2.CV_32F, disk / disk.sum())
    rim_mean = cv2.filter2D(gray, cv2.CV_32F, rim / rim.sum())
    score = (center_mean - rim_mean) / (center_mean + rim_mean + 1.0)

    # Ignore positions where the full circular template would leave the ROI.
    valid = search_area.copy()
    valid[:support, :] = False
    valid[-support:, :] = False
    valid[:, :support] = False
    valid[:, -support:] = False
    score[~valid] = -1.0

    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    best_score = float(score[y, x])
    if best_score < 0.12:
        raise ValueError("Không tìm thấy lỗ định hướng 2 mm đủ rõ trong vành khuyên")

    hole = np.array([float(x), float(y)], dtype=np.float64)
    candidate = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(candidate, (int(x), int(y)), max(2, round(bore_radius)), 255, -1)
    annulus = search_area.astype(np.uint8) * 255
    return hole, candidate, annulus, None

def process_ring(roi_image, mask):
    outer, inner, center, hsv = find_ring_geometry(roi_image, mask)
    hole, candidate, annulus, selected = find_ring_locator_hole(
        hsv, outer, inner, center
    )
    theta = math.atan2(hole[1] - center[1], hole[0] - center[0])

    final = roi_image.copy()
    cv2.ellipse(final, tuple(np.rint(outer["center"]).astype(int)),
                (round(outer["a"]), round(outer["b"])), outer["angle"],
                0, 360, (0, 255, 0), 2)
    cv2.ellipse(final, tuple(np.rint(inner["center"]).astype(int)),
                (round(inner["a"]), round(inner["b"])), inner["angle"],
                0, 360, (255, 180, 0), 2)
    cp, hp = tuple(np.rint(center).astype(int)), tuple(np.rint(hole).astype(int))
    cv2.drawMarker(final, cp, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.circle(final, hp, 5, (255, 0, 255), -1)
    cv2.arrowedLine(final, cp, hp, (255, 0, 255), 2, tipLength=0.18)

    debug = {
        "yolo_mask": (mask > 0).astype(np.uint8) * 255,
        "annular_roi": annulus,
        "locator_candidates": candidate,
        "final_result": final,
    }
    return {
        "center": tuple(center), "theta": theta,
        "hole_center": tuple(hole), "debug_images": debug,
        "debug_img": final,
    }


def find_inner_contour(mask, roi_image):
    """Get the largest interior contour; recover from image edges if mask fills it."""
    binary = (mask > 0).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if hierarchy is not None:
        hierarchy = hierarchy[0]
        outer_ids = [i for i, item in enumerate(hierarchy) if item[3] < 0]
        if outer_ids:
            outer_id = max(outer_ids, key=lambda i: cv2.contourArea(contours[i]))
            holes = [
                i for i, item in enumerate(hierarchy) if item[3] == outer_id
            ]
            if holes:
                return max(holes, key=lambda i: cv2.contourArea(contours[i]))
    gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 100)
    edges = cv2.bitwise_and(edges, binary)
    edge_contours, edge_hierarchy = cv2.findContours(
        edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )
    if edge_hierarchy is not None:
        hierarchy = edge_hierarchy[0]
        options = [
            i for i, c in enumerate(edge_contours)
            if hierarchy[i][3] >= 0 and cv2.contourArea(c) >= 4
        ]
        if options:
            return edge_contours[max(options, key=lambda i: cv2.contourArea(edge_contours[i]))]
    raise ValueError("KhÃ´ng tÃ¬m Ä‘Æ°á»£c biÃªn lá»— trong cá»§a mo_bia")


def process_tab(roi_image, mask):
    inner = find_inner_contour(mask, roi_image)
    (cx, cy), _ = cv2.minEnclosingCircle(inner)

    points = np.column_stack(np.where(mask > 0))[:, ::-1].astype(np.float32)
    if len(points) < 2:
        raise ValueError("Mask mo_bia cÃ³ quÃ¡ Ã­t Ä‘iá»ƒm Ä‘á»ƒ tÃ­nh PCA")
    _, eigenvectors, eigenvalues = cv2.PCACompute2(points, mean=None)
    axis = eigenvectors[int(np.argmax(eigenvalues[:, 0]))].astype(float)

    # Direct the PCA axis from the inner-hole center toward the part centroid.
    centroid = points.mean(axis=0)
    if float(np.dot(axis, centroid - np.array([cx, cy]))) < 0:
        axis = -axis
    theta = math.atan2(float(axis[1]), float(axis[0]))

    final = roi_image.copy()
    cv2.drawContours(final, [inner], -1, (0, 255, 255), 2)
    cv2.drawMarker(final, (round(cx), round(cy)), (0, 0, 255),
                   cv2.MARKER_CROSS, 18, 2)
    end = (round(cx + 0.35 * max(roi_image.shape[:2]) * axis[0]),
           round(cy + 0.35 * max(roi_image.shape[:2]) * axis[1]))
    cv2.arrowedLine(final, (round(cx), round(cy)), end,
                    (255, 0, 255), 2, tipLength=0.2)
    return {
        "center": (float(cx), float(cy)), "theta": theta,
        "axis": tuple(axis), "debug_images": {
            "yolo_mask": (mask > 0).astype(np.uint8) * 255,
            "inner_contour": cv2.drawContours(
                np.zeros_like(mask, dtype=np.uint8), [inner], -1, 255, 2
            ),
            "final_result": final,
        }, "debug_img": final,
    }


def process_rectangle(roi_image, mask):
    binary = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("Mask hÃ¬nh chá»¯ nháº­t khÃ´ng cÃ³ contour ngoÃ i")
    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    (cx, cy), (width, height), angle_cv = rect
    # Use the longer side as the orientation axis.
    theta = math.radians(float(angle_cv) + (0.0 if width >= height else 90.0))
    box = cv2.boxPoints(rect).astype(int)
    final = roi_image.copy()
    cv2.drawContours(final, [box], 0, (0, 255, 0), 2)
    cv2.drawMarker(final, (round(cx), round(cy)), (0, 0, 255),
                   cv2.MARKER_CROSS, 18, 2)
    end = (round(cx + 0.35 * max(roi_image.shape[:2]) * math.cos(theta)),
           round(cy + 0.35 * max(roi_image.shape[:2]) * math.sin(theta)))
    cv2.arrowedLine(final, (round(cx), round(cy)), end,
                    (255, 0, 255), 2, tipLength=0.2)
    return {
        "center": (float(cx), float(cy)), "theta": theta,
        "size": (float(width), float(height)),
        "debug_images": {
            "yolo_mask": binary, "rectangle_fit": cv2.drawContours(
                np.zeros_like(binary), [box.reshape(-1, 1, 2)], -1, 255, 2
            ), "final_result": final,
        }, "debug_img": final,
    }


def image_to_bottom_left(point, image_height):
    return float(point[0]), float(image_height - 1 - point[1])


def image_angle_to_bottom_left(theta):
    if theta is None:
        return None
    return math.atan2(-math.sin(theta), math.cos(theta))


def infer_detections(image, model):
    """One YOLO inference; return each detection as an image-space ROI."""
    h, w = image.shape[:2]
    result = model.predict(
        source=image, imgsz=IMAGE_SIZE, conf=CONFIDENCE,
        retina_masks=True, verbose=False
    )[0]
    detections = []
    if result.boxes is None or result.masks is None:
        return detections

    boxes = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    masks = result.masks.data.cpu().numpy()

    for raw_mask, class_id, confidence, box in zip(
            masks, classes, confidences, boxes):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        if x2 <= x1 or y2 <= y1:
            continue
        full_mask = cv2.resize(
            (raw_mask > MASK_THRESHOLD).astype(np.uint8),
            (w, h), interpolation=cv2.INTER_NEAREST
        )
        roi_mask = full_mask[y1:y2, x1:x2].copy()
        if not np.any(roi_mask):
            continue
        name = result.names.get(int(class_id), CLASS_NAMES.get(int(class_id), str(class_id)))
        detections.append({
            "class_name": name, "class_id": int(class_id),
            "confidence": float(confidence),
            "bbox": (int(x1), int(y1), int(x2), int(y2)),
            "mask": roi_mask, "roi_image": image[y1:y2, x1:x2].copy(),
        })
    return detections


def draw_detection(canvas, detection, pose):
    x1, y1, x2, y2 = detection["bbox"]
    name = detection["class_name"]
    color = {
        "vanh_khuyen": (0, 220, 255),
        "mo_bia": (0, 255, 0),
        "hinh_chu_nhat": (255, 160, 0),
    }.get(name, (255, 255, 255))
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    cx, cy = pose["center"]
    cxg, cyg = cx + x1, cy + y1
    cv2.drawMarker(canvas, (round(cxg), round(cyg)), (0, 0, 255),
                   cv2.MARKER_CROSS, 18, 2)
    theta = pose.get("theta")
    if theta is not None:
        length = max(30, min(100, round(math.hypot(x2-x1, y2-y1) * 0.35)))
        end = (round(cxg + length * math.cos(theta)),
               round(cyg + length * math.sin(theta)))
        cv2.arrowedLine(canvas, (round(cxg), round(cyg)), end,
                        (255, 0, 255), 2, tipLength=0.2)
    cv2.putText(
        canvas, f"{name} {detection['confidence']:.2f}",
        (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX,
        0.55, color, 2, cv2.LINE_AA
    )


def save_debug_montage(image_stem, class_name, index, debug_images, output_dir):
    tiles = []
    for label, image in debug_images.items():
        tile = as_bgr(np.asarray(image))
        cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    target_h = max(tile.shape[0] for tile in tiles)
    normalized = [
        cv2.resize(
            tile,
            (max(1, round(tile.shape[1] * target_h / tile.shape[0])), target_h),
            interpolation=cv2.INTER_NEAREST
        ) for tile in tiles
    ]
    montage = cv2.hconcat(normalized)
    cv2.imwrite(
        str(output_dir / f"{image_stem}_{index:02d}_{class_name}_debug.jpg"),
        montage
    )


def process_image(image_path, model, output_dir, show=False):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"KhÃ´ng Ä‘á»c Ä‘Æ°á»£c áº£nh: {image_path}")
    h, _ = image.shape[:2]
    canvas = image.copy()
    detections = infer_detections(image, model)
    rows = []

    print(f"\n{image_path.name}: {len(detections)} detection(s)")
    for index, detection in enumerate(detections, 1):
        name = detection["class_name"]
        x1, y1, _, _ = detection["bbox"]
        try:
            if name == "vanh_khuyen":
                pose = process_ring(detection["roi_image"], detection["mask"])
            elif name == "mo_bia":
                pose = process_tab(detection["roi_image"], detection["mask"])
            elif name == "hinh_chu_nhat":
                pose = process_rectangle(detection["roi_image"], detection["mask"])
            else:
                print(f"  Bá» qua class chÆ°a há»— trá»£: {name}")
                continue

            center_global = (pose["center"][0] + x1, pose["center"][1] + y1)
            x_bl, y_bl = image_to_bottom_left(center_global, h)
            theta_bl = image_angle_to_bottom_left(pose.get("theta"))
            angle_deg = None if theta_bl is None else math.degrees(theta_bl)

            hole_global = None
            if pose.get("hole_center") is not None:
                hole_global = (
                    pose["hole_center"][0] + x1,
                    pose["hole_center"][1] + y1
                )

            draw_detection(canvas, detection, pose)
            if output_dir is not None:
                save_debug_montage(
                    image_path.stem, name, index,
                    pose.get("debug_images", {"final_result": pose["debug_img"]}),
                    output_dir
                )

            rows.append({
                "image": image_path.name,
                "detection": index,
                "class_name": name,
                "confidence": detection["confidence"],
                "status": "OK",
                "error": "",
                "center_x_px": x_bl,
                "center_y_px": y_bl,
                "angle_deg": angle_deg,
                "locator_x_px": "" if hole_global is None else hole_global[0],
                "locator_y_px": "" if hole_global is None else h - 1 - hole_global[1],
                "bbox_x1": detection["bbox"][0],
                "bbox_y1": detection["bbox"][1],
                "bbox_x2": detection["bbox"][2],
                "bbox_y2": detection["bbox"][3],
            })
            angle_text = "n/a" if angle_deg is None else f"{angle_deg:.2f} deg"
            print(
                f"  {name}: center=({x_bl:.2f}, {y_bl:.2f}) px; "
                f"angle={angle_text}; confidence={detection['confidence']:.3f}"
            )
        except (ValueError, cv2.error, IndexError) as exc:
            rows.append({
                "image": image_path.name,
                "detection": index,
                "class_name": name,
                "confidence": detection["confidence"],
                "status": "REVIEW",
                "error": str(exc),
                "center_x_px": "", "center_y_px": "", "angle_deg": "",
                "locator_x_px": "", "locator_y_px": "",
                "bbox_x1": detection["bbox"][0],
                "bbox_y1": detection["bbox"][1],
                "bbox_x2": detection["bbox"][2],
                "bbox_y2": detection["bbox"][3],
            })
            print(f"  {name}: REVIEW - {exc}")

    if output_dir is not None:
        result_path = output_dir / f"{image_path.stem}_result.jpg"
        cv2.imwrite(str(result_path), canvas)
    if show:
        cv2.imshow("YOLO11-seg | 3-part pose", canvas)
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        return rows, key
    return rows, None


def main():
    global CONFIDENCE, IMAGE_SIZE
    parser = argparse.ArgumentParser(
        description="Integrated YOLO11-seg pose extraction for three workpieces"
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="áº¢nh Ä‘áº§u vÃ o hoáº·c thÆ° má»¥c áº£nh")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="ÄÆ°á»ng dáº«n best.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="ThÆ° má»¥c lÆ°u káº¿t quáº£ (máº·c Ä‘á»‹nh consult_12_03_8)")
    parser.add_argument("--conf", type=float, default=CONFIDENCE,
                        help="NgÆ°á»¡ng confidence YOLO (máº·c Ä‘á»‹nh 0.25)")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE,
                        help="KÃ­ch thÆ°á»›c inference (máº·c Ä‘á»‹nh 640)")
    parser.add_argument("--no-save", action="store_true",
                        help="Chỉ hiển thị, không lưu ảnh hoặc CSV")
    parser.add_argument("--show", action="store_true",
                        help="Hiá»ƒn thá»‹ tá»«ng áº£nh; nháº¥n q/ESC Ä‘á»ƒ dá»«ng hiá»ƒn thá»‹")
    args = parser.parse_args()

    CONFIDENCE = args.conf
    IMAGE_SIZE = args.imgsz

    if not args.source.exists():
        raise FileNotFoundError(f"KhÃ´ng tÃ¬m tháº¥y nguá»“n áº£nh: {args.source}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"KhÃ´ng tÃ¬m tháº¥y YOLO weights: {args.weights}")

    paths = (
        sorted(p for p in args.source.iterdir()
               if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if args.source.is_dir() else [args.source]
    )
    if not paths:
        raise FileNotFoundError(f"KhÃ´ng cÃ³ áº£nh há»£p lá»‡ trong: {args.source}")

    output_dir = None if args.no_save else args.output
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights), task="segment")
    all_rows = []
    show = args.show

    for path in paths:
        rows, key = process_image(path, model, output_dir, show=show)
        all_rows.extend(rows)
        if key in (27, ord("q")):
            show = False

    fields = [
        "image", "detection", "class_name", "confidence", "status", "error",
        "center_x_px", "center_y_px", "angle_deg",
        "locator_x_px", "locator_y_px",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    ]
    if output_dir is not None:
        report = output_dir / "coordinates.csv"
        with report.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"K???t qu???: {output_dir.resolve()}")
        print(f"CSV: {report.resolve()}")

    print("\nHo??n t???t.")
    print(f"T???ng detection: {len(all_rows)} | OK: "
          f"{sum(r['status'] == 'OK' for r in all_rows)} | REVIEW: "
          f"{sum(r['status'] == 'REVIEW' for r in all_rows)}")

if __name__ == "__main__":
    main()




