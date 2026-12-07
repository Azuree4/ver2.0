"""Interactive DXF-to-image alignment tool for manual ground-truth labeling.

Usage examples:
    python trackbar.py
    python trackbar.py --image consult_12_03/vk_1_result.jpg \
        --dxf mapping/vanh_khuyen00.dxf

Controls: use the trackbars to translate/rotate the DXF outline. Press S to
save the overlay and current pixel pose as JSON; Q or Esc exits.
Requires: opencv-python, numpy, ezdxf.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from ezdxf import path as ezpath


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "consult_12_03"
DXF_DIR = ROOT / "mapping"
OUTPUT_DIR = ROOT / "consult_trackbar"
WINDOW = "DXF Trackbar - Ground Truth"
IMAGE_NAMES = [
    "all_1_result.jpg", "all_2_result.jpg",
    "vk_1_result.jpg", "vk_2_result.jpg",
    "mb_1_result.jpg", "mb_2_result.jpg",
    "hcn_1_result.jpg", "hcn_2_result.jpg",
]
DXF_NAMES = ["vanh_khuyen00.dxf", "mo_bia00.dxf", "hinh_chu_nhat00.dxf"]


def read_dxf(path: Path) -> list[np.ndarray]:
    """Read supported DXF curves and return their vertices as XY arrays."""
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    outlines: list[np.ndarray] = []
    for entity in msp:
        try:
            if entity.dxftype() in {"LINE", "CIRCLE", "ARC", "ELLIPSE", "LWPOLYLINE", "POLYLINE", "SPLINE"}:
                path_obj = ezpath.make_path(entity)
                points = np.asarray([(p.x, p.y) for p in path_obj.flattening(0.25, 8)], dtype=np.float64)
                if len(points) >= 2:
                    outlines.append(points)
        except (ValueError, TypeError, AttributeError):
            continue
    if not outlines:
        raise ValueError(f"Không tìm thấy đường biên DXF được hỗ trợ: {path}")
    return outlines


def create_controls(image_index: int, dxf_index: int, tx: int, ty: int, scale_percent: int) -> None:
    cv2.createTrackbar("Anh (danh sach)", WINDOW, image_index, len(IMAGE_NAMES) - 1, lambda _: None)
    cv2.createTrackbar("DXF (danh sach)", WINDOW, dxf_index, len(DXF_NAMES) - 1, lambda _: None)
    cv2.createTrackbar("X (pixel, lech tam)", WINDOW, tx + 2000, 4000, lambda _: None)
    cv2.createTrackbar("Y (pixel, lech tam)", WINDOW, ty + 2000, 4000, lambda _: None)
    cv2.createTrackbar("Goc (do)", WINDOW, 0, 3600, lambda _: None)
    cv2.createTrackbar("Ti le (%)", WINDOW, scale_percent, 300, lambda _: None)


def pose_overlay(image: np.ndarray, outlines: list[np.ndarray], angle_deg: float,
                 dx: float, dy: float, scale: float) -> tuple[np.ndarray, tuple[float, float]]:
    h, w = image.shape[:2]
    all_points = np.vstack(outlines)
    bounds_min, bounds_max = all_points.min(axis=0), all_points.max(axis=0)
    center = (bounds_min + bounds_max) / 2
    span = np.maximum(bounds_max - bounds_min, 1e-9)
    base_scale = min(w * 0.62 / span[0], h * 0.62 / span[1]) * scale
    theta = math.radians(angle_deg)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    target = np.array([w / 2 + dx, h / 2 + dy])
    canvas = image.copy()
    for points in outlines:
        xy = (points - center) @ rot.T * base_scale
        # DXF coordinates use Cartesian +Y upward; image coordinates use +Y downward.
        pixels = np.rint(xy * np.array([1.0, -1.0]) + target).astype(np.int32)
        cv2.polylines(canvas, [pixels.reshape(-1, 1, 2)], False, (0, 255, 0), 2, cv2.LINE_AA)
    cx, cy = int(round(target[0])), int(round(target[1]))
    cv2.drawMarker(canvas, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    return canvas, (float(target[0]), float(target[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Can le DXF tren anh bang OpenCV trackbar")
    parser.add_argument("--image", type=Path, help="Duong dan anh ket qua (mac dinh consult_12_03)")
    parser.add_argument("--dxf", type=Path, help="Duong dan DXF (mac dinh mapping)")
    args = parser.parse_args()

    image_paths = [IMAGE_DIR / name for name in IMAGE_NAMES if (IMAGE_DIR / name).is_file()]
    dxf_paths = [DXF_DIR / name for name in DXF_NAMES if (DXF_DIR / name).is_file()]
    if args.image:
        image_path = args.image if args.image.is_absolute() else ROOT / args.image
        image_paths = [image_path.resolve()]
    if args.dxf:
        dxf_path = args.dxf if args.dxf.is_absolute() else ROOT / args.dxf
        dxf_paths = [dxf_path.resolve()]
    if not image_paths or not dxf_paths:
        raise SystemExit("Khong tim thay anh hoac DXF. Kiem tra thu muc/duong dan.")

    image_index = 0
    dxf_index = 0
    image = cv2.imread(str(image_paths[image_index]))
    if image is None:
        raise SystemExit(f"Khong doc duoc anh: {image_paths[image_index]}")
    outlines = read_dxf(dxf_paths[dxf_index])
    h, w = image.shape[:2]
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(w, 1200), min(h + 230, 1000))
    create_controls(0, 0, 0, 0, 100)

    previous = (0, 0)
    while True:
        selected = (cv2.getTrackbarPos("Anh (danh sach)", WINDOW),
                    cv2.getTrackbarPos("DXF (danh sach)", WINDOW))
        if selected != previous:
            image_index, dxf_index = selected
            new_image = cv2.imread(str(image_paths[image_index]))
            if new_image is None:
                raise SystemExit(f"Khong doc duoc anh: {image_paths[image_index]}")
            image = new_image
            outlines = read_dxf(dxf_paths[dxf_index])
            previous = selected

        dx = cv2.getTrackbarPos("X (pixel, lech tam)", WINDOW) - 2000
        dy = cv2.getTrackbarPos("Y (pixel, lech tam)", WINDOW) - 2000
        angle = cv2.getTrackbarPos("Goc (do)", WINDOW) / 10.0
        scale = cv2.getTrackbarPos("Ti le (%)", WINDOW) / 100.0
        rendered, center = pose_overlay(image, outlines, angle, dx, dy, scale)
        label = f"{image_paths[image_index].name} | {dxf_paths[dxf_index].name} | center=({center[0]:.1f}, {center[1]:.1f}) px | angle={angle:.1f} deg | S: save"
        cv2.putText(rendered, label[:150], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(WINDOW, rendered)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = f"{image_paths[image_index].stem}_{dxf_paths[dxf_index].stem}_{stamp}"
            overlay_path = OUTPUT_DIR / f"{stem}_overlay.jpg"
            data_path = OUTPUT_DIR / f"{stem}_ground_truth.json"
            cv2.imwrite(str(overlay_path), rendered)
            payload = {
                "image": str(image_paths[image_index].relative_to(ROOT)) if image_paths[image_index].is_relative_to(ROOT) else str(image_paths[image_index]),
                "dxf": str(dxf_paths[dxf_index].relative_to(ROOT)) if dxf_paths[dxf_index].is_relative_to(ROOT) else str(dxf_paths[dxf_index]),
                "center_px_top_left_origin": {"x": center[0], "y": center[1]},
                "center_px_bottom_left_origin": {"x": center[0], "y": image.shape[0] - 1 - center[1]},
                "angle_deg_ccw_dxf": angle,
                "translation_from_image_center_px": {"x": dx, "y": dy},
                "scale_relative_to_fit": scale,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            }
            data_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Da luu overlay: {overlay_path}\nDa luu Ground Truth: {data_path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
