"""Tach phoi trong Anh_test_app, so sanh mat na va tinh he truc cuc bo.

Chay tu thu muc nao cung duoc: python "Code nhap/cm678.py"
Can opencv-python va numpy. Anh ket qua duoc ghi vao Code nhap/ket_qua_cm678/.

Quy uoc mac dinh: den.jpg la mo bia (X huong ve lo tay cam), xanh.jpg la
vanh khuyen (X huong ve lo d2 nho). Sua DIRECTION_MODE_BY_STEM neu anh khac.
"""
from pathlib import Path
import csv
import json
import math

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
IMAGE_DIR = SCRIPT_DIR.parent / "Anh_test_app"
OUTPUT_ROOT = SCRIPT_DIR / "ket_qua_cm678"
DIRECTION_MODE_BY_STEM = {"den": "handle", "xanh": "d2"}


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Khong ghi duoc anh: {path}")


def clean_mask(mask, k=5):
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)


def inspect_mask(mask):
    contours, hierarchy = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or not contours:
        return None
    hierarchy = hierarchy[0]
    roots = [i for i, row in enumerate(hierarchy) if row[3] == -1]
    if not roots:
        return None
    outer_i = max(roots, key=lambda i: cv2.contourArea(contours[i]))
    outer = contours[outer_i]
    area = cv2.contourArea(outer)
    if area <= 0:
        return None
    holes = []
    for i, contour in enumerate(contours):
        if hierarchy[i][3] != outer_i:
            continue
        hole_area = cv2.contourArea(contour)
        m = cv2.moments(contour)
        if hole_area > 0 and m["m00"]:
            holes.append({"contour": contour, "area": hole_area,
                          "center": [m["m10"] / m["m00"], m["m01"] / m["m00"]]})
    return outer, holes, area


def score_mask(mask, image_area):
    shape = inspect_mask(mask)
    if shape is None:
        return -1e9, None
    outer, holes, area = shape
    fraction = area / image_area
    # Phoi trong anh nho; bo mat na nhan nham ca nen.
    if not 0.001 <= fraction <= 0.35:
        return -1e9, shape
    x, y, w, h = cv2.boundingRect(outer)
    fill = area / max(1, w * h)
    meaningful_holes = [q for q in holes if q["area"] >= max(3, area * 0.0005)]
    # Phuong an dung thuong co lo vong lon, lo tay cam va lo d2 nho.
    hole_score = max(0.0, 1.0 - abs(len(meaningful_holes) - 3) * 0.22)
    score = 1.8 + min(fill, 0.9) + 1.25 * hole_score
    score -= max(0, len(meaningful_holes) - 6) * 0.25
    return score, shape


def candidate_masks(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Phoi sang tren nen toi/xanh: thu nhieu muc nguong HSV, Lab va xam.
    for s_max in (35, 55, 75, 100):
        for v_min in (120, 145, 170, 190):
            mask = cv2.inRange(hsv, np.array([0, 0, v_min]), np.array([179, s_max, 255]))
            yield f"hsv_s{s_max}_v{v_min}", clean_mask(mask)
    for l_min in (135, 150, 165, 180, 195, 210):
        mask = cv2.inRange(lab[:, :, 0], l_min, 255)
        yield f"lab_L{l_min}", clean_mask(mask)
    for name, source in (("gray", gray), ("gray_blur", cv2.GaussianBlur(gray, (5, 5), 0))):
        threshold, binary = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield f"{name}_otsu_{threshold:.0f}", clean_mask(binary)
        yield f"{name}_otsu_inv_{threshold:.0f}", clean_mask(cv2.bitwise_not(binary))
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 41, -4)
    yield "gray_adaptive", clean_mask(adaptive)


def choose_direction(holes, mode):
    # Lo vong la lo co dien tich lon nhat.
    ranked = sorted(holes, key=lambda q: q["area"], reverse=True)
    if not ranked:
        raise RuntimeError("Khong tim thay lo trong phoi.")
    ring = ranked[0]
    center = np.asarray(ring["center"], dtype=float)
    # Loc nhieu contour nho; lo d2 nho van duoc giu neu co tu 3 pixel tro len.
    others = [q for q in ranked[1:] if q["area"] >= 3]
    if mode == "d2":
        # d2 la lo nho tren phoi, khac lo rong lon cua tay mo bia.
        small = [q for q in others if q["area"] < ring["area"] * 0.06]
        target = min(small, key=lambda q: q["area"]) if small else None
        label = "lo d2"
    else:
        # Lo tay cam la khoang rong lon tiep theo sau lo vong.
        handle_candidates = [q for q in others if q["area"] >= ring["area"] * 0.06]
        target = max(handle_candidates, key=lambda q: q["area"]) if handle_candidates else None
        label = "lo tay cam"
    if target is None:
        raise RuntimeError(f"Khong tim thay {label}; hay xem cac mat na trong thu_nghiem.")
    dest = np.asarray(target["center"], dtype=float)
    dx, dy = dest - center
    angle = math.degrees(math.atan2(-dy, dx))
    return ring, target, angle, label


def process_image(image_path):
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Khong doc duoc anh: {image_path}")
    h, w = bgr.shape[:2]
    out_dir = OUTPUT_ROOT / image_path.stem
    (out_dir / "thu_nghiem").mkdir(parents=True, exist_ok=True)
    save_image(out_dir / "00_anh_goc.jpg", bgr)

    candidates = []
    tiles = []
    for name, mask in candidate_masks(bgr):
        score, shape = score_mask(mask, h * w)
        save_image(out_dir / "thu_nghiem" / f"{name}.png", mask)
        view = bgr.copy()
        if shape:
            cv2.drawContours(view, [shape[0]], -1, (0, 255, 0), 2)
            for q in shape[1]:
                cv2.drawContours(view, [q["contour"]], -1, (0, 0, 255), 1)
        cv2.putText(view, f"{name} | {score:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 0, 255), 2, cv2.LINE_AA)
        tile_w = min(300, w)
        tile_h = max(1, int(h * tile_w / w))
        tiles.append(cv2.resize(view, (tile_w, tile_h)))
        candidates.append((score, name, mask, shape))

    candidates.sort(key=lambda row: row[0], reverse=True)
    if not candidates or candidates[0][0] <= -1e8 or candidates[0][3] is None:
        raise RuntimeError(f"Khong tach duoc phoi trong {image_path.name}.")
    best_score, best_name, best_mask, shape = candidates[0]
    outer, holes, outer_area = shape
    save_image(out_dir / "02_mat_na_nhi_phan_tot_nhat.png", best_mask)

    cols = 4
    rows = []
    for i in range(0, len(tiles), cols):
        row_tiles = tiles[i:i + cols]
        if len(row_tiles) < cols:
            blank = np.zeros_like(row_tiles[0])
            row_tiles += [blank.copy() for _ in range(cols - len(row_tiles))]
        rows.append(cv2.hconcat(row_tiles))
    save_image(out_dir / "01_so_sanh_phuong_an.jpg", cv2.vconcat(rows))

    mode = DIRECTION_MODE_BY_STEM.get(image_path.stem.lower(), "handle")
    ring, target, angle, target_label = choose_direction(holes, mode)
    annotated = bgr.copy()
    # Ve tat ca duong bao contour tim duoc trong phoi: bien ngoai va moi lo.
    cv2.drawContours(annotated, [outer], -1, (0, 255, 0), 3)
    for q in holes:
        cv2.drawContours(annotated, [q["contour"]], -1, (0, 0, 255), 2)
        px, py = map(int, q["center"])
        cv2.circle(annotated, (px, py), 5, (255, 0, 255), -1)
    start = tuple(np.rint(ring["center"]).astype(int))
    finish = tuple(np.rint(target["center"]).astype(int))
    cv2.circle(annotated, start, 8, (255, 255, 0), -1)
    cv2.arrowedLine(annotated, start, finish, (255, 0, 0), 3, tipLength=0.18)
    cv2.putText(annotated, f"X -> {target_label}: {angle:.1f} deg",
                (max(5, finish[0] + 8), max(24, finish[1])), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 0, 0), 2, cv2.LINE_AA)
    save_image(out_dir / "03_duong_bao_tam_lo_truc_X.jpg", annotated)

    with (out_dir / "duong_bao.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["loai", "x_pixel", "y_pixel"])
        for kind, contour in [("bien_ngoai", outer)] + [
                (f"lo_{i+1}", q["contour"]) for i, q in enumerate(holes)]:
            writer.writerows((kind, int(p[0]), int(p[1])) for p in contour.reshape(-1, 2))
    result = {
        "anh": str(image_path), "phuong_an_tot_nhat": best_name, "diem": float(best_score),
        "che_do_truc": mode, "huong_truc": target_label,
        "tam_lo_vong_px": {"x": ring["center"][0], "y": ring["center"][1]},
        "tam_dich_px": {"x": target["center"][0], "y": target["center"][1]},
        "goc_X_do_tu_phai_nguoc_chieu_kim_dong_ho": angle,
        "cac_lo": [{"tam_px": {"x": q["center"][0], "y": q["center"][1]},
                    "dien_tich_px": q["area"]} for q in holes],
    }
    (out_dir / "thong_so.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"{image_path.name}: best={best_name}, score={best_score:.3f}, "
          f"X -> {target_label} {angle:.2f} deg; ket qua: {out_dir}")


def main():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc anh: {IMAGE_DIR}")
    paths = sorted(p for p in IMAGE_DIR.iterdir()
                   if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    if not paths:
        raise FileNotFoundError(f"Khong co anh trong thu muc: {IMAGE_DIR}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for path in paths:
        try:
            process_image(path)
        except Exception as exc:
            print(f"LOI {path.name}: {exc}")


if __name__ == "__main__":
    main()
