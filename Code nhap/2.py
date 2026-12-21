"""Xu ly anh 2.jpg: histogram xam, thu Otsu, contour, tam lo va truc X.

Chay: python "Code nhap/2.py"
Can cai dat: opencv-python, numpy.
"""
from pathlib import Path
import csv
import json
import math

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_IMAGE = SCRIPT_DIR.parent / "2.jpg"
OUTPUT_DIR = SCRIPT_DIR / "ket_qua_2"


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Khong ghi duoc anh: {path}")


def clean_mask(mask, close_size=7):
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)


def get_shape(mask):
    contours, hierarchy = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return None
    hierarchy = hierarchy[0]
    roots = [i for i, h in enumerate(hierarchy) if h[3] == -1]
    if not roots:
        return None
    outer_i = max(roots, key=lambda i: cv2.contourArea(contours[i]))
    outer = contours[outer_i]
    area = cv2.contourArea(outer)
    if area <= 0:
        return None
    holes = []
    for i, c in enumerate(contours):
        if hierarchy[i][3] == outer_i and cv2.contourArea(c) > 0:
            m = cv2.moments(c)
            if m["m00"]:
                holes.append({"contour": c, "area": cv2.contourArea(c),
                              "center": (m["m10"] / m["m00"], m["m01"] / m["m00"])})
    return outer, holes, area


def candidate_score(mask, image_area):
    shape = get_shape(mask)
    if shape is None:
        return -1e9, None
    outer, holes, area = shape
    fraction = area / image_area
    if not 0.005 <= fraction <= 0.70:
        return -1e9, shape
    x, y, w, h = cv2.boundingRect(outer)
    fill = area / max(1, w * h)
    # Hinh phoi la mot thanh phan lien thong va co lo vong lon.
    large_holes = [q for q in holes if q["area"] > area * 0.01]
    score = 2.0 + min(fill, 1.0) + (1.5 if large_holes else 0.0)
    score -= max(0, len(holes) - 5) * 0.2
    return score, shape


def main():
    if not INPUT_IMAGE.exists():
        raise FileNotFoundError(f"Khong tim thay anh dau vao: {INPUT_IMAGE}")
    bgr = cv2.imread(str(INPUT_IMAGE))
    if bgr is None:
        raise ValueError(f"Khong doc duoc anh: {INPUT_IMAGE}")
    height, width = bgr.shape[:2]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_image(OUTPUT_DIR / "00_anh_goc.jpg", bgr)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    save_image(OUTPUT_DIR / "01_anh_xam.png", gray)

    # Otsu tren gray, gray blur, gray CLAHE va dao nguong; HSV/Lab chi lam doi chieu.
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    proposals = []
    for name, plane in (("gray_otsu", gray), ("gray_blur_otsu", blur), ("gray_clahe_otsu", clahe)):
        threshold, mask = cv2.threshold(plane, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        proposals.append((name, threshold, clean_mask(mask)))
        proposals.append((name + "_inverse", threshold,
                          clean_mask(cv2.bitwise_not(mask))))
    # Phuong an mau phu hop phoi vang/trang kem, chi de so sanh voi Otsu.
    proposals.append(("hsv_phoi_sang", None,
                      clean_mask(cv2.inRange(hsv, np.array([10, 15, 130]), np.array([45, 255, 255])))))
    proposals.append(("lab_b_otsu", None,
                      clean_mask(cv2.threshold(lab[:, :, 2], 0, 255,
                                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])))

    # Histogram cua phoi va dai bien phoi (xap xi vung canh huong camera).
    hsv_mask = cv2.inRange(hsv, np.array([10, 10, 100]), np.array([48, 255, 255]))
    coarse = cv2.morphologyEx(hsv_mask, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(coarse, 8)
    if n > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        coarse = np.where(labels == idx, 255, 0).astype(np.uint8)
    eroded = cv2.erode(coarse, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)
    edge_band = cv2.subtract(coarse, eroded)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_top = cv2.calcHist([gray], [0], eroded, [256], [0, 256]).flatten()
    hist_edge = cv2.calcHist([gray], [0], edge_band, [256], [0, 256]).flatten()
    hist_img = np.full((560, 900, 3), 255, np.uint8)
    cv2.rectangle(hist_img, (60, 25), (860, 475), (40, 40, 40), 1)
    maxv = max(float(hist.max()), 1.0)
    for values, color in ((hist, (160, 160, 160)), (hist_top, (255, 80, 20)), (hist_edge, (20, 40, 220))):
        values = values / max(float(values.max()), 1.0) * 430
        pts = np.array([[60 + i * 800 // 255, 475 - int(v)] for i, v in enumerate(values)], np.int32)
        cv2.polylines(hist_img, [pts], False, color, 2, cv2.LINE_AA)
    cv2.putText(hist_img, "Gray histogram: all / eroded top-face proxy / edge-band proxy",
                (60, 515), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.line(hist_img, (590, 545), (620, 545), (160, 160, 160), 3)
    cv2.putText(hist_img, "all", (625, 550), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
    cv2.line(hist_img, (675, 545), (705, 545), (255, 80, 20), 3)
    cv2.putText(hist_img, "top", (710, 550), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
    cv2.line(hist_img, (755, 545), (785, 545), (20, 40, 220), 3)
    cv2.putText(hist_img, "edge", (790, 550), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
    cv2.putText(hist_img, "gray", (60, 545), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1)
    save_image(OUTPUT_DIR / "02_histogram_so_sanh.png", hist_img)
    save_image(OUTPUT_DIR / "thu_nghiem" / "vung_mau_phoi_uoc_tinh.png", coarse)
    save_image(OUTPUT_DIR / "thu_nghiem" / "vung_canh_uoc_tinh.png", edge_band)

    with (OUTPUT_DIR / "histogram.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["muc_xam", "toan_anh", "mat_tren_uoc_tinh", "dai_canh_uoc_tinh"])
        writer.writerows((i, int(hist[i]), int(hist_top[i]), int(hist_edge[i])) for i in range(256))

    trials = []
    for name, threshold, mask in proposals:
        score, shape = candidate_score(mask, width * height)
        save_image(OUTPUT_DIR / "thu_nghiem" / f"{name}.png", mask)
        preview = bgr.copy()
        if shape:
            cv2.drawContours(preview, [shape[0]], -1, (0, 255, 0), 3)
            for q in shape[1]:
                cv2.drawContours(preview, [q["contour"]], -1, (0, 0, 255), 2)
        text = f"{name} score={score:.2f}" + (f" T={threshold:.0f}" if threshold is not None else "")
        cv2.putText(preview, text[:60], (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        trials.append((score, name, mask, shape, threshold, preview))

    # Luoi tong hop de nhin truc tiep phuong an nao tach phoi sach nhat.
    tile_w = min(360, width)
    tile_h = max(1, int(height * tile_w / width))
    tiles = []
    for _, name, _, _, _, preview in trials:
        tile = cv2.resize(preview, (tile_w, tile_h))
        cv2.putText(tile, name, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
        tiles.append(tile)
    cols = 3
    rows = [cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    max_width = max(row.shape[1] for row in rows)
    rows = [cv2.copyMakeBorder(row, 0, 0, 0, max_width-row.shape[1], cv2.BORDER_CONSTANT) for row in rows]
    save_image(OUTPUT_DIR / "03_so_sanh_phuong_an.jpg", cv2.vconcat(rows))

    trials.sort(key=lambda item: item[0], reverse=True)
    score, best_name, best_mask, shape, threshold, _ = trials[0]
    if score <= -1e8 or shape is None:
        raise RuntimeError("Khong tach duoc phoi. Hay xem thu_nghiem va chinh nguong HSV/Otsu.")
    outer, holes, outer_area = shape
    save_image(OUTPUT_DIR / "04_mat_na_nhi_phan_tot_nhat.png", best_mask)
    save_image(OUTPUT_DIR / "05_phoi_tach_nen.png", cv2.bitwise_and(bgr, bgr, mask=best_mask))

    # Lo vong la lo co dien tich lon nhat; lo phia tay cam thuong la lo lon thu hai.
    useful = [q for q in holes if q["area"] >= outer_area * 0.001]
    useful.sort(key=lambda q: q["area"], reverse=True)
    if not useful:
        raise RuntimeError("Da tach phoi nhung khong tim thay lo ben trong.")
    ring_hole = useful[0]
    handle_hole = useful[1] if len(useful) > 1 else None
    center = ring_hole["center"]
    if handle_hole:
        dx = handle_hole["center"][0] - center[0]
        dy = handle_hole["center"][1] - center[1]
        source = "tam lo tay cam - tam lo vong"
    else:
        pts = outer.reshape(-1, 2).astype(np.float32)
        mean, eigenvectors = cv2.PCACompute(pts, mean=None)
        vec = eigenvectors[0]
        if np.dot(vec, np.asarray(center) - mean[0]) < 0:
            vec = -vec
        dx, dy = float(vec[0]), float(vec[1])
        source = "PCA contour (lo tay cam khong tim thay)"
    angle = math.degrees(math.atan2(-dy, dx))

    annotated = bgr.copy()
    cv2.drawContours(annotated, [outer], -1, (0, 255, 0), 3)
    for i, q in enumerate(holes):
        cv2.drawContours(annotated, [q["contour"]], -1, (0, 0, 255), 2)
        cv2.circle(annotated, tuple(map(int, q["center"])), 5, (255, 0, 255), -1)
        cv2.putText(annotated, f"lo {i+1}", tuple(map(int, q["center"])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    cx, cy = map(int, center)
    length = int(math.sqrt(outer_area) * 0.55)
    ex = int(round(cx + dx / max(1e-9, math.hypot(dx, dy)) * length))
    ey = int(round(cy + dy / max(1e-9, math.hypot(dx, dy)) * length))
    cv2.circle(annotated, (cx, cy), 8, (255, 255, 0), -1)
    cv2.arrowedLine(annotated, (cx, cy), (ex, ey), (255, 0, 0), 4, tipLength=0.12)
    cv2.putText(annotated, f"X local {angle:.1f} deg", (ex + 8, ey),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
    save_image(OUTPUT_DIR / "06_contour_tam_lo_truc_X.jpg", annotated)

    with (OUTPUT_DIR / "contours.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["loai", "x_pixel", "y_pixel"])
        for kind, contour in [("outer", outer)] + [(f"hole_{i+1}", q["contour"]) for i, q in enumerate(holes)]:
            writer.writerows((kind, int(x), int(y)) for x, y in contour.reshape(-1, 2))
    info = {
        "anh_dau_vao": str(INPUT_IMAGE), "phuong_an_tot_nhat_theo_diem_hinh_hoc": best_name,
        "diem": float(score), "nguong_otsu": threshold,
        "kich_thuoc_anh": {"width": width, "height": height},
        "tam_lo_vong_px": {"x": center[0], "y": center[1]},
        "tam_lo_tay_cam_px": ({"x": handle_hole["center"][0], "y": handle_hole["center"][1]}
                               if handle_hole else None),
        "truc_X_goc_do_tu_phai_nguoc_chieu_kim_dong_ho": angle,
        "nguon_huong_truc": source,
        "cac_lo": [{"tam_px": {"x": q["center"][0], "y": q["center"][1]},
                    "dien_tich_px": q["area"]} for q in holes],
        "ghi_chu_histogram": "Mat tren uoc tinh bang phan trong cua mask; dai canh uoc tinh bang bien cua mask, khong phai phan loai mat vat ly chinh xac."
    }
    (OUTPUT_DIR / "thong_so.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Phuong an: {best_name} (score={score:.3f}); tam lo=({center[0]:.1f}, {center[1]:.1f}) px")
    print(f"Truc X ve tay cam: {angle:.2f} do ({source})")
    print(f"Ket qua: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
