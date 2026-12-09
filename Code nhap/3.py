"""Tach phoi tu anh 3.png (hoac 3.jpg neu chua co PNG), thu nhieu mat na va luu ket qua tung giai doan.

Can cai dat: opencv-python, numpy. Chay: python "Code nhap/3.py"
Anh mac dinh nam o thu muc cha cua file nay; co the doi INPUT_IMAGE ben duoi.
"""
from pathlib import Path
import csv
import json
import math

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_IMAGE = SCRIPT_DIR.parent / "3.png"
if not INPUT_IMAGE.exists():
    INPUT_IMAGE = SCRIPT_DIR.parent / "3.jpg"
OUTPUT_DIR = SCRIPT_DIR / "ket_qua_3"


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Khong ghi duoc anh: {path}")


def clean_mask(mask, close_size=9):
    """Lam kin khe nho va bo nhieu, giu lai cac lo nam trong phoi."""
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)


def extract_shape(mask):
    contours, hierarchy = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hierarchy = hierarchy[0]
    outer_index = max((i for i, h in enumerate(hierarchy) if h[3] == -1),
                      key=lambda i: cv2.contourArea(contours[i]), default=-1)
    if outer_index < 0:
        return None
    outer = contours[outer_index]
    outer_area = cv2.contourArea(outer)
    if outer_area <= 0:
        return None
    holes = []
    for i, contour in enumerate(contours):
        if hierarchy[i][3] == outer_index:
            area = cv2.contourArea(contour)
            if area > 0:
                m = cv2.moments(contour)
                if m["m00"]:
                    holes.append({"index": i, "contour": contour, "area": area,
                                  "center": (m["m10"] / m["m00"], m["m01"] / m["m00"])})
    return outer, holes, outer_area


def score_candidate(mask, image_area):
    """Diem heuristic: phoi lien thong, dung kich thuoc, co 2-3 lo ben trong."""
    shape = extract_shape(mask)
    if shape is None:
        return -1e9, None
    outer, holes, outer_area = shape
    ratio = outer_area / image_area
    if ratio < 0.015 or ratio > 0.85:
        return -1e9, shape
    # Phat hien phoi rieng le: mat na gan day va co so lo hop ly duoc uu tien.
    hole_score = 1.0 if 2 <= len(holes) <= 4 else max(0.0, 1.0 - abs(len(holes) - 3) * 0.25)
    x, y, w, h = cv2.boundingRect(outer)
    fill = outer_area / max(1, w * h)
    score = 2.0 * min(ratio / 0.10, 1.0) + 1.5 * hole_score + min(fill, 0.8)
    score -= max(0, len(holes) - 6) * 0.35
    return score, shape


def make_candidates(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Pham vi mau vang trong HSV, va kenh b* trong Lab (vang co b* cao).
    for sat_min in (35, 55, 75, 95):
        for val_min in (120, 145, 165):
            mask = cv2.inRange(hsv, np.array([12, sat_min, val_min]), np.array([42, 255, 255]))
            yield f"hsv_s{sat_min}_v{val_min}", clean_mask(mask)
    for b_min in (135, 145, 155, 165, 175):
        mask = cv2.inRange(lab, np.array([0, 0, b_min]), np.array([255, 255, 255]))
        yield f"lab_b{b_min}", clean_mask(mask)
    # Otsu va adaptive de co phuong an doi chieu voi nguong mau.
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield "gray_otsu", clean_mask(otsu)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 51, -5)
    yield "gray_adaptive", clean_mask(adaptive)


def main():
    if not INPUT_IMAGE.exists():
        raise FileNotFoundError(f"Khong tim thay anh dau vao: {INPUT_IMAGE}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(INPUT_IMAGE))
    if bgr is None:
        raise ValueError(f"Khong doc duoc anh: {INPUT_IMAGE}")
    h, w = bgr.shape[:2]
    write_image(OUTPUT_DIR / "00_anh_goc.jpg", bgr)

    previews = []
    candidates = []
    for name, mask in make_candidates(bgr):
        score, shape = score_candidate(mask, h * w)
        write_image(OUTPUT_DIR / "thu_nghiem" / f"{name}.png", mask)
        preview = bgr.copy()
        if shape:
            cv2.drawContours(preview, [shape[0]], -1, (0, 255, 0), 3)
            for hole in shape[1]:
                cv2.drawContours(preview, [hole["contour"]], -1, (0, 0, 255), 2)
        cv2.putText(preview, f"{name} score={score:.2f}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv2.LINE_AA)
        previews.append((name, preview))
        candidates.append((score, name, mask, shape))

    # Anh ghep giup so sanh nhanh toan bo cac cach tach nen.
    thumb_w = min(420, w)
    thumb_h = max(1, int(h * thumb_w / w))
    tiles = []
    for name, preview in previews:
        thumb = cv2.resize(preview, (thumb_w, thumb_h))
        cv2.putText(thumb, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 0, 255), 2, cv2.LINE_AA)
        tiles.append(thumb)
    cols = 3
    rows = [cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    row_width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, row_width-r.shape[1], cv2.BORDER_CONSTANT)
            for r in rows]
    write_image(OUTPUT_DIR / "01_so_sanh_phuong_an.jpg", cv2.vconcat(rows))

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_name, best_mask, best_shape = candidates[0]
    if best_score <= -1e8 or best_shape is None:
        raise RuntimeError("Khong tim duoc mat na phoi hop le. Hay dieu chinh cac nguong mau.")
    outer, holes, outer_area = best_shape
    write_image(OUTPUT_DIR / "02_mat_na_nhi_phan_tot_nhat.png", best_mask)

    # Cac lo duoc loc theo dien tich; lo lon nhat la lo vong, lo tiep theo la tay cam.
    valid_holes = [hole for hole in holes if hole["area"] >= outer_area * 0.001]
    valid_holes.sort(key=lambda item: item["area"], reverse=True)
    if not valid_holes:
        raise RuntimeError("Da tach phoi nhung khong tim thay lo ben trong.")
    main_hole = valid_holes[0]
    handle_hole = None
    if len(valid_holes) >= 2:
        # Tay cam nho hon lo vong; uu tien lo co dien tich tu 3% den 75% lo lon.
        options = [q for q in valid_holes[1:] if 0.03 <= q["area"] / main_hole["area"] <= 0.75]
        if options:
            handle_hole = max(options, key=lambda q: q["area"])

    m = cv2.moments(main_hole["contour"])
    hole_center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    if handle_hole is not None:
        handle_center = handle_hole["center"]
        dx, dy = handle_center[0] - hole_center[0], handle_center[1] - hole_center[1]
        axis_angle_deg = math.degrees(math.atan2(-dy, dx))  # toa do anh co truc y huong xuong
        axis_source = "tam lo tay cam - tam lo vong"
    else:
        # Du phong: huong ve phia dau hep tren than phoi theo truc PCA cua contour.
        pts = outer.reshape(-1, 2).astype(np.float32)
        mean, eigenvectors = cv2.PCACompute(pts, mean=None)
        vec = eigenvectors[0]
        center_xy = tuple(mean[0])
        # Chon dau PCA gan tam lo lon hon (lo vong nam trong than phoi).
        direction = np.array(hole_center) - np.array(center_xy)
        if float(np.dot(vec, direction)) < 0:
            vec = -vec
        handle_center = (hole_center[0] + vec[0] * 0.35 * math.sqrt(outer_area),
                         hole_center[1] + vec[1] * 0.35 * math.sqrt(outer_area))
        dx, dy = vec[0], vec[1]
        axis_angle_deg = math.degrees(math.atan2(-dy, dx))
        axis_source = "PCA du phong (khong nhan dien duoc lo tay cam)"

    annotated = bgr.copy()
    cv2.drawContours(annotated, [outer], -1, (0, 255, 0), 4)
    for hole in holes:
        cv2.drawContours(annotated, [hole["contour"]], -1, (0, 0, 255), 3)
        cx, cy = map(int, hole["center"])
        cv2.circle(annotated, (cx, cy), 8, (255, 0, 255), -1)
    cx, cy = map(int, hole_center)
    cv2.circle(annotated, (cx, cy), 12, (255, 255, 0), -1)
    cv2.putText(annotated, "tam lo vong", (cx + 12, cy), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 0), 2, cv2.LINE_AA)
    length = int(math.sqrt(outer_area) * 0.7)
    end_x = int(round(hole_center[0] + math.cos(math.radians(axis_angle_deg)) * length))
    end_y = int(round(hole_center[1] - math.sin(math.radians(axis_angle_deg)) * length))
    cv2.arrowedLine(annotated, (cx, cy), (end_x, end_y), (255, 0, 0), 5, tipLength=0.12)
    cv2.putText(annotated, f"X local {axis_angle_deg:.1f} deg", (end_x + 8, end_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
    write_image(OUTPUT_DIR / "03_duong_bao_tam_lo_va_truc_X.jpg", annotated)

    # Luu toa do cac contour va thong so de dung lai trong cac buoc xu ly tiep theo.
    contour_rows = []
    for kind, contour in [("outer", outer)] + [(f"hole_{i+1}", q["contour"])
                                                for i, q in enumerate(holes)]:
        for point in contour.reshape(-1, 2):
            contour_rows.append((kind, int(point[0]), int(point[1])))
    with (OUTPUT_DIR / "duong_bao.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["loai", "x_pixel", "y_pixel"])
        writer.writerows(contour_rows)
    data = {
        "anh_dau_vao": str(INPUT_IMAGE), "phuong_an_tot_nhat": best_name,
        "diem": float(best_score), "kich_thuoc_anh": {"width": w, "height": h},
        "tam_lo_vong_px": {"x": hole_center[0], "y": hole_center[1]},
        "tam_lo_tay_cam_px": ({"x": handle_center[0], "y": handle_center[1]}
                               if handle_hole is not None else None),
        "truc_X_goc_do_tu_phai_nguoc_chieu_kim_dong_ho": axis_angle_deg,
        "nguon_huong_truc": axis_source,
        "cac_lo": [{"tam_px": {"x": q["center"][0], "y": q["center"][1]},
                    "dien_tich_px": q["area"]} for q in holes],
    }
    (OUTPUT_DIR / "thong_so.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(f"Phuong an tot nhat: {best_name} (score={best_score:.3f})")
    print(f"Tam lo vong (px): ({hole_center[0]:.1f}, {hole_center[1]:.1f})")
    print(f"Truc X huong tay cam: {axis_angle_deg:.2f} do; {axis_source}")
    print(f"Da luu cac giai doan tai: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()


