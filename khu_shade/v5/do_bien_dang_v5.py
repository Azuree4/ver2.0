"""Automatic measurement on the green plate using v5 geometry and v4 fits."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.measure import find_contours

from ban_v5 import (BG_H, PART_H, ROOT, Background, calibration, plane_to_pixels,
                    read_image, register, transform)
from do_bien_dang_v4 import FIELDS, HOLE_MIN, MIN_AREA, fit_component, write_csv
from geometry_v4 import project_to_top_plane

ALPHA = .424
TABLE, SHADOW, PART, UNKNOWN = 1, 2, 3, 4
PALETTE = np.uint8([[24, 24, 24], [113, 114, 18], [139, 48, 99],
                    [222, 239, 248], [30, 30, 220]])
DATA = ROOT / "anh_phoi_2912"
OUT = ROOT / "ket_qua_2912"
TYPES = {"chu_nhat": "HCN", "mo_bia": "MB", "vanh_khuyen": "VK"}
EXTRA = ["day_vanh_mm", "dai_toan_bo_mm"]


def coarse(img, raw, bg):
    """Align only the blank reference. Keep all edge samples on original pixels."""
    x, y, w, h = cv.boundingRect(raw.astype('f'))
    roi = img[y:y+h, x:x+w]
    poly = np.rint(raw - [x, y]).astype('int32')
    board = cv.fillConvexPoly(np.zeros((h, w), 'uint8'), poly, 1)
    # Leave a margin around fixtures and the origin triangle.
    board = cv.erode(board, np.ones((13, 13), 'uint8'), borderValue=0)
    cv.fillConvexPoly(board, poly[3] + np.int32([[-8, 8], [51, 8], [-8, -51]]), 0)
    ref = cv.warpPerspective(bg.image, transform(bg.corners, raw-[x, y]), (w, h))
    b, g, r = cv.split(roi.astype('f'))
    b0, g0, r0 = cv.split(ref.astype('f'))
    light = (b+g) / np.maximum(b0+g0, 40)
    green = (board > 0) & (g-r > 40)
    if green.sum() < .25 * board.sum():
        raise ValueError("Too little visible green background")
    gain = np.median(light[green])
    otsu = cv.threshold(roi[..., 2][board > 0], 0, 255, cv.THRESH_OTSU)[0]
    # A shadow darkens the green surface. Pale material increases relative red.
    contrast = r - light*r0
    neutral = (2*r > .66*(b+g)) & (contrast > 30)
    seed = (board > 0) & neutral & ((r > otsu) | (r > .52*gain*g0))
    labels = board.copy()
    dark = cv.medianBlur((light < .79*gain).astype('uint8'), 3)
    labels[(board > 0) & ~seed & (dark > 0)] = SHADOW
    return (x, y), board, labels, seed.astype('uint8'), float(otsu)


def local_levels(red, region):
    # Weighted local averages follow the moving shadow across a single part.
    count = cv.boxFilter(region.astype('f'), -1, (25, 25), normalize=False)
    total = cv.boxFilter(red*region, -1, (25, 25), normalize=False)
    return np.where(count >= 12, total/np.maximum(count, 1), np.median(red[region]))


def contours(red, own, table, offset, alpha):
    core = cv.erode(own, np.ones((5, 5), 'uint8')) > 0
    near = cv.dilate(own, np.ones((11, 11), 'uint8')) > 0
    far = cv.dilate(own, np.ones((7, 7), 'uint8')) == 0
    ring = near & far & table
    if not core.any() or not ring.any():
        raise ValueError("No reliable foreground or background")
    fg, bg = local_levels(red, core), local_levels(red, ring)
    level = bg + alpha*(fg-bg)
    field = np.where(near, red-level, -255)
    paths = []
    for c in find_contours(field, 0):
        p = c[:, ::-1] + offset
        area = cv.contourArea(p.astype('f'))
        if area >= HOLE_MIN and np.array_equal(p[0], p[-1]):
            paths.append((area, p))
    if not paths:
        raise ValueError("No closed contour")
    paths.sort(key=lambda pair: -pair[0])
    outer = paths[0][1]
    inside = [(a, p) for a, p in paths[1:]
              if cv.pointPolygonTest(outer.astype('f'), tuple(p[0]), False) > 0]
    holes = [p for a, p in inside if a > MIN_AREA]
    marks = [p for a, p in inside if a < 150]
    return outer, holes, marks, float(np.median(level[near & ~core]))


def measure(img, bg, geometry, alpha=ALPHA):
    geometry, raw, audit = register(img, geometry, bg.size)
    (x, y), board, labels, seed, otsu = coarse(img, raw, bg)
    audit.update(otsu=otsu, alpha=alpha)
    border = board - cv.erode(board, np.ones((3, 3), 'uint8'))
    n, ids, stats, _ = cv.connectedComponentsWithStats(seed)
    parts = []
    for i in range(1, n):
        u, v, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        u0, v0 = max(0, u-9), max(0, v-9)
        sl = np.s_[v0:v+h+9, u0:u+w+9]
        own = (ids[sl] == i).astype('uint8')
        offset = np.array([x+u0, y+v0])
        paths = []
        try:
            if (border[sl] & own).any():
                raise ValueError("Touches plate margin")
            red = img[y:y+board.shape[0], x:x+board.shape[1], 2][sl].astype('f')
            table = (board[sl] > 0) & (seed[sl] == 0)
            outer, holes, marks, level = contours(red, own, table, offset, alpha)
            paths = [outer, *holes, *marks]
            component = (i, outer, holes, marks, level, paths)
            row, _ = fit_component(component, *geometry, True)
            if row["loai"] == "tron_dac":
                raise ValueError("Outside the three supported shapes")
            if holes:
                row["day_vanh_mm"] = (row["d_ngoai_mm"] - row["d_trong_mm"])/2
            if row["loai"] == "mo_bia":
                points = project_to_top_plane(outer, *geometry, row["z_mm"])
                lobe = project_to_top_plane(holes[1], *geometry, row["z_mm"]).mean(0)
                axis = lobe - [row["tam_x_may_mm"], row["tam_y_may_mm"]]
                row["dai_toan_bo_mm"] = np.ptp(points @ (axis/np.linalg.norm(axis)))
            # Ignore writing on the rectangles when filling the material mask.
            if not holes:
                paths = [outer]
            polys = [np.rint((p-[x,y])*16).astype('int32') for p in paths]
            cv.fillPoly(labels, polys, PART, shift=4)
        except (ValueError, np.linalg.LinAlgError) as err:
            row = dict(component_id=i, loai="khong_xac_dinh", status=str(err))
            labels[sl][own > 0] = UNKNOWN
        parts.append((row, paths))
    mask = np.zeros(img.shape[:2], 'uint8')
    mask[y:y+board.shape[0], x:x+board.shape[1]] = labels
    audit.update(n=sum(r["status"] == "ok" for r, _ in parts),
                 rejected=sum(r["status"] != "ok" for r, _ in parts),
                 bong_pct=100*np.count_nonzero(labels == SHADOW)/int(board.sum()))
    return parts, mask, raw, geometry, audit


def preview(img, parts, mask, raw, geometry, audit, name):
    """Pair the original subpixel edges with the class map at the same scale."""
    x, y, w, h = cv.boundingRect(raw.astype('f'))
    x, y, w, h = x-18, y-18, w+36, h+36
    frame = img[y:y+h, x:x+w].copy()
    colors = PALETTE[mask[y:y+h, x:x+w]]
    start = np.array([x, y])
    gold = (40, 209, 255)
    white = (247, 247, 247)

    def label(canvas, pos, txt, color=white, scale=.54):
        cv.putText(canvas, txt, pos, cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)

    cv.polylines(frame, [np.rint(raw-start).astype('int32')], True, gold, 1, cv.LINE_AA)
    origin = plane_to_pixels([[0, 0], [18, 0], [0, 18]], *geometry, 0)
    o, a, b = np.rint(origin-start).astype(int)
    for end in (a, b):
        cv.arrowedLine(frame, o, end, gold, 2, cv.LINE_AA)
    for r, paths in parts:
        for p in paths:
            cv.polylines(frame, [np.rint((p-start)*16).astype('int32')], True,
                         (34, 54, 248), 1, cv.LINE_AA, 4)
        if r["status"] != "ok":
            if paths:
                label(frame, np.rint(paths[0].mean(0)-start).astype(int), "?", gold)
            continue
        center = np.rint([r["tam_x_px"]-x, r["tam_y_px"]-y]).astype(int)
        cv.drawMarker(frame, center, (255, 67, 27), cv.MARKER_CROSS, 13, 2)
        if r["loai"] == "chu_nhat":
            dims = f"{r['chieu_dai_mm']:.2f} x {r['chieu_rong_mm']:.2f}"
        else:
            dims = f"{r['d_ngoai_mm']:.2f} / {r['d_trong_mm']:.2f}"
        lines = [f"{TYPES[r['loai']]}  #{r['component_id']}", dims]
        if "dai_toan_bo_mm" in r:
            lines.append(f"L {r['dai_toan_bo_mm']:.2f}")
        ink = (22, 28, 31) if r["loai"] == "chu_nhat" else white
        for j, txt in enumerate(lines):
            tw = cv.getTextSize(txt, 0, .45, 1)[0][0]
            label(colors, center + [-tw//2, 5+18*j-9*(len(lines)-1)], txt, ink, .45)

    result = cv.copyMakeBorder(np.hstack((frame, colors)), 48, 40, 0, 0,
                               cv.BORDER_CONSTANT, value=(24, 24, 24))
    label(result, (18, 31), f"{name}    /    {audit['n']} phoi    /    {audit['rejected']} can kiem tra")
    label(result, (w+18, 31), "mm     HCN  dai x rong      MB, VK  D ngoai / D trong")
    mode = "UOC LUONG TU 4 CANH BAN" if audit["uoc_luong"] else "H ChArUco"
    label(result, (18, h+74), f"{mode}    /    lech goc ban {audit['lech_max_px']:.2f} px", gold)
    for j, txt in enumerate(["Nen ban", "Bong", "Phoi", "Chua ro"], 1):
        left = w + 18 + 172*(j-1)
        cv.rectangle(result, (left, h+60), (left+20, h+76), PALETTE[j].tolist(), -1)
        label(result, (left+30, h+74), txt)
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def summary(rows):
    for kind in TYPES:
        selected = [r for r in rows if r["loai"] == kind]
        for key in ["chieu_dai_mm", "chieu_rong_mm", "d_ngoai_mm", "d_trong_mm", *EXTRA]:
            values = [r[key] for r in selected if r.get(key) is not None]
            if values:
                yield dict(loai=kind, dai_luong=key, n=len(values), tb=np.mean(values),
                           sd=np.std(values, ddof=1) if len(values)>1 else None,
                           min=min(values), max=max(values))


def run(folder, out, alpha=ALPHA, bg_h=BG_H, part_h=PART_H):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len({p.stem.lower() for p in files}) != len(files) or folder.resolve() == out.resolve():
        raise ValueError("Use distinct input names and a separate output folder")
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")
    blanks = [p for p in files if p.stem.lower().startswith("bg")]
    g0, g = calibration(bg_h), calibration(part_h)
    bg = Background.build(blanks, g0)
    for sub in ["anh", "mask", "outputs"]:
        (out/sub).mkdir(exist_ok=True, parents=True)
    write_json(out/"vung_lam_viec.json", dict(xy_mm=bg.size.tolist(), h_bg=bg_h.name,
               h_phoi=part_h.name, nen=bg.measurements))
    rows, audits = [], []
    for path in files:
        audit = dict(anh=path.stem, status="ok")
        audits.append(audit)
        try:
            img = read_image(path)
            base = g0 if path in blanks else g
            parts, mask, raw, geometry, info = measure(img, bg, base, alpha)
        except (ValueError, np.linalg.LinAlgError, cv.error) as error:
            audit.update(status=str(error))
            continue
        source = (bg_h if path in blanks else part_h).stem
        if info["uoc_luong"]:
            source = "uoc_luong_4_canh"
        audit.update(info, hieu_chuan=source)
        counts = Counter(r["loai"] for r, _ in parts)
        audit.update({kind: counts[kind] for kind in TYPES})
        rows.extend(dict(anh=path.stem, hieu_chuan=source, **r) for r, _ in parts)
        image = preview(img, parts, mask, raw, geometry, audit, path.stem)
        for sub, data in [("anh", image), ("mask", mask)]:
            target = out/sub/(path.stem+".png")
            if not cv.imwrite(str(target), data):
                raise OSError(target)
        paths = {str(r["component_id"]): [p.round(4).tolist() for p in curves]
                 for r, curves in parts}
        details = dict(contours_px=paths, corners_px=raw.tolist(),
                       H=geometry[2].tolist(), C=geometry[3].tolist())
        (out/"outputs"/(path.stem+".json")).write_text(
            json.dumps(details, allow_nan=False), encoding="utf-8")
    write_csv(out/"ket_qua.csv", FIELDS+EXTRA, rows)
    keys = ("anh status hieu_chuan n rejected lech_max_px x_ban_mm y_ban_mm goc_O "
            "uoc_luong otsu alpha bong_pct").split()
    write_csv(out/"kiem_tra_anh.csv", keys+list(TYPES), audits)
    write_csv(out/"tong_hop.csv", "loai dai_luong n tb sd min max".split(), summary(rows))
    failed = sum(a["status"] != "ok" for a in audits)
    print(f"Plate {bg.size[0]:.2f} x {bg.size[1]:.2f} mm. {len(files)} images, {failed} failed.")
    print(dict(Counter(r["loai"] for r in rows)))
    print(out)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--bg-h", type=Path, default=BG_H)
    parser.add_argument("--part-h", type=Path, default=PART_H)
    args = parser.parse_args()
    raise SystemExit(bool(run(args.input, args.output, args.alpha, args.bg_h, args.part_h)))
