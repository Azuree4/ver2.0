"""Check whether the local subpixel isophote threshold moves the fitted edge inward."""
import csv
from pathlib import Path

import cv2
import numpy as np
from skimage.measure import find_contours

import do_bien_dang_v3 as pipeline
from pixel_to_machine import pixel_to_machine

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / "raw"
OUT = ROOT / "audit_edge_threshold_sensitivity.csv"
OFFSETS = (-12, -8, -4, 0, 4, 8, 12)
rows = []

for path in sorted(RAW.glob("CIR_P??_R1.jpg")):
    img = cv2.imread(str(path))
    C = pipeline.channel(img, "R")
    bm = pipeline.board_mask(img)
    sample = C[bm > 0].astype(np.uint8).reshape(-1, 1)
    T0, _ = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = ((C > T0) & (bm > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < pipeline.MIN_AREA:
            continue
        pad = 8
        x0, y0 = max(0, x-pad), max(0, y-pad)
        x1, y1 = min(C.shape[1], x+w+pad), min(C.shape[0], y+h+pad)
        sub = C[y0:y1, x0:x1]
        own = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        near = cv2.dilate(own, np.ones((11, 11), np.uint8)) > 0
        far = cv2.dilate(own, np.ones((7, 7), np.uint8)) == 0
        core = cv2.erode(own, np.ones((5, 5), np.uint8)) > 0
        base_T = (np.median(sub[core]) + np.median(sub[near & far])) / 2
        s2 = np.where(near, sub, sub.min())
        for offset in OFFSETS:
            contours = []
            for contour in find_contours(s2, base_T + offset):
                p = contour[:, ::-1] + [x0, y0]
                q = p - p[0]
                a = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
                if a >= pipeline.HOLE_MIN:
                    contours.append((a, p))
            if not contours:
                continue
            contours.sort(key=lambda z: -z[0])
            circle = pipeline.fit_circle(contours[0][1])
            rows.append({"image": path.stem, "threshold_base": float(base_T), "threshold_offset": offset,
                         "threshold_used": float(base_T + offset), "diameter_px": float(2*circle[2]),
                         "fit_rms_px": float(circle[3]), "inlier_ratio": float(circle[4]),
                         "component_area_px": int(area)})
        break

with OUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

for offset in OFFSETS:
    vals = np.array([r["diameter_px"] for r in rows if r["threshold_offset"] == offset])
    print(f"offset {offset:+}: n={len(vals)} mean_D_px={vals.mean():.4f} median_D_px={np.median(vals):.4f}")
