"""Validated fits of subpixel contours expressed in machine mm."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3"))
from do_bien_dang_v3 import fit_circle, fit_line_ransac

from geometry_v4 import intersection

CIRCLE_TOL_MM = .24
LINE_TOL_MM = .60


def rectangle(points):
    box = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32))).astype(float)
    tangents = np.roll(box, -1, axis=0) - box
    sizes = np.linalg.norm(tangents, axis=1)
    if sizes.min() < 2 * LINE_TOL_MM:
        raise ValueError("degenerate rectangle")
    tangents /= sizes[:, None]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    groups = np.abs(points @ normals.T - (box * normals).sum(1)).argmin(axis=1)
    lines, ratios, errors = [], [], []
    for i in range(4):
        p = points[groups == i]
        n, c, _ = fit_line_ransac(p, tol=LINE_TOL_MM, seed=31 + i)
        e = np.abs(p @ n - c)
        ok = e < LINE_TOL_MM
        if ok.sum() < 3 or ok.mean() < .80 or np.ptp(p[ok] @ tangents[i]) < .8 * sizes[i]:
            raise ValueError("insufficient edge support")
        ratios.append(float(ok.mean()))
        errors.extend(e[ok])
        lines.append((n, c))
    corners = np.array([intersection(lines[i-1], lines[i]) for i in range(4)])
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    unit = edges / lengths[:, None]
    if (not cv2.isContourConvex(corners.astype(np.float32))
            or np.max(np.abs((unit * np.roll(unit, -1, axis=0)).sum(1))) > np.sin(np.deg2rad(5))
            or np.any((unit * np.roll(unit, 2, axis=0)).sum(1) > -np.cos(np.deg2rad(5)))):
        raise ValueError("invalid rectangle angles")
    sides = (lengths[:2] + lengths[2:]) / 2
    j = int(np.argmax(sides))
    direction = unit[j] - unit[j + 2]
    if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
        direction *= -1
    return dict(loai="chu_nhat", center=corners.mean(0), corners_mm=corners,
                direction=direction if abs(sides[0] - sides[1]) > LINE_TOL_MM else None,
                chieu_dai_mm=max(sides), chieu_rong_mm=min(sides), edge_ratios=ratios,
                inlier_outer=len(errors) / len(points), rms_mm=np.sqrt(np.mean(np.square(errors))))


def circle(points):
    x, y, r, rms, ratio = fit_circle(points, tol=CIRCLE_TOL_MM)
    if not np.isfinite([x, y, r, rms, ratio]).all() or r <= 0:
        raise ValueError("invalid circle")
    return np.array([x, y]), r, rms, ratio


def fit_part(outer, holes, marks):
    center, radius, rms, ratio = circle(outer)
    if len(holes) == 0 and ratio <= .90:
        return rectangle(outer)
    result = dict(loai="tron_dac", center=center, direction=None, inlier_outer=ratio,
                  rms_mm=rms, d_ngoai_mm=2 * radius, outer_circle=(center, radius))
    if not holes:
        return result
    ci, ri, rms_i, ratio_i = circle(holes[0])
    if ratio_i <= .90 or ri + np.linalg.norm(ci - center) >= radius:
        raise ValueError("invalid circular bore or containment")
    if ratio > .90 and len(holes) == 1:
        result.update(loai="vanh_khuyen", center=(center + ci) / 2)
    elif .50 <= ratio <= .90 and len(holes) == 2:
        # Main annulus with a perforated outer lobe in the V4 opener.
        if np.linalg.norm(holes[1].mean(0) - ci) <= radius:
            raise ValueError("missing outer lobe")
        result.update(loai="mo_bia", center=ci)
    else:
        raise ValueError("unsupported outer contour / hole topology")
    result.update(inlier_inner=ratio_i, rms_inner_mm=rms_i, d_trong_mm=2*ri, inner_circle=(ci, ri))
    if len(marks) == 1:
        m = cv2.moments(marks[0].astype(np.float32))
        if m["m00"]:
            delta = np.array([m["m10"], m["m01"]]) / m["m00"] - result["center"]
            if np.linalg.norm(delta) > CIRCLE_TOL_MM:
                result["direction"] = -delta if result["loai"] == "mo_bia" else delta
    return result
