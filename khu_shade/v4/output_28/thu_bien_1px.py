"""Thử dịch biên trên ảnh gốc trước khi chiếu H9 và bù chiều dày."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import do_bien_dang_v4 as v4
from geometry_v4 import ROOT, intersection, load_calibration, plane_to_pixels, project_to_top_plane
from fit_parts_v4 import circle, rectangle


def width_at_offset(corners, px, mm, distance):
    # Offset only the two long edges. Keep the two end lines fixed.
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    lines = []
    for start, edge, length in zip(corners, edges, lengths):
        normal = np.array([-edge[1], edge[0]]) / length
        if length > lengths.mean():
            sample = start + np.linspace(0, 1, 60)[:, None] * edge
            pixels = px(sample)
            tangent = pixels[-1] - pixels[0]
            outward = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
            if outward @ (pixels.mean(0) - px([corners.mean(0)])[0]) < 0:
                outward *= -1
            shifted = mm(pixels + distance * outward)
            start = shifted.mean(0)
            normal = np.linalg.svd(shifted - start, full_matrices=False)[2][-1]
        lines.append((normal, normal @ start))
    q = np.array([intersection(lines[i-1], lines[i]) for i in range(4)])
    sides = np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
    return min((sides[:2]+sides[2:])/2)


def run():
    cv2.setNumThreads(2)
    K, D, H, _, C = load_calibration()
    assert C[2] == 445
    source = OUT / "H9_anh_phoi_chi_bu_thi_sai/so_sanh.csv"
    with source.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for name in sorted({r["anh"] for r in rows}):
        image = cv2.imread(str(ROOT.parent / "anh_phoi" / (name+".jpg")))
        parts = {str(p[0]):p for p in v4.segment(image)[0]}
        for row in (r for r in rows if r["anh"]==name):
            part = parts[row["id"]]
            z = float(row["z_mm"])
            def mm(points):
                return project_to_top_plane(points,K,D,H,C,z)
            def px(points):
                return plane_to_pixels(points,K,D,H,C,z)
            original = float(row["sau_2_mm"])
            kind = row["loai"]
            if kind == "vanh_khuyen":
                hole = part[2][0]
                center = circle(mm(hole))[0]
                radial = hole - px([center])[0]
                radial /= np.linalg.norm(radial,axis=1)[:,None]
                def shifted(d):
                    return 2*circle(mm(hole+d*radial))[1]
            elif kind == "chu_nhat":
                corners = rectangle(mm(part[1]))["corners_mm"]
                def shifted(d):
                    return width_at_offset(corners,px,mm,d)
            else:
                def shifted(d):
                    return original
            assert abs(shifted(0)-original)<1e-6
            for mode,d in [("noi_1px",1),("noi_nua_px",.5),("thu_lo_1px" , -1 if kind=="vanh_khuyen" else 1),
                           ("thu_lo_nua_px",-.5 if kind=="vanh_khuyen" else .5)]:
                value = shifted(d)
                row[mode+"_mm"] = value
                std = row["chuan_2_mm"]
                err = value-float(std) if std else None
                row["e_"+mode+"_mm"] = err
                row["dat_"+mode] = int(max(abs(float(row["e_sau_1_mm"])),abs(err))<=.5) if std else None
    assert len(rows)==74
    v4.write_csv(OUT/"thu_bien_1px.csv",list(rows[0]),rows)
    for mode in ["sau","noi_1px","noi_nua_px","thu_lo_1px","thu_lo_nua_px"]:
        ok = [r for r in rows if r["chuan_2_mm"]]
        print(mode,sum(int(r["dat_"+mode]) for r in ok))
        for kind in ("vanh_khuyen","chu_nhat"):
            a=[r for r in ok if r["loai"]==kind]
            field = "e_sau_2_mm" if mode == "sau" else "e_"+mode+"_mm"
            e=[float(r[field]) for r in a]
            print(kind,sum(int(r["dat_"+mode]) for r in a),min(e),max(e))
        if mode in ("noi_1px","thu_lo_1px","thu_lo_nua_px"):
            print([(r["anh"],round(float(r["e_"+mode+"_mm"]),4)) for r in ok if r["dat_sau"]=="0"])


if __name__=="__main__":
    run()
