"""Export subpixel contours and machine-frame pose for the archived H9 run."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from geometry_v4 import ROOT, load_calibration, project_to_top_plane
from do_bien_dang_v4 import segment, fit_component, write_csv


def main():
    cv2.setNumThreads(2)
    K, D, H, size, C = load_calibration()
    dest = ROOT / "output_28/H9_anh_phoi_chi_bu_thi_sai"
    with (dest / "ket_qua.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = {(r["anh"],r["component_id"]):r for r in csv.DictReader(stream)}
    folder = dest / "bien"
    folder.mkdir(exist_ok=True)
    rows = []
    for name in sorted({key[0] for key in saved}):
        img = cv2.imread(str(ROOT.parent / "anh_phoi" / (name+".jpg")))
        if img is None or img.shape[1::-1] != size:
            raise ValueError(name)
        components, _ = segment(img)
        for part in components:
            idx, outer, holes, marks, threshold, contours = part
            result, overlay = fit_component(part, K, D, H, C, True)
            reference = saved[name,str(idx)]
            for field in ("tam_x_may_mm","tam_y_may_mm","goc_may_do","d_ngoai_mm",
                          "d_trong_mm","chieu_dai_mm","chieu_rong_mm"):
                if reference[field]:
                    np.testing.assert_allclose(result[field], float(reference[field]), atol=1e-5, rtol=0)
            z = result["z_mm"]
            def project(points):
                return project_to_top_plane(points,K,D,H,C,z)
            data = {"anh":name,"component_id":int(idx),"loai":result["loai"],"z_mm":z,
                    "tam_px":[result["tam_x_px"],result["tam_y_px"]],
                    "tam_mm":[result["tam_x_may_mm"],result["tam_y_may_mm"]],
                    "goc_may_do":result.get("goc_may_do"),
                    "se2":json.loads(result["se2"]) if result.get("se2") else None,
                    "bien":[]}
            if overlay["corners"] is not None:
                data["dinh_mm"] = project(overlay["corners"]).tolist()
            for pts in contours:
                kind = "ngoai" if pts is outer else "lo" if any(pts is h for h in holes) else "dau" if any(pts is m for m in marks) else "khac"
                data["bien"].append(dict(vai_tro=kind,uv_px=pts.tolist(),xy_mm=project(pts).tolist()))
            target = folder / f"{name}_{idx}.json"
            target.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
            rows.append(dict(anh=name,component_id=idx,loai=result["loai"],X_mm=data["tam_mm"][0],
                             Y_mm=data["tam_mm"][1],goc_may_do=data["goc_may_do"],
                             so_bien=len(contours),file="bien/"+target.name))
    if len(rows) != len(saved):
        raise ValueError("Component count changed")
    write_csv(dest/"tam_goc_bien.csv",list(rows[0]),rows)
    print(len(rows), "components checked")


if __name__ == "__main__":
    main()
