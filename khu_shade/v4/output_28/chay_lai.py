"""Measure both archived datasets with H9 and the matched H3 control."""
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import do_bien_dang_v4 as v4
import summarize_v4 as report
from do_bien_dang_v3 import load_calibration as historical
from geometry_v4 import (ROOT, load_calibration, read_json, plate_samples, plate_corners,
                         marker_origin, register_origin, origin_record)


def run(dataset):
    K, D, H, size, C = load_calibration()
    old_k, old_d, old_h, _, old_c = historical()
    old_c[2] = C[2]
    setups = {"H9": (K, D, H, C), "H3_control": (old_k, old_d, old_h, old_c)}
    background = cv2.imread(str(ROOT.parent / "raw/nen.jpg"))
    references = {
        "H9": np.array(read_json(ROOT / "homography_machine.json")["registration"]["plate_corners_raw_px"]),
        "H3_control": plate_corners(plate_samples(background)),
    }
    results = {}
    for setup in setups:
        for mode in report.MODES:
            dest = OUT / setup / f"ket_qua_{dataset}_{mode}"
            dest.mkdir(parents=True, exist_ok=True)
            results[setup, mode] = (dest, [], [])
    for file in sorted((ROOT.parent / dataset).glob("*.jpg")):
        image = cv2.imread(str(file))
        assert image.shape[1::-1] == size, file
        corners = plate_corners(plate_samples(image))
        marker = marker_origin(image, corners[3])
        if marker is None:
            raise ValueError(f"Missing white origin marker in {file}")
        drift = {name+"_max_px": np.linalg.norm(corners-ref, axis=1).max() for name, ref in references.items()}
        assert drift["H3_control_max_px"] <= v4.SETUP_TOL_PX, file
        components, otsu = v4.segment(image)
        for (setup, mode), (dest, rows, audit) in results.items():
            geometry = register_origin(setups[setup], marker)
            registration = origin_record(marker, geometry)
            top = mode == "bu_thi_sai"
            parts = [v4.fit_component(part, *geometry, top) for part in components]
            rows.extend(dict(anh=file.stem, hieu_chuan=setup, **record) for record, _ in parts)
            audit.append(dict(anh=file.stem, status="processed", hieu_chuan=setup, **drift,
                              khop_moc=drift[setup+"_max_px"] <= v4.SETUP_TOL_PX, otsu=otsu, n=len(parts),
                              **registration))
            if setup == "H9" and top and parts:
                origin = [registration["O_x_px"], registration["O_y_px"]]
                preview = v4.debug_image(image, parts, origin, f"H9 / Cz={C[2]:g} mm / parallax")
                if not cv2.imwrite(str(dest / (file.stem+"_ketqua.png")), preview, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                    raise OSError(file)
    for (setup, mode), (dest, rows, audit) in results.items():
        v4.write_csv(dest / "ket_qua.csv", v4.FIELDS, rows)
        v4.write_csv(dest / "kiem_tra_anh.csv", list(audit[0]), audit)
        print(dataset, setup, mode, len(audit), len(rows), flush=True)
    for setup in setups:
        report.ROOT = OUT / setup
        report.summarize(dataset)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    for dataset in ("raw", "anh_phoi"):
        run(dataset)

