"""Compare the same v3 pixel-circle fits under H0 and H3 mappings."""
import csv
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
H0_PATH = ROOT.parents[1] / "demo_1214" / "pixel_to_machine.py"
spec = importlib.util.spec_from_file_location("pixel_to_machine_h0", H0_PATH)
h0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h0)


def mapped_circle_diameter(mapper, center, radius, angles):
    points = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    mapped = mapper(points)
    centroid = mapped.mean(axis=0)
    return float(2.0 * np.mean(np.linalg.norm(mapped - centroid, axis=1)))


rows = list(csv.DictReader((ROOT / "ket_qua_raw_chua_bu" / "ket_qua.csv").open(encoding="utf-8-sig")))
angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
output = []
for row in rows:
    center = np.array([float(row["tam_x_px"]), float(row["tam_y_px"])])
    radius = float(row["d_ngoai_px"]) / 2
    d_v3 = mapped_circle_diameter(__import__("pixel_to_machine").pixel_to_machine, center, radius, angles)
    d_h0 = mapped_circle_diameter(h0.pixel_to_machine, center, radius, angles)
    output.append({
        "anh": row["anh"], "d_fit_px": 2 * radius,
        "d_mm_H3": d_v3, "d_mm_H0_same_pixel_fit": d_h0,
        "delta_H0_minus_H3_mm": d_h0 - d_v3,
        "error_H3_vs_41.9125_mm": d_v3 - 41.9125,
        "error_H0_vs_41.9125_mm": d_h0 - 41.9125,
        "fit_rms_px": float(row["rms_px"]),
    })

out_path = ROOT / "audit_diameter_mapping.csv"
with out_path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)

for key in ("d_fit_px", "d_mm_H3", "d_mm_H0_same_pixel_fit", "delta_H0_minus_H3_mm", "error_H3_vs_41.9125_mm", "error_H0_vs_41.9125_mm", "fit_rms_px"):
    values = np.array([r[key] for r in output])
    print(f"{key}: mean={values.mean():.5f}, median={np.median(values):.5f}, min={values.min():.5f}, max={values.max():.5f}")
