import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
FILES = {
    "chua_bu": ROOT / "ket_qua_anh_phoi_chua_bu" / "ket_qua.csv",
    "bu_thi_sai": ROOT / "ket_qua_anh_phoi_bu_thi_sai" / "ket_qua.csv",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


data = {name: read(path) for name, path in FILES.items()}
summary = {}
for name, rows in data.items():
    summary[name] = {
        "objects": len(rows),
        "images_with_detected_objects": len({r["anh"] for r in rows}),
        "types": dict(Counter(r["loai"] for r in rows)),
        "mean_outer_diameter_mm": mean(float(r["d_ngoai_mm"]) for r in rows if r["d_ngoai_mm"]) if any(r["d_ngoai_mm"] for r in rows) else None,
    }

indexed = {}
for mode, rows in data.items():
    counts = defaultdict(int)
    mapping = {}
    for row in rows:
        group = (row["anh"], row["loai"])
        occurrence = counts[group]
        counts[group] += 1
        mapping[(*group, occurrence)] = row
    indexed[mode] = mapping

keys = sorted(set(indexed["chua_bu"]) & set(indexed["bu_thi_sai"]))
comparison = []
for key in keys:
    a, b = indexed["chua_bu"][key], indexed["bu_thi_sai"][key]
    comparison.append({
        "anh": key[0], "loai": key[1], "instance_index_within_type": key[2] + 1,
        "x_mm_chua_bu": float(a["tam_x_may_mm"]), "y_mm_chua_bu": float(a["tam_y_may_mm"]),
        "x_mm_bu": float(b["tam_x_may_mm"]), "y_mm_bu": float(b["tam_y_may_mm"]),
        "delta_x_bu_tru_chua_bu_mm": float(b["tam_x_may_mm"]) - float(a["tam_x_may_mm"]),
        "delta_y_bu_tru_chua_bu_mm": float(b["tam_y_may_mm"]) - float(a["tam_y_may_mm"]),
        "d_ngoai_mm_chua_bu": a["d_ngoai_mm"], "d_ngoai_mm_bu": b["d_ngoai_mm"],
        "delta_d_ngoai_mm": float(b["d_ngoai_mm"]) - float(a["d_ngoai_mm"]) if a["d_ngoai_mm"] and b["d_ngoai_mm"] else None,
    })

with (ROOT / "so_sanh_anh_phoi_hai_che_do.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(comparison[0]) if comparison else ["anh", "loai"])
    writer.writeheader()
    writer.writerows(comparison)

payload = {"input_image_count": len(list((ROOT.parent / "anh_phoi").glob("*.jpg"))), "modes": summary, "matched_objects": len(comparison)}
(ROOT / "summary_anh_phoi_v3.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
report = f'''# Chạy bộ anh_phoi với H v3 từ anh_tim_H

- H fit từ `anh_tim_H.jpg`, ChArUco 10×7 ô, kích thước thực 252×175 mm, marker 18 mm; K/D giữ nguyên.
- Gốc O lấy từ giao cạnh trái/cạnh đáy tấm xanh trong `raw/nen.jpg` theo cách `demo_phoi`; chiều cao camera bù thị sai là 445 mm.
- Đầu vào: {payload['input_image_count']} ảnh trong `../anh_phoi/`.
- Chưa bù: {summary['chua_bu']['objects']} đối tượng trong {summary['chua_bu']['images_with_detected_objects']} ảnh; loại {summary['chua_bu']['types']}; đường kính ngoài trung bình trên các đối tượng tròn {summary['chua_bu']['mean_outer_diameter_mm']:.4f} mm.
- Đã bù thị sai: {summary['bu_thi_sai']['objects']} đối tượng trong {summary['bu_thi_sai']['images_with_detected_objects']} ảnh; đường kính ngoài trung bình trên các đối tượng tròn {summary['bu_thi_sai']['mean_outer_diameter_mm']:.4f} mm.
- Đối tượng ghép cặp giữa hai chế độ: {len(comparison)}.

CSV nằm trong `ket_qua_anh_phoi_chua_bu/` và `ket_qua_anh_phoi_bu_thi_sai/`; bảng đối chiếu là `so_sanh_anh_phoi_hai_che_do.csv`.
'''
(ROOT / "report_anh_phoi_v3.md").write_text(report, encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=True))
