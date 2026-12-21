import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
MODES = {
    "chua_bu": ROOT / "ket_qua_raw_chua_bu" / "ket_qua.csv",
    "bu_thi_sai": ROOT / "ket_qua_raw_bu_thi_sai" / "ket_qua.csv",
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows):
    return {
        "rows": len(rows),
        "unique_images_with_parts": len({r["anh"] for r in rows}),
        "types": dict(Counter(r["loai"] for r in rows)),
        "mean_outer_diameter_mm": mean(float(r["d_ngoai_mm"]) for r in rows if r["d_ngoai_mm"]),
        "mean_center_x_mm": mean(float(r["tam_x_may_mm"]) for r in rows),
        "mean_center_y_mm": mean(float(r["tam_y_may_mm"]) for r in rows),
    }


data = {name: read_rows(path) for name, path in MODES.items()}
summaries = {name: summarize(rows) for name, rows in data.items()}
by_mode = {
    name: {(r["anh"], r["loai"]): r for r in rows}
    for name, rows in data.items()
}
keys = sorted(set(by_mode["chua_bu"]) & set(by_mode["bu_thi_sai"]))
comparison = []
for key in keys:
    a, b = by_mode["chua_bu"][key], by_mode["bu_thi_sai"][key]
    comparison.append({
        "anh": key[0], "loai": key[1],
        "x_mm_chua_bu": a["tam_x_may_mm"], "y_mm_chua_bu": a["tam_y_may_mm"],
        "x_mm_bu": b["tam_x_may_mm"], "y_mm_bu": b["tam_y_may_mm"],
        "delta_x_bu_tru_chua_bu_mm": float(b["tam_x_may_mm"]) - float(a["tam_x_may_mm"]),
        "delta_y_bu_tru_chua_bu_mm": float(b["tam_y_may_mm"]) - float(a["tam_y_may_mm"]),
        "d_ngoai_mm_chua_bu": a["d_ngoai_mm"], "d_ngoai_mm_bu": b["d_ngoai_mm"],
        "delta_d_ngoai_mm": (float(b["d_ngoai_mm"]) - float(a["d_ngoai_mm"])) if a["d_ngoai_mm"] and b["d_ngoai_mm"] else None,
    })

with (ROOT / "so_sanh_hai_che_do.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(comparison[0]) if comparison else [])
    writer.writeheader()
    writer.writerows(comparison)

summary = {"input_raw_files": 126, "modes": summaries, "matched_rows": len(comparison)}
(ROOT / "summary_raw_v3.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
dx = [abs(r["delta_x_bu_tru_chua_bu_mm"]) for r in comparison]
dy = [abs(r["delta_y_bu_tru_chua_bu_mm"]) for r in comparison]
disp = [((r["delta_x_bu_tru_chua_bu_mm"] ** 2 + r["delta_y_bu_tru_chua_bu_mm"] ** 2) ** 0.5) for r in comparison]
report = f'''# Kết quả chạy bộ raw bằng hiệu chuẩn v3

- Pipeline phân đoạn/fit giữ theo v2; đầu vào là ảnh gốc trong `../raw/`, K/D giữ nguyên và dùng H v3.
- Pitch vật lý dùng 252×175 mm cho bảng 10×7 ô (25,2×25,0 mm/ô); marker ChArUco 18 mm. Số đo span nội bộ cũ được lưu để đối chiếu, không còn đặt scale.
- Gốc O lấy theo giao cạnh trái/cạnh đáy tấm xanh trong `../raw/nen.jpg`, theo cách làm của `demo_phoi`, tức góc vuông tại miếng tam giác trắng. H đã dịch đăng ký theo giao điểm đo được `{json.loads((ROOT / 'homography_machine.json').read_text(encoding='utf-8'))['registration']['green_plate_origin_before_registration_mm']} mm` trong frame trước đăng ký.
- Pose bù thị sai dùng khoảng cách camera–mặt bàn đo là 445 mm.
- H mới chiếu ngược O về raw pixel {json.loads((ROOT / 'homography_machine.json').read_text(encoding='utf-8'))['registration']['machine_origin_inverse_projected_raw_px']}.
- Chạy chưa bù: `ket_qua_raw_chua_bu/ket_qua.csv` và PNG cùng tên ảnh.
- Chạy bù thị sai: `ket_qua_raw_bu_thi_sai/ket_qua.csv` và PNG cùng tên ảnh.
- Chế độ bù dùng ray-plane correction với tâm camera từ `camera_pose_v3.json`; độ dày là 2,0 mm cho chi tiết tròn và 2,7 mm cho chi tiết chữ nhật (theo logic v2).
- Tổng ảnh raw: 126; mỗi CSV có {summaries['chua_bu']['rows']} dòng phôi, {summaries['chua_bu']['unique_images_with_parts']} ảnh có phôi. Ảnh nền không có phôi nên không tạo dòng CSV.
- Số dòng khớp để so sánh: {len(comparison)}.
- Độ dịch chuyển tâm do bù thị sai: median {median(disp):.4f} mm, mean {mean(disp):.4f} mm, max {max(disp):.4f} mm.
- |ΔX| median/max: {median(dx):.4f}/{max(dx):.4f} mm; |ΔY| median/max: {median(dy):.4f}/{max(dy):.4f} mm.

CSV đối chiếu theo từng ảnh nằm tại `so_sanh_hai_che_do.csv`; số liệu tổng nằm trong `summary_raw_v3.json`. Bù thị sai chỉ ảnh hưởng các tọa độ và kích thước quy đổi mm; pixel, phân đoạn và fit biên giữ cùng thuật toán v2.
'''
(ROOT / "report_raw_v3.md").write_text(report, encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=True))
