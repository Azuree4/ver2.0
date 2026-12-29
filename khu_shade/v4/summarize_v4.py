"""Compare matched observations by setup, source component and capture position."""
import csv
import re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from do_bien_dang_v4 import write_csv
from geometry_v4 import ROOT, save_json

MODES = ("chua_bu", "bu_thi_sai")
DIMENSIONS = ("d_ngoai_mm", "d_trong_mm", "chieu_dai_mm", "chieu_rong_mm")
FIELDS = ("tam_x_may_mm", "tam_y_may_mm", *DIMENSIONS)
REFERENCE = ROOT.parents[1] / "demo_1214/phoi_tron/notes/do_duong_kinh.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def error_stats(values, reference):
    if reference is None:
        return {}
    e = np.asarray(values) - reference
    return dict(reference_mm=reference, bias_mm=float(e.mean()), mae_mm=float(abs(e).mean()),
                rmse_mm=float(np.sqrt(np.mean(e**2))), max_abs_mm=float(abs(e).max()))


def stats(values):
    return dict(n=len(values), mean_mm=float(np.mean(values)),
                sd_mm=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def positions(group, field, ref):
    by_position = defaultdict(list)
    for r in group:
        m = re.fullmatch(r"(?:CIR|MB|REC|RNG)_P(\d+)(?:_R\d+)?", r["anh"])
        if m:
            by_position[int(m[1])].append(float(r[field]))
    rows = []
    for p, values in sorted(by_position.items()):
        rows.append(dict(P=f"P{p:02d}", **stats(values), **error_stats(values, ref)))
    return rows


def paired_csv(dataset, modes):
    keys = lambda r: (r["anh"], r["hieu_chuan"], r["component_id"])
    before, after = ({keys(r): r for r in modes[m]} for m in MODES)
    pairs = []
    for key in sorted(before.keys() | after.keys()):
        a, b = before.get(key, {}), after.get(key, {})
        row = dict(zip(("anh", "hieu_chuan", "component_id"), key))
        row.update(loai_chua_bu=a.get("loai"), loai_bu=b.get("loai"))
        for f in FIELDS:
            x, y = a.get(f), b.get(f)
            row.update({f+"_chua_bu":x, f+"_bu":y, f+"_delta":float(y)-float(x) if x and y else None})
        pairs.append(row)
    fields = ["anh", "hieu_chuan", "component_id", "loai_chua_bu", "loai_bu"]
    fields += [f+"_"+s for f in FIELDS for s in ("chua_bu", "bu", "delta")]
    write_csv(ROOT / f"so_sanh_{dataset}_hai_che_do.csv", fields, pairs)


def disk_grid(detail, modes):
    """One row per setup and physical position, including both measurement modes."""
    grid = {}
    for r in detail:
        if r["loai"] != "tron_dac":
            continue
        row = grid.setdefault((r["hieu_chuan"], r["P"]), dict(hieu_chuan=r["hieu_chuan"], P=r["P"]))
        suffix = "0" if r["che_do"] == MODES[0] else "1"
        if r["dai_luong"] == "d_ngoai_mm":
            row.update({"D"+suffix: r["mean_mm"], "sdD"+suffix: r["sd_mm"], "n"+suffix: r["n"],
                        "Dref": r.get("reference_mm")})
            for key in ("bias_mm", "mae_mm", "rmse_mm", "max_abs_mm"):
                row[key+"_"+suffix] = r.get(key)
        else:
            axis = {"tam_x_may_mm": "x", "tam_y_may_mm": "y"}.get(r["dai_luong"])
            if axis:
                tag = axis if suffix == "0" else axis+"_bu"
                row.update({tag:r["mean_mm"], "sd"+tag:r["sd_mm"]})
    pixels = defaultdict(list)
    for r in modes[MODES[0]]:
        m = re.fullmatch(r"CIR_(P\d+)_R\d+", r["anh"])
        if m and r["loai"] == "tron_dac" and r["status"] == "ok":
            pixels[r["hieu_chuan"], m[1]].append(float(r["d_ngoai_px"]))
    for key, row in grid.items():
        if pixels[key]:
            row["Dpx"] = np.mean(pixels[key])
    header = "P hieu_chuan x y Dpx D0 D1 Dref n0 n1 sdD0 sdD1 sdx sdy x_bu y_bu sdx_bu sdy_bu".split()
    header += [f"{f}_{i}" for i in (0, 1) for f in ("bias_mm", "mae_mm", "rmse_mm", "max_abs_mm")]
    write_csv(ROOT / "sai_so_25_vi_tri.csv", header, [grid[k] for k in sorted(grid)])


def summarize(dataset):
    caliper = [float(r["duong_kinh_mm"]) for r in read_csv(REFERENCE) if r["lan_do"].isdigit()]
    ref_disk = float(np.mean(caliper))
    lines = [f"# Thực nghiệm V4 · {dataset}", "",
             "Mỗi dòng thống kê dùng một loại phôi, đại lượng, chế độ và hiệu chuẩn.",
             "H9 là lần gá ChArUco 9×9. H3_control là đối chứng với hiệu chuẩn V3 của ảnh lịch sử.", ""]
    modes, summaries, detail, inventory = {}, [], [], {}
    for mode in MODES:
        folder = ROOT / f"ket_qua_{dataset}_{mode}"
        audit = read_csv(folder / "kiem_tra_anh.csv")
        modes[mode] = read_csv(folder / "ket_qua.csv")
        counts = Counter(r["hieu_chuan"] or "excluded" for r in audit)
        drifts = [float(r["H9_max_px"]) for r in audit if r["H9_max_px"]]
        rejects = Counter(r["status"] for r in modes[mode] if r["status"] != "ok")
        inventory[mode] = dict(input_images=len(audit), image_counts=counts,
                               h9_max_corner_shift_px_range=[min(drifts), max(drifts)] if drifts else [],
                               invalid_models=rejects)
        lines.append(f"- `{mode}` có {len(audit)} ảnh đầu vào, {counts['H9']} ảnh dùng H9, "
                     f"{counts['H3_control']} ảnh đối chứng H3, {counts['excluded']} ảnh loại. "
                     f"Có {len(modes[mode])} ứng viên và {sum(rejects.values())} mô hình bị loại.")
        groups = defaultdict(list)
        for r in modes[mode]:
            if r["status"] == "ok":
                groups[r["hieu_chuan"], r["loai"]].append(r)
        for (setup, kind), rows in groups.items():
            for field in FIELDS:
                group = [r for r in rows if r[field]]
                if not group:
                    continue
                ref = ref_disk if (dataset, kind, field) == ("raw", "tron_dac", "d_ngoai_mm") else None
                values = [float(r[field]) for r in group]
                info = dict(hieu_chuan=setup, che_do=mode, loai=kind, dai_luong=field)
                pos = positions(group, field, ref)
                detail.extend(dict(**info, **p) for p in pos)
                df = sum(p["n"]-1 for p in pos)
                pooled = np.sqrt(sum((p["n"]-1)*p["sd_mm"]**2 for p in pos if p["n"]>1) / df) if df else None
                summaries.append(dict(**info, **stats(values), **error_stats(values, ref),
                                      n_positions=len(pos), n_at_positions=sum(p["n"] for p in pos),
                                      pooled_within_sd_mm=pooled,
                                      range_position_means_mm=float(np.ptp([p["mean_mm"] for p in pos])) if len(pos)>1 else None))
    paired_csv(dataset, modes)
    summary = dict(dataset=dataset, inventory=inventory, caliper_disk_mm=caliper if dataset=="raw" else [],
                   measurements=summaries)
    save_json(ROOT / f"summary_{dataset}_v4.json", summary)
    metrics = ["reference_mm", "bias_mm", "mae_mm", "rmse_mm", "max_abs_mm"]
    header = ["hieu_chuan", "che_do", "loai", "dai_luong", "P", "n", "mean_mm", "sd_mm", *metrics]
    if dataset == "raw":
        disk_grid(detail, modes)
    else:
        write_csv(ROOT / "thong_ke_vi_tri_anh_phoi.csv", header, detail)
    lines += ["", "| H | Chế độ | Phôi | Kích thước | n | TB (mm) | SD lặp gộp (mm) | Khoảng TB vị trí (mm) | Bias | MAE | RMSE | Max tuyệt đối |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        if s["dai_luong"] not in DIMENSIONS:
            continue
        fmt = lambda key: f"{s[key]:.4f}" if s.get(key) is not None else "—"
        lines.append("| " + " | ".join([s["hieu_chuan"],s["che_do"],s["loai"],s["dai_luong"],str(s["n"])]
                     + [fmt(key) for key in ("mean_mm","pooled_within_sd_mm","range_position_means_mm",*metrics[1:])]) + " |")
    lines += ["", "SD lặp gộp dùng phương sai mẫu trong cùng vị trí. Khoảng vị trí là max − min của các trung bình vị trí. "
              "Hai chỉ số này chỉ dùng ảnh đơn có mã P. Ảnh MIX và MULTI tham gia thống kê kích thước chung. "
              "Bộ nhiều loại chưa có mã cá thể để tách biến thiên giữa các phôi khỏi biến thiên theo vị trí.",
              "", "Dấu — chỉ đại lượng thiếu dữ liệu đối chiếu. Các tâm chưa có tọa độ chuẩn độc lập. "
              "Độ dày CIR 2 mm có trong sổ đo. Các độ dày còn lại là giá trị danh định của V4."]
    if dataset == "raw":
        lines += ["", f"Chuẩn đường kính CIR là {ref_disk:.4f} mm, trung bình của {caliper} mm. Sai số bằng số đo ảnh trừ chuẩn."]
    (ROOT / f"report_{dataset}_v4.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    plot(dataset, detail)


def plot(dataset, detail):
    series = sorted({(r["hieu_chuan"], r["loai"], r["dai_luong"]) for r in detail if r["dai_luong"] in DIMENSIONS})
    path = ROOT / f"kich_thuoc_theo_vi_tri_{dataset}.png"
    if not series:
        path.unlink(missing_ok=True)
        return
    fig, axes = plt.subplots(len(series), 1, figsize=(9, 2.7*len(series)+.4), squeeze=False, layout="constrained")
    for ax, (setup, kind, dim) in zip(axes[:, 0], series):
        for mode in MODES:
            rows = [r for r in detail if (r["hieu_chuan"],r["loai"],r["dai_luong"],r["che_do"])==(setup,kind,dim,mode)]
            if rows:
                ax.errorbar([int(r["P"][1:]) for r in rows],[r["mean_mm"] for r in rows],
                            yerr=[r["sd_mm"] or 0 for r in rows],fmt="o-",ms=3,label=mode)
                if mode==MODES[0] and "reference_mm" in rows[0]:
                    ax.axhline(rows[0]["reference_mm"],ls="--",color="black",label="Thước cặp")
        ax.set(title=f"{setup} · {kind} · {dim}", xlabel="Vị trí P", ylabel="Trung bình ± SD (mm)")
        ax.legend(fontsize=8)
    fig.savefig(path,dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    for name in ("raw", "anh_phoi"):
        summarize(name)
