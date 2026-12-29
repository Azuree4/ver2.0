"""Build the spatial analysis and evaluate the archived part assignments."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SETUPS = ("H9", "H3_control")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grid(setup):
    rows = sorted(read(OUT / setup / "sai_so_25_vi_tri.csv"), key=lambda r: r["P"])
    assert [r["P"] for r in rows] == [f"P{i:02}" for i in range(1, 26)]
    assert all(r["n0"] == r["n1"] == "5" for r in rows)
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k not in ("P", "hieu_chuan")}


def models(setup, data):
    x = (data["x_bu"] - 150) / 100
    y = (data["y_bu"] - 150) / 100
    e = data["bias_mm_1"]
    scores = []
    for name, columns in [("TB", []), ("X", [x]), ("Y", [y]), ("X+Y", [x,y]),
                          ("X+Y+XY", [x,y,x*y]), ("Bac 2", [x,y,x*y,x*x,y*y])]:
        design = np.column_stack([np.ones(len(e)), *columns])
        coef = np.linalg.lstsq(design, e, rcond=None)[0]
        prediction = design @ coef
        held_out = np.empty_like(e)
        for i in range(len(e)):
            train = np.arange(len(e)) != i
            held_out[i] = design[i] @ np.linalg.lstsq(design[train], e[train], rcond=None)[0]
        scores.append(dict(H=setup, mo_hinh=name, R2=1-np.var(e-prediction)/np.var(e),
                           RMSE_bo_tung_vi_tri_mm=np.sqrt(np.mean((e-held_out)**2)),
                           **dict(zip(["b0","bx","by","bxy","bxx","byy"],np.pad(coef,(0,6-len(coef)))))))
        if name == "X+Y+XY":
            data["du_bao_bo_vi_tri_mm"] = held_out
            data["phan_du_bo_vi_tri_mm"] = e-held_out
    return scores


def heatmap(values, titles, name, heading, limit, caption):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    fig.subplots_adjust(left=.065, right=.89, top=.83, bottom=.15, wspace=.2)
    fig.suptitle(heading, fontsize=18, weight="bold", y=.965)
    fig.text(.5,.895,caption, ha="center", fontsize=11)
    for ax, vals, title in zip(axes, values, titles):
        im = ax.imshow(vals.reshape(5,5), origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
        for i, v in enumerate(vals):
            row, col = divmod(i, 5)
            c = "white" if abs(v) > .61*limit else "#122338"
            ax.text(col,row+.15,f"P{i+1:02}", ha="center", va="center", color=c, fontsize=10)
            ax.text(col,row-.13,f"{v:+.3f}", ha="center", va="center", color=c, fontsize=13, weight="bold")
        ax.set_title(title, pad=12, fontsize=14)
        ax.set_xticks(range(5), range(1,6))
        ax.set_yticks(range(5), range(1,6))
        ax.set_xlabel("Cột theo +X  →")
        ax.set_ylabel("Hàng theo +Y  →")
        ax.set_xticks(np.arange(.5,4.5), minor=True)
        ax.set_yticks(np.arange(.5,4.5), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.colorbar(im,cax=fig.add_axes([.91,.17,.015,.64]),label="mm")
    fig.text(.5,.04,"Mỗi ô là trung bình 5 lần đo tại một vị trí. Lưới biểu diễn thứ tự đặt phôi, khoảng cách thực giữa các tâm có chênh lệch.",ha="center")
    fig.savefig(OUT / name, dpi=175)
    plt.close(fig)


def analyze_raw():
    scores, details = [], []
    grids = [grid(s) for s in SETUPS]
    for setup, data in zip(SETUPS,grids):
        scores.extend(models(setup,data))
        for i in range(25):
            details.append(dict(H=setup,P=f"P{i+1:02}",hang=i//5+1,cot=i%5+1,
                                **{key: values[i] for key,values in data.items()}))
    write("raw_25_vi_tri.csv",details)
    write("kiem_tra_mo_hinh.csv",scores)
    heatmap([grids[0]["bias_mm_0"],grids[0]["bias_mm_1"]],["Chưa bù","Bù thị sai · h = 2 mm"],
            "heatmap_raw.png","Sai số đường kính theo vị trí đặt đĩa",
            .18,"H9 thử trên ảnh lần gá cũ   •   Cz = 445 mm   •   Sai số = đường kính đo − 41,9125 mm   •   Xanh đo thiếu, đỏ đo dư")
    heatmap([d["bias_mm_1"]-d["bias_mm_1"].mean() for d in grids],
            ["H9 · thử khác lần gá","H3 · khớp lần gá"],"heatmap_raw_tuong_doi.png",
            "Ảnh hưởng của vị trí sau khi trừ sai lệch trung bình",.11,
            "Đã bù thị sai   •   Mỗi ô = sai số tại vị trí − sai số trung bình của hiệu chuẩn tương ứng   •   Đỏ là cao hơn trung bình")
    fig, axes = plt.subplots(1,2,figsize=(12,5),layout="constrained",sharey=True)
    for ax, data, setup in zip(axes,grids,SETUPS):
        for col in range(5):
            ids = np.arange(col,25,5)
            ax.errorbar(data["y_bu"][ids],data["bias_mm_1"][ids]-data["bias_mm_1"].mean(),
                        yerr=data["sdD1"][ids], marker="o",label=f"Cột {col+1}",capsize=3)
        ax.axhline(0,color="grey",ls="--",lw=1)
        ax.set(title=setup,xlabel="Y của tâm đo được (mm)")
        ax.grid(alpha=.16)
    axes[0].set_ylabel("Chênh so với sai số trung bình (mm)")
    axes[1].legend(fontsize=8,ncol=2)
    fig.suptitle("Biến thiên theo Y ở 5 cột  •  Sau bù  •  Thanh sai số ±1 SD của 5 lần đo")
    fig.savefig(OUT / "xu_huong_raw.png",dpi=165)
    plt.close(fig)


def compare_parts():
    # Transfer only the archived labels and standards. Compute every measurement anew.
    labels = {(row["anh"], row["component_id"]): row for row in
              read(OUT.parent / "ket_qua_anh_phoi_H9_doi_chieu.csv")}
    results, summaries = [], []
    for setup in SETUPS:
        for mode in ["chua_bu","bu_thi_sai"]:
            rows = read(OUT / setup / f"ket_qua_anh_phoi_{mode}/ket_qua.csv")
            assert len(rows) == len(labels) == 74
            group = []
            for row in rows:
                ref = labels[row["anh"],row["component_id"]]
                assert row["loai"] == ref["loai"]
                assert abs(float(row["tam_x_px"])-float(ref["tam_x_px"])) < 2
                assert abs(float(row["tam_y_px"])-float(ref["tam_y_px"])) < 2
                fields = ("chieu_dai_mm","chieu_rong_mm") if row["loai"]=="chu_nhat" else ("d_ngoai_mm","d_trong_mm")
                item = dict(H=setup,che_do=mode,anh=row["anh"],id=row["component_id"],
                            loai=row["loai"],ma_ghep=ref["ma_ghep"])
                errors = []
                for i, field in enumerate(fields,1):
                    std = ref[f"chuan_{i}_mm"]
                    measured = float(row[field])
                    item[f"kich_thuoc_{i}"] = ref[f"kich_thuoc_{i}"]
                    item[f"do_{i}_mm"] = measured
                    item[f"chuan_{i}_mm"] = std
                    item[f"sai_so_{i}_mm"] = measured-float(std) if std else None
                    if std:
                        errors.append(measured-float(std))
                item["dat_05_mm"] = int(max(map(abs,errors))<=.5) if len(errors)==2 else None
                results.append(item)
                if len(errors)==2:
                    group.append(item)
            for kind in ["mo_bia","vanh_khuyen","chu_nhat","tong"]:
                parts = [r for r in group if kind=="tong" or r["loai"]==kind]
                e = np.array([[r["sai_so_1_mm"],r["sai_so_2_mm"]] for r in parts])
                summaries.append(dict(H=setup,che_do=mode,loai=kind,n=len(parts),
                                      dat=sum(r["dat_05_mm"] for r in parts),MAE_mm=np.mean(abs(e)),
                                      RMSE_mm=np.sqrt(np.mean(e**2)),max_abs_mm=abs(e).max()))
    write("sai_so_anh_phoi.csv",results)
    write("tong_hop_anh_phoi.csv",summaries)


if __name__ == "__main__":
    analyze_raw()
    compare_parts()

