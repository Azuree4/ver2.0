"""Apply frozen CIR coefficients to V4 part measurements after parallax correction."""
import numpy as np
from phan_tich import OUT, SETUPS, read, write


def compare():
    models = {(r["H"], r["model"]): np.fromstring(r["coefficients"], sep=" ")
              for r in read(OUT / "doi_chieu_bu_theo_vi_tri.csv")}
    source = read(OUT / "sai_so_anh_phoi.csv")
    labels = {(r["anh"],r["component_id"]):r["nhom_lap"]
              for r in read(OUT.parent / "ket_qua_anh_phoi_H9_doi_chieu.csv")}
    details, summary, coefficients = [], [], []
    for setup in SETUPS:
        measurements = read(OUT / setup / "ket_qua_anh_phoi_bu_thi_sai/ket_qua.csv")
        centers = {(r["anh"], r["component_id"]): r for r in measurements}
        parts = [r for r in source if r["H"] == setup and r["che_do"] == "bu_thi_sai"]
        assert len(centers) == len(parts) == 74
        for part in parts:
            row = centers[part["anh"], part["id"]]
            X, Y = float(row["tam_x_may_mm"]), float(row["tam_y_may_mm"])
            x, y = (X-150)/100, (Y-150)/100
            bias = models[setup, "XY"] @ [1, x, y, x*y]
            fields = ("chieu_dai_mm","chieu_rong_mm") if part["loai"]=="chu_nhat" else ("d_ngoai_mm","d_trong_mm")
            for i, field in enumerate(fields, 1):
                measured = float(part[f"do_{i}_mm"])
                assert abs(measured-float(row[field])) < 1e-8
                standard = part[f"chuan_{i}_mm"]
                item = dict(H=setup, anh=part["anh"], id=part["id"], loai=part["loai"],
                            ma=part["ma_ghep"], nhom=labels[part["anh"],part["id"]],
                            X_mm=X, Y_mm=Y, kich_thuoc=part[f"kich_thuoc_{i}"],
                            chuan_mm=standard, goc_mm=measured, offset_mm=measured-models[setup,"offset"][0],
                            XY_mm=measured-bias)
                for mode in ("goc","offset","XY"):
                    item["e_"+mode]=item[mode+"_mm"]-float(standard) if standard else None
                details.append(item)
        # Keep repeated captures and all parts of the test image out of training.
        kinds = ("mo_bia","vanh_khuyen","chu_nhat")
        for kind in kinds:
            for dim in ("D_ngoai","D_trong","L","W"):
                items = [r for r in details if r["H"]==setup and r["loai"]==kind
                         and r["kich_thuoc"]==dim and r["chuan_mm"]]
                if not items:
                    continue
                for mode in ("goc","XY"):
                    residuals = np.array([r["e_"+mode] for r in items])
                    coefficients.append(dict(H=setup,loai=kind,kich_thuoc=dim,nen=mode,
                                             n=len(items),nhom=len({r["nhom"] for r in items}),
                                             bias_fit_mm=residuals.mean()))
                    for r in items:
                        train = [s["nhom"]!=r["nhom"] and s["anh"]!=r["anh"] for s in items]
                        bias = residuals[train].mean()
                        r["e_"+mode+"_rieng"] = r["e_"+mode]-bias
                        r[mode+"_rieng_mm"] = r[mode+"_mm"]-bias
        for kind in (*kinds,"tong"):
            group = [r for r in details if r["H"]==setup and r["chuan_mm"]
                     and (kind=="tong" or r["loai"]==kind)]
            for dim in ["ca_hai", *sorted({r["kich_thuoc"] for r in group})]:
                subset = [r for r in group if dim=="ca_hai" or r["kich_thuoc"]==dim]
                for mode in ("goc","offset","XY","goc_rieng","XY_rieng"):
                    errors = np.array([r["e_"+mode] for r in subset])
                    failed = {(r["anh"],r["id"]) for r in subset if abs(r["e_"+mode])>.5}
                    n = len({(r["anh"],r["id"]) for r in subset})
                    summary.append(dict(H=setup,loai=kind,kich_thuoc=dim,model=mode,n_phoi=n,
                                        dat=n-len(failed),n_do=len(errors),bias_mm=errors.mean(),
                                        MAE_mm=abs(errors).mean(),RMSE_mm=np.sqrt(np.mean(errors**2)),
                                        max_abs_mm=abs(errors).max()))
    write("he_so_rieng_anh_phoi.csv",coefficients)
    write("anh_phoi_bu_CIR.csv",details)
    write("tong_hop_bu_CIR.csv",summary)


if __name__ == "__main__":
    compare()
