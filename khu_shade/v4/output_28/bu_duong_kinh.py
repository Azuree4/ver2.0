"""Kiểm tra trên từng vị trí giữ lại, cho đĩa CIR cao 2 mm."""
import sys
from collections import defaultdict

import numpy as np
from phan_tich import OUT, SETUPS, read, write, plt

sys.path.insert(0, str(OUT.parent))
from geometry_v4 import load_calibration, undistort, warp
import do_bien_dang_v4
from do_bien_dang_v3 import load_calibration as historical


def evaluate(setup):
    folder = OUT / setup
    K, D, H, _, C = load_calibration() if setup == "H9" else historical()
    audits = {r["anh"]: r for r in read(folder / "ket_qua_raw_chua_bu/kiem_tra_anh.csv")}
    rows = read(folder / "so_sanh_raw_hai_che_do.csv")
    ref = float(read(folder / "sai_so_25_vi_tri.csv")[0]["Dref"])
    details = []
    for row in rows:
        name = row["anh"]
        origin = [[float(audits[name][k]) for k in ("O_x_px","O_y_px")]]
        center = C[:2] - warp(undistort(origin,K,D),H)[0]
        base, top = [np.array([float(row[f"tam_{k}_may_mm_{m}"]) for k in "xy"]) for m in ("chua_bu","bu")]
        radial = base-center
        fit_delta = np.linalg.norm(top-base + 2/445*radial)
        diameter = float(row["d_ngoai_mm_bu"])
        details.append(dict(H=setup,anh=name,P=name.split("_")[1],X=top[0],Y=top[1],r_mm=np.linalg.norm(radial),
                            dx_mm=-2/445*radial[0],dy_mm=-2/445*radial[1],lech_tam_fit_mm=fit_delta,
                            D_mm=diameter,e_mm=diameter-ref))
    groups = np.array([r["P"] for r in details])
    positions = np.unique(groups)
    assert len(details)==125 and len(positions)==25
    x,y,radius,err = np.array([[r[k] for r in details] for k in ("X","Y","r_mm","e_mm")])
    x,y=(x-150)/100,(y-150)/100
    stats=[]
    for model, cols in [("offset",[]),("radial",[radius/100]),("XY",[x,y,x*y])]:
        A=np.column_stack([np.ones(len(err)),*cols])
        predicted=np.empty_like(err)
        for p in positions:
            hold=groups==p
            predicted[hold]=A[hold]@np.linalg.lstsq(A[~hold],err[~hold],rcond=None)[0]
        residual=err-predicted
        coeff=np.linalg.lstsq(A,err,rcond=None)[0]
        stats.append(dict(H=setup,model=model,coefficients=" ".join(f"{c:.9f}" for c in coeff),
                          RMSE_125_mm=np.sqrt(np.mean(residual**2)),MAE_125_mm=np.mean(abs(residual)),
                          max_abs_mm=max(abs(residual))))
        if model=="XY":
            for row,pred,fit in zip(details,predicted,A@coeff):
                row.update(D_bu_kiem_tra_mm=row["D_mm"]-pred,e_kiem_tra_mm=row["e_mm"]-pred,
                           D_bu_fit_25_mm=row["D_mm"]-fit)
    return details,stats


def plot(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["P"]].append(row)
    def means(key):
        return np.array([np.mean([r[key] for r in group]) for _,group in sorted(groups.items())])
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout="constrained")
    u,v=np.meshgrid(np.linspace(-155,155,180),np.linspace(-155,155,180))
    field=axes[0].contourf(u,v,2/445*np.hypot(u,v),levels=18,cmap="viridis")
    axes[0].scatter(-445/2*means("dx_mm"),-445/2*means("dy_mm"),s=14,c="white",edgecolors="black")
    axes[0].set(title="Dịch tâm do thị sai · mô hình",xlabel="X so với chân camera (mm)",ylabel="Y so với chân camera (mm)")
    fig.colorbar(field,ax=axes[0],label="Độ dịch (mm)")
    for ax,key,title in zip(axes[1:],["e_mm","e_kiem_tra_mm"],["Sai số D sau bù thị sai","Sai số D sau bù theo vị trí"]):
        vals=means(key)
        dots=ax.scatter(means("X"),means("Y"),c=vals,cmap="RdBu_r",vmin=-.16,vmax=.16,s=540,marker="s")
        for x,y,i in zip(means("X"),means("Y"),range(1,26)):
            ax.text(x,y,str(i),ha="center",va="center",color="white" if vals[i-1]<-.09 else "black")
        ax.set(title=title,xlabel="X máy (mm)",ylabel="Y máy (mm)",xlim=(0,300),ylim=(0,300))
    fig.colorbar(dots,ax=axes[-1],label="Đo − chuẩn (mm)")
    for ax in axes:
        ax.set_aspect("equal")
    fig.suptitle("H9  ·  CIR 2 mm  ·  25 vị trí   |   Ô cuối dự đoán bằng 24 vị trí còn lại")
    fig.savefig(OUT/"thi_sai_va_duong_kinh.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    measurements,metrics=[],[]
    for setup in SETUPS:
        rows,scores=evaluate(setup)
        measurements.extend(rows)
        metrics.extend(scores)
        if setup=="H9":
            plot(rows)
    write("duong_kinh_da_bu.csv",measurements)
    write("doi_chieu_bu_theo_vi_tri.csv",metrics)
