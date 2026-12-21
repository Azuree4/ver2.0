# Khu shade v3 calibration

`pixel_to_machine.py` accepts raw image pixels. It applies the same K/D lens
undistortion as the parent calibration, then applies the v3 homography to return
machine XY in millimeters. The inverse function returns raw distorted pixels.

The homography was fit from all detected ChArUco corners in
`../danh_dau_charuco_z0.jpg`, after undistorting that image with the unchanged
`../camera_calibration_KD_reference.json` parameters. Physical square pitch is
derived from the measured full board size: 252/10 = 25.2 mm horizontally and
175/7 = 25.0 mm vertically. The 18 mm marker setting remains the
ChArUco detector geometry. Earlier internal-span measurements (201.42/8 and
124.85/5) are retained in the H JSON for comparison, but the outer board
measurement now sets physical scale.

Registration now follows `demo_phoi`: detect the green table plate in
`../raw/nen.jpg`, transform its contour through K/D/H, fit the left and bottom
edges, and use their intersection at the white triangular marker as machine
O=(0,0). The ChArUco board's lower-left outer grid corner starts at (22,18) mm
from the paper corner; the green-edge intersection then registers that frame to
the physical marker. The machine height for parallax compensation is set to the
user-measured 445 mm; camera XY is recovered from the v3 ChArUco pose. The final
origin overlay is `machine_origin_v3_check.png`.

All 54 detected ChArUco corners were RANSAC inliers; mean inlier residual was
0.1446 mm and RMSE was 0.1581 mm. These are fit residuals on the same image, not
independent machine-coordinate accuracy measurements.

Recreate the homography from this directory with:

```powershell
python fit_homography_v3.py
```

The v2 workpiece pipeline is preserved in `do_bien_dang_v3.py`; it loads this
folder's K/D, H, and metric camera pose. To run the raw set in both modes:

```powershell
python do_bien_dang_v3.py --input ..\raw --output ket_qua_raw_chua_bu --parallax none
python do_bien_dang_v3.py --input ..\raw --output ket_qua_raw_bu_thi_sai --parallax top
```

Each output folder contains `ket_qua.csv` and one annotated PNG per raw image.
`so_sanh_hai_che_do.csv`, `summary_raw_v3.json`, and `report_raw_v3.md` summarize
the two completed runs.

The `../anh_phoi/` set is also run into `ket_qua_anh_phoi_chua_bu/` and
`ket_qua_anh_phoi_bu_thi_sai/`; its paired CSV and JSON summary are
`so_sanh_anh_phoi_hai_che_do.csv` and `summary_anh_phoi_v3.json`.
