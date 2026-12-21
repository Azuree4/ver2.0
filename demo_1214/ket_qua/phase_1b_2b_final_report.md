# Báo cáo tổng kết Phase 1B + Phase 2B

Ngày chạy: 14/12/2026. Mục tiêu là kiểm tra liệu calibration target, distortion, homography và pose có góp phần vào sai lệch đường kính theo vị trí. Đây là nghiên cứu ngoại tuyến; không có cấu hình sản xuất nào được kích hoạt.

## 1. Cơ sở và giới hạn hình học

Ảnh camera được undistort theo K,D và ma trận H đang nhận đầu vào ở pixel đã undistort, đầu ra theo mm. Hàm `pixel_to_machine` ánh xạ pixel gốc (có distortion) → pixel undistort hệ K → H → mm. Chiều ngược đã được sửa để không undistort lần hai. Crop/scale trong thử nghiệm giữ nguyên ảnh 1920×1080; các phép hình học hiện lưu mm.

Board có 10×7 ô, do đó 9×6 = 54 corner IDs. Pitch đo nội bộ suy ra là X=201.42/8=25.1775 mm, Y=124.85/5=24.9700 mm. Hai trục được scale riêng đúng một lần, không ép đẳng hướng. Đây là giả thiết uniform pitch theo từng trục, chưa có uncertainty và chưa chứng minh độ phẳng/vuông góc tuyệt đối. Các kích thước máy 299×300 mm được giữ nguyên; không có căn cứ để đổi 299 thành 300.

Với PnP, tâm camera trong frame bảng là C=−Rᵀt. Chân vuông góc của C, giao trục quang học với Z=0, giao trục quang học với Z=2 và tâm bàn máy là các điểm khác nhau. Pose ChArUco chỉ nằm trong frame bảng cục bộ. Giá trị 435 mm đo từ vỏ camera không được dùng làm tâm chiếu tuyệt đối. Bù chiều dày dùng giao tia với mặt Z=2; kiểm tra công thức và roundtrip nằm trong automated tests.

## 2. Dữ liệu và thiết kế

- Calibration: 19 ảnh gốc `Anh_calib`, 1.026 góc, 1920×1080; cùng IDs/image points cho K0 reproduced và K1 measured. Detector mặc định, flags=0, criteria 100 vòng và 1e−9; không thêm cornerSubPix/outlier rejection.
- Geometry validation: ảnh primary `charuco_z0.jpg` và ảnh độc lập `WIN_20261214_15_31_44_Pro.jpg`, nhận 54/54 góc và 35 marker mỗi ảnh. Validation không tham gia fit. Tất cả model được chấm bằng cùng measured reference pitches.
- A/B/C/D là factorial 2×2: A K0 + pitch nominal; B K0 + pitch measured; C K1 + pitch nominal; D K1 + pitch measured. Mỗi tổ hợp tạo H1 planar homography và H2 solvePnP. Validation alignment chỉ dùng rotation+translation SE(2), không scale/shear/reflection.
- Workpiece: đủ 125 ảnh, 25 vị trí × 5 lần; cùng position_id/repeat_id. Mask/contour/fit/gates và reference 41.9125 mm được giữ cố định. Geometry isolation tái dùng contour baseline; end-to-end dựng lại undistortion và mask với cùng thuật toán/tham số. Thickness=2 mm.

## 3. Calibration nội tại

| Model | fx | fy | cx | cy | fx/fy | RMSE train (px) | LOIO median (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| K0 stored | 1135.2175 | 1124.0212 | 976.3462 | 539.3230 | 1.009961 | 0.353334 | — |
| K0 reproduced | 1135.2171 | 1124.0209 | 976.3463 | 539.3229 | 1.009961 | 0.353334 | 0.350545 |
| K1 measured | 1131.0121 | 1129.2106 | 975.7474 | 539.2982 | 1.001595 | 0.353410 | 0.348974 |

K0 reproduction khớp rất sát dữ liệu đã lưu. K1 gần như không đổi training RMSE; LOIO median thấp hơn khoảng 0.00157 px nhưng mức này nhỏ và không có uncertainty đo pitch, nên chưa đủ chứng minh K1 tuyệt đối tốt hơn. Distortion coefficients, per-image RMSE, mean/median/P95/max point error, standard errors và residual vectors nằm trong `01b_calibration_target_correction/`. Không ép fx=fy.

## 4. Homography/Pose và validation độc lập

Independent rigid-shape (54 góc, không scale alignment):

| Model | Validation RMSE (mm) | P95 (mm) | Max (mm) | Mean abs orthogonality (deg) | Primary fit evidence |
|---|---:|---:|---:|---:|---|
| A/H1 | 0.6184 | 1.1056 | xem residual CSV | 0.2257 | H fit trên primary |
| A/H2 | 0.5648 | 1.0169 | xem residual CSV | 0.2267 | reprojection RMS 0.4012 px |
| B/H1 | 0.2393 | 0.4288 | xem residual CSV | 0.2261 | H fit trên primary |
| B/H2 | 2.3710 | 4.4436 | xem residual CSV | 1.2312 | reprojection RMS 2.8337 px |
| C/H1 | 0.6191 | 1.1061 | xem residual CSV | 0.2263 | H fit trên primary |
| C/H2 | 1.8056 | 3.0441 | xem residual CSV | 0.4864 | reprojection RMS 1.1638 px |
| D/H1 | 0.2404 | 0.4321 | xem residual CSV | 0.2266 | H fit trên primary |
| D/H2 | **0.1868** | **0.3312** | xem residual CSV | 0.2291 | reprojection RMS 0.4007 px |

Các số A/H2≈0.565 mm và D/H2≈0.187 mm đã được tái xác minh trực tiếp từ `validation_summary.json`. `rigid_alignment_errors.csv`, `spacing_errors.csv`, `orthogonality_errors.csv` giữ residual vectors, span theo X/Y/chéo và sai số theo vị trí; roundtrip inverse/forward tối đa khoảng 0.00007 px. H0 original và raw click points được giữ; H0 recomputed K1 có mean residual tại 5 điểm 0.34850 mm, chỉ là fitting residual. Không dùng nó như bằng chứng độc lập.

Phân rã factorial trên validation cho H1: B−A khoảng −0.379 mm do geometry; C−A khoảng +0.001 mm do intrinsic; D−C khoảng −0.379 mm; hiệu ứng intrinsic gần như không đổi theo geometry. Với H2, B−A khoảng +1.806 mm, C−A khoảng +1.241 mm, D−C khoảng −1.619 mm; có tương tác lớn giữa calibration và board geometry. Vì vậy không thể quy nguyên nhân chỉ từ A so với D. D/H2 là kết quả validation tốt nhất, nhưng pose candidate chưa được machine-register.

Pose camera suy ra từ D/H2: camera center z≈−446.50 mm trong frame bảng, tilt≈0.643°. H1 cho ≈446.26 mm, ≈0.558°. Các con số phụ thuộc frame/pose và khác giá trị H0 suy ra trước đây 445.409 mm/0.801°; cần xem chúng là ước lượng mô hình, không phải chiều cao đo máy. Chưa có phép đo tâm chiếu độc lập.

Trong frame máy H0 audit, C=(151.330,143.231,445.409) mm; hình chiếu vuông góc C lên Z=0 có XY=(151.330,143.231), giao trục quang học với Z=0 là (153.396,149.109), còn giao với Z=2 là (153.387,149.083). Tâm hình học theo khai báo 299×300 là (149.5,150) mm. Không điểm nào trong ba điểm đầu đồng nhất với tâm bàn; phép đo 435 mm từ vỏ camera không thay thế các đại lượng này.

## 5. Đo 125 ảnh phôi

Kết quả End-to-End; mỗi dòng 125/125 thành công. Geometry isolation gần như trùng với end-to-end (đối chiếu CSV), cho thấy khác biệt do đổi K/D trong segmentation rất nhỏ trên tập này.

| Model | Mean dia (mm) | Bias (mm) | MAE (mm) | RMSE (mm) | SD (mm) | P95 abs (mm) | Repeat SD (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Saved H0 | 41.9714 | +0.0589 | 0.1106 | 0.1414 | 0.1290 | 0.2819 | 0.0231 |
| A/H1 | 41.8788 | −0.0337 | 0.0801 | 0.0958 | 0.0900 | 0.1665 | 0.0207 |
| A/H2 | 41.9110 | −0.0015 | **0.0655** | **0.0806** | 0.0809 | 0.1549 | 0.0220 |
| B/H1 | 42.0077 | +0.0952 | 0.1003 | 0.1326 | 0.0927 | 0.2876 | 0.0221 |
| B/H2 | 42.8232 | +0.9107 | 1.4467 | 1.7414 | 1.4903 | 3.2244 | 0.1269 |
| C/H1 | 41.8772 | −0.0353 | 0.0803 | 0.0953 | 0.0889 | 0.1658 | 0.0210 |
| C/H2 | 41.4145 | −0.4980 | 0.8150 | 0.9326 | 0.7916 | 1.5045 | 0.0269 |
| D/H1 | 42.0059 | +0.0934 | 0.0984 | 0.1309 | 0.0921 | 0.2899 | 0.0228 |
| D/H2 | 42.0357 | +0.1232 | 0.1243 | 0.1500 | 0.0859 | 0.2893 | 0.0228 |
| H0 recomputed K1 | 41.9699 | +0.0574 | 0.1111 | 0.1410 | 0.1293 | 0.2839 | 0.0238 |

All models had mean inlier ratio 0.955–1.000; mean fitting RMSE and max absolute error are in `model_detail.csv`.

`model_detail.csv` có mean fitting RMSE, inlier ratio, SD, median, P95, max, pooled repeatability và độ biến thiên mean-bias giữa vị trí. `paired_cluster_bootstrap.csv` báo CI95% cho chênh lệch MAE/RMSE so với H0, bootstrap 10.000 lần theo 25 position_id, giữ nguyên 5 repeat trong cluster, seed=20261214. Các khoảng này là uncertainty lấy mẫu vị trí, không phải uncertainty đo lường tuyệt đối.

End-to-end, paired cluster bootstrap A/H2 trừ H0 cho ΔMAE CI95%=[−0.0877,−0.0043] mm và ΔRMSE=[−0.1046,−0.0143] mm; cả hai dưới 0. D/H2 có ΔMAE=[−0.0319,+0.0590] mm và ΔRMSE=[−0.0433,+0.0606] mm, gồm 0. Kết quả này ủng hộ khác biệt phôi cho A/H2 trong tập hiện tại; không biến nó thành xác nhận độ chính xác tuyệt đối.

Trên 25 position_id (đơn vị thống kê độc lập), sử dụng cùng tọa độ tâm baseline H0 làm tọa độ tham chiếu cố định cho mọi mô hình: H0 bias theo Y có slope≈+0.001343 mm/mm, r≈0.909, R²≈0.826; A/H2 slope≈−0.000068, R²≈0.006; D/H2 slope≈−0.000148, R²≈0.023. Đây giảm đáng kể xu hướng tuyến tính theo Y. Xu hướng theo radial distance vẫn còn ở candidate frame (A/H2 R²≈0.181; D/H2≈0.135), xem `spatial_regression.csv`; tọa độ radial candidate không chung tọa độ gốc tuyệt đối. Đây là bằng chứng sai lệch theo vị trí có liên quan đến phép biến đổi hình học/frame hiện tại, nhưng không cô lập duy nhất H0 vì H1/H2 thay cả calibration/frame và chưa có machine registration. `fixed_reference_spatial_regression.csv` lưu phân tích cùng tọa độ tham chiếu cho mọi mô hình.

Kết quả phôi không đồng thuận hoàn toàn với validation: A/H2 cho MAE thấp nhất, trong khi D/H2 cho validation shape tốt nhất nhưng workpiece bias +0.123 mm và MAE 0.124 mm. Vì vậy không chọn D/H2 làm cấu hình đo chỉ từ validation, cũng không chọn A/H2 chỉ vì đường kính gần 41.9125 mm. B/H2 và C/H2 có sai số lớn, cần kiểm tra planar PnP/model interaction và height compensation trước khi dùng.

## 6. Automated tests và tái lập

Synthetic tests bao gồm corner mapping/pitch, hướng biến đổi, SE(2) không scale/reflection, giao tia Z=0/Z=2 và thống kê nghiệm biết trước. Artifact tests kiểm tra pixel↔machine roundtrip, validation isolation, 54 góc, 25×5 capture completeness, H0 preservation và finite outputs. Kết quả cuối: **10 tests, 10 pass, 0 fail** (`test_phase1b2b.py`). Toàn bộ script Phase 1B/2B compile bằng `py_compile`.

Lệnh tái lập từ thư mục project:

```powershell
.venv\Scripts\python.exe demo_1214\run_phase1b_calibration.py
.venv\Scripts\python.exe demo_1214\run_phase2b_validation.py
.venv\Scripts\python.exe demo_1214\run_phase2b_workpieces.py
.venv\Scripts\python.exe demo_1214\analyze_phase2b_statistics.py
.venv\Scripts\python.exe -m unittest demo_1214\test_phase1b2b.py -v
```

## 7. Kết luận và khuyến nghị

- H0 cho dấu hiệu rõ về xu hướng sai số theo Y; các candidate transforms làm xu hướng này giảm đáng kể trên tập ảnh hiện có. Điều đó ủng hộ giả thuyết hình học là một thành phần của sai lệch vị trí, chưa xác nhận H0 là nguyên nhân duy nhất.
- Có căn cứ để nghiên cứu tính lại H, vì kiểm chứng ChArUco độc lập cải thiện rõ ở measured geometry; giữ H0 nguyên làm baseline và không thay production.
- Chưa cần loại bỏ 125 ảnh: toàn bộ ảnh dùng được, 100% success. Chúng phù hợp so sánh tương đối, nhưng không tạo ra absolute metrology ground truth.
- Chưa cần chụp lại ChArUco chỉ để nhận diện: hai ảnh nhận đủ 54 góc. Để xác lập accuracy/frame và đánh giá Z/planarity cần thêm ảnh ở nhiều vị trí/tilt, target đo độc lập, cùng thông tin vị trí target trên bàn máy.
- Trước Phase 3 cần cung cấp: machine X/Y tọa độ độc lập cho ít nhất 3 điểm không thẳng hàng trên mặt bàn; định nghĩa gốc và chiều X/Y; đo chiều cao từ tâm chiếu/optical center tới Z=0 và uncertainty; uncertainty/traceability của pitch X/Y và đường kính phôi; xác nhận board phẳng/vuông góc; vị trí và Z thật của ChArUco ở từng ảnh; kiểm chứng camera mount ổn định.
- Chưa đủ điều kiện chuyển sang Phase 3/production. Chuyển tiếp chỉ sau khi kiểm tra H2 interaction, xác lập board-to-machine SE(2), xác minh mặt Z=2/chiều dày và thực hiện kiểm tra độc lập có uncertainty budget.

## 8. Artifact index

- Calibration: `01b_calibration_target_correction/`
- ChArUco/H0/H1/H2: `02b_geometry_validation/`
- 125-image outputs, tables and figures: `02b_workpiece_evaluation/`
- Original baseline retained: `01_baseline/`
