# Phase 3 — Kiểm toán biên bề mặt trên, tinh chỉnh subpixel và sai số đo

Ngày chạy: 14-12-2026. Phạm vi: 125 ảnh phôi tròn đã có trong bộ Phase 2B; đây là đánh giá nghiên cứu, không thay đổi pipeline sản xuất, mask, contour baseline, calibration hay homography gốc. Đường kính danh nghĩa 41.9125 mm chỉ được dùng tính sai số đánh giá, không tham gia quyết định vị trí biên.

## Kết luận điều hành

- Các phép tinh chỉnh biên pixel M2–M5 **không cải thiện phép đo đường kính thật trên 125 ảnh** so với contour M0 cố định. Với H2/D_H2, M0 có MAE 0.1253 mm; M2 0.2699, M3A 0.3089, M3B 0.3783, M5 0.3783 và M4 0.1897 mm. M4 là phương án refinement ít làm xấu MAE nhất trong lượt này, nhưng vẫn kém M0 và không được đề xuất đưa vào sản xuất.
- Có dấu hiệu sai số theo vị trí phụ thuộc lựa chọn mô hình hình học: hồi quy trung bình theo 25 vị trí cho D_H2/M0 cho độ dốc +0.000807 mm sai số trên mỗi mm tọa độ X (R²=0.608); tương quan theo Y thấp (R²=0.023). Do các mô hình H0/A_H2/D_H1/D_H2 khác nhau cả biến đổi và hệ gốc, kết quả này cho thấy hình học là một nguồn cần kiểm tra, nhưng **chưa chứng minh riêng H0 sai** và không loại trừ sai lệch quan sát/chiếu sáng.
- H2/A_H2 có MAE M0 lần lượt 0.0655 mm và tốt hơn H0 0.1106 mm, D_H1 0.0995 mm trong bộ đánh giá này. Đây là so sánh trên dữ liệu hiện có, không phải xác nhận tọa độ gốc máy tuyệt đối: ChArUco xác lập khoảng cách nội bộ, không xác lập vị trí bảng trên bàn máy.
- Chưa có căn cứ sửa kích thước bàn 299 mm thành 300 mm. Không ghi đè `homography_machine.json`; không có H sản xuất mới.

## Dữ liệu và quy trình

Đầu vào là ảnh/cấu hình Phase 2B đã có. Các mô hình hình học được giữ nguyên: `H0_baseline`, `A_H2`, `D_H1`, `D_H2`. M0 lấy nguyên kết quả Phase 2B `geometry_isolation`; đối chiếu integrity kiểm tra giá trị đường kính, sai số, tâm, split theo từng ảnh trùng khớp. Segmentation HSV, morphology và contour khởi tạo được giữ cố định. M1 thay Gaussian blur ở 0.5/0.8/1.0/1.2 px; M2 lấy cực đại gradient theo pháp tuyến; M3A nội suy parabol quanh cực đại; M3B fit profile erf; M4 xếp hạng ứng viên bằng prior chiếu mặt trên mềm; M5 lọc confidence/MAD. RANSAC vòng tròn và phép đổi hình học giữ nguyên theo model trong từng phép so sánh.

Phân tích sai số dùng split được khóa từ Phase 2B: development 15 ảnh, repeat-seen 60, holdout vị trí chưa thấy 50. Bootstrap ghép cặp theo cụm vị trí, 5,000 lần, seed 20261214. Các hồi quy không gian gộp trung bình theo 25 vị trí và dùng chung tọa độ tham chiếu H0 cố định, tránh so sánh trực tiếp tọa độ tâm ở các hệ gốc cục bộ.

### Audit contour/pose

- Pipeline baseline undistort ảnh bằng K,D sang ảnh K-pixel với `new_K=K`; kích thước ảnh không crop/scale. Chuyển điểm phải dùng đúng hệ pixel undistorted khi áp H. Contour gốc là tọa độ nguyên từ `CHAIN_APPROX_NONE`; khâu H/fit sau đó phụ thuộc hiệu chỉnh mặt phẳng và bù chiều dày. `RETR_EXTERNAL` không giữ biên lỗ trong segmentation sản xuất.
- Hình học camera dùng phân biệt `C=-Rᵀt`, hình chiếu vuông góc của C lên mặt phẳng, giao trục quang học với mặt bàn/mặt trên phôi và tâm hình học bàn. Suy ra pose từ H cho tâm độ cao khoảng 445.409 mm; con số này không thể đồng nhất với 435 mm đo từ vỏ camera. Góc nghiêng nhỏ xấp xỉ 0.801° khiến các đại lượng trên khác nhau.
- Bù mặt trên kiểm chứng bằng giao tia/phép chiếu lên mặt phẳng Z theo pose. Trong hệ local D/H2, mặt trên có Z=-2 mm do dấu của pose; dùng +2 mm sẽ sai phía. Prior chiếu 2 mm tạo dịch chuyển ảnh có cỡ khoảng 1–2.25 px tùy vị trí, không phải một dịch chuyển hằng. M4 chỉ dùng prior mềm. Dịch chuyển này không đủ để xác định pixel nào là bề mặt thật nếu profile chứa rim/sidewall/shadow.
- Thông tin matrix/distortion và kiểm toán từng phép ánh xạ nằm trong các artifact Phase 1B/2B đã có; Phase 3 không thay đổi các file đó. Các số 299×300 mm được giữ nguyên như cấu hình đã ghi, không diễn giải kích thước cơ khí khi thiếu bản đo.

## Kết quả phép đo phôi thực

### D_H2, Stage 1 (125 ảnh)

| Phương pháp | Bias (mm) | MAE (mm) | RMSE (mm) | P95 | Thành công |
|---|---:|---:|---:|---:|---:|
| M0 | +0.1245 | 0.1253 | 0.1513 | 0.2885 | 125/125 |
| M1 σ=0.5 | +0.1752 | 0.1752 | 0.1961 | 0.3442 | 125/125 |
| M1 σ=0.8 | +0.2427 | 0.2427 | 0.2582 | 0.4100 | 125/125 |
| M1 σ=1.0 | +0.2846 | 0.2846 | 0.2977 | 0.4402 | 125/125 |
| M1 σ=1.2 | +0.3217 | 0.3217 | 0.3342 | 0.4794 | 125/125 |
| M2 | −0.2699 | 0.2699 | 0.2771 | 0.3684 | 125/125 |
| M3A | −0.3089 | 0.3089 | 0.3155 | 0.4115 | 125/125 |
| M3B | −0.3783 | 0.3783 | 0.3841 | 0.4918 | 125/125 |
| M4 | +0.0441 | 0.1897 | 0.2248 | 0.4444 | 125/125 |
| M5 | −0.3783 | 0.3783 | 0.3841 | 0.4918 | 125/125 |

M1 blur sigma càng lớn thì sai số đường kính càng tăng. CI bootstrap 95% cho mức tăng MAE so với M0 là [0.0449, 0.0550] mm ở σ=0.5; [0.1088, 0.1258] ở σ=0.8; [0.1491, 0.1702] ở σ=1.0; [0.1834, 0.2103] ở σ=1.2. Với M2–M5, CI tăng MAE so với M0 lần lượt là [0.0930, 0.1957], [0.1325, 0.2330], [0.1999, 0.3042], [0.0246, 0.1040] mm. Tất cả đều dương trong lần bootstrap này.

M0 D_H2 trên development có MAE 0.1385 mm; holdout 0.1069 mm. M4 tương ứng 0.1995 và 0.1710 mm. M2/M3A/M3B/M5 có MAE trên holdout lần lượt 0.2755/0.3144/0.3810/0.3810 mm. Không thấy dấu hiệu refinement có ích riêng trên holdout.

### Tương tác hình học (M0, cùng bộ phôi)

| Model | Bias (mm) | MAE (mm) | RMSE (mm) |
|---|---:|---:|---:|
| H0_baseline | +0.0589 | 0.1106 | 0.1414 |
| A_H2 | −0.0015 | 0.0655 | 0.0806 |
| D_H1 | +0.0944 | 0.0995 | 0.1322 |
| D_H2 | +0.1245 | 0.1253 | 0.1513 |

Đây là đánh giá với đường kính danh nghĩa, không phải ChArUco độc lập. Trong bootstrap ghép cặp theo 25 vị trí, chênh MAE M0 của A_H2 so với H0 là −0.0451 mm (CI95% [−0.0867, −0.0057]); D_H1 là −0.0111 mm ([-0.0662, +0.0430]); D_H2 là +0.0147 mm ([-0.0302, +0.0614]). Chênh lệch giữa các ứng viên chưa xác nhận frame/gốc tuyệt đối. Bảng paired geometry chi tiết theo phương pháp nằm ở `geometry_interaction/model_pair_comparison.csv`.

### Xu hướng vị trí, lặp lại, profile

D_H2/M0 cho slope sai số-X +0.000807 mm/mm (r=0.780, R²=0.608), Y −0.000148 mm/mm (r=−0.152, R²=0.023), bán kính 0.000838 mm/mm (R²=0.141). Độ dốc X giảm còn +0.000647 mm/mm với M2, nhưng MAE tổng tăng; M4 có R² theo khoảng cách 0.766 và cũng tăng MAE. Vì vậy không được coi việc giảm một slope riêng lẻ là cải thiện metrology.

Profile sampling cho thấy nhiều chuyển tiếp gradient dọc cùng pháp tuyến; trung bình khoảng 6.2 peak cho ví dụ P01/R1 M2. M2 trung bình dịch biên −0.57 px trong mẫu đó và MAE displacement 0.66 px; tỷ lệ đa peak gần 100% ở contour mẫu, dù tỷ lệ cờ ambiguity toàn bộ thấp khoảng 1%. Vì vậy chưa thể xác định gradient/refit đang chọn biên mặt trên hay rim, sidewall hoặc bóng đổ. Không có ảnh độ sâu/nhãn ground truth biên để phân loại chắc chắn.

Độ lệch chuẩn đường kính theo lần lặp được lưu từng vị trí trong `repeatability.csv`; các ảnh lặp cùng vị trí không được xem như vị trí độc lập khi bootstrap. Module M2/M3A nhanh hơn M3B/M4; tại D_H2, median runtime xấp xỉ 34.8 ms (M2), 40.2 ms (M3A), 158.4 ms (M3B), 194.7 ms (M4), 162.5 ms (M5) mỗi ảnh theo thời điểm chạy. Runtime chỉ mang tính tham khảo trên máy chạy audit.

## Synthetic validation độc lập với ảnh thực

Đã chạy 1,626 dòng điều kiện supersampled 8×: cạnh thẳng, tròn, vành, chữ nhật xoay, lõm và lỗ trong; phase subpixel 0/0.25/0.5/0.75 px, blur, contrast, noise; thêm profile sidewall, shadow và kết hợp. Với biên bước đơn, MAE điểm biên trung bình tổng thể M0 0.575 px, M2 0.438, M3A 0.429, M3B 0.409, M4 0.429, M5 0.416. Với nhóm tròn/vành/lỗ, refine thường giảm sai số so với contour pixel nguyên. Góc sắc bị giảm confidence có chủ đích.

Khi thêm band sidewall/shadow, sai số có thể tăng: trên các trường hợp sidewall được dựng, MAE trung bình M0 0.517 px, M2 0.979, M3A 0.961, M3B 0.783, M4 0.915; profile sidewall+shadow còn khó hơn. Đây là cảnh báo về ambiguity và phụ thuộc profile, không phải mô hình quang học được hiệu chuẩn cho camera thật. Synthetic không thể thay ground truth trên ảnh phôi.

## Quyết định và giới hạn

1. **H có dấu hiệu sai lệch theo vị trí không?** Có dấu hiệu phụ thuộc vị trí, rõ nhất theo X với D_H2/M0; kết quả thay đổi đáng kể khi đổi hình học. Chưa thể quy toàn bộ xu hướng đó cho H0 vì phép đo phôi còn chứa segmentation/biên quan sát và các ứng viên không cùng gốc máy đã được xác nhận độc lập.
2. **Có cần tính lại H không?** Chưa nên thay H sản xuất từ Phase 3. Nhưng cần một phép đo độc lập diện rộng (ChArUco có tọa độ/căn chỉnh với bàn máy hoặc artefact đo kích thước đã hiệu chuẩn) để quyết định; ứng viên A_H2 cho MAE danh nghĩa tốt hơn không phải đủ căn cứ gán gốc máy.
3. **Có cần chụp lại ChArUco không?** Có, nếu ảnh hiện có không ghi lại đầy đủ vị trí/góc nghiêng và trạng thái đặt phẳng, hoặc không phủ cùng vùng nhìn với phôi. Bộ ảnh hiện có có thể dùng kiểm tra khoảng cách nội bộ; không dùng để suy ra gốc tuyệt đối nếu vị trí bảng không biết.
4. **Bộ 125 ảnh còn dùng được không?** Có: giữ nguyên để baseline, repeatability, vị trí và A/B offline; không cần chụp lại chỉ để chạy lại phép đo. Tuy nhiên, không có nhãn biên mặt trên, nên không đủ để xác nhận M2–M5 đúng hơn về mặt vật lý.
5. **Dữ liệu cần bổ sung:** bản đo xác nhận kích thước bàn (xác định riêng 299/300 mm và dung sai), kích thước chính xác lưới/marker và phiên bản ChArUco, khoảng cách gốc bàn cờ đến mốc bàn máy (X/Y và định hướng), xác nhận mặt nào của phôi được đo và chiều dày thực, chiều cao camera đo từ chuẩn cơ khí có định nghĩa, tối thiểu 2–3 chiều dài chuẩn/artefact được đặt ở tâm và rìa vùng nhìn, cùng ảnh phóng đại/profile ánh sáng hoặc nhãn biên trên độc lập.

Kết luận Phase 3: giữ M0/H hiện hành làm tham chiếu nghiên cứu, không chuyển refinement sang sản xuất. Dữ liệu hiện tại gợi ý hình học có thể góp phần vào xu hướng vị trí, nhưng chưa tách được khỏi quan sát cạnh. Cần chuẩn đo độc lập trước khi hiệu chỉnh H hoặc xác nhận thuật toán xác định biên trên.

## Tệp đầu ra

CSV và hình được lưu cạnh báo cáo: `method_comparison.csv`, `paired_bootstrap.csv`, `geometry_interaction/`, `spatial_regression_position_means.csv`, `repeatability.csv`, `boundary_quality.csv`, `profile_analysis/`, `baseline_audit/`, `synthetic_validation/`, `representative_images/`, `figures/`. Cấu hình đóng băng ở `configs/phase3_boundary.json`. Bộ kết quả được đóng gói riêng trong `ket_qua/phase3_boundary_bundle.zip` (không kèm ảnh JPG gốc).
