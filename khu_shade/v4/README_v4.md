# Đo hình học phôi trong hệ máy · V4

V4 dùng ảnh [charuco9x9.jpg](charuco9x9.jpg) để hiệu chuẩn mặt bàn $Z=0$. [H và pose](homography_machine.json) cùng [ảnh đánh dấu mốc bàn, trục và ID](charuco9x9_debug.png) thuộc lần gá này. Trong hai bộ thực nghiệm hiện có, cả 171 ảnh đều lệch mốc bàn so với ảnh mới. Các kết quả phôi đã chạy lại mang nhãn **H3_control**. Hiện chưa có phép đo phôi thật xác nhận độ chính xác của H9.

## Hiệu chuẩn và gốc máy

- Bảng có 9 × 9 ô, bước danh định 30 mm, cạnh marker danh định 22 mm. V4 giải mã đủ 40 marker ID 0–39, kiểm tra vị trí và thứ tự cả bốn đỉnh của mỗi marker với mẫu OpenCV, rồi fit 64 góc giao lưới ID 0–63. Dictionary chạy là **DICT_5X5_50**. Bốn dictionary 50/100/250/1000 có cùng từ mã ở các ID in trên bảng. Chỉ từ ảnh này chưa thể xác định tùy chọn dung lượng trên PDF nguồn. Mẫu OpenCV mặc định khớp cả 40 ô, và quy ước legacy cho số hàng lẻ cho cùng bố trí. [Calib.io ChArUco](https://calib.io/products/charuco-targets) · [Tùy chọn bộ tạo bảng](https://calib.io/pages/camera-calibration-pattern-generator)
- K và D đọc từ [hồ sơ nội tại 1920 × 1080](../camera_calibration_KD_reference.json). Ảnh mới đúng độ phân giải và thiếu EXIF xác nhận camera, tiêu cự hay chế độ crop. Việc dùng lại K/D giả định quang học giữ nguyên. Bước 30 mm lấy theo cấu hình được cung cấp, chưa có số đo độc lập trên bản in.
- Fit H từ pixel đã khử méo sang mm của bảng. Dùng chính ảnh mới để fit đường thẳng trên các dải mép ngoài màu xanh trong mặt phẳng mm. +X dọc mép trên sang phải, +Y vuông góc tới phía trên ảnh. Tờ in che mốc trắng dưới trái. Đáy được suy từ đầu mút xanh dưới phải và giả thiết song song với mép trên. Giao với cạnh trái cho O. Đây là đăng ký hình học theo cạnh bàn, còn thiếu điểm máy đã đo để kiểm định độc lập.
- O chiếu về ảnh gốc ở **(590,687; 912,198) px**. Góc ngoài lưới dưới trái vật lý có **(x0, y0) = (10,762; 11,693) mm**. Bảng có xoay nhẹ so với bàn, nên phải dùng toàn bộ ma trận board_to_machine cho các góc còn lại. Tọa độ (0,0) của mẫu OpenCV nằm ở góc khác trên ảnh.
- H có 64/64 inlier, RMS **0,103 mm**, lớn nhất **0,204 mm** trên chính ảnh fit. solvePnP dùng điểm máy và pixel gốc kèm K/D. Tâm chiếu ước lượng $C=-R^Tt=(152,493;\ 146,599;\ 448,306)$ mm. RMS chiếu lại bằng pose **1,666 px**, lớn nhất **2,699 px**. H phẳng có nhiều bậc tự do hơn pose ràng buộc bởi K/D. Sai số dư của H, sai số dư của pose và sai số kích thước phôi là ba đại lượng khác nhau.
- Các lần hiệu chuẩn cho chiều cao từ 444,33 đến 448,31 mm. V4 chọn **$C_z=445$ mm** làm chiều cao quy ước cho công thức bù thị sai và báo cáo H9. Hàm `load_calibration()` lấy $C_x,C_y$ từ pose và đọc chiều cao cố định từ [calib.json](calib.json) kể cả sau khi chạy lại bước tính H.

### Gốc O khi đo phôi

Trên ảnh có tam giác trắng, V4 dùng giao hai cạnh vuông ở góc dưới trái làm O. Hàm `marker_origin` tìm hai mép sáng bằng trung vị chênh lệch mức xám trên nhiều hàng và cột gần góc bàn. Trong `kiem_tra_anh.csv`, `nguon_O` ghi `tam_giac_trang` khi nhận được mốc và `hieu_chuan` khi phải dùng gốc hiệu chuẩn. Hai cột `O_x_px`, `O_y_px` ghi gốc trên ảnh gốc.

Gọi $s$ là tọa độ mm của góc trắng ở Z = 0 trong hệ hiệu chuẩn. V4 trừ $s$ khỏi cả tọa độ mặt bàn và $C_{xy}$ trước khi bù thị sai. Vì thế tọa độ tâm, phần tịnh tiến của SE(2) và dấu cộng vàng cùng tham chiếu một gốc. X hướng sang phải, Y lên trên. Kiểm tra độ lệch lần gá vẫn dùng bốn mốc trước khi dời gốc.

## Luồng xử lý

[Lưu đồ tổng thể V4 (PNG)](luu_do_tong_the_v4.png) · [Bản chỉnh sửa bằng draw.io](luu_do_tong_the_v4.drawio)

~~~mermaid
flowchart TD
    A[Ảnh gốc] --> B{Kiểm tra độ phân giải và mốc bàn}
    B -->|Khác lần gá| E[Ghi lý do vào nhật ký ảnh]
    B -->|Đúng lần gá| C[Giới hạn vùng bàn xanh]
    C --> D[Kênh R và Otsu trong vùng bàn]
    D --> F[Thành phần liên thông và ngưỡng cục bộ]
    F --> G[Marching Squares và contour subpixel]
    G --> I[Undistort từng điểm bằng K và D]
    I --> J[Homography tới Z bằng 0]
    G --> H[Nhận dạng sơ bộ để chọn chiều dày]
    H --> K[Bù tia tới mặt đo]
    J --> K
    K --> L[Fit đường tròn hoặc bốn đường thẳng trong mm]
    L --> M{Inlier và hình học hợp lệ}
    M -->|Không| N[Ghi ứng viên chưa xác định]
    M -->|Có| O[Nhận dạng cuối và kiểm tra lại chiều dày]
    O --> P[Tâm, kích thước, hướng và SE2 nếu xác định được]
~~~

Phân đoạn giữ logic V4. Otsu tách vùng sáng trong bao lồi nền xanh đã co biên. Trong mỗi ROI, ngưỡng cục bộ bằng trung bình hai trung vị của lõi và vành nền lân cận. Marching Squares nội suy đường mức trên kênh R. Bao ngoài, lỗ lớn và dấu nhỏ dùng cùng contour subpixel ở cả hai chế độ.

Với pixel gốc $p$, đặt $u=\mathrm{undistortPoints}(p,K,D,P=K)$ và $\pi([a,b,w]^T)=[a/w,b/w]^T$. Toàn bộ phôi dùng chung [phép đổi tọa độ và phép nghịch](geometry_v4.py).

$$
q_0=\pi(H[u_x,u_y,1]^T),\qquad q_z=C_{xy}+(1-z/C_z)(q_0-C_{xy}).
$$

Chế độ none dùng $z=0$. Chế độ top dùng [chiều dày theo loại](workpieces.json). Sổ thước cặp ghi chiều dày đĩa CIR là 2 mm. Vành khuyên và mở bia dùng 2 mm, chữ nhật dùng 2,7 mm theo cấu hình danh định V4. Chưa có sổ đo ba loại này. Cấu trúc lỗ và tỷ lệ diện tích so với hình chữ nhật bao chỉ dùng chọn chiều dày sơ bộ. Nếu kết quả fit đổi chiều dày thì fit lại. [Phiếu đo CIR](../../demo_1214/phoi_tron/notes/do_duong_kinh.csv)

| Mô hình | Fit, nhận dạng và đại lượng xuất |
|---|---|
| Tròn đặc | RANSAC ba điểm và tinh chỉnh bình phương tối thiểu như V4. Ngưỡng phần dư bán kính 0,24 mm, trên 90% biên ngoài là inlier. Đường kính bằng 2r, tâm từ fit ngoài. |
| Vành khuyên | Biên ngoài và lỗ chính đều đạt ngưỡng tròn, lỗ nằm trong đường tròn ngoài. Tâm bằng trung bình hai tâm. +X hướng tới trọng tâm dấu nhỏ khi có một dấu duy nhất. |
| Mở bia | Một lỗ chính tròn, một lỗ lớn ở phần nhô ngoài và cung ngoài có 50–90% inlier. Đường kính ngoài mô tả cung tròn của phần vành. Tâm lấy từ lỗ chính, +X hướng ngược dấu nhỏ. |
| Chữ nhật | minAreaRect trong mm khởi tạo bốn cạnh. Gán điểm cho cạnh gần nhất, fit từng đường $n_i^Tq=c_i$ bằng RANSAC/SVD, ngưỡng 0,60 mm. Mỗi cạnh cần ít nhất 80% inlier, phủ ít nhất 80% chiều dài sơ bộ. Kiểm tra tứ giác lồi, vuông góc và song song trong 5°. Giao các cạnh kề cho bốn góc. Lấy trung bình mỗi cặp cạnh đối để tính dài, rộng và trung bình bốn góc để tính tâm. |
| Chưa xác định | Xuất component_id, lý do loại và vẽ biên ứng viên. Loại khỏi thống kê kích thước. |

Các dung sai trên là tham số kiểm tra mô hình theo đơn vị mm và độ. Đường kính thước cặp chỉ tham gia đánh giá sau cùng. Cột rms_mm dùng phần dư hướng kính trên inlier biên ngoài, hoặc RMS khoảng cách vuông góc tới cạnh cho chữ nhật. rms_inner_mm ghi riêng phần dư lỗ. edge_ratios ghi bốn tỷ lệ inlier cạnh. Kích thước pixel tính từ mô hình đã fit trong mm bằng chiếu ngược.

## Góc và SE(2)

Với tâm $o=(x,y)$, đặt $u=(u_x,u_y)$ là hướng +X đơn vị, $v=(-u_y,u_x)$, $\theta=\mathrm{atan2}(u_y,u_x)$. Góc máy xuất bằng độ. Góc ảnh dùng atan2 với dấu âm của độ chênh hàng pixel. Chữ nhật lấy hướng trung bình hai cạnh dài, chọn chiều có thành phần +X máy dương (nếu thẳng đứng chọn +Y). Hướng vật lý của chữ nhật có chu kỳ 180°. Đĩa tròn, chi tiết thiếu dấu, hoặc chữ nhật có hai kích thước chênh không quá dung sai đường thẳng chỉ xuất tâm khi hướng mơ hồ.

$$
{}^{may}T_{phoi}=\begin{bmatrix}u_x&-u_y&x\\u_y&u_x&y\\0&0&1\end{bmatrix},\qquad
p_{may}=o+u\,p_x+v\,p_y.
$$

CSV ghi các cột vector và ma trận 3 × 3 dạng JSON khi xác định được hướng. Trên ảnh debug, +X màu tím hồng và +Y màu xanh lơ, mỗi vector dài 14 mm trên mặt đo.

## Dữ liệu và đánh giá thực nghiệm

Bộ raw gồm 125 ảnh đĩa ở 25 vị trí × 5 lần và một ảnh nền. Bộ anh_phoi gồm 45 ảnh với 74 phôi. So sánh bốn góc bàn suy ra từ cùng các dải mép trong hệ pixel gốc, trước bước đổi tọa độ. Ngưỡng phân biệt lần gá là 3 px. Độ dịch lớn nhất trong bốn mốc của ảnh cũ so với nền cũ nằm trong 0–2,893 px. So với ảnh H9, khoảng này là 5,435–6,342 px ở raw và 4,335–6,142 px ở anh_phoi. Ảnh nền gỗ và nền gạch cũng khác nhau. Kiểm tra mốc là phép sàng lọc lần gá, cần nhật ký camera hoặc mốc độc lập cho các thay đổi nhỏ hơn ngưỡng.

Chế độ mặc định chỉ xử lý ảnh phù hợp với H9. Tùy chọn đối chứng trên hai bộ cũ dùng H và pose V3 khi ảnh khớp nền cũ. Cột hieu_chuan trong kết quả và nhãn ảnh debug cho biết phép hiệu chuẩn của từng ảnh. kiem_tra_anh.csv ghi cả ảnh nền, độ dịch, lựa chọn H và lý do loại. Các báo cáo tách theo H, loại, kích thước và chế độ bù.

Với sai số $e_i=d_i-d_{ref}$, Bias là trung bình $e_i$, MAE là trung bình $|e_i|$, RMSE là $\sqrt{\mathrm{mean}(e_i^2)}$, sai số lớn nhất là $\max |e_i|$. Độ lặp lại gộp $s_w=\sqrt{\sum_p(n_p-1)s_p^2/\sum_p(n_p-1)}$. Biến thiên vị trí lấy khoảng giữa trung bình vị trí lớn nhất và nhỏ nhất. Chỉ bộ CIR có số đo kích thước thực gắn với mẫu. Dữ liệu vị trí và góc chưa có chuẩn máy độc lập.

- [Báo cáo đĩa CIR](report_raw_v4.md) · [25 vị trí, hai chế độ](sai_so_25_vi_tri.csv) · [Biểu đồ đường kính](kich_thuoc_theo_vi_tri_raw.png). Trong CSV, D0 là trung bình chưa bù, D1 là trung bình có bù. Dpx là đường kính pixel trung bình chưa bù.
- [Báo cáo phôi nhiều loại](report_anh_phoi_v4.md) · [Thống kê vị trí](thong_ke_vi_tri_anh_phoi.csv) · [Biểu đồ kích thước](kich_thuoc_theo_vi_tri_anh_phoi.png). Các phép đo nhiều phôi trong một ảnh được ghép giữa hai chế độ bằng ID thành phần liên thông.
- [Hồ sơ JSON raw](summary_raw_v4.json) · [Hồ sơ JSON anh_phoi](summary_anh_phoi_v4.json). Các báo cáo cho biết số ảnh, mô hình bị loại, độ lặp lại và độ biến thiên theo vị trí.

## Tái lập từ thư mục gốc dự án

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$v4 = "khu_shade/v4"
& $py "$v4/fit_homography_v4.py"
foreach ($d in "raw", "anh_phoi") {
    & $py "$v4/do_bien_dang_v4.py" --input "khu_shade/$d" --output "$v4/ket_qua_${d}_chua_bu" --parallax none --matched-control
    & $py "$v4/do_bien_dang_v4.py" --input "khu_shade/$d" --output "$v4/ket_qua_${d}_bu_thi_sai" --parallax top --matched-control
}
& $py "$v4/summarize_v4.py"
& $py "$v4/test_v4.py"
~~~

Với bộ phôi của lần gá mới, truyền thư mục ảnh qua --input và chạy hai lần với --parallax none và --parallax top vào hai thư mục kết quả riêng. Bỏ --matched-control để chỉ dùng H9. Các test bao phủ phép chiếu thuận/nghịch tại ba độ cao, chiều trục máy, ảnh tổng hợp có kích thước biết trước, SE(2), loại tam giác và loại ảnh lịch sử khi chạy với H9.
