# Đo phôi trên bàn xanh · 29/12

Chạy từ thư mục gốc dự án bằng môi trường đã có NumPy, OpenCV và scikit-image. Giữ các thư mục v3 và v4 vì v5 dùng lại phép chiếu, RANSAC, kiểm tra mô hình và chiều dày phôi.

```powershell
.\.venv\Scripts\python.exe khu_shade/v5/do_bien_dang_v5.py
.\.venv\Scripts\python.exe khu_shade/v5/test_do_bien_dang_v5.py -v
```

Đầu vào là ảnh gốc 1920 × 1080 trong `anh_phoi_2912`. Cần ít nhất một ảnh bàn trống có tên bắt đầu bằng `bg`. Mọi ảnh, kể cả nền, đều qua bộ phát hiện. Tên loại và số phôi không tham gia nhận dạng. Dùng `--input`, `--output` để đổi thư mục. Khi thử ngưỡng khác, chẳng hạn `--alpha 0.5`, hãy chọn thư mục đầu ra riêng.

## Xem kết quả

- [Ảnh có bóng đậm](ket_qua_2912/anh/shadow_2.png) và [ảnh nhiều phôi](ket_qua_2912/anh/MIX_4.png) đặt biên đỏ, tâm xanh và mốc vàng ở bên trái. Bên phải là mặt nạ và kích thước mm. Số sau dấu # là ID trong từng ảnh.
- [Kết quả từng phôi](ket_qua_2912/ket_qua.csv) có tâm, góc, kích thước, tỷ lệ điểm khớp và RMS phần dư hình học. HCN ghi dài và rộng. MB và VK ghi đường kính ngoài phần vành, đường kính lỗ chính, bề rộng vành suy ra bằng nửa hiệu hai đường kính. L của MB là độ dài hình chiếu toàn biên lên hướng từ tâm lỗ tròn tới trung bình điểm biên lỗ mở bia.
- [Kiểm tra ảnh](ket_qua_2912/kiem_tra_anh.csv) ghi số phôi mỗi loại, số ứng viên bị loại, độ lệch góc bàn và tỷ lệ bóng trên vùng xét. `x_ban_mm`, `y_ban_mm` dùng H đầu vào trước bước ước lượng lại. Kiểm tra cả `status` và `uoc_luong` trước khi dùng số đo.
- [Tổng hợp](ket_qua_2912/tong_hop.csv) gộp các mẫu, tư thế và cả hai ảnh ước lượng. SD là độ phân tán của nhóm. [Vùng làm việc](ket_qua_2912/vung_lam_viec.json) lưu kích thước từng nền và bốn góc theo thứ tự trên trái, trên phải, dưới phải, dưới trái.
- `mask/*.png` lưu nhãn nguyên 0 ngoài vùng xét, 1 nền, 2 bóng trên nền, 3 phôi, 4 chưa xác định. `outputs/*.json` lưu các contour pixel gốc theo ID, biên ngoài trước rồi đến lỗ lớn và dấu nhỏ, kèm H và tâm camera sau đăng ký gốc.

## Vùng làm việc

[ban_v5.py](ban_v5.py) dùng H để tìm dải quét quanh bốn mép dự kiến của bàn khoảng 300 mm. Nội suy điểm vượt nửa mức xanh G−R, khử méo, fit đường thẳng bằng RANSAC và giao bốn cạnh. Đổi sang mm qua H, trung bình mỗi cặp cạnh đối rồi trung bình hai ảnh nền. Kết quả **299,41 × 299,70 mm** là ước lượng toàn mặt xanh. Vùng tìm phôi co vào 6 px và bỏ tam giác trắng.

Hai ảnh nền gần lần chụp 16h19 nên mặc định dùng `WIN_20261229_16_19_35_Pro.json`. Nhóm phôi chính dùng `homography_machine.json` lúc 16h55. Có thể chỉ định hai tệp bằng `--bg-h` và `--part-h`. Nếu chụp nền và phôi cùng lần gá, dùng cùng một H. Ảnh nền cung cấp mốc màu và bốn cạnh. Tỷ lệ mm vẫn phụ thuộc hiệu chuẩn ChArUco.

Nếu góc bàn lệch quá 4 px so với vị trí dự đoán, chương trình giả định bàn hình chữ nhật có kích thước vừa tính, dựng lại H từ bốn góc và ước lượng tâm camera bằng solvePnP. Hai ảnh `shadow_1`, `shadow_2` lệch 6,30 và 7,79 px, được đánh dấu `uoc_luong_4_canh`. Để kiểm chứng số đo trên các ảnh này cần bảng chuẩn cùng lần gá. Gốc lấy từ tam giác trắng khi thấy được. X sang phải và Y hướng lên.

## Tách bóng và đo cạnh

1. [do_bien_dang_v5.py](do_bien_dang_v5.py) căn ảnh nền theo bốn góc. Tỷ số tổng B+G với nền ước lượng độ sáng tương đối. Trung vị trên bàn xanh bù thay đổi phơi sáng. Vùng ngoài phôi có độ sáng dưới 79% mức nền đã bù được đánh dấu bóng sau lọc trung vị. Phôi dưới bóng vẫn ưu tiên nhãn phôi.
2. Otsu trên R kết hợp tỷ lệ đỏ so với B+G và độ tăng đỏ so với nền. Loại thành phần dưới 2.000 px, cảnh báo phôi chạm biên. Trong mỗi vùng ứng viên, lấy lõi co 5×5 và vành nền giãn 11×11 trừ 7×7 như v4. Tính trung bình riêng hai tập trong cửa sổ 25×25 trượt dọc biên, dùng trung vị của tập tương ứng khi thiếu mẫu.
3. Dùng `T(x,y) = bg + 0,424 × (fg − bg)` theo thử nghiệm v4. Marching Squares nội suy mức 0 của R−T trên ảnh gốc. `nguong_cuc_bo` ghi giá trị trung vị quanh biên. Hệ số 0,424 cần kiểm chứng lại bằng mẫu thật khi đổi vật liệu hoặc quang học.
4. Khử méo điểm biên, đổi sang mm, bù thị sai theo tâm camera của v5 và [chiều dày danh định v4](../v4/workpieces.json) 2,7 mm cho HCN, 2 mm cho MB và VK. [Bộ fit v4](../v4/fit_parts_v4.py) kiểm tra bốn cạnh HCN, hai đường tròn VK hoặc cung tròn và hai lỗ lớn của MB. Phôi chạm nhau, bị che khuất, vật liệu xanh gần màu bàn hoặc lệch khỏi dải quét mép bàn có thể gây bỏ sót.

## Kiểm tra

Đối chiếu bằng mắt số lượng theo loại trên 45 ảnh cho 35 HCN, 36 MB, 26 VK và hai ảnh nền không có phôi. [Bài kiểm tra](test_do_bien_dang_v5.py) kiểm tra từng ảnh, vùng tâm lỗ, hai ảnh có bóng và khung hình không hợp lệ. Thử giảm sáng theo dải Gaussian xuống 55% và 40% trên MIX_1, MIX_4, MIX_8 và RNG_P13. Mức thay đổi lớn nhất trong 72 phép so sánh dài, rộng hoặc đường kính là 0,0624 mm.

Chưa có nhãn bóng theo từng pixel hoặc số đo thước kẹp gắn với từng phôi trong bộ này. Muốn đánh giá sai số tuyệt đối, cần gắn mã mẫu, đo độc lập hai kích thước chính, chụp lại ở nhiều vị trí và góc, tách ảnh dùng chọn ngưỡng khỏi ảnh đánh giá rồi tính bias, MAE và sai số lớn nhất theo từng kích thước.
