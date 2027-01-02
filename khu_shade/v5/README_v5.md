# V5 · Hiệu chuẩn theo kích thước bản in

Tạm hiểu số đo theo chiều ảnh Anh homo. Sáu ô ngang dài 179,68 mm và sáu ô dọc dài 180,62 mm. Bước ô theo trục X và Y của bảng ChArUco lần lượt là **29,946667 mm và 30,103333 mm**. Giả định cùng mẫu in và tỷ lệ đều theo từng trục trên toàn bảng, kể cả ảnh v4 dùng suy chiều dài bàn.

Trong 38 ảnh Anh calib 2, X bảng hướng xuống và Y bảng hướng trái. Trong 3 ảnh Anh homo, X hướng phải và Y hướng xuống. Tọa độ 3D được nhân tỷ lệ theo ID góc nên bước ngang và dọc trên ảnh đổi chỗ khi bảng xoay. Nếu đảo cách hiểu số đo, RMS pose trên Anh homo tăng từ 0,295 lên khoảng 2,55 px. Đây là bằng chứng ủng hộ cách gán hiện tại, chưa xác nhận hướng đo thực tế.

Xem [hướng dẫn đo phôi V5](DO_PHOI.md) để chạy bộ `anh_phoi_2912` và đọc kết quả.

## Đối chiếu trên cùng tọa độ thực đo

| Chỉ tiêu RMS | K,D v2–v4 | K,D v5 ô 30 mm | K,D v5 thực đo |
|---|---:|---:|---:|
| Kiểm tra chéo 38 ảnh (px) | 1,209 | 0,736 | **0,363** |
| Pose trên 3 ảnh homo (px) | 1,144 | 0,692 | **0,295** |
| Fit H trung bình (mm) | 0,0987 | 0,0896 | **0,0894** |
| Góc giữ lại khi fit H (mm) | 0,1094 | 0,1019 | **0,1016** |

Chia theo thứ tự thời gian thành 5 nhóm, giữ riêng từng nhóm. Fit hai bộ v5 trên phần còn lại theo kích thước tương ứng. K,D cũ giữ cố định. Giải pose từng ảnh kiểm tra theo cùng kích thước thực đo. V5 mới thắng v2–v4 trên 38/38 ảnh. RMS fit nội tại 0,324 px từ 2.276 góc. Số liệu trong nominal_30mm dùng cả tọa độ kiểm tra danh định nên khác bảng trên.

Hiệu chỉnh cải thiện rõ pose và tỷ lệ kích thước. Sai số dư H thay đổi rất ít vì H có thể hấp thụ tỷ lệ riêng hai trục. Mỗi ảnh fit H riêng trên 64 góc. Kiểm tra chéo bằng cách giữ lại lần lượt 16 góc theo chỉ số cột modulo 4. Trên ảnh cuối, RMS giữ lại của v5 là 0,1064 mm, cao hơn v2–v4 ở 0,1040 mm. Đo lại trên chính lưới đã fit ở ảnh cuối cho trung bình 179,675 mm ngang và 180,627 mm dọc. Đây là kiểm tra tính nhất quán nội bộ.

| Tham số | V2–V4 | V5 danh định | V5 thực đo |
|---|---:|---:|---:|
| fx | 1135,217 | 1102,993 | 1100,903 |
| fy | 1124,021 | 1096,417 | 1100,075 |
| cx | 976,346 | 969,568 | 970,102 |
| cy | 539,323 | 543,204 | 542,643 |
| k1 | 0,000690 | −0,019246 | −0,019120 |
| k2 | 0,022749 | 0,028994 | 0,028002 |
| p1 | 0,000414 | 0,000722 | 0,000660 |
| p2 | 0,002276 | 0,001710 | 0,001727 |
| k3 | −0,034740 | −0,030459 | −0,029384 |

Qua 50 lần lấy mẫu ngẫu nhiên, độ phân tán RMS của điểm khử méo trong vùng bàn là 0,136 px với 15/19 ảnh cũ, 0,121 px với 15/38 ảnh mới và 0,062 px với 30/38 ảnh mới. SD fx tương ứng 12,91, 16,23 và 4,08 px. Từng hệ số vẫn nhạy với lựa chọn ảnh. Kết quả chưa xác nhận độ lặp giữa các lần gá.

## Sử dụng

Tại v5 chạy python calibrate_v5.py với NumPy và OpenCV có aruco. Giữ cấu trúc thư mục gốc để đọc Anh_calib và dữ liệu v4. Bản lưu nominal_30mm chứa mã và số liệu trước hiệu chỉnh. Xem validation.csv và comparison.json để đối chiếu từng ảnh.

Dùng camera_calibration_KD_reference.json và homography_machine.json cùng phiên bản ở 1920 × 1080. Điểm gốc qua cv2.undistortPoints(points,K,D,P=K), sau đó cv2.perspectiveTransform với homography_undistorted_pixel_to_machine_mm. Trên ảnh đã khử méo giữ K trong undistorted_calib và homo, áp dụng H trực tiếp. Ảnh debug dùng pixel gốc.

Mặc định dùng ảnh cuối 16h55m41, giả định giữ lần gá cuối. Từng H lưu trong WIN_*.json. Gốc ước lượng dịch khoảng 6,2 px giữa hai thời điểm nên không lấy trung bình H. Giấy che đáy bàn. Gốc dưới trái suy từ mép xanh trên, trái và chiều dài bàn Y khoảng 299,69 mm tính lại từ v4. O ảnh cuối khoảng (591,26 và 912,09) px. Cz 435,26–436,14 mm, chưa thay chiều cao bù thị sai 445 mm của v4. Cần mốc máy và phôi chuẩn độc lập để xác nhận sai số tuyệt đối.
