# Hiệu chuẩn V5

Ưu tiên K, D mới để khử méo trong vùng bàn cho lần chụp 29/12. Chưa xác nhận tọa độ máy tuyệt đối hoặc bù thị sai. Giữ nguyên các bản trước.

## Nội tại và sai số

Dùng 38/38 ảnh Anh calib 2, 2.276 góc, 1920 × 1080. Bảng ChArUco 9 × 9, DICT_5X5_50, ô 30 mm và marker 22 mm danh định theo v4. RMS fit 0,321 px. Bản cũ fit 19 ảnh bảng 10 × 7 khác, RMS 0,353 px. Hai RMS fit này không đủ để xếp hạng.

| Tham số | v2–v4 | v5 |
|---|---:|---:|
| fx | 1135,217 | 1102,993 |
| fy | 1124,021 | 1096,417 |
| cx | 976,346 | 969,568 |
| cy | 539,323 | 543,204 |
| k1 | 0,000690 | −0,019246 |
| k2 | 0,022749 | 0,028994 |
| p1 | 0,000414 | 0,000722 |
| p2 | 0,002276 | 0,001710 |
| k3 | −0,034740 | −0,030459 |

Chia 38 ảnh theo thời gian thành 5 nhóm liên tiếp. Với mỗi nhóm, fit lại v5 trên 4 nhóm còn lại, giữ cố định K,D cũ. Giải pose riêng từng ảnh kiểm tra cho cả hai bộ. RMS gộp theo góc giảm từ 0,632 xuống 0,359 px, tốt hơn trên 37 ảnh. Xem validation.csv.

## Độ ổn định

Mỗi cột dùng 50 lần lấy mẫu ngẫu nhiên không lặp trong mỗi lần, seed 42. Độ lệch chuẩn tham số tính giữa các lần fit. Độ phân tán tọa độ là RMS khoảng cách đến vị trí trung bình sau khử méo trên lưới bước 50 px trong vùng x 600–1350, y 160–910.

| Chỉ số | Cũ 15/19 | V5 15/38 | V5 30/38 |
|---|---:|---:|---:|
| SD fx (px) | 12,91 | 15,85 | 4,68 |
| SD fy (px) | 12,83 | 15,75 | 4,65 |
| SD k3 | 0,0126 | 0,0435 | 0,0074 |
| Phân tán tọa độ (px) | 0,136 | 0,119 | 0,063 |

Cùng 15 ảnh, tọa độ vùng bàn ổn định hơn nhẹ dù từng tham số K,D thường dao động mạnh hơn. Nên dùng trọn bộ 38 ảnh. Tập cũ và mới khác bảng và phân bố tư thế. Kết quả đo độ nhạy với chọn ảnh, chưa đo độ lặp giữa các lần gá độc lập. Không suy rộng ra góc ảnh.

## Homography ở Z = 0

Mỗi ảnh Anh homo có 64 góc. Fit H riêng cho từng bộ K,D và từng ảnh. Kiểm tra chéo H bằng cách lần lượt giữ lại một trong bốn nhóm cột (chỉ số cột modulo 4), fit trên 48 góc và kiểm tra 16 góc. Đơn vị mm.

| Giờ | Fit cũ | Fit v5 | Kiểm tra cũ | Kiểm tra v5 |
|---|---:|---:|---:|---:|
| 16h19m32 | 0,1005 | 0,0901 | 0,1120 | 0,0998 |
| 16h19m35 | 0,1003 | 0,0894 | 0,1120 | 0,0991 |
| 16h55m41 | 0,0950 | 0,0891 | 0,1039 | 0,1065 |

Chọn ảnh cuối theo thời gian làm mặc định, giả định giữ lần gá cuối. Trên ảnh này v5 kém hơn 0,0026 mm ở góc giữ lại. Các file WIN_*.json lưu từng lần. Gốc ước lượng dịch khoảng 6,2 px giữa hai thời điểm nên không lấy trung bình H.

Giấy che đáy bàn. Lấy hướng +X từ mép xanh trên, +Y lên trên, suy gốc dưới trái từ mép trái lộ ra và chiều dài bàn theo Y 298,66 mm ước tính lại từ ảnh và các góc bàn v4 với K,D mới. O ảnh cuối khoảng (591,23 và 912,09) px. Cần kiểm tra bằng mốc máy đã biết trước khi dùng tọa độ tuyệt đối. Sai số lưới không kiểm tra được gốc, kích thước thực bản in hoặc phôi. Cz từ pose v5 khoảng 434,5–435,4 mm, lệch so với 445 mm quy ước v4. Chưa thay chiều cao bù thị sai.

## Sử dụng

Chạy python calibrate_v5.py với NumPy và OpenCV có aruco. Giữ cấu trúc thư mục gốc vì phần so sánh đọc Anh_calib, K,D cũ và dữ liệu v4. Kết quả chi tiết ở comparison.json. Ảnh đã khử méo ở undistorted_calib và homo, ảnh debug dùng pixel gốc.

Đọc camera_calibration_KD_reference.json và homography_machine.json cùng thư mục v5. Với điểm ảnh gốc dùng cv2.undistortPoints(points,K,D,P=K), sau đó cv2.perspectiveTransform với homography_undistorted_pixel_to_machine_mm. Với ảnh đã khử méo giữ K, áp dụng H trực tiếp. Nếu chỉ cần hệ bảng, dùng homography_undistorted_pixel_to_board_mm.
