# Báo cáo baseline Phase 1

- Cấu hình khóa: `{'pipeline': 'B_HSV_background', 'channels': 'SV', 'weights': [0.0, 0.7, 0.3], 'blur': 3, 'morph': 3, 'threshold': 'otsu', 'scale': 1.0}`
- Số ảnh tìm thấy theo regex: 125/125; ảnh thiếu: 0; lỗi/ảnh không đúng kích thước được ghi trong audit.
- Thành công: 125/ 125; lỗi phát hiện: 0.
- Pooled within-position SD (đường kính): 0.023142 mm
- Tái lập 15 ảnh development khớp chính xác: 15/15.

## Chỉ số theo tập

| Tập | Thành công | Bias (mm) | MAE (mm) | RMSE (mm) | SD (mm) | P95 AE (mm) |
|---|---:|---:|---:|---:|---:|---:|
| development | 15/15 (100.0%) | 0.06919625235539305 | 0.11155402821216948 | 0.14677020535676008 | 0.1339777640416803 | 0.2643124631056074 |
| repeat_seen_positions | 60/60 (100.0%) | 0.07462421285613476 | 0.11851935153898233 | 0.15033637509510162 | 0.13160902240594366 | 0.30448191800724755 |
| holdout_unseen_positions | 50/50 (100.0%) | 0.03697143921765246 | 0.10080008582743233 | 0.12796416446338044 | 0.12375065478691544 | 0.2671133403007854 |
| all_125 | 125/125 (100.0%) | 0.05891174814065283 | 0.11059580645514479 | 0.14136266289658359 | 0.12901928616234143 | 0.28189044611763164 |
| mean_of_25_positions | 25/25 (100.0%) | 0.05891174814065282 | 0.10887758871320141 | 0.13983907176478227 | 0.12943938383084402 | 0.2655823795874288 |

## Phân tích xu hướng

- Sai số có tương quan Pearson với Y là 0.909, Spearman 0.928; hồi quy đơn theo Y có slope 0.001343 mm/mm và R²=0.826. Theo X, tương quan yếu hơn rõ rệt; xem bảng hồi quy để biết các yếu tố khác.
- Trong bốn mô hình không gian, M3/M4 cần được so sánh bằng LOPO: RMSE M3=0.0591 mm, M4=0.0437 mm. Hệ số khớp trên 25 vị trí không chứng minh nguyên nhân và không được dùng bù sai số.
- Mẫu hình theo Y là dấu hiệu chẩn đoán phù hợp với sai số chiếu/hiệu chuẩn còn lại theo vùng bàn; cũng có thể liên quan sai khác mặt phẳng Z, biên phân đoạn hoặc độ phẳng/bố trí bàn. Dữ liệu hiện tại chưa đủ để kết luận nguyên nhân; cần phép đo tọa độ/đường kính độc lập tại các vị trí.

## Kiểm tra dữ liệu và giới hạn

- Hash trùng: 0; shape ảnh: {'(1080, 1920, 3)': 125}.
- Độ sáng ảnh trung bình quan sát từ 117.78 đến 124.43; phương sai Laplacian từ 72.57 đến 77.37.
- `vi_tri_5x5.csv` ghi tâm phát hiện trung bình theo vị trí để lập chỉ mục, được gắn nhãn ước lượng; không xem là ground truth.
- Khoảng cách principal point được tính trên ảnh undistort; khoảng cách optical-axis foot được tính trên mặt phẳng máy; hai đại lượng không đồng nhất.
- Độ sáng nền cục bộ là trung bình patch 81×81 px tại vị trí tâm trong ảnh nền `nen.jpg`; chỉ có một ảnh nền chung nên không đo được biến động nền theo lần chụp.
- Các biểu đồ overlay và các bảng được tạo từ ảnh/kết quả đo thực tế; không nội suy dữ liệu.
