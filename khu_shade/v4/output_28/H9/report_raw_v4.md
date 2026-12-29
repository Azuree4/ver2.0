# Thực nghiệm V4 · raw

Mỗi dòng thống kê dùng một loại phôi, đại lượng, chế độ và hiệu chuẩn.
H9 là lần gá ChArUco 9×9. H3_control là đối chứng với hiệu chuẩn V3 của ảnh lịch sử.

- `chua_bu` có 126 ảnh đầu vào, 126 ảnh dùng H9, 0 ảnh đối chứng H3, 0 ảnh loại. Có 125 ứng viên và 0 mô hình bị loại.
- `bu_thi_sai` có 126 ảnh đầu vào, 126 ảnh dùng H9, 0 ảnh đối chứng H3, 0 ảnh loại. Có 125 ứng viên và 0 mô hình bị loại.

| H | Chế độ | Phôi | Kích thước | n | TB (mm) | SD lặp gộp (mm) | Khoảng TB vị trí (mm) | Bias | MAE | RMSE | Max tuyệt đối |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H9 | chua_bu | tron_dac | d_ngoai_mm | 125 | 41.9831 | 0.0061 | 0.1268 | 0.0706 | 0.0706 | 0.0767 | 0.1754 |
| H9 | bu_thi_sai | tron_dac | d_ngoai_mm | 125 | 41.7944 | 0.0061 | 0.1262 | -0.1181 | 0.1181 | 0.1218 | 0.1591 |

SD lặp gộp dùng phương sai mẫu trong cùng vị trí. Khoảng vị trí là max − min của các trung bình vị trí. Hai chỉ số này chỉ dùng ảnh đơn có mã P. Ảnh MIX và MULTI tham gia thống kê kích thước chung. Bộ nhiều loại chưa có mã cá thể để tách biến thiên giữa các phôi khỏi biến thiên theo vị trí.

Dấu — chỉ đại lượng thiếu dữ liệu đối chiếu. Các tâm chưa có tọa độ chuẩn độc lập. Độ dày CIR 2 mm có trong sổ đo. Các độ dày còn lại là giá trị danh định của V4.

Chuẩn đường kính CIR là 41.9125 mm, trung bình của [41.99, 41.97, 41.86, 41.83] mm. Sai số bằng số đo ảnh trừ chuẩn.
