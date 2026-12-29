# Thực nghiệm V4 · anh_phoi

Mỗi dòng thống kê dùng một loại phôi, đại lượng, chế độ và hiệu chuẩn.
H9 là lần gá ChArUco 9×9. H3_control là đối chứng với hiệu chuẩn V3 của ảnh lịch sử.

- `chua_bu` có 45 ảnh đầu vào, 45 ảnh dùng H9, 0 ảnh đối chứng H3, 0 ảnh loại. Có 74 ứng viên và 0 mô hình bị loại.
- `bu_thi_sai` có 45 ảnh đầu vào, 45 ảnh dùng H9, 0 ảnh đối chứng H3, 0 ảnh loại. Có 74 ứng viên và 0 mô hình bị loại.

| H | Chế độ | Phôi | Kích thước | n | TB (mm) | SD lặp gộp (mm) | Khoảng TB vị trí (mm) | Bias | MAE | RMSE | Max tuyệt đối |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H9 | chua_bu | mo_bia | d_ngoai_mm | 31 | 52.0789 | 0.0073 | 0.0538 | — | — | — | — |
| H9 | chua_bu | mo_bia | d_trong_mm | 31 | 42.7193 | 0.0054 | 0.1120 | — | — | — | — |
| H9 | chua_bu | vanh_khuyen | d_ngoai_mm | 22 | 52.1284 | 0.0024 | 0.2046 | — | — | — | — |
| H9 | chua_bu | vanh_khuyen | d_trong_mm | 22 | 42.6983 | 0.0061 | 0.2476 | — | — | — | — |
| H9 | chua_bu | chu_nhat | chieu_dai_mm | 21 | 90.9381 | 0.0075 | 0.4460 | — | — | — | — |
| H9 | chua_bu | chu_nhat | chieu_rong_mm | 21 | 60.4696 | 0.0095 | 0.3298 | — | — | — | — |
| H9 | bu_thi_sai | mo_bia | d_ngoai_mm | 31 | 51.8449 | 0.0073 | 0.0536 | — | — | — | — |
| H9 | bu_thi_sai | mo_bia | d_trong_mm | 31 | 42.5273 | 0.0054 | 0.1115 | — | — | — | — |
| H9 | bu_thi_sai | vanh_khuyen | d_ngoai_mm | 22 | 51.8941 | 0.0024 | 0.2037 | — | — | — | — |
| H9 | bu_thi_sai | vanh_khuyen | d_trong_mm | 22 | 42.5063 | 0.0061 | 0.2465 | — | — | — | — |
| H9 | bu_thi_sai | chu_nhat | chieu_dai_mm | 21 | 90.3863 | 0.0075 | 0.4433 | — | — | — | — |
| H9 | bu_thi_sai | chu_nhat | chieu_rong_mm | 21 | 60.1027 | 0.0094 | 0.3278 | — | — | — | — |

SD lặp gộp dùng phương sai mẫu trong cùng vị trí. Khoảng vị trí là max − min của các trung bình vị trí. Hai chỉ số này chỉ dùng ảnh đơn có mã P. Ảnh MIX và MULTI tham gia thống kê kích thước chung. Bộ nhiều loại chưa có mã cá thể để tách biến thiên giữa các phôi khỏi biến thiên theo vị trí.

Dấu — chỉ đại lượng thiếu dữ liệu đối chiếu. Các tâm chưa có tọa độ chuẩn độc lập. Độ dày CIR 2 mm có trong sổ đo. Các độ dày còn lại là giá trị danh định của V4.
