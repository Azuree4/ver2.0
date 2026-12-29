# Thực nghiệm V4 · anh_phoi

Mỗi dòng thống kê dùng một loại phôi, đại lượng, chế độ và hiệu chuẩn.
H9 là lần gá ChArUco 9×9. H3_control là đối chứng với hiệu chuẩn V3 của ảnh lịch sử.

- `chua_bu` có 45 ảnh đầu vào, 0 ảnh dùng H9, 45 ảnh đối chứng H3, 0 ảnh loại. Có 74 ứng viên và 0 mô hình bị loại.
- `bu_thi_sai` có 45 ảnh đầu vào, 0 ảnh dùng H9, 45 ảnh đối chứng H3, 0 ảnh loại. Có 74 ứng viên và 0 mô hình bị loại.

| H | Chế độ | Phôi | Kích thước | n | TB (mm) | SD lặp gộp (mm) | Khoảng TB vị trí (mm) | Bias | MAE | RMSE | Max tuyệt đối |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H3_control | chua_bu | mo_bia | d_ngoai_mm | 31 | 51.8301 | 0.0065 | 0.0531 | — | — | — | — |
| H3_control | chua_bu | mo_bia | d_trong_mm | 31 | 42.5119 | 0.0050 | 0.1063 | — | — | — | — |
| H3_control | chua_bu | vanh_khuyen | d_ngoai_mm | 22 | 51.8768 | 0.0025 | 0.1760 | — | — | — | — |
| H3_control | chua_bu | vanh_khuyen | d_trong_mm | 22 | 42.4916 | 0.0057 | 0.2582 | — | — | — | — |
| H3_control | chua_bu | chu_nhat | chieu_dai_mm | 21 | 90.3771 | 0.0078 | 0.0665 | — | — | — | — |
| H3_control | chua_bu | chu_nhat | chieu_rong_mm | 21 | 60.2388 | 0.0099 | 0.2278 | — | — | — | — |
| H3_control | bu_thi_sai | mo_bia | d_ngoai_mm | 31 | 51.5971 | 0.0064 | 0.0529 | — | — | — | — |
| H3_control | bu_thi_sai | mo_bia | d_trong_mm | 31 | 42.3209 | 0.0050 | 0.1058 | — | — | — | — |
| H3_control | bu_thi_sai | vanh_khuyen | d_ngoai_mm | 22 | 51.6437 | 0.0025 | 0.1752 | — | — | — | — |
| H3_control | bu_thi_sai | vanh_khuyen | d_trong_mm | 22 | 42.3006 | 0.0057 | 0.2570 | — | — | — | — |
| H3_control | bu_thi_sai | chu_nhat | chieu_dai_mm | 21 | 89.8287 | 0.0077 | 0.0661 | — | — | — | — |
| H3_control | bu_thi_sai | chu_nhat | chieu_rong_mm | 21 | 59.8733 | 0.0098 | 0.2264 | — | — | — | — |

SD lặp gộp dùng phương sai mẫu trong cùng vị trí. Khoảng vị trí là max − min của các trung bình vị trí. Hai chỉ số này chỉ dùng ảnh đơn có mã P. Ảnh MIX và MULTI tham gia thống kê kích thước chung. Bộ nhiều loại chưa có mã cá thể để tách biến thiên giữa các phôi khỏi biến thiên theo vị trí.

Dấu — chỉ đại lượng thiếu dữ liệu đối chiếu. Các tâm chưa có tọa độ chuẩn độc lập. Độ dày CIR 2 mm có trong sổ đo. Các độ dày còn lại là giá trị danh định của V4.
