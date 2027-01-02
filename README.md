# Đo phôi bằng camera và mô phỏng khắc laser

[Tổng hợp đo phôi ngày 29/12](khu_shade/v5/ket_qua_2912/tong_hop.csv) · [Chạy Laser Simulator V2](laser_simulator_v2/README.md) · [Lịch sử cập nhật](https://github.com/Azuree4/ver2.0/commits/main/)

Laser Simulator V2 dùng bộ nhận dạng V4. V5 là nhánh thử nghiệm hiệu chuẩn và đo phôi riêng. Khi xử lý ảnh, hãy dùng thông số camera và ma trận homography của cùng phiên bản.

## Tra cứu theo công việc

| Công việc | Tài liệu và dữ liệu |
| --- | --- |
| Tìm hiểu quy trình V4 | [Hướng dẫn](khu_shade/v4/README_v4.md) · [Lưu đồ](khu_shade/v4/luu_do_tong_the_v4.png) · [Bản draw.io](khu_shade/v4/luu_do_tong_the_v4.drawio) |
| Đối chiếu ngưỡng H9 ở 0,424 | [Mã thử nghiệm](khu_shade/v4/output_28/H9_anh_phoi_nguong_424/chay_thu.py) · [74 lượt đo](khu_shade/v4/output_28/H9_anh_phoi_nguong_424/ket_qua.csv) · [So sánh với thước kẹp](khu_shade/v4/output_28/H9_anh_phoi_nguong_424/so_sanh.csv) |
| Hiệu chuẩn V5 | [Kích thước bản in](khu_shade/v5/README_v5.md) · [Ô danh định 30 mm](khu_shade/v5/nominal_30mm/README_v5.md) · [Kiểm tra chéo](khu_shade/v5/validation.csv) |
| Đo phôi V5 | [Hướng dẫn](khu_shade/v5/DO_PHOI.md) · [Kiểm tra 45 ảnh](khu_shade/v5/ket_qua_2912/kiem_tra_anh.csv) · [97 lượt đo](khu_shade/v5/ket_qua_2912/ket_qua.csv) |
| Thiết kế và mô phỏng | [Bố cục trên phôi](laser_simulator_v2/design/) · [Lập đường chạy](laser_simulator_v2/simulation/routing.py) · [Kiểm thử](laser_simulator_v2/tests/) |

## Dữ liệu cần có khi chạy lại

- V5 dùng ảnh gốc trong `khu_shade/v5/anh_phoi_2912/`. Các bảng CSV có thể đọc trực tiếp trên GitHub. Độ lệch chuẩn trong bảng tổng hợp cho biết độ phân tán của các lượt đo. Để xác định sai số tuyệt đối cần số đo độc lập của từng phôi.
- [Gói H9](H9_424/Tai_len_Gemini/) cần thêm `08_ChArUco_9x9.jpg` và `10_Anh_goc_45.pdf` từ máy lưu dữ liệu để chạy lại mã `03_H9_424.txt`. Hai bảng `05_Tam_goc_kich_thuoc.csv` và `06_Doi_chieu_thuoc_kep.csv` lần lượt trùng với `ket_qua.csv` và `so_sanh.csv` trong [thư mục thử ngưỡng](khu_shade/v4/output_28/H9_anh_phoi_nguong_424/). Nếu cần dựng lại gói, sao chép hai bảng vào thư mục gói với tên tương ứng.

## Tìm thay đổi của một tệp

Ví dụ, để xem các lần cập nhật bảng tổng hợp V5 và mở một phiên bản cụ thể, thay `MA_COMMIT` bằng mã ở đầu dòng trong kết quả lệnh đầu.

```sh
git log --oneline --follow -- khu_shade/v5/ket_qua_2912/tong_hop.csv
git show MA_COMMIT:khu_shade/v5/ket_qua_2912/tong_hop.csv
```
