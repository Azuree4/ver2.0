# Chạy bộ anh_phoi với H v3 từ anh_tim_H

- H fit từ `anh_tim_H.jpg`, ChArUco 10×7 ô, kích thước thực 252×175 mm, marker 18 mm; K/D giữ nguyên.
- Gốc O lấy từ giao cạnh trái/cạnh đáy tấm xanh trong `raw/nen.jpg` theo cách `demo_phoi`; chiều cao camera bù thị sai là 445 mm.
- Đầu vào: 45 ảnh trong `../anh_phoi/`.
- Chưa bù: 74 đối tượng trong 45 ảnh; loại {'mo_bia': 31, 'chu_nhat': 21, 'vanh_khuyen': 22}; đường kính ngoài trung bình trên các đối tượng tròn 51.8483 mm.
- Đã bù thị sai: 74 đối tượng trong 45 ảnh; đường kính ngoài trung bình trên các đối tượng tròn 51.6153 mm.
- Đối tượng ghép cặp giữa hai chế độ: 74.

CSV nằm trong `ket_qua_anh_phoi_chua_bu/` và `ket_qua_anh_phoi_bu_thi_sai/`; bảng đối chiếu là `so_sanh_anh_phoi_hai_che_do.csv`.
