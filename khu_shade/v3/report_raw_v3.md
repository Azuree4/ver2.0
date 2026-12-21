# Kết quả chạy bộ raw bằng hiệu chuẩn v3

- Pipeline phân đoạn/fit giữ theo v2; đầu vào là ảnh gốc trong `../raw/`, K/D giữ nguyên và dùng H v3.
- Pitch vật lý dùng 252×175 mm cho bảng 10×7 ô (25,2×25,0 mm/ô); marker ChArUco 18 mm. Số đo span nội bộ cũ được lưu để đối chiếu, không còn đặt scale.
- Gốc O lấy theo giao cạnh trái/cạnh đáy tấm xanh trong `../raw/nen.jpg`, theo cách làm của `demo_phoi`, tức góc vuông tại miếng tam giác trắng. H đã dịch đăng ký theo giao điểm đo được `[4.89455133969832, -1.6031832143265503] mm` trong frame trước đăng ký.
- Pose bù thị sai dùng khoảng cách camera–mặt bàn đo là 445 mm.
- H mới chiếu ngược O về raw pixel [591.8432592383402, 916.4571663554378].
- Chạy chưa bù: `ket_qua_raw_chua_bu/ket_qua.csv` và PNG cùng tên ảnh.
- Chạy bù thị sai: `ket_qua_raw_bu_thi_sai/ket_qua.csv` và PNG cùng tên ảnh.
- Chế độ bù dùng ray-plane correction với tâm camera từ `camera_pose_v3.json`; độ dày là 2,0 mm cho chi tiết tròn và 2,7 mm cho chi tiết chữ nhật (theo logic v2).
- Tổng ảnh raw: 126; mỗi CSV có 125 dòng phôi, 125 ảnh có phôi. Ảnh nền không có phôi nên không tạo dòng CSV.
- Số dòng khớp để so sánh: 125.
- Độ dịch chuyển tâm do bù thị sai: median 0.5453 mm, mean 0.5129 mm, max 0.8038 mm.
- |ΔX| median/max: 0.2980/0.5490 mm; |ΔY| median/max: 0.3598/0.6047 mm.

CSV đối chiếu theo từng ảnh nằm tại `so_sanh_hai_che_do.csv`; số liệu tổng nằm trong `summary_raw_v3.json`. Bù thị sai chỉ ảnh hưởng các tọa độ và kích thước quy đổi mm; pixel, phân đoạn và fit biên giữ cùng thuật toán v2.
