V2 - bù thị sai theo mặt trên của phôi

Code: do_bien_dang_v2.py
Kết quả anh_phoi: ket_qua_anh_phoi\ket_qua.csv và các PNG cùng tên
Kết quả raw:      ket_qua_raw\ket_qua.csv và các PNG cùng tên

V2 đọc K, D, H0 giống bản hiện tại. H0 đổi pixel ảnh sang XY của mặt bàn Z=0.
Pose H0 cho tâm chiếu camera C=(151.329533, 143.231194, 445.409068) mm,
lấy từ camera_pose_audit_source.json (demo_1214, H0). Với mỗi điểm, V2 trước
hết dùng H0 tìm giao tia ở Z=0, sau đó chiếu ngược tia từ C tới mặt Z=t:

  XY_top = Cxy + (XY_Z0 - Cxy) * (Cz - t) / Cz

t=2.0 mm cho phôi tròn đặc, vành khuyên, mở bia; t=2.7 mm cho hình chữ nhật.
Tâm, đường kính mm, góc và kích thước chữ nhật mm đều được tính trên mặt Z=t.
Số đo pixel vẫn lấy từ ảnh, không bị thay đổi bởi hiệu chỉnh này.

Đây là bù hình học dựa trên pose suy ra từ H0/K, không phải phép đo pose độc lập.
Giữ bản gốc ngoài thư mục v2 để có thể đối chiếu trực tiếp với kết quả đã bù.
