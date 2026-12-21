# Đồ án: tách biên, phân lớp, tính tâm và góc phôi gỗ 2 mm trên nền xanh

## Chạy
`python demo.py` xử lý mọi ảnh trong `anh/`, ghi vào `ket_qua/`.

## Quy ước (không tự đổi)
- Đơn vị mm. Gốc O là đỉnh vuông của tam giác trắng ở góc dưới trái nền. X sang phải, Y lên trên. Góc ngược chiều kim đồng hồ từ +X.
- Đã qua bước tìm H từ anh_tim_H.jpg. Không chạy lại hay sửa camera_calibration.json, homography.json.
- Lớp: mở bia (góc: tâm vòng -> lỗ quai), vành khuyên (góc: tâm -> lỗ chấm), đĩa tròn đặc (không có góc).

## Giới hạn cần ghi đúng trong báo cáo
- Đây là demo trên ảnh chụp sẵn, chưa có số đo chuẩn nên chưa biết sai số thực. Không được bịa số liệu.
- Còn lệch khoảng 4 mm ở gốc O so với số đo (21; 17) và tấm nền nghiêng 0,65-0,97 độ so với bảng ChArUco: phải kiểm tra lại trên máy.
- Chỉ ngưỡng Otsu trên a* là tự thích nghi; ngưỡng tìm nền và lọc diện tích là cố định.
