# Project Development Rules

## Project scope

Phát triển phần mềm desktop mô phỏng nhận diện và căn chỉnh nội dung trên nhiều phôi bằng Python, PySide6, YOLO11-seg và OpenCV.

## Working directory

Thư mục phát triển chính: `ver2.0/laser_simulator_v1/`.

## Mandatory rules

- Chỉ tạo và chỉnh sửa code bên trong `laser_simulator_v1/`, trừ khi người dùng cho phép rõ ràng.
- Không xóa, di chuyển hoặc sửa đổi các file thuật toán cũ.
- Không thay đổi dữ liệu training.
- Không ghi đè model đã train.
- Không tự động training lại model.
- Sử dụng môi trường `.venv` hiện tại nếu tương thích.
- Ưu tiên tái sử dụng thuật toán nhận diện hiện có.
- Tích hợp code cũ thông qua Vision Adapter.
- Sử dụng pathlib để quản lý đường dẫn.
- Tách biệt GUI, xử lý ảnh, xử lý hình học và mô phỏng.
- Viết unit test cho các module quan trọng.
- Không tạo dữ liệu nhận diện giả khi thuật toán thất bại.
- Không kết nối hoặc điều khiển phần cứng laser. V1 chỉ thực hiện mô phỏng trên máy tính.

## Supported workpieces

- vanh_khuyen
- hinh_chu_nhat
- mo_bia

## Development workflow

Sau mỗi phase:
1. Kiểm thử chức năng.
2. Liệt kê các file đã tạo hoặc chỉnh sửa.
3. Báo cáo lỗi và hạn chế còn tồn tại.
4. Cập nhật tài liệu dự án.