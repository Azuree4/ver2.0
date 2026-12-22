# Laser Simulator V2

V2 giữ workflow desktop, thư viện design, Auto-Fit và mô phỏng của V1. Lõi nhận diện và hiệu chỉnh dùng pipeline `khu_shade/v3`: tách phôi trên nền xanh, fit đường tròn/cạnh, áp dụng K/D/H và bù thị sai theo độ dày danh định.

## Chạy

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe main.py
```

Mở ảnh calibration ở độ phân giải 1920×1080. Trong `config/app_config.yaml`, đường dẫn calibration trỏ tới K/D, homography và pose camera ở `../khu_shade/v3`. Tham số calibration hiện tại dùng độ dày 2.0 mm cho chi tiết tròn và 2.7 mm cho hình chữ nhật theo pipeline v3.

## Lõi vision

`vision/vision_adapter.py` nạp `khu_shade/v3/do_bien_dang_v3.py` trực tiếp và chuyển kết quả sang `Workpiece`. Adapter không gọi YOLO. Kết quả đo (đường kính, kích thước, RMS và góc) được giữ trong `Workpiece.metadata["measurements"]`; pipeline cổ điển không cung cấp confidence.

Homography v3 được fit trên pixel đã khử méo. Workflow chuyển cấu trúc K/D/H v3 sang kiểu calibration của simulator, rồi bù độ dày lên tọa độ tâm, contour ngoài và contour lỗ trước khi tạo vùng an toàn cho Auto-Fit.

## Hạn chế đã biết

- Pipeline v3 cần ảnh đúng kích thước calibration 1920×1080 và nền xanh nhìn thấy được.
- `tron_dac` được nhận diện và có vùng an toàn hình học; không có hướng pose vì chi tiết tròn đặc không có locator.
- Sai số 0.1581 mm trong báo cáo v3 là residual fit trên cùng ảnh hiệu chuẩn, không phải kiểm chứng độc lập độ chính xác máy.
- Các safety margin trong config là 0.0 mm baseline; cần thay bằng giá trị đã duyệt trước khi dùng kết quả Auto-Fit cho sản xuất.

## Cấu trúc

Các module `ui`, `design`, `geometry`, `jobs`, `simulation` và `controller` bắt nguồn từ V1. Tệp calibration gốc và thuật toán trong `khu_shade` không bị chỉnh sửa.
