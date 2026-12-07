# DEVELOPMENT_PROGRESS

Ngày cập nhật: 2026-12-08

## Phase 1 — Code audit

- Đã khảo sát pipeline nhận diện hiện có và ghi lại trong docs/CODE_AUDIT.md.
- Nguồn nhận diện đang tích hợp là project-level 12_03.py; file gốc được giữ nguyên.

## Phase 2 — Desktop application shell

- Đã tạo ứng dụng PySide6 ba cột, Processing Log, mở ảnh bằng OpenCV và controller/worker QThread.
- Đã tạo các model Workpiece, EngravingDesign, EngravingJob, ValidationResult và cấu hình YAML.
- Auto-Fit thiết kế và G-code chưa triển khai.

## Phase 3 — YOLO11-seg/OpenCV adapter

- Đã bọc inference và pose của 12_03.py trong detector, pose estimator, vision adapter và worker.
- GUI hiển thị từng Workpiece, contour, tâm, trục X/Y và thuộc tính instance.
- Đã đối chiếu Test_Images_Adr/all_1.jpg với chương trình gốc: 3 instance thuộc 3 class; class, confidence, bbox, tâm và góc trùng nhau.
- pose_confidence giữ None vì pipeline gốc không tính điểm pose độc lập.

## Phase 4 — Camera calibration and coordinate transforms

- Đã thêm camera intrinsics/distortion calibration từ ảnh chessboard và lưu/nạp JSON.
- Đã thêm khử méo ảnh/điểm; homography từ ít nhất bốn cặp điểm đo camera-pixel ↔ machine-mm.
- Đã thêm biến đổi tâm, toàn bộ contour và vector định hướng; góc tính lại theo hệ máy X phải/Y lên, gốc dưới-trái.
- Bàn máy cấu hình 300×300 mm. Có kiểm tra kích thước ảnh calibration và giới hạn bàn; tọa độ ngoài bàn không bị clamp.
- Có toggle bật/tắt. Tắt trả về pixel với đơn vị/hệ ảnh rõ ràng; bật yêu cầu homography, và yêu cầu camera calibration nếu homography fit trên pixel đã undistort.
- Cấu hình mặc định calibration.enabled=false. Chưa có dữ liệu camera chessboard hoặc điểm chuẩn bàn máy đã đo trong project; không có phép chuyển đổi thực địa nào được khẳng định.

## Kiểm thử phase 4

- Chạy: `..\.venv\Scripts\python.exe -m unittest discover -s tests -v` từ thư mục laser_simulator_v1.
- Kết quả lần cập nhật: 18 test đạt; compileall đạt.
- Điểm chuẩn homography nhân tạo: RMS reprojection xấp xỉ 6.96e-14 mm, sai số lớn nhất xấp xỉ 1.17e-13 mm.
- Điểm radial distortion nhân tạo: sai số khử méo xấp xỉ 1.09e-10 px.
- Các sai số rất nhỏ trên là sai số số học của fixture tổng hợp; không đại diện sai số vật lý của camera, độ phẳng bàn, cách đo điểm hay gá đặt phôi.

## Giới hạn còn lại

- Cần chụp nhiều ảnh chessboard ở đúng resolution camera làm việc để lấy camera matrix/distortion thực tế.
- Cần đo tối thiểu bốn điểm tương ứng trên mặt bàn, nhập tọa độ theo gốc dưới-trái và kiểm tra reprojection error trước khi bật calibration.
- Homography chỉ hợp lệ trên mặt phẳng/độ cao đã hiệu chuẩn; thay đổi độ cao phôi có thể gây sai lệch vị trí.
- Các module hiện cung cấp API; giao diện chưa có màn hình nhập điểm calibration hoặc nút so sánh calibration. Không kết nối phần cứng laser.
- Chưa triển khai phase tiếp theo (Auto-Fit thiết kế hoặc G-code).
