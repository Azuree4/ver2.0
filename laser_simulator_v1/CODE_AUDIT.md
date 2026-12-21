# CODE_AUDIT — khảo sát project nhận diện phôi

Phạm vi: khảo sát tĩnh. Không chạy lại nhận diện, không sửa thuật toán và không thay đổi kết quả. Báo cáo mô tả hiện trạng, không xác nhận độ chính xác đo lường.

## Cấu trúc code hiện tại

| Thành phần | Vai trò |
|---|---|
| 12_03.py | Pipeline YOLO11-seg và pose cho cả ba lớp; xuất ảnh debug và CSV. |
| 11_30_ver.py | Phiên bản pipeline ba lớp trước đó. |
| vk_goc.py | Xử lý chuyên biệt vanh_khuyen; có hỗ trợ calibration tùy chọn. |
| test_cr.py, test_cr_2.py | Thử nghiệm contour/frame/hệ tọa độ, xuất coordinate_frames.csv. |
| predict_test_images_adr.py | Batch inference; xuất dự đoán box/class/confidence/mask. |
| ssdemo.py | Thử nghiệm khớp hình học DXF với biên ảnh; không phải camera calibration. |
| trackbar.py | Căn DXF lên ảnh thủ công bằng OpenCV trackbar. |
| chup_anh_test.py | Capture camera qua OpenCV/DirectShow và thiết lập một số thuộc tính. |
| mapping/*.dxf | Ba bản vẽ: vanh_khuyen00.dxf, mo_bia00.dxf, hinh_chu_nhat00.dxf. |
| train/, valid/, test/, data.yaml | Dataset YOLO segmentation và cấu hình ba lớp. |
| runs/segment/yolo11n_custom/weights/ | best.pt, last.pt và args.yaml. |
| Consult_cr_1/, Consult_cr_2/, consult_11_30_ver/, consult_12_03/, consult_vk_goc/, consult_ssdemo/ | Ảnh thử nghiệm, overlay/debug, CSV/JSON output. |
| yolo11n-seg.pt | Trọng số YOLO11-seg pretrained; khác với best.pt. |

Không thấy ứng dụng PySide6, QApplication hay QMainWindow trong mã Python. Project chủ yếu gồm script độc lập, dữ liệu và đầu ra.

## Model và cách load

- Trọng số fine-tuned là runs/segment/yolo11n_custom/weights/best.pt; có last.pt cùng thư mục.
- Các script dùng Ultralytics: YOLO(str(weights), task="segment"). Mặc định thường ghép đường dẫn tương đối từ thư mục script; predict_test_images_adr.py nhận weights qua CLI.
- data.yaml đặt nc=3 và class ID theo thứ tự: 0=hinh_chu_nhat, 1=mo_bia, 2=vanh_khuyen.
- args.yaml ghi task segment, model gốc yolo11n-seg.pt, ảnh 640, epochs 100, batch 2. Runtime phổ biến trong pipeline pose là imgsz=640, conf=0.25, retina_masks=True; 11_30_ver.py dùng retina_masks=False. Script predict batch có tham số CLI và IoU 0.7.

## Pipeline nhận diện

### Detection và mask

12_03.py::infer_detections gọi YOLO một lần cho ảnh, đọc boxes.xyxy, boxes.cls, boxes.conf và masks.data; threshold mask ở 0.5, resize nearest-neighbor về kích thước ảnh, crop theo bbox. Mỗi instance trả class, confidence, bbox, ROI ảnh và ROI mask. Không có boxes/masks thì trả danh sách rỗng.

11_30_ver.py, test_cr.py, test_cr_2.py và vk_goc.py cũng có bước đọc detection/mask nhưng cách threshold, resize và fallback khác nhau. Khi tích hợp cần bọc đúng nhánh hiện hành, không thay helper bằng biến thể khác.

### Tâm và góc trong 12_03.py

| Loại phôi | Cách tính hiện có | Pose |
|---|---|---|
| vanh_khuyen | Fit ellipse biên ngoài/trong từ ảnh màu trong vùng mask YOLO; fallback biên ngoài là contour mask. Tâm là trung bình tâm hai ellipse. Dò lỗ nhỏ bằng độ tương phản đĩa sáng/vành tối trong vùng vành. | Tâm vòng và góc vector từ tâm tới lỗ định hướng. |
| mo_bia | Tìm contour lỗ trong bằng hierarchy; nếu mask không giữ lỗ thì thử Canny trong ROI. Tâm machining lấy từ minEnclosingCircle của contour lỗ. PCA trên pixel mask tạo trục chính; chiều trục hướng từ tâm lỗ tới centroid mask. | Tâm lỗ và góc trục có hướng. |
| hinh_chu_nhat | Contour ngoài → minAreaRect; lấy tâm, chọn cạnh dài làm trục. | Tâm và góc cạnh dài; hướng đối xứng 180°. |

Hệ ảnh OpenCV có gốc trên-trái, y tăng xuống. 12_03.py có helper đổi sang gốc dưới-trái và góc ngược chiều kim đồng hồ khi xuất CSV. Các CSV cũ có thể dùng quy ước khác; cần đọc header/method trước khi ghép.

Các nhánh thử nghiệm không hoàn toàn tương đương: 11_30_ver.py dùng ellipse/đặc trưng lỗ, PCA và min-area rectangle; test_cr.py/test_cr_2.py có frame, moments, ellipse, Hough/PCA; vk_goc.py chuyên vòng khuyên.

## Nhiều phôi trong cùng ảnh

- 12_03.py xử lý từng instance sau một inference và giữ class/confidence/bbox/status/debug riêng. Các script 11_30_ver.py, test_cr.py, test_cr_2.py cũng lặp theo detection; vk_goc.py chỉ nhận class ID 2.
- CSV có ví dụ all_1.jpg/all_2.jpg chứa cả ba loại phôi. Điều này cho thấy luồng đã chạy với nhiều instance, không đảm bảo tách đúng vật bị che/chồng lấp.
- ssdemo.py đọc pose theo khóa (image, class); nếu cùng class có nhiều instance, các dòng có thể ghi đè nhau.
- Index detection theo thứ tự model trả về không phải ID bền vững giữa frame.

## Calibration và tọa độ hiện có

- Không tìm thấy file calibration camera thực tế. vk_goc.py hỗ trợ JSON tùy chọn với camera_matrix, dist_coeffs, image_center_px, camera_height_mm, part_thickness_mm, homography_px_to_mm, nhưng không có cấu hình hiệu chuẩn ứng dụng đi kèm.
- corrected_point có thể undistort, hiệu chỉnh độ cao/độ dày và homography. part_thickness_mm=2.0 chỉ là default trong code, không phải kết quả đo.
- 11_30_ver.py mặc định px_per_mm=1.0 và comment gọi là placeholder. consult_vk_goc/coordinates.csv có cột mm nhưng giá trị hiện có trùng px, phù hợp với chạy không calibration.
- ssdemo.py ước lượng scale_px_per_mm từ fit DXF lên ảnh; code ghi rõ đây là provisional, không phải hiệu chuẩn camera.
- chup_anh_test.py đặt camera index 1, DirectShow, preview 1280 px, exposure -5, WB 4500K, tắt autofocus, sharpness 0. Đây là thiết lập capture phụ thuộc driver, không phải calibration. SAVE_DIR hiện là đường dẫn tuyệt đối.
- data.yaml trỏ dataset bằng đường dẫn tuyệt đối D:/sch/DATN/ver2.0.

## Input/output từng module

| Module | Input | Output |
|---|---|---|
| 12_03.py | Ảnh BGR, model; CLI nhận ảnh/thư mục và weights | Detection/pose/status theo instance, overlay/debug, CSV pixel |
| 11_30_ver.py | Ảnh, model, px/mm tùy chọn | Pose/debug/CSV |
| vk_goc.py | Ảnh BGR, model, calibration dict tùy chọn | Records vanh_khuyen, pixel và optional corrected mm |
| test_cr.py, test_cr_2.py | Tập ảnh, weights | Frame/axes overlay và coordinate_frames.csv |
| predict_test_images_adr.py | Thư mục ảnh, weights | Ảnh/nhãn dự đoán và predictions.csv |
| ssdemo.py | Ảnh, model, pose CSV, DXF | Fit pose/scale, overlay và JSON/CSV |
| trackbar.py | Ảnh, DXF, thao tác người dùng | Overlay căn chỉnh thủ công/thông số căn |
| chup_anh_test.py | Camera OpenCV | Preview và ảnh chụp |

## Vấn đề đang tồn tại

1. Chưa có desktop UI PySide6, luồng camera/UI hoặc orchestration.
2. Chưa có calibration vật lý; px/mm=1.0 và thickness default 2 mm không thể dùng làm tọa độ máy. Cột mm hiện có thể vẫn chứa pixel.
3. Quy ước gốc tọa độ, chiều góc, định nghĩa machining origin và schema CSV khác nhau giữa nhánh.
4. Hướng hình chữ nhật đối xứng 180°; vòng khuyên cần dò lỗ định hướng; hướng mo_bia phụ thuộc mask. Một số instance sẽ lỗi khi không tìm thấy đặc trưng.
5. Cách xử lý thiếu mask/contour khác nhau: bỏ instance, mask zero hoặc exception.
6. Chỉ vk_goc.py có hiệu chỉnh qua homography/camera matrix và không kèm thông số đo thực.
7. ssdemo.py dùng khóa ảnh+lớp nên có thể ghi đè instance cùng class. Nó tìm mo_bia.dxf/vanh_khuyen.dxf, trong khi mapping hiện có tên mo_bia00.dxf/vanh_khuyen00.dxf.
8. CSV/JSON là kết quả các lần thử khác schema/method, không nên trộn để điều khiển hay so sánh trực tiếp.
9. chup_anh_test.py lưu ảnh tại đường dẫn tuyệt đối của máy phát triển.

## File có thể tái sử dụng

- 12_03.py: infer_detections, process_ring, process_tab, process_rectangle, helper tọa độ và draw_detection. Đây là điểm gọi ba lớp rõ ràng nhất; giữ nguyên các hàm đã chọn.
- vk_goc.py: tham khảo calibration/undistort cho vanh khuyên khi đã có tham số thực được xác nhận.
- chup_anh_test.py: tham khảo capture camera và thuộc tính DirectShow.
- trackbar.py, ssdemo.py: tham khảo render/căn DXF; chưa phải bộ điều khiển CNC/G-code.
- data.yaml, mapping class và best.pt: nguồn cấu hình/model inference.

## Đề xuất adapter

Tạo lớp vỏ VisionAdapter, không thay công thức thuật toán: nạp model một lần, nhận frame BGR, gọi một inference cùng các hàm xử lý hiện có, trả dữ liệu thuần để UI không phụ thuộc object Ultralytics/OpenCV.

    FrameResult: image_size, detections[]
    DetectionResult: instance_id (duy nhất trong frame), class_id/name,
      confidence, bbox_xyxy_px, origin_px (ghi rõ hệ trục), angle_deg
      (ghi rõ quy ước), status (OK/REVIEW/ERROR), error, debug tùy chọn

Chạy inference trong worker thread để không khóa event loop; chuyển kết quả qua signal tới UI. Calibration phải được truyền tường minh; nếu thiếu thông số hợp lệ thì đánh dấu pixel-only, không gắn nhãn mm. Tầng mô phỏng chỉ nhận kết quả status OK theo contract tọa độ đã xác nhận; tách mô phỏng khỏi inference để phát lại ảnh/kết quả.

## Kết luận

Project có các thành phần nhận diện offline: YOLO11 segmentation, xử lý pose theo lớp, ảnh test, trọng số, CSV và thử nghiệm DXF. Chưa có UI PySide6, calibration camera thực tế hay adapter chuẩn hóa. Điểm tích hợp phù hợp là bọc pipeline ba lớp đang chọn (12_03.py mô tả rõ nhất) và bảo toàn kết quả; chuyển pixel sang tọa độ máy cần calibration và quy ước tọa độ được xác lập.

