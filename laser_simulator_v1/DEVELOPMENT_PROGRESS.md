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

## Phase 5 — Geometry processing bằng Shapely

- Đã tạo geometry/contour_builder.py: biến outer contour và inner contours từ mask/contour tường minh sang polygon machine-mm qua CoordinateTransformer; giữ polygon holes.
- Đã tạo geometry/geometry_transform.py: đổi toàn bộ tọa độ vòng polygon pixel↔mm; yêu cầu calibration bật, không suy đoán tỷ lệ pixel/mm.
- Đã tạo geometry/polygon_operations.py: sửa/kiểm tra topology, inward buffer và Boolean Difference; geometry rỗng được trả/đánh dấu rõ.
- Đã tạo geometry/safe_region.py: ring dùng outer inward buffer trừ hole đã nới; mo_bia trừ hole và vùng cấm; hinh_chu_nhat dùng inward buffer. Thiếu lỗ cần thiết thì safe region rỗng và invalid.
- Đã tạo geometry/collision_checker.py: kiểm tra containment/intersection trên polygon chính xác, không dùng bounding box.
- Đã tạo geometry/preview.py và mở rộng ui/image_view.py: có thể overlay outer contour, inner contours và safe region trong Workspace khi có homography raw đang bật.
- Đã thêm cấu hình margin riêng cho ba class và vùng cấm tọa độ mm trong config/app_config.yaml. Margin mặc định 0.0 chỉ là placeholder; cần thay bằng khoảng hở đã xác nhận trước khi dùng kết quả cho thiết kế thực tế.
- Đã thêm test cho chuyển contour, vành khuyên, mo_bia/hole/vùng cấm, inward buffer hình chữ nhật, geometry rỗng, lỗi thiếu lỗ, collision chính xác và preview.

## Kiểm thử phase 5

- Lệnh: ..\.venv\Scripts\python.exe -m unittest tests.test_geometry_processing -v.
- Kết quả: 13 test geometry đạt; toàn bộ 31 test trong project đạt; compileall và import các module geometry đạt. Kiểm thử dựa trên homography identity và polygon chuẩn đã biết, không phải phép đo camera/máy thực.
- Chưa kiểm tra được YAML qua config.loader trong môi trường hiện tại do thiếu PyYAML; package này đã có trong requirements.txt. Có thể khởi tạo SafeRegionBuilder.from_config bằng mapping Python tương đương; test cấu hình vùng cấm dạng tọa độ đã đạt.
- Hạn chế: chưa có calibration đo thực; mask YOLO có thể không giữ lỗ trong phôi, khi đó cần truyền contour lỗ tường minh. Preview ngược hiện hỗ trợ homography raw, chưa hỗ trợ tái áp méo ống kính cho homography undistorted.
- Geometry API đã sẵn sàng cho caller; GUI chưa có nút tự động tạo safe region từ danh sách phôi. Không kết nối phần cứng laser và không triển khai phase tiếp theo.

## Phase 6 — Design processing

- Đã thêm design/design_model.py với VectorEngravingDesign và RasterEngravingDesign tách biệt; EngravingDesign cũ được giữ tương thích dưới dạng alias cho vector.
- Đã thêm text_generator.py tạo outline vector từ font TTF/OTF được chọn, kích thước và khoảng cách theo mm.
- Đã thêm dxf_loader.py hỗ trợ modelspace LINE, ARC, CIRCLE, POLYLINE, LWPOLYLINE, SPLINE; cung đơn vị DXF sang mm và yêu cầu units tường minh nếu DXF không khai báo đơn vị.
- Đã thêm svg_loader.py chuyển path và shape cơ bản sang Shapely, hỗ trợ curve/path commands, transform, viewBox và các đơn vị vật lý; bảo toàn tỉ lệ viewport.
- Đã thêm image_loader.py giữ pixel array và byte nguồn raster. Ảnh không có DPI yêu cầu physical_size_mm; GUI hỏi chiều rộng đã biết và tính chiều cao theo tỉ lệ pixel.
- Đã thêm design_normalizer.py chuẩn hóa tọa độ vector sang mm và hỗ trợ scale/rotate/translate; raster transform lưu dưới dạng ma trận, không resample dữ liệu gốc.
- Đã thêm design_preview.py và giao diện Design Library trong MainWindow để tạo text, nhập file, preview, lưu, nạp lại và xóa thiết kế. Repository lưu vector dạng WKB trong JSON và raster dưới dạng asset kèm manifest.
- Đã thêm test cho các định dạng, đơn vị, tỉ lệ, biến đổi, persistence và hiển thị GUI.

## Kiểm thử phase 6

- Lệnh: ..\.venv\Scripts\python.exe -m unittest tests.test_design_processing -v.
- Kết quả phase riêng: 15 test design đạt, gồm import sáu loại DXF entity, unitless DXF, SVG path/hole/curve, ảnh raster, text outline, phép biến đổi, lưu/nạp/xóa và Workspace preview.
- Kiểm tra cuối: unittest discover -s tests -v đạt 46/46 test; compileall cho calibration, config, controller, design, geometry, jobs, tests, ui, vision và workpiece đạt.
- Đã đọc thử ba DXF thực có sẵn trong ../mapping mà không sửa file nguồn: hinh_chu_nhat00.dxf (1 entity), mo_bia00.dxf (23), vanh_khuyen00.dxf (6). Cả ba khai báo mm, tải thành geometry hợp lệ; bbox lần lượt là 90×60 mm, xấp xỉ 88.28×57.20 mm và 57.20×57.20 mm.

## Giới hạn phase 6

- DXF chỉ đọc modelspace; INSERT/block, hatch, dimension, text entity và các entity khác bị bỏ qua, được ghi vào metadata ignored_entity_types.
- SPLINE/ARC/CIRCLE được xấp xỉ bằng polyline với sagitta mặc định 0.1 mm; có thể giảm tolerance để tăng độ mịn và dung lượng geometry.
- SVG clipping/mask/filter/use và CSS style phức tạp chưa được giải khai. Text outline phụ thuộc font file người dùng chọn; kerning nâng cao chưa áp dụng.
- PNG/JPG không có DPI cần kích thước vật lý do người dùng cung cấp; dữ liệu byte/pixel gốc không bị scale nội bộ.
- Chưa có calibration bàn để đặt design lên ảnh camera theo machine mm; Workspace hiện preview design trong một khung mm độc lập. Chỉ mô phỏng, không kết nối laser.

## Phase 7 — Auto-Fit Engine

- Đã tạo jobs/fit_engine.py với UserSettings, FitRequest/FitResult, ba strategy CENTER_FIT, MAX_SIZE_FIT, USER_POSITION_FIT và trạng thái NO_VALID_PLACEMENT.
- Đã mở rộng geometry/geometry_transform.py bằng phép scale/rotate/translate geometry Shapely theo mm, giữ nguyên topology và tỷ lệ với scale đồng nhất.
- Đã mở rộng geometry/collision_checker.py để kiểm tra exact coverage/intersection cả polygon lẫn linework; không dùng bounding box hay sai số area để cho qua phần vượt biên.
- CENTER_FIT cố định tâm design tại tâm machine-mm của phôi; USER_POSITION_FIT dùng vị trí do người dùng nhập; MAX_SIZE_FIT tìm scale lớn nhất trong các vị trí ứng viên an toàn.
- fit_jobs hỗ trợ nhiều EngravingJob, thiết kế dùng lại giữa nhiều phôi, thiết kế riêng từng job và reserve các geometry đã đặt trên cùng phôi; job_clearance_mm có thể tạo khoảng hở bổ sung.
- Thiếu pose machine-mm, góc, Workpiece OK, design vector hợp lệ hoặc SafeRegion hợp lệ thì không đặt geometry và trả NO_VALID_PLACEMENT.

## Kiểm thử phase 7

- Test riêng Auto-Fit: 15 test đạt, gồm ba loại phôi, góc 0/45/90 độ, ba strategy, vị trí cấm, không thể fit, nhiều job, collision linework và feasibility scale không đơn điệu.
- Kiểm tra cuối: toàn bộ 61/61 test đạt; compileall cho calibration, config, controller, design, geometry, jobs, tests, ui, vision và workpiece đạt.
- Đã quét scale giảm dần trước binary refine vì miền khả thi có thể không đơn điệu với polygon lõm hoặc design có lỗ; test donut xác nhận min_scale không fit nhưng scale lớn hơn vẫn được tìm thấy.

## Giới hạn phase 7

- MAX_SIZE_FIT dùng lưới vị trí hữu hạn tối đa 41×41; kết quả tốt nhất tìm được phụ thuộc position_step_mm/max_position_candidates, không phải chứng minh tối ưu toàn cục cho mọi polygon lõm.
- Scale search có số bước hữu hạn scale_scan_steps và binary refine; một miền khả thi hẹp hơn khoảng quét có thể không được phát hiện. Tăng scale_scan_steps để quét kỹ hơn, đổi lại thời gian xử lý tăng.
- Auto-Fit chỉ nhận vector geometry mm. RasterEngravingDesign chưa có thuật toán raster placement/clearance.
- Workpiece hiện từ vision adapter có tâm pixel, không phải tâm machine-mm. Caller cần đưa kết quả CoordinateTransformer vào origin_xy_mm hoặc machine_pose metadata; engine không đoán pixel-to-mm hay tạo pose thay thế.
- fit_jobs xử lý tuần tự theo thứ tự jobs; job trước được ưu tiên khi hai thiết kế không thể cùng vừa trên phôi.


## Phase 8 ? Desktop workflow and simulation UI

- Expanded MainWindow with four Workspace tabs: camera/detection, design before fit, calibrated machine workspace after fit, and software simulation. Existing Text, DXF, SVG, and raster import/library flows remain available.
- Added per-workpiece design assignment, shared/per-workpiece design support, strategy and relative-angle controls, plus Auto Fit All, Validate All, and Simulation actions.
- Added controller task workers so Auto-Fit, validation, and simulation execute off the GUI thread. Processing Log reports calibration, geometry, fit, validation, and simulation failures per workpiece where available.
- Added machine bed rendering with a bottom-left origin, millimetre grid, safe region, forbidden regions, fitted geometry, rapid travel (laser expected OFF), and engraving vectors (laser expected ON), including instance processing order.
- Simulation is a display-only plan generated from successful fits; it rechecks exact safe-region collision and machine-bed bounds and does not connect to hardware.
- Calibration remains disabled by default. Auto-Fit refuses to create machine poses until a valid configured homography (and camera calibration when required) is available. Raster data remains preserved but the existing Auto-Fit engine only supports vector placement.

### Phase 8 verification

- `..\.venv\Scripts\python.exe -m unittest discover -s tests` ? 65 tests passed.
- `..\.venv\Scripts\python.exe -m compileall -q .` ? passed.
- Offscreen MainWindow smoke check ? passed; the four workspace tabs and controls instantiate.

### Phase 8 limitations

- There is no calibration capture/setup wizard in this phase; users must provide the previously defined camera and homography JSON files and enable calibration in `config/app_config.yaml`.
- Safe margins and forbidden regions still use the project configuration values; defaults are zero margins and empty forbidden lists, so these should be set to measured project requirements before relying on fit previews.
- Raster engraving placement/simulation is not implemented; a raster design receives an explicit unsupported-fit error while its source pixels remain intact.
- Simulation does not generate G-code or communicate with a laser/CNC controller. Its laser ON/OFF labels describe the preview plan only.


## Phase 9 - Workspace navigation and safe engraving regions

- Camera / Detection now keeps the source photograph and renders all detected outlines in image-pixel coordinates. Design previews no longer replace the camera scene. Fit View targets the active tab, each tab retains independent zoom and pan, and resize preserves either fitted or manual navigation.
- Added bounded cursor-centered wheel zoom, drag-to-pan, a safe-region visibility toggle, and machine-bed rendering based on configured dimensions.
- Raw YOLO masks are checked for child contours. The `vanh_khuyen00.dxf` concentric hole is used only when its declared millimetre circles and the detected outer contour, circularity, aspect ratio, and pose center agree. The `mo_bia` mask has no hole contour and its DXF was not verified against the observed outline, so it is marked `HOLE_UNVERIFIED` and cannot be auto-fitted.
- Safe-region previews preserve polygon interiors. Shapely collision validation checks complete transformed paths, including crossings through holes and outside the configured edge margin. Disjoint safe components remain available after Boolean subtraction.
- Auto Fit All skips unassigned workpieces and reports calibration as a per-assigned-workpiece blocker. Calibration remains disabled; no homography or machine pose is fabricated.

### Phase 9 verification and limitations

- `..\.venv\Scripts\python.exe -m unittest discover -s tests -v` - 71 tests passed.
- `..\.venv\Scripts\python.exe -m compileall -q .` - passed.
- Real `Test_Images_Adr/all_1.jpg` inference returned WP-001 ring, WP-002 rectangle, and WP-003 mo_bia. Ring DXF alignment passed; mo_bia hole remains unverified.
- No measured camera/homography files are present. End-to-end machine-coordinate fitting cannot be validated. Configured safety margins are currently 0.0 mm placeholders and must be set from approved measurements before relying on physical clearances.
