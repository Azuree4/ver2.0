# Báo cáo Phase 4A — tách instance, topology và mô tả hình học

**Ngày:** 2026-12-15  
**Phạm vi:** foreground M0, connected components, contour hierarchy, descriptors, chất lượng và validation. Không triển khai classification, tracking, pose cuối cùng hay GUI.

## 1. Bài toán và ranh giới phase

Đầu vào là ảnh cùng ảnh nền, ROI, cấu hình segmentation đã khóa và geometry model tùy chọn. Đầu ra là một `WorkpieceCandidate` cho mỗi connected material component. Mask pixel gốc là dữ liệu vật liệu có thẩm quyền; contours mô tả biên và topology. Object ID chỉ có hiệu lực trong một frame. Chưa gán class, góc pose hoặc tracking ID.

Pipeline được tách thành foreground segmentation, component extraction, topology recovery, geometric description và quality assessment. Classification và pose là phase sau.

## 2. Kiểm kê code single-workpiece và cách tổng quát hóa

| Logic cũ | Giả định/giới hạn | Phase 4A |
|---|---|---|
| `optimize_threshold.detect()` lấy contour lớn nhất | Bỏ các object khác và chi tiết rời | Gán nhãn tất cả connected components |
| `RETR_EXTERNAL` | Mất hole và quan hệ lồng nhau | `RETR_TREE` theo từng component |
| `len(significant_contours)==1` | Chỉ chấp nhận một contour lớn | Mỗi component là candidate; quality riêng |
| Circularity > 0.85 và circle fit bắt buộc | Gate dành cho vật tròn, loại hình lạ | Circularity chỉ descriptor; không circle fit khi extract |
| area threshold theo contour lớn nhất | Kích thước nhỏ lệ thuộc object lớn | Ngưỡng pixel độc lập, mọi component giữ lại; cờ noise riêng |
| contour fill có thể lấp lỗ | Sai vùng vật liệu ở annulus | Dùng mask component gốc, contour parity chỉ làm chẩn đoán |
| open/close có thể nối vật hoặc xóa/lấp đặc trưng | Thay topology theo kernel | Giữ M0 nguyên trạng làm comparator; đo thêm nhánh không morphology |
| ROI erode/crop có thể cắt vật | Mép bị nhận là vật đầy đủ | Gắn cờ border/workspace contact |

Baseline vẫn được tái lập bằng `optimize_threshold.candidate_mask`; Phase 4A không sửa baseline hay `best_vision_config.json`.

## 3. Segmentation và connected components

`segment_foreground()` thực hiện HSV background difference M0, trọng số S/V 0.7/0.3, Gaussian blur 3 px, Otsu trong ROI và morphology elliptical 3 px open rồi close. Nó không dùng số lượng, loại, kích thước danh nghĩa, đường kính tham chiếu, circle fit hoặc CAD.

Foreground dùng 8-connectivity, background quy ước 4-connectivity để phân giải tiếp xúc chéo. Mỗi candidate lưu label, pixel count, bbox, local mask, global offset, centroid, border contact và frame ID. Không có số lượng object tối đa. Component nhỏ hơn 16 px² vẫn được xuất và chỉ nhận cờ `POSSIBLE_NOISE`; 16 px² là ngưỡng raster thăm dò, không phải kích thước vật lý và không loại component.

## 4. Contour hierarchy, topology và vùng vật liệu

Chọn `RETR_TREE` vì nó giữ parent, child, sibling và nesting depth tổng quát hơn `RETR_CCOMP`, hữu ích cả khi có cấu trúc lồng nhiều tầng. Depth chẵn mô tả material shell, depth lẻ là hole shell; Euler characteristic là tổng `(+1)` cho depth chẵn và `(-1)` cho depth lẻ. Một vật thể vật liệu độc lập nằm trong vùng hole vẫn được connected-component labeling thành candidate riêng.

Outer contour là root contour của component; inner contours là các boundary có depth lẻ. Concavity không bị xem là hole. Reconstruction parity được tính để audit, nhưng không thay mask gốc. OpenCV raster hóa contour theo pixel-center convention nên reconstruction có thể khác vài pixel ở đường cong; báo cáo IoU và số pixel đổi.

Các contour đang được kiểm tra là closed với tối thiểu 3 điểm. Tự giao hình học chưa có validator độc lập và được giữ trong giới hạn hiện tại; topology hierarchy không tự chứng minh contour đơn giản.

## 5. Descriptor và tọa độ

Descriptor pixel gồm material pixel count; outer polygon area/perimeter; hole polygon area và perimeter; bbox; minimum area rectangle; aspect ratio; extent; hull area/solidity; circularity; hole-area ratio; equivalent diameter; material centroid; outer-contour centroid; central moments; eigenvalues/PCA axis không hướng; Euler characteristic. Pixel count không đồng nhất polygon area; material area khác outer area; centroid vật liệu khác centroid contour; PCA axis là descriptor chứ không phải pose cuối.

Mỗi pixel contour toàn ảnh được map bằng H0 (undistorted-K frame), sau đó bù thickness danh định 2 mm một lần theo phép chiếu ray/plane xấp xỉ từ H0. `geometry_model_id` và `coordinate_frame` ghi rõ H0 nominal hoặc pixel-only; đây không phải xác nhận machine accuracy. Không undistort lần hai. D/H2 chưa được đăng ký nên không được gắn nhãn machine coordinates. Phép biến đổi dùng float64 trước khi tính metric.

## 6. Quality và morphology

Quality flags hỗ trợ possible noise, partial/border, touching/merged suspect, invalid topology, ambiguous hole và insufficient geometry. Các cờ hiện có bằng chứng được gắn; trạng thái không có cờ là `VALID_CANDIDATE`, không phải class hợp lệ. Segmentation hiện chưa đo LOW_CONTRAST riêng. Touching được giữ thành component gộp và chỉ gắn suspect theo descriptor thô; không watershed.

Trên 125 ảnh, số component M0 có morphology khác nhánh không morphology trên 123/125 ảnh; số hole được phát hiện vẫn bằng 0 ở cả hai nhánh. Điều này chỉ mô tả chính mask M0 của tập ảnh này, không chứng minh morphology luôn bảo toàn topology.

## 7. Synthetic validation

18/18 automated binary-mask cases qua: empty, rectangle, annulus, nhiều annulus, rectangle+annulus, concave, nhiều holes, nested material island, border clip, tiếp xúc chéo, cầu vật liệu hẹp, hole nhỏ, ba hình khác nhau, rectangle xoay, kích thước khác nhau, gần chạm, morphology-induced merge và noise rời. Kiểm tra object count, hole count, Euler characteristic, 4/8 connectivity, local/global offset, orientation dấu outer/inner, H0 transform/thickness một lần, class/pose để trống, và noise flag.

IoU reconstruction synthetic curved boundaries dao động theo rasterization; original component mask được giữ nguyên. Đây là kiểm tra thuật toán trên mask nhị phân có ground truth, không phải accuracy trên ảnh thật. Chưa có synthetic rendered-image photometric test đầy đủ.

## 8. Dataset và kết quả ảnh thật

Inventory ghi 171 file ảnh ở hai vùng: 126 file/reference trong `phoi_tron/raw` (125 captures + background) và 45 file trong `anh_phoi`. Cả 45 file bổ sung decode được qua byte-based loader. Manifest để trống nhãn; tên file/folder không được dùng làm ground truth.

Regression 125 captures: M0 mask Phase 4A trùng pixel 125/125 với `optimize_threshold.candidate_mask` (0 pixel khác, IoU 1). Tái dùng circle fit legacy chỉ cho regression: diameter major-component khớp baseline 125/125 (MAE và max absolute difference 0 mm; center displacement 0 mm). Đây là kiểm tra tái lập nhánh M0, không phải đo độ chính xác mới.

Connected components xuất 167 regions: 86 ảnh có 1, 36 ảnh có 2, 3 ảnh có 3. 31 region nhận cờ dưới 16 px². Dataset kiểm tra trực quan `CIR_P01_R1.jpg` là đĩa tròn đặc, không có hole; trong cả 125 ảnh không phát hiện inner contour. Vì vậy tập này không đánh giá hole recovery trên vật thể có lỗ dù synthetic annulus qua test.

45 ảnh bổ sung được chạy thành 74 candidates với geometry off. Chưa có nhãn object count/instance masks nên không báo precision, recall, F1, mask IoU thực, false merge/split hay độ chính xác phân loại. Tên dạng `MIX`/`MULTI` chỉ là hint để tìm ảnh cần gán nhãn, không phải annotation đã xác thực.

Mean runtime regression gần nhất là 0.556 s/ảnh trên môi trường chạy này; gồm undistort, segmentation, audit nhánh morphology, extraction, transform và ghi overlay/JSON. Không phải benchmark tối ưu.

## 9. Hỏng hóc, giới hạn và bước tới Phase 4B

- Một số ảnh single-piece phát sinh nhiều connected components. 31 vùng nhỏ đã được gắn cờ, nhưng các vùng lớn hơn có thể là nhiễu hoặc segmentation split; cần annotation để phân biệt.
- Morphology thay component count trên phần lớn ảnh. Baseline được giữ nguyên để so sánh; topology-preserving segmentation chưa được chọn vì chưa có evidence đủ để thay M0.
- Hole thật và touching/merged thật chưa được kiểm chứng bằng ảnh có nhãn.
- ROI mask border hiện cho quality diagnostics; vật ngoài ROI không được quảng bá như candidate hợp lệ.
- H0 là machine-frame baseline khai báo, chưa có independent board-to-machine registration. Không dùng kết quả mm như khẳng định absolute accuracy.

Trước Phase 4B cần nhãn instance-level cho từng vật thể, outer/inner mask, object count, clipped/touching status trên đại diện ảnh đơn và đa vật; xác nhận class ontology của `vanh_khuyen`, `hinh_chu_nhat`, `mo_bia`; xem xét các failure masks và thống nhất cách xử lý unreadable/low-contrast captures. Giữ calibration, homography và production M0 không đổi.

## 10. Lệnh chạy Windows

Từ repository root:

```powershell
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --image demo_1214\anh_phoi\MIX1.jpg
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --input-dir demo_1214\anh_phoi --geometry-model none --output-dir demo_1214\ket_qua\04a_instance_extraction\new_images
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --regression-125 --output-dir demo_1214\ket_qua\04a_instance_extraction
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --synthetic-only
.venv\Scripts\python.exe -m unittest demo_1214.test_phase4a_instances -v
```

Chọn geometry bằng `--geometry-model H0|none`, output bằng `--output-dir`, tắt overlay bằng `--no-visualization`. Bổ sung `--background <path>` cho background reference phù hợp. `objects.csv`, `holes.csv`, `geometry_descriptors.csv`, `quality_summary.csv`, `instances_by_image.csv`, `runtime_summary.csv` và `instances.jsonl` nằm trong output folder. Inventory và annotation template cũng được tạo.
