# Kế hoạch chụp khảo sát — 14/12/2026

## Project memory và trạng thái

Khi bắt đầu phiên project mới, đọc [`AGENTS.md`](AGENTS.md), [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md), [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md), [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md), sau đó tài liệu phase liên quan.

- Kiến trúc và kết quả: `docs/PROJECT_STRUCTURE.md`, `docs/RESEARCH_LOG.md`, `docs/EXPERIMENT_REGISTRY.md`.
- Tọa độ/tham số/sai số: `docs/COORDINATE_SYSTEMS.md`, `docs/PARAMETERS.md`, `docs/ERROR_BUDGET.md`.
- Rủi ro, roadmap, tái lập: `docs/KNOWN_ISSUES.md`, `docs/ROADMAP.md`, `docs/REPRODUCIBILITY.md`.
- Kiểm toán: `docs/audit/PROJECT_AUDIT.md`, `docs/audit/CLEANUP_REPORT.md`, `docs/audit/REGRESSION_REPORT.md`.
- Handoff ngắn: `docs/NEXT_SESSION_HANDOFF.md`; gói tài liệu/source: `ket_qua/project_consolidation_bundle.zip`.

Đánh giá baseline mặc định ghi vào `ket_qua/01_baseline/`. Regression phải dùng output cô lập:

```powershell
.venv\Scripts\python.exe demo_1214\evaluate_baseline.py --output-dir demo_1214\ket_qua\regression_<run-id>
```

## Mục tiêu
- Giữ nguyên bộ K, D đã hiệu chuẩn cho camera UGREEN ở 1920×1080.
- Chụp lại ChArUco nằm trên mặt chuẩn z=0 sau khi thay đổi vị trí máy/bàn.
- Đo đường kính biểu kiến của cùng một phôi tròn đặc ở nhiều vị trí để thấy biến đổi theo vị trí.

## Bộ K, D tham chiếu
`camera_calibration_KD_reference.json` được sao nguyên từ `demo_phoi/camera_calibration.json`:
- K (ma trận camera) và D (hệ số méo) chỉ phù hợp khi giữ đúng camera, ống kính, zoom/focus và độ phân giải 1920×1080.
- Không tính lại K,D từ ảnh ChArUco z=0. ChArUco lần này dùng để kiểm tra mặt phẳng/ước lượng phép chiếu H mới.
- Nếu thay đổi zoom, focus, độ phân giải, hoặc camera/ống kính thì bộ K,D cũ không còn đảm bảo đúng.

## Homography theo gốc O bàn máy đã chọn
Ảnh `danh_dau_charuco_z0.jpg` là ảnh chú thích; code lấy ảnh gốc `charuco_z0/charuco_z0.jpg` để các nét đánh dấu không ảnh hưởng điểm ảnh. Chạy `python homography_charuco.py`, rồi click lần lượt A, B, C, E, F trên ảnh gốc. Nhập các tọa độ đã đo:

| Mốc | X (mm) | Y (mm) |
|---|---:|---:|
| A | 0 | 300 |
| B | 299 | 300 |
| C | 299 | 0 |
| E | 22 | 18 |
| F | 22 | 192 |

Quy ước trục là O ở góc vuông mẩu giấy trắng dưới trái, +X sang phải, +Y hướng lên/ra xa camera như hình đánh dấu. Script khử méo các pixel bằng K,D rồi fit H từ pixel đã khử méo sang tọa độ máy mm, lưu vào `homography_machine.json`. Năm mốc phải được click đúng vị trí vật lý tương ứng; sai số khớp được in ra để phát hiện click nhầm. Hàm `pixel_to_machine()` trong `pixel_to_machine.py` nhận pixel ảnh gốc (còn méo) và trả tọa độ mm theo O.

H này chỉ đúng cho mặt phẳng z=0 và bố trí camera/bàn hiện tại. Phôi dày 2 mm; nếu đo biên ở mặt trên, độ cao khác z=0 có thể tạo sai số phối cảnh nhỏ. Ghi rõ mặt/biên được đo khi so sánh đường kính.

## Đo chuẩn phôi tròn đặc
Đường kính đo bằng thước kẹp điện tử (độ phân giải 0,01 mm): 41,99; 41,97; 41,86; 41,83 mm. Trung bình 41,9125 mm (làm tròn 41,91 mm), khoảng đo 41,83–41,99 mm. Chiều dày: 2 mm.

## Tối ưu ngưỡng phân đoạn phôi tròn
Chạy từ thư mục dự án bằng `.venv\Scripts\python.exe demo_1214\optimize_threshold.py` (hoặc `python optimize_threshold.py` khi đang ở `demo_1214`). Mặc định dùng `phoi_tron/raw/nen.jpg`, ảnh `CIR_Pxx_R1.jpg` tại 15 vị trí phân bố trên lưới 5×5, K/D tham chiếu, H máy mới, đường kính danh nghĩa 41,9125 mm và hiệu chỉnh parallax z=2 mm theo tâm chiếu/cao độ suy ra từ H.

Kết quả lượt chạy hiện tại: HSV background subtraction với S,V trọng số 0,7/0,3, Gaussian 3×3, Otsu, morphology opening/closing ellipse 3×3 đạt 15/15 mẫu, MAE 0,112 mm, STD 0,134 mm. Đây là kết quả trên 15 ảnh đại diện (R1), không phải đánh giá độc lập trên toàn bộ 125 ảnh.

- `best_vision_config.json`: pipeline và tham số thắng cùng chỉ số đánh giá.
- `optimization_results.csv`: đường kính/tâm/sai số cho từng ảnh trong mẫu.
- `debug_comparison.png`: mask và đường tròn fit ở các góc bàn.

Có thể truyền `--background`, `--images`, `--calib`, `--homography`, `--nominal-diameter-mm`, `--camera-height-mm`, `--optical-center-mm X0 Y0`, `--output-dir`. Thêm `--debug-only` để dựng lại ảnh debug theo cấu hình đã lưu mà không quét lại.

## Cách chụp ChArUco z=0
Bảng hiện khai báo trong bộ K,D: 10×7 ô, ô 25 mm, marker 18 mm, DICT_4X4_50. Đặt bảng phẳng, áp sát mặt chuẩn z=0; chụp 9 ảnh ở các vùng như sơ đồ vị trí bên dưới, bảng phải nằm trọn khung và thấy rõ góc. Giữ camera cố định, ảnh gốc 1920×1080, không zoom/crop; tránh rung, lóe sáng và bóng gắt.

Để kiểm tra độ phẳng thật sự, cần ghi vị trí/chiều xoay của bảng theo một lưới tọa độ cố định trên bàn (mm). Nếu không có mốc vị trí đã biết, ảnh bảng ở các chỗ khác nhau chỉ giúp so sánh cục bộ, không đủ để ghép thành một H toàn bàn có tọa độ thống nhất. Có thể lấy H tại tâm làm phép biến đổi cục bộ, nhưng không mặc định H cũ còn đúng sau khi dịch chuyển bàn/máy.

## Bố trí phôi tròn đặc
Dùng cùng một phôi, cùng mặt hướng lên, không đổi chiều cao kê và không nghiêng. Chụp 9 vị trí: tâm, bốn vùng giữa cạnh và bốn vùng gần góc trong vùng nhìn hữu dụng. Để tâm phôi cách mép bàn/vùng nhìn ít nhất nửa đường kính phôi + 30 mm; tránh đặt sát mép ảnh. Đánh dấu tọa độ tâm từng điểm trên bàn và ghi vào `phoi_tron/notes/vi_tri.csv`.

| Hàng \ Cột | Trái | Giữa | Phải |
|---|---|---|---|
| Xa camera | P1 | P2 | P3 |
| Giữa bàn | P4 | P5 (tâm) | P6 |
| Gần camera | P7 | P8 | P9 |

Tại mỗi điểm: đặt phôi đúng dấu, chụp 3 ảnh liên tiếp không di chuyển phôi; chụp thêm 3 ảnh ở P5 cuối buổi để kiểm tra độ lặp lại. Giữ nguyên ánh sáng, exposure, khoảng cách và cách đặt. Tên gợi ý: `P1_r1.jpg` ... `P9_r3.jpg`, và `P5_repeat_r1.jpg` ...

## Để tách nguyên nhân sai khác
- Chụp trước ảnh nền không phôi tại P1–P9 để kiểm tra vùng nền/ánh sáng.
- Đo đường kính thật của phôi bằng thước cặp (ít nhất 3 lần, hai phương vuông góc); ghi trung bình và độ phân giải thước vào notes. Không dùng đường kính danh nghĩa làm ground truth.
- Chụp phôi trên đúng mặt z=0 nếu mục tiêu là kiểm tra biến đổi kích thước do vị trí trong ảnh. Nếu phôi được nâng cao, ghi chiều cao mặt đo so với z=0 vì phép chiếu có thể đổi kích thước theo độ cao.
- Không dùng ngay homography cũ trong `demo_phoi/homography.json` để kết luận sai số: homography đó gắn với cấu hình/bố trí trước.

## Nội dung thư mục
- `charuco_z0/`: ảnh ChArUco mới, các vị trí lưới.
- `phoi_tron/raw/`: ảnh gốc phôi và nền.
- `phoi_tron/notes/vi_tri.csv`: tọa độ vị trí, lần chụp, ghi chú và phép đo đường kính.
- `ket_qua/`: kết quả xử lý sau khảo sát.
- `backup/`: bản sao đầu vào/kết quả nếu cần đóng gói.

## Đánh giá baseline trên 125 ảnh

Chạy từ project root bằng `.venv\Scripts\python.exe demo_1214\evaluate_baseline.py`.
Module dùng lại pipeline trong `optimize_threshold.py`, seed RANSAC cố định và cấu hình khóa từ `best_vision_config.json`. Kết quả được ghi vào `ket_qua/01_baseline/`; chạy lại sẽ cập nhật các file kết quả trong thư mục này. Ảnh gốc, cấu hình tối ưu, calibration và homography không bị sửa.

`phoi_tron/notes/vi_tri_5x5.csv` đánh chỉ mục 25 vị trí theo quy ước P01 dưới trái, P05 dưới phải, P21 trên trái, P25 trên phải. Tọa độ tâm trong file là trung bình tâm detection ước lượng, không phải ground truth. Không dùng các tọa độ đó làm chuẩn để đánh giá sai số.

Workbook `results_baseline.xlsx`, các bảng CSV, hình trong `ket_qua/01_baseline/figures/` và overlay từng ảnh là đầu ra của lượt chạy thực tế. Phân tích hồi quy chỉ dùng để chẩn đoán xu hướng; không bù sai số và không tối ưu lại tham số trên holdout.

## Kiểm chứng Homography — Phase 2

Chạy `.venv\Scripts\python.exe demo_1214\audit_homography.py` từ project root. Kết quả nằm trong `ket_qua/02_homography_audit/`. H0 được lưu nguyên dạng; H1/H2 chỉ dùng hệ tọa độ cục bộ của ChArUco và không tự gán gốc bàn máy. Script giữ nguyên segmentation baseline khi so sánh đường kính.

`pixel_to_machine.py` dùng K,D,H cho ánh xạ pixel ảnh gốc sang tọa độ máy. Chiều ngược đã được sửa để không khử méo lần hai trên pixel mà H nghịch đảo trả về trong hệ undistorted K-pixel. Sửa này không thay đổi H hay phép forward dùng trong baseline.
# Phase 1B + Phase 2B research audit

Run the reproducible offline pipeline from the repository root:

```powershell
.venv\Scripts\python.exe demo_1214\run_phase1b_calibration.py
.venv\Scripts\python.exe demo_1214\run_phase2b_validation.py
.venv\Scripts\python.exe demo_1214\run_phase2b_workpieces.py
.venv\Scripts\python.exe demo_1214\analyze_phase2b_statistics.py
.venv\Scripts\python.exe -m unittest demo_1214\test_phase1b2b.py -v
```

Outputs are isolated under `ket_qua/01b_calibration_target_correction`, `ket_qua/02b_geometry_validation` and `ket_qua/02b_workpiece_evaluation`. These experiments do not change the production homography or switch Phase 3 on. See `ket_qua/phase_1b_2b_final_report.md` for interpretation and limitations.

## Phase 3: boundary localization audit (research only)

From the repository root, run the 125-image comparison and independent synthetic validation:

```powershell
.venv\Scripts\python.exe demo_1214\run_phase3_boundary.py
.venv\Scripts\python.exe demo_1214\run_phase3_synthetic.py
.venv\Scripts\python.exe demo_1214\analyze_phase3_statistics.py
.venv\Scripts\python.exe -m unittest demo_1214\test_phase3_boundary.py -v
```

Results are isolated under `ket_qua/03_boundary_refinement/`; see `phase3_final_report.md`. `--limit N` runs a smoke subset into a separate smoke output directory. Phase 3 keeps Phase 2B M0 measurements as the reference, preserves the frozen split and compares geometry/refinement offline. It does not update `homography_machine.json`, production configuration, or switch the production detector to refined edges.
