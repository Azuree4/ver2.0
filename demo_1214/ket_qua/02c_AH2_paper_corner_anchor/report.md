# Thử đăng ký A/H2 vào hệ bàn máy bằng góc giấy dưới trái

**Ngày:** 2026-12-21  
**Trạng thái:** phép ngoại suy nghiên cứu; không thay H0 và không xác nhận tọa độ máy tuyệt đối.

## Giả định đăng ký

Ảnh dùng để chọn điểm neo là `charuco_z0/charuco_z0.jpg`. Góc dưới trái của tờ giấy trắng được đánh dấu xấp xỉ tại raw pixel `(589, 920)`. Sau undistort một lần bằng K0, A/H2 đưa điểm này tới board-local `(-20.6861, 193.3289)` mm. Transform board-local sang machine-local được đặt:

```text
X_machine = X_board - X_anchor
Y_machine = Y_anchor - Y_board
```

Điều này đặt góc giấy tại machine O và phản chiếu trục Y. Phép tính giả định board +X song song machine +X, board +Y hướng xuống trong ảnh và do đó ngược machine +Y. Một điểm neo không thể ước lượng hoặc xác minh góc xoay, độ vuông góc hay tỷ lệ giữa hai hệ.

Ứng viên pixel-to-machine là `T_board_to_machine @ A_H2`, lưu tại `A_H2_machine_anchor_candidate.json`. H0 và file production không bị thay đổi.

## Kết quả

- H0 dự đoán điểm neo hiện tại tại `(1.0233, 0.1470)` mm; candidate ép điểm đó thành `(0,0)` theo giả định người dùng.
- Trên 125 tâm đã đo bằng A/H2, candidate lệch tâm H0 trung bình **3.409 mm**, median **3.247 mm**, P95 **5.159 mm**, lớn nhất **5.665 mm**. Các giá trị này là khác biệt giữa hai mô hình, không phải sai số với ground truth.
- So với 5 landmark click dùng để định nghĩa H0, residual candidate trung bình **3.047 mm**, lớn nhất **6.157 mm**. Đây là kiểm tra nhất quán với H0, không phải phép đo độc lập.
- Đường kính giữ nguyên vì phép đổi frame chỉ tịnh tiến và phản chiếu trục; MAE A/H2 **0.06554 mm** không đổi. Chỉ số đường kính không đánh giá chất lượng machine registration.
- Các góc giấy khác của candidate so với H0 lệch khoảng 2.05–5.47 mm trong `paper_corners_candidate_vs_H0.csv`.

## Cách đọc và giới hạn

H2 được fit trên các ChArUco inner corners; góc tờ giấy nằm ngoài miền corner đã quan sát, nên đây là ngoại suy. Điểm `(589,920)` cũng là click ảnh xấp xỉ, chưa phải tọa độ survey. Sai khác 3–6 mm cho thấy neo một góc chưa đủ để dùng candidate làm machine homography đã hiệu chuẩn. Cần ít nhất một hướng/trục đã survey, tốt hơn là nhiều mốc board-to-machine độc lập phủ diện tích bàn.

CSV tâm: `centers_125_anchor_vs_H0.csv`. Landmark check: `manual_H0_landmark_check.csv`. Tọa độ bốn góc giấy và ảnh đánh dấu điểm neo nằm cùng thư mục.
