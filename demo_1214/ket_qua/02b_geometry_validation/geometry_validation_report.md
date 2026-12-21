# Phase 2B — xác thực hình học độc lập

- Primary: `charuco_z0.jpg`; validation: `WIN_20261214_15_31_44_Pro.jpg`. Validation được phát hiện riêng và **không tham gia fit H1/H2**.
- Góc ChArUco primary/validation: 54/54 và 54/54; marker: 35 và 35.
- Các mô hình A–D dùng cùng 54 corner ID, calibration tương ứng và các tổ hợp K/D với geometry danh nghĩa/đo riêng trục. Tất cả điểm validation được chấm với reference hình học measured 25.1775×24.9700 mm.
- H1 là direct planar H từ ảnh primary; H2 là pose IPPE/PnP từ raw pixels với đúng K,D, chọn nghiệm positive-depth có residual nhỏ nhất. H2 candidate được xuất cùng nghiệm IPPE khác để kiểm tra ambiguity.
- Alignment validation chỉ rigid SE(2) (rotation+translation); không scale/shear. Residual sau alignment chỉ đo shape consistency, không phải machine absolute accuracy.
- H0 original giữ nguyên. H0 recomputed K1 dùng raw clicks/machine points đã lưu; sai số tại 5 điểm là fitting residual, không phải kiểm chứng độc lập. 299×300 mm giữ nguyên.
- Chi tiết từng span theo 1/2/4 cell, max X/Y, diagonal và all valid: `spacing_errors.csv`; residual rigid: `rigid_alignment_errors.csv`; góc: `orthogonality_errors.csv`.
- Chưa có board-to-machine SE(2) đáng tin cậy; H1/H2 vẫn trong local board frame. Không ghép tọa độ validation vào primary frame như absolute coordinates.
