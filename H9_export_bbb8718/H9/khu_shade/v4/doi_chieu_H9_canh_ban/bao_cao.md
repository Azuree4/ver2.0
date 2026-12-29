# Dựng lại cạnh đáy H9 từ ảnh phôi

Gốc O trên ảnh charuco9x9.jpg chuyển từ (590,6874 / 912,1984) tới (590,6862 / 911,6805) px, tức lên 0,518 px. Trong hệ H9 ban đầu, gốc mới có tọa độ (−0,00013 / +0,20433) mm. Dời gốc đồng thời với tâm camera làm tọa độ Y của phôi giảm 0,20433 mm và bảo toàn kích thước.

## Cách tính

- Lấy mép xanh trái, phải, trên và đáy từ các ảnh phôi, khử méo và chiếu tới mặt bàn H9. Khớp riêng từng cạnh. Dùng trung vị góc giữa cạnh đáy và cạnh trên của 170 ảnh có phôi (125 raw, 45 anh_phoi). Góc tương đối là −0,03936°. Ảnh nền nen chỉ dùng để kiểm tra.
- Giữ ba mép H9 thấy được, dựng cạnh đáy theo góc tương đối trên qua trung vị hình chiếu của 9 điểm đáy bên phải H9. Giao với mép trái cho O. Không dùng số đo thước kẹp để tính cạnh.
- Thử nghiệm thứ hai ghép bốn góc từng ảnh vào bốn góc H9 vừa dựng bằng phép biến đổi phối cảnh. Phép ghép thay đổi cả tỉ lệ. Giả định cùng tấm bàn cứng và giữ chiều cao camera danh định khi bù thị sai. Sai lệch góc sau ghép trên chính bốn mốc dùng để ghép không đánh giá được độ chính xác thực của vị trí.
- Đo cùng contour ở hai chế độ. Dùng chuẩn MB3 51,81 × 42,17 mm và ghép lại mã theo kích thước. Đường kính mở bia loại cung hướng tay cầm ±65°. Hai vành khuyên thiếu chuẩn chỉ có số đo. Đạt khi mọi kích thước của lượt phôi lệch tối đa 0,5 mm. MAE là trung bình trị tuyệt đối của từng sai số kích thước, đơn vị mm.

## Kết quả

| Bộ ảnh | Chế độ | MAE H9 cũ | MAE căn bốn góc | Đạt cũ | Đạt sau căn |
|---|---|---:|---:|---:|---:|
| raw | Chưa bù | 0,0706 | 0,2966 | 125/125 | 125/125 |
| raw | Bù thị sai | 0,1167 | 0,4822 | 125/125 | 74/125 |
| anh_phoi | Chưa bù | 0,4103 | 0,2250 | 20/72 | 70/72 |
| anh_phoi | Bù thị sai | 0,2606 | 0,3044 | 67/72 | 41/72 |

Sau bù, vành khuyên tăng từ 16 lên 20/20 lượt đạt, chữ nhật giảm từ 20 xuống 0/21 và mở bia giảm từ 31 xuống 21/31. Chưa có điểm tọa độ máy chuẩn độc lập để kết luận O mới chính xác hơn. Mã phôi trong anh_phoi là mã ước lượng theo kích thước.

## Tệp kết quả

- [Số đo và tọa độ tâm](kich_thuoc.csv) ghi từng kích thước theo ảnh, chế độ và mã phôi. Cột doi_O_mm bằng H9_cu_mm do phép tịnh tiến bảo toàn khoảng cách.
- [Thống kê](tong_hop.csv) chia theo loại phôi. H9 moi là phương án căn bốn góc.
- [Tọa độ góc bàn](goc_ban.csv) theo thứ tự A trên trái, B trên phải, C dưới phải, O dưới trái. Tọa độ pixel được chiếu ngược từ giao điểm các cạnh trong mặt phẳng đã khử méo.
- [Thông số thử nghiệm](H9_thu_nghiem.json) gồm H9 dời gốc và ma trận riêng từng ảnh, đầu vào pixel đã khử méo.
- [Chạy lại](do_lai.py) bằng Python trong môi trường .venv của dự án.


## Thử bù sai lệch kích thước sau khi sửa chuẩn MB3

Giữ H9 cũ đã bù thị sai. Với mỗi nhóm vị trí lặp, loại nhóm đó và lấy trung vị sai số của các nhóm còn lại theo từng kích thước D_trong và W, rồi trừ trung vị khỏi số đo tương ứng. Dùng chung mức bù đường kính trong cho vành khuyên và mở bia. Các kích thước khác giữ số đo gốc. [Đối chiếu từng kích thước](thu_bu_sai_lech.csv).

Kết quả đạt 197/197 lượt có chuẩn, gồm 125 phôi tròn và 72 lượt phôi khác. Đây là đánh giá thăm dò vì đã chọn hai kích thước cần bù sau khi xem sai số trên bộ này. Mã phôi ghép theo kích thước, MB2 và MB3 có cùng đường kính trong và đường kính ngoài chỉ chênh 0,01 mm. Cần kiểm chứng riêng trên ảnh mới để đánh giá độ ổn định.
