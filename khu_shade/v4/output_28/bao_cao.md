# Đo lại hai bộ ảnh V4 với Cz = 445 mm

**Trên đĩa tròn, mức đo thiếu giảm rõ nhất khi đi từ dưới lên ở phía trái bàn.** Ở hàng trên, sai số đường kính sau bù thay đổi 0,111 mm từ trái sang phải. Ở hàng dưới, hai đầu hàng chỉ chênh 0,004 mm. Bù chiều cao làm thay đổi mức sai lệch trung bình nhiều hơn mức chênh giữa các vị trí.

Cả hai bộ ảnh thuộc lần gá H3. Độ dịch lớn nhất trong bốn góc bàn so với H9 là 5,435–6,342 px ở raw và 4,335–6,142 px ở anh_phoi, vượt ngưỡng 3 px. Vì vậy H9 ở đây là thử nghiệm áp dụng hiệu chuẩn mới cho ảnh cũ. H3_control khớp mốc của lần gá cũ. Cả hai dùng Cz = 445 mm, với H và tâm XY riêng. Muốn xác nhận độ chính xác của H9 trên lần gá mới cần ảnh phôi cùng lần gá đó.

## Gốc tọa độ máy trên ảnh

Dấu cộng vàng nằm tại góc vuông dưới trái của tam giác trắng. Chương trình đo lại mốc trên từng ảnh và tịnh tiến đồng thời hệ bàn cùng tâm camera XY trước khi bù thị sai. Trên CIR_P01_R1, O chuyển từ (590,69 / 912,20) tới (589,51 / 917,35) px. Tọa độ tâm phôi trong hệ mới tăng 0,472 mm theo X và 2,031 mm theo Y. Độ dịch thay đổi theo ảnh. [Xem góc bàn trước và sau khi đánh dấu](kiem_tra_goc.png) · [Mốc từng ảnh raw](H9/ket_qua_raw_bu_thi_sai/kiem_tra_anh.csv) · [Mốc từng ảnh phôi](H9/ket_qua_anh_phoi_bu_thi_sai/kiem_tra_anh.csv)

## Đĩa tròn · raw

Đo 125 ảnh ở 25 vị trí, mỗi vị trí 5 lần. Ảnh nen.jpg dùng kiểm tra mốc. Số đo thước cặp 41,99 / 41,97 / 41,86 / 41,83 mm cho đường kính tham chiếu 41,9125 mm. Sai số có dấu e = D đo − D tham chiếu. Màu xanh chỉ đường kính đo nhỏ hơn chuẩn. X và Y là tọa độ tâm đo được, gốc dưới trái. Chưa có tọa độ máy chuẩn độc lập để đánh giá sai số tâm.

![Đường kính trước và sau bù](heatmap_raw.png)

| Hiệu chuẩn | Bù thị sai | D trung bình (mm) | Sai lệch TB (mm) | MAE (mm) | RMSE (mm) | Max tuyệt đối (mm) |
|---|---|---:|---:|---:|---:|---:|
| H9 | Chưa | 41,9831 | +0,0706 | 0,0706 | 0,0767 | 0,1754 |
| H9 | Có | 41,7944 | −0,1181 | 0,1181 | 0,1218 | 0,1591 |
| H3 | Chưa | 41,7766 | −0,1359 | 0,1359 | 0,1410 | 0,1940 |
| H3 | Có | 41,5889 | −0,3236 | 0,3236 | 0,3258 | 0,3815 |

Với đĩa dày 2 mm, hệ số bù là 1 − 2/445 ≈ 0,995506. Đường kính trung bình H9 giảm 0,1887 mm. Khoảng dao động giữa 25 trung bình vị trí chỉ giảm từ 0,1268 xuống 0,1262 mm. Sai lệch khi đo lặp tại một vị trí có độ lệch chuẩn gộp 0,0061 mm. Biến thiên giữa các vị trí lớn hơn nhiều so với độ phân tán khi chụp lặp. Bốn lần đo thước cặp trải rộng 0,16 mm, nên việc chọn chuẩn ảnh hưởng trực tiếp đến độ lệch chung.

### Quy luật theo vị trí sau bù

- **Theo Y**. Từ dưới lên, sai số trung bình 5 hàng H9 là −0,1388 / −0,1422 / −0,1126 / −0,1080 / −0,0889 mm. Hàng trên cùng gần chuẩn hơn hàng dưới cùng 0,0500 mm. So riêng từng lượt R1–R5, chênh lệch cùng chiều ở cả 5 lượt, từ 0,046 đến 0,056 mm.
- **Theo X**. Ở hàng trên, từ P21 tới P25, sai số lần lượt là −0,024 / −0,079 / −0,094 / −0,111 / −0,135 mm. Ở hàng dưới, P01 và P05 lệch −0,140 và −0,136 mm. Ảnh hưởng của X phụ thuộc vào Y. P06 có mức đo thiếu lớn nhất theo trung bình 5 ảnh (−0,1504 mm), P21 nhỏ nhất (−0,0242 mm).
- **Đối chiếu H3**. Sau khi trừ độ lệch chung của từng hiệu chuẩn, tương quan Pearson giữa hai bản đồ 25 vị trí là 0,944. Cả hai đều có vùng trên trái đo lớn hơn mức trung bình. Hai phép tính cùng dùng một bộ ảnh, nên có thể so xu hướng nhưng chưa thể quy nguyên nhân riêng cho góc camera, méo ảnh, ánh sáng hay việc gá bàn.

![Sai lệch theo vị trí quanh trung bình](heatmap_raw_tuong_doi.png)

![Xu hướng Y từng cột và độ phân tán](xu_huong_raw.png)

### Công thức thực nghiệm cho H9

Đặt x = (X − 150)/100, y = (Y − 150)/100 với X, Y tính bằng mm sau bù. Hồi quy bình phương tối thiểu trên 25 trung bình vị trí cho dự đoán sai số đường kính theo mm.

**ê = −0,12048 − 0,01008x + 0,02331y − 0,01626xy**

Tại X = 150 mm, khi tăng Y thêm 100 mm, đường kính đo được tăng trung bình khoảng 0,023 mm theo mô hình. Hệ số xy âm cho thấy mức tăng này yếu dần khi đi sang phải. Mô hình mô tả 67,8% biến thiên giữa 25 trung bình vị trí. Ở từng vòng kiểm tra, bỏ cả 5 ảnh của một vị trí, khớp trên 24 vị trí và dự đoán trung bình ở vị trí đã bỏ.

| Biến dùng để dự đoán | R² trên 25 vị trí | RMSE khi bỏ từng vị trí (mm) |
|---|---:|---:|
| Trung bình chung | 0,000 | 0,0306 |
| X | 0,120 | 0,0303 |
| Y | 0,409 | 0,0248 |
| X, Y | 0,527 | 0,0236 |
| X, Y, XY | 0,678 | 0,0205 |
| X, Y, XY, X², Y² | 0,751 | 0,0209 |

Mô hình có tích XY giảm khoảng 33% RMSE dự đoán sai số so với dùng một mức trung bình. Đây là kiểm tra nội bộ để chọn mô hình trên 25 vị trí của đĩa CIR. Các số đo xuất ra giữ nguyên kết quả V4. Sai số dự đoán nằm ở cột du_bao_bo_vi_tri_mm, phần dư bằng sai số quan sát trừ dự đoán. [Bảng 25 vị trí](raw_25_vi_tri.csv) · [Hệ số và kiểm tra](kiem_tra_mo_hinh.csv) · [Số đo từng ảnh](H9/so_sanh_raw_hai_che_do.csv)

## Bộ anh_phoi

45 ảnh có 74 lượt phôi. Giữ mã ghép và chuẩn kích thước từ [bảng đối chiếu V4](../ket_qua_anh_phoi_H9_doi_chieu.csv) theo tên ảnh và ID thành phần. Mã ghép theo kích thước có thể nhầm giữa những phôi gần bằng nhau. V4 đo lại contour trực tiếp, dùng chiều dày danh định 2 mm cho mở bia và vành khuyên, 2,7 mm cho chữ nhật. Hai vành khuyên RNG_MULTI_2 (ID 6) và RNG_MULTI_3 (ID 3) thiếu chuẩn. MAE tính trên 144 kích thước của 72 lượt có chuẩn. Mỗi lượt đạt khi cả hai kích thước đều có |e| ≤ 0,5 mm.

| H | Chế độ | Mở bia | Vành khuyên | Chữ nhật | Tổng đạt | MAE (mm) |
|---|---|---:|---:|---:|---:|---:|
| H9 | Chưa bù | 8/31 | 8/20 | 4/21 | 20/72 | 0,4148 |
| H9 | Sau bù | 31/31 | 16/20 | 20/21 | 67/72 | 0,2566 |
| H3 | Sau bù | 31/31 | 20/20 | 1/21 | 52/72 | 0,2697 |

[Sai số từng phôi](sai_so_anh_phoi.csv) · [Tổng hợp các chế độ](tong_hop_anh_phoi.csv) · [Tọa độ và kích thước H9](H9/so_sanh_anh_phoi_hai_che_do.csv)

## Tra cứu và tái lập

Trong H9 và H3_control, mỗi bộ và chế độ có ket_qua.csv và kiem_tra_anh.csv. Cột khop_moc ghi kết quả so mốc theo ngưỡng 3 px. Ảnh đánh dấu nằm trong [raw sau bù](H9/ket_qua_raw_bu_thi_sai/) và [anh_phoi sau bù](H9/ket_qua_anh_phoi_bu_thi_sai/). Trong bảng raw, hậu tố 0 chỉ chưa bù và 1 chỉ sau bù. SD dùng đơn vị mm, Dpx dùng pixel.

Chạy [chay_lai.py](chay_lai.py) rồi [phan_tich.py](phan_tich.py) bằng Python trong .venv của dự án. Cấu hình [calib.json](../calib.json) và [H9](../homography_machine.json) dùng chung với V4.

