# Laser Simulator V2

V2 giữ workflow desktop, thư viện design, Auto-Fit và mô phỏng của V1. Lõi nhận diện và hiệu chỉnh dùng pipeline `khu_shade/v4`: tách phôi trên nền xanh, fit đường tròn/cạnh, áp dụng K/D/H và bù thị sai theo độ dày danh định.

## Chạy

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe main.py
```

Mở ảnh calibration ở độ phân giải 1920×1080. Trong `config/app_config.yaml`, đường dẫn calibration trỏ tới K/D, homography và pose camera ở `../khu_shade` và `../khu_shade/v4`. Tham số calibration hiện tại dùng độ dày 2.0 mm cho chi tiết tròn và 2.7 mm cho hình chữ nhật theo pipeline V4.

## Lõi vision

`vision/vision_adapter.py` nạp `khu_shade/v4/do_bien_dang_v4.py` trực tiếp và chuyển kết quả sang `Workpiece`. Adapter không gọi YOLO. Kết quả đo (đường kính, kích thước, RMS và góc) được giữ trong `Workpiece.metadata["measurements"]`; pipeline cổ điển không cung cấp confidence.

Homography V4 được fit trên pixel đã khử méo. Workflow chuyển cấu trúc K/D/H V4 sang kiểu calibration của simulator, rồi bù độ dày lên tọa độ tâm, contour ngoài và contour lỗ trước khi tạo vùng an toàn cho Auto-Fit.

## Thiết kế trên phôi

Chọn phôi trong Object List, sau đó gán chữ hoặc vector từ Design Library. Trong **Design Before Fit** và **Machine / After Fit**, kéo bên trong khung để di chuyển, kéo một góc để đổi tỷ lệ, hoặc kéo nút tròn nối với cạnh trên để xoay. Nút **×** gỡ thiết kế khỏi phôi. Con lăn phóng to để thao tác với chữ nhỏ.

Properties Panel hiển thị X/Y cục bộ (mm), góc tương đối và tỷ lệ. Các nút căn cạnh dùng trục cục bộ của phôi. Căn giữa trên phôi chữ nhật đặt thiết kế tại gốc phôi. Có thể chỉnh riêng nội dung và kiểu chữ của từng phôi dù chúng dùng cùng một mẫu.

Trên `mo_bia` và `vanh_khuyen`, chữ và vector tự uốn theo vành quanh tâm lỗ. Khung cong được kiểm tra theo biên thực và các lỗ định vị. Mặc định hai đầu chữ đối xứng qua trục X cục bộ, trên bán kính trung bình của vành. Vùng cấm bao quanh lỗ định vị được nới thêm 2 mm tính từ mép lỗ. Bấm **Center** để căn lại theo trục. Trên phôi chữ nhật, chữ tự ngắt dòng theo chiều rộng của vùng đã offset và thu nhỏ khi chiều cao vượt vùng khắc.

Hai tab dùng chung bố cục. **Auto Fit All** giữ nguyên thiết kế đã chỉnh tay và tìm vị trí cho thiết kế chưa chỉnh. Chế độ auto-fit có sẵn trong dịch vụ (khi gọi không kèm bố cục) vẫn hỗ trợ chữ uốn cung.

Kéo tay cầm góc **dọc theo cung** để giãn hoặc thu khoảng cách ký tự trên phôi tròn. Chiều cao chữ được giữ nguyên và khoảng giãn dừng ở biên an toàn. Trường **Scale** vẫn chỉnh tỷ lệ đồng nhất. Sau khi nhận diện, hai canvas ảnh lấy khung nhìn theo biên bàn máy đã hiệu chuẩn.

Chọn logo PNG/JPG từ thư viện để đặt đường nét logo lên phôi. Ảnh có nền trong suốt dùng kênh alpha. Với ảnh không trong suốt, ứng dụng dùng độ sáng tại viền ảnh để phân biệt hình trắng trên nền tối và hình tối trên nền sáng. Mỗi phôi có hai vị trí **Design 1** và **Design 2** trong **Active layer**. Chọn từng vị trí rồi chọn mẫu trong **Design**. Khi chọn logo raster và chữ từ thư viện, ứng dụng tự chuyển sang vị trí tương ứng. Trên phôi chữ nhật, bố cục ban đầu đặt logo bên trái, chữ bên phải. Nhấp từng khung để chỉnh độc lập. Enter trong **Content** đặt ngắt dòng thủ công. Nếu nhập một dòng dài, ứng dụng tự ngắt tại khoảng trắng và co khối chữ cho vừa phôi.

**Open Image → Capture & Detect** chụp ảnh 1920×1080 từ camera cấu hình tại `camera.index` (mặc định 1), lưu PNG vào `output/captures` và chạy nhận diện. Trên Windows, `camera.backend: auto` thử Media Foundation rồi DirectShow với cùng chỉ số thiết bị. Mỗi lần thử có giới hạn `camera.timeout_s` (mặc định 6 giây). Có thể chọn riêng `dshow` hoặc `msmf`. Processing Log ghi từng lần thử và bước gặp lỗi.

Khi MSMF mở được thiết bị nhưng không đọc được khung hình, V2 giải phóng camera rồi thử lại một lần ở 5 fps trong cùng giới hạn thời gian. V4 vẫn yêu cầu ảnh gốc 1920×1080. Nếu gặp mã `0xC00D3704` (`-1072875772`), đóng các phiên V2 cũ và ứng dụng đang dùng camera rồi chụp lại. Nếu lỗi tiếp diễn, thử cắm trực tiếp camera vào cổng USB khác.

**Open image file…** mở ảnh từ đĩa. V4 kiểm tra mốc bàn với H9 trước, sau đó thử H3_control cho bộ ảnh cũ theo chế độ matched-control của V4. Processing Log ghi bộ hiệu chuẩn thực tế. Nếu cả hai lệch quá 3 px, ứng dụng báo lỗi.

### Lưu từng phôi và áp dụng mẫu

1. Chọn phôi, gán chữ, logo hoặc đường SVG/DXF rồi chỉnh nội dung, X/Y cục bộ, góc và tỷ lệ của từng lớp. **Save workpiece design** lưu cả hai lớp của phôi đang chọn. Khi gỡ một lớp rồi lưu lại, lớp đó cũng được gỡ khỏi bản đã lưu của phôi này.
2. Dùng **Apply to same class** trên phôi mẫu. **Only empty workpieces** chỉ điền vào phôi chưa gán. **Replace both layers on all** thay cả hai lớp của những phôi cùng loại đặt được mẫu, kể cả các lớp đã chỉnh tay. Mỗi bản sao vẫn sửa chữ riêng được.
3. Mẫu đi theo gốc và góc cục bộ từng phôi. Trên vành, phần mềm giữ góc đặt và vị trí tương đối theo bề dày vành. Nếu cần, phần mềm thu nhỏ đồng bộ các lớp để vừa vùng khắc. Nếu không tìm được vị trí phù hợp, bố cục cũ được giữ và Processing Log ghi ID phôi.
4. **Save layout** lưu toàn bộ bố cục theo đường dẫn ảnh, ID và loại phôi trong `output/layouts`. Mở lại cùng ảnh và chạy nhận diện để khôi phục. Bố cục tham chiếu mẫu trong `output/designs`, cần giữ mẫu gốc và font chữ. **Save** ở Design Library chỉ lưu mẫu thư viện.

### Lập đường chạy và mô phỏng

Kiểm tra bộ đếm dưới Object List. Mỗi phôi có vùng khắc hợp lệ cần ít nhất một lớp. Bấm **Auto Fit All**, có thể dùng **Validate All** để xem lỗi, rồi chọn **Simulation**. Nếu thiếu nội dung, một lớp vượt vùng khắc hoặc không tạo được nét vector, ứng dụng báo lỗi và không phát một phần lô.

**Toàn bộ vùng trắng của chữ và logo là vùng khắc.** Sau khi căn chỉnh, ứng dụng sinh các dòng quét song song trục X máy, đổi chiều sau mỗi hàng. Laser bật trong vùng trắng và tắt qua lỗ chữ, khoảng trống giữa các hình và khi chuyển hàng. Bước quét tối đa theo `engraving.line_interval_mm` trong `config/app_config.yaml` (mặc định 0,1 mm). Đường vector đơn vẫn được khắc theo nét. Chiều dài và thời gian của cả ba thuật toán bao gồm tất cả các đoạn quét và chuyển tiếp.

Chọn phương án trong danh sách ở tab Simulation để so sánh quãng chạy không, chiều dài khắc và thời gian. **Phát**, **Tạm dừng**, **Về đầu**, thanh tua và hệ số tốc độ điều khiển bản xem trước. Nét đỏ liền là khắc, nét xanh lam đứt là chạy không, phần mờ là đường chưa chạy. Số trên phôi là thứ tự thực hiện. Chấm tròn và dòng trạng thái cho biết tọa độ đầu laser theo mm, phôi hiện tại và trạng thái BẬT/TẮT. Chỉnh thiết kế sẽ xóa đường chạy cũ.

Trong tab **Simulation**, dùng danh sách bên trái tên thuật toán để chuyển giữa **Machine View** (bàn máy theo mm) và **Camera View** (ảnh gốc đã dùng để nhận diện). Có thể chuyển khi đang phát hoặc tạm dừng. Hai chế độ dùng chung đường chạy, thời điểm và tốc độ phát. Dùng con lăn để phóng to, **Fit View** để xem lại toàn bàn và **Show engraving region** để ẩn hoặc hiện vùng khắc.

**Camera View** dùng ảnh tĩnh đã mở hoặc chụp. Ứng dụng chiếu các nét và đầu laser lên ảnh qua `VisionAdapter.machine_to_pixel`, có bù chiều dày từng phôi, homography ngược và độ méo ống kính. Khi chạy không giữa hai bề mặt khác độ cao, phần hiển thị nội suy độ cao từ điểm đi đến điểm đến để nối liền đường vẽ. Đoạn đầu xuất phát từ gốc trên mặt bàn. Phép chiếu chỉ phục vụ quan sát, mọi khoảng cách và thời gian vẫn tính theo đường XY trong hệ máy.

Để kiểm tra chữ nhỏ và chi tiết logo, bấm **Xem nét khắc**. Mô phỏng tạm dừng và cửa sổ mới hiển thị vùng cần khắc màu trắng trên nền tối. Bật **Đường quét** để xem các đoạn laser bật bằng nét tối trên nền trắng. Chọn phôi và lớp trong danh sách, dùng con lăn để phóng to và kéo để di chuyển. **Vừa khung** đưa toàn bộ lớp vào vùng nhìn. Mặc định hình được xoay về trục phôi cho dễ đọc. Bật **Theo góc máy** để xem đúng hướng đặt thực tế. Độ dày nét từ 0,7 đến 2 px chỉ ảnh hưởng đến hiển thị. Nhấn Esc để đóng rồi bấm **Phát** để tiếp tục.

Trong cả hai chế độ mô phỏng, vùng trắng dần chuyển sang đỏ khi laser quét qua. Các đoạn chạy không bên trong cùng vùng quét chỉ hiện khi đầu laser đi qua để tránh che chi tiết. Bỏ chọn **Chạy không** để ẩn nét đứt màu xanh và tiếp tục theo dõi đầu laser. Chọn **Chỉ nét khắc** để xem toàn bộ nét trên tất cả phôi, ẩn đầu laser, số thứ tự và đường chạy không. Hai tùy chọn đều giữ nguyên kế hoạch và thời gian chạy.

- **Held–Karp mở rộng** tối thiểu hóa tổng chiều dài chạy không, bắt đầu tại (0, 0) và kết thúc tại nét cuối. Trạng thái gồm tập phôi đã xử lý, phôi cuối và chiều chạy của phôi đó. Các lớp, lượt và nét của một phôi tạo thành một khối liên tục. Có thể đảo ngược cả khối, giữ nguyên chiều dài các đoạn chạy không nội bộ. Thuật toán không hoán vị tùy ý từng nét trong khối.
- **Nearest Neighbor** chọn đầu vào gần nhất trong hai chiều của các phôi còn lại. **Thứ tự nhận dạng** giữ thứ tự và chiều ban đầu.
- Tối đa 18 phôi, Held–Karp cho kết quả chính xác trong mô hình trên. Với lô lớn hơn, phần mềm chia thứ tự Nearest Neighbor thành nhóm tối đa 14 phôi, giải từng nhóm rồi giữ đường ngắn nhất giữa kết quả ghép và hai đối chứng. Giao diện ghi rõ đây là kết quả xấp xỉ.
- Thời gian được tính theo tốc độ đều trong `config/app_config.yaml`, mặc định khắc 20 mm/s và chạy không 100 mm/s. Hệ số phát chỉ đổi tốc độ xem. Mô phỏng không tính gia tốc hay độ trễ đóng ngắt và không kết nối máy laser.

## Hạn chế đã biết

- Pipeline V4 cần ảnh đúng kích thước calibration 1920×1080 và nền xanh nhìn thấy được.
- `tron_dac` được nhận diện và có vùng an toàn hình học; không có hướng pose vì chi tiết tròn đặc không có locator.
- Sai số 0.103 mm trong báo cáo V4 là residual fit trên cùng ảnh hiệu chuẩn, không phải kiểm chứng độc lập độ chính xác máy.
- Lề hình chữ nhật mặc định là 0,5 mm. Có thể đổi theo loại phôi trong `geometry.safety_margin_mm` của cấu hình.

## Cấu trúc

Các module `ui`, `design`, `geometry`, `jobs`, `simulation` và `controller` bắt nguồn từ V1. Tệp calibration gốc và thuật toán trong `khu_shade` không bị chỉnh sửa.
