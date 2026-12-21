# Phase 2 — Kiểm chứng Homography và hệ tọa độ camera

- Ảnh ChArUco: `charuco_z0\charuco_z0.jpg`; độ phân giải 1920×1080; nhận diện 35 marker và 54/54 góc nội bộ; refined subpixel 5×5.
- H0 vẫn là homography máy hiện tại. H1/H2 chỉ ánh xạ tới hệ cục bộ ChArUco, không có gốc/tọa độ máy đã kiểm chứng.
- Kiểm tra khoảng cách được tính từ góc lưới 25 mm; không cần biết gốc bảng và không sửa kích thước bàn 299×300 mm.

## Audit chuỗi hình học

- Calibration khai báo K,D cho 1920×1080; `new_K` không được khai báo riêng nên code dùng K. Ảnh được undistort với `P=new_K`; điểm được undistort với `P=new_K`; không có crop hoặc resize ở hai module.
- H0 nhận undistorted pixel trong cùng hệ K-pixel và trả X,Y mm tại Z=0. `pixel_to_machine()` dùng cùng K,D,H; chiều +X sang phải, +Y lên/ra xa camera. Phép bù phôi dày 2 mm dùng tia từ tâm camera tới mặt Z=0 rồi giao với mặt trên.
- Kết quả pose từ H0: chiều cao |Cz|=445.409 mm, nghiêng=0.801°. Đây là suy luận hình học từ H/K, không phải phép đo độc lập; 435 mm đo từ vỏ camera không thể thay thế tọa độ tâm chiếu.
- Tâm camera C, hình chiếu vuông góc Cxy, giao trục quang học với Z=0/Z=2 và tâm hình học bàn là các đại lượng riêng; tọa độ riêng theo từng frame được ghi trong `camera_pose_audit.json`.
- Công thức bù chiều dày hiện tại so với giao tia-phẳng Z=2 sai tối đa 0.000e+00 mm trong phép kiểm tra số.
- Kiểm tra inverse: `machine_to_pixel()` hiện khử méo thêm lần nữa trên pixel vốn đã undistorted. Sai số vòng kín hiện tại trung bình/tối đa 0.9603/20.7709 px; dùng chuyển đổi đúng từ pixel undistorted về normalized bằng K rồi project distortion cho 5.186e-05/7.511e-04 px. Đã sửa inverse helper trong pixel_to_machine.py bằng cách không áp D thêm lần nữa; phép forward đo baseline không đổi.

## Kiểm chứng độc lập bằng ChArUco

- H0: sai số cạnh kề 25 mm theo X MAE=0.1532 mm; theo Y MAE=0.1242 mm. Các span nhiều ô và đường chéo có trong `charuco_spacing_errors.csv`.
- H1 fit 54 góc và H2 solvePnP từ K,D. H1 có 9 spatial folds; H2 có 9 folds. Chi tiết sai số holdout theo vùng nằm trong `charuco_group_cv.csv`.
- Góc ChArUco có định danh board; khoảng cách kiểm tra được tính độc lập với gốc. Tuy nhiên chỉ có một ảnh/bố trí, nên CV vùng kiểm tra nội suy/ngoại suy cục bộ chứ không chứng minh độ phẳng toàn bàn hoặc tính ổn định qua lần chụp.

## So sánh hình học trên 125 ảnh

- Giữ nguyên cấu hình mask/contour baseline và chỉ thay H/pose. H0: success 125/125, bias 0.0589 mm, MAE 0.1106 mm.
- So sánh H1/H2 theo từng tập, sai lệch theo X/Y và khoảng cách nằm trong `homography_comparison.csv`; đường kính từng ảnh nằm trong `geometry_measurements_by_image.csv`. H1/H2 chỉ ở frame bảng nên không diễn giải tọa độ tâm như tọa độ máy.

## Kết luận

- **H0 có dấu hiệu sai lệch hình học theo vị trí:** kiểm tra khoảng cách ChArUco độc lập cho thấy local scale/spacing thay đổi; kết quả định lượng theo X/Y, span và vùng ở các CSV/figure. Xu hướng đường kính baseline theo Y tương thích với sai số hình học còn lại nhưng chưa chứng minh Homography là nguyên nhân duy nhất.
- **Khuyến nghị:** chưa ghi đè H0. H1/H2 là ứng viên có căn cứ hình học tốt hơn để so sánh, nhưng một ảnh ChArUco chỉ phủ vùng bảng; muốn H toàn bàn máy cần biết mapping board-to-machine và kiểm tra nhiều vị trí. Chưa có cơ sở sửa chiều rộng 299 mm thành 300 mm.
- **Có cần chụp lại ChArUco?** Chưa bắt buộc để thực hiện audit cục bộ: ảnh hiện tại đủ 54/54 góc. Nên chụp thêm nhiều vị trí/bố trí nếu cần chứng minh mặt phẳng/toàn bàn hoặc kiểm tra độ ổn định.
- **125 ảnh baseline còn dùng được:** có, để so sánh tương đối H0/H1/H2 với segmentation cố định. Chúng không cung cấp ground truth tọa độ vị trí; không dùng riêng sai số đường kính để chọn H.
- **Thông tin cần bổ sung để chốt H máy:** xác nhận đo thực tế chiều rộng 299 mm và chiều cao 300 mm giữa đúng các mốc; định nghĩa vị trí/chiều xoay bảng so với gốc O; xác nhận mặt ChArUco trùng Z=0 và camera không dịch chuyển giữa chụp ChArUco với 125 ảnh; đo tọa độ chuẩn một số điểm độc lập trên bàn.

## Giới hạn

- H0 fitting residual 5 điểm là training residual của các điểm click, không phải kiểm chứng độc lập. H0 spacing test hiện dùng ChArUco độc lập hơn nhưng chỉ ở một vùng/bố trí.
- Bảng ChArUco xác nhận cấu hình 10×7, ô 25 mm, marker 18 mm, DICT_4X4_50 theo file calibration; kiểm tra bằng detect thấy đầy đủ marker/corners.
