# Phase 1B — hiệu chỉnh hình học bảng calibration

## Dữ liệu và phương pháp

- Dùng lại 19 ảnh gốc trong `Anh_calib/`, độ phân giải 1920×1080, 1026 quan sát góc. Ảnh bị loại: 0.
- Giữ detector `CharucoDetector` mặc định và board nhận diện 10×7, ô danh nghĩa 25 mm, marker danh nghĩa 18 mm, DICT_4X4_50. Không thêm cornerSubPix hay làm mượt.
- Tạo hai tập object points theo cùng corner ID và cùng imagePoints. Mode nominal dùng pitch 25/25; mode measured dùng pitch 25.1775/24.9700 mm. Dùng `calibrateCameraExtended`, flags=0, criterion 100 vòng/1e-9. Không ép fx=fy.
- Calibration trước đó được tạo bằng code `calib_charuco.py`; code lưu rõ default detector, không có cornerSubPix, không có outlier rejection, flags=0, và calibrateCamera thường. K0 reproduction dùng chính sách đó với cùng tập view.
- K0 stored RMS trong JSON=0.3533324866919365; K0 reproduced RMS=0.353334px; K1 measured RMS=0.353410px. Median leave-one-image-out RMS lần lượt nominal=0.350545px, measured=0.348974px. CV không dùng ảnh test để fit intrinsics; pose riêng của ảnh test được solvePnP.

## Intrinsic và residual

| Model | fx | fy | cx | cy | fx/fy | train point RMSE (px) | LOIO median RMSE (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| K0 stored | 1135.2175 | 1124.0212 | 976.3462 | 539.3230 | 1.009961 | 0.353334 | — |
| K0 reproduced | 1135.2171 | 1124.0209 | 976.3463 | 539.3229 | 1.009961 | 0.353334 | 0.350545 |
| K1 measured | 1131.0121 | 1129.2106 | 975.7474 | 539.2982 | 1.001595 | 0.353410 | 0.348974 |

K0->reproduced max intrinsic absolute difference=0.000342; reproduced->K1 max intrinsic absolute difference=5.189783. Full D, standard errors, per-view errors and CV are in the JSON/CSV outputs.

## Giới hạn

Các phép đo target 251.5×174.5 mm ở mép ngoài không hoàn toàn trùng với pitch nội bộ suy ra 25.1775×24.9700 mm; dùng pitch kẹp nội bộ theo yêu cầu, không gộp hai phép đo. Chưa có độ không đảm bảo thước nên không dựng uncertainty budget tuyệt đối. Detector vẫn dùng board nominal để interpolate corners, nên imagePoints có thể mang bias do nội suy theo geometry sai; đây là giới hạn chung của hai lần fit. Training/CV residual không chứng minh target phẳng hoặc pitch uniform.
