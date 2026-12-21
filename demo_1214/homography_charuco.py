"""Tạo homography ảnh đã khử méo -> tọa độ bàn máy (mm).

Chạy từ thư mục demo_1214:
    python homography_charuco.py

Click lần lượt A, B, C, E, F trên ảnh charuco_z0/charuco_z0.jpg.
Tọa độ vật lý được khai báo theo gốc O của bàn máy, +X sang phải, +Y ra
xa camera/đi lên trong ảnh đánh dấu.
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "charuco_z0" / "charuco_z0.jpg"
CALIBRATION = ROOT / "camera_calibration_KD_reference.json"
OUTPUT = ROOT / "homography_machine.json"

# 5 điểm có tọa độ đã đo. Có dư 1 điểm so với tối thiểu 4 để giảm nhiễu.
LABELS = ["A (0,300)", "B (299,300)", "C (299,0)", "E (22,18)", "F (22,192)"]
MACHINE_MM = np.array([[0, 300], [299, 300], [299, 0], [22, 18], [22, 192]], np.float32)
clicked = []


def on_mouse(event, x, y, flags, userdata):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < len(LABELS):
        clicked.append((x, y))


def main():
    calib = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
    K = np.asarray(calib["camera_matrix"], np.float64)
    D = np.asarray(calib["distortion_coefficients"], np.float64)
    image = cv2.imread(str(IMAGE))
    if image is None:
        raise FileNotFoundError(IMAGE)
    h, w = image.shape[:2]
    if (w, h) != (calib["image_width"], calib["image_height"]):
        raise ValueError(f"Ảnh {w}x{h}, K,D tham chiếu yêu cầu "
                         f"{calib['image_width']}x{calib['image_height']}")

    print("Click đúng tâm/giao điểm của từng mốc theo thứ tự:")
    for i, label in enumerate(LABELS, 1):
        print(f"  {i}. {label}")
    print("Enter: xác nhận điểm; Esc: hủy.")
    view = image.copy()
    win = "Chon moc homography"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        canvas = view.copy()
        for i, (x, y) in enumerate(clicked):
            cv2.circle(canvas, (x, y), 7, (0, 0, 255), 2)
            cv2.putText(canvas, LABELS[i], (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        prompt = f"Click {LABELS[len(clicked)]}" if len(clicked) < len(LABELS) else "Enter=save, Esc=cancel"
        cv2.putText(canvas, prompt, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            print("Đã hủy; không ghi homography.")
            return
        if key in (10, 13) and len(clicked) == len(LABELS):
            break
    cv2.destroyAllWindows()

    raw = np.asarray(clicked, np.float32).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(raw, K, D, P=K).reshape(-1, 2)
    H, inliers = cv2.findHomography(undistorted, MACHINE_MM, method=0)
    predicted = cv2.perspectiveTransform(undistorted.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(predicted - MACHINE_MM, axis=1)
    payload = {
        "homography_undistorted_pixel_to_machine_mm": H.tolist(),
        "source_image": str(IMAGE.relative_to(ROOT)),
        "camera_calibration": CALIBRATION.name,
        "image_size": [w, h],
        "axis": {"origin": "machine O", "x": "+X right", "y": "+Y away from camera / up in marked image"},
        "image_points_raw_px": dict(zip([x.split()[0] for x in LABELS], raw.reshape(-1, 2).tolist())),
        "machine_points_mm": dict(zip([x.split()[0] for x in LABELS], MACHINE_MM.tolist())),
        "fit_error_mm": dict(zip([x.split()[0] for x in LABELS], errors.tolist())),
        "mean_fit_error_mm": float(errors.mean()),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Đã lưu {OUTPUT}")
    print("Sai số khớp các mốc (mm):", np.round(errors, 3).tolist())
    print("Lưu ý: sai số khớp 5 điểm không phải kiểm định độc lập; hãy kiểm tra thêm mốc khác.")


if __name__ == "__main__":
    main()
