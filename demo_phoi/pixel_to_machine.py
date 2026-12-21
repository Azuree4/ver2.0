"""Đổi điểm trên ảnh gốc (chưa khử méo) sang tọa độ máy (mm).
Gốc O ở dưới trái, X sang phải, Y lên trên (theo hướng nhìn của ảnh)."""
import json
import cv2
import numpy as np

c = json.load(open("camera_calibration.json", encoding="utf-8"))
K = np.array(c["camera_matrix"])
D = np.array(c["distortion_coefficients"])
H = np.array(json.load(open("homography.json", encoding="utf-8"))
             ["homography_image_undistorted_to_board_px"])

# Góc đen dưới trái của bảng, đo từ O (mm)
P1 = np.array([21.0, 17.0])
# Góc đen dưới phải, đo thêm để tính góc lệch trục. None = coi như song song.
P2 = None  # ví dụ: np.array([271.0, 17.0])

BOARD_H = 175.0          # mm
CAM_BOARD = (129.8, 45.6)  # hình chiếu camera, hệ bảng (mm)
CAM_Z = 444.3            # mm, suy từ H
PART_T = 2.0             # mm


def _rot():
    if P2 is None:
        return np.eye(2)
    a = np.arctan2(*(P2 - P1)[::-1])
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _board_to_machine(p):
    q = np.column_stack((p[:, 0], BOARD_H - p[:, 1]))  # đảo trục Y
    return P1 + q @ _rot().T


def pixel_to_machine(pts, height=PART_T):
    """pts: (N, 2) pixel ảnh gốc; height: cao độ của điểm so với mặt bàn (mm)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, D, P=K)
    board = cv2.perspectiveTransform(und, H).reshape(-1, 2) / 4.0
    p = _board_to_machine(board)
    p0 = _board_to_machine(np.array([CAM_BOARD]))[0]
    return p0 + (p - p0) * (CAM_Z - height) / CAM_Z


def machine_to_pixel(pts, height=PART_T):
    """Đổi tọa độ máy (mm, trước khi trừ gốc O ảnh) sang pixel ảnh gốc."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    p0 = _board_to_machine(np.array([CAM_BOARD]))[0]
    board_machine = p0 + (pts - p0) * CAM_Z / (CAM_Z - height)
    q = (board_machine - P1) @ _rot()
    board = np.column_stack((q[:, 0], BOARD_H - q[:, 1]))
    und = cv2.perspectiveTransform((board * 4.0).reshape(-1, 1, 2),
                                   np.linalg.inv(H)).reshape(-1, 2)
    rays = np.column_stack((und, np.ones(len(und)))) @ np.linalg.inv(K).T
    obj = np.column_stack((rays[:, :2] / rays[:, 2:3], np.ones(len(rays))))
    pix, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K, D)
    return pix.reshape(-1, 2)
