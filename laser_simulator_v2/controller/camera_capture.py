"""Run OpenCV camera calls in a killable process. stdout carries only BGR pixels."""
import sys
import time

import cv2
import numpy as np


class FrameReadError(ValueError):
    """The device opened but the driver did not supply a frame."""


def read_camera(index: int, size: tuple[int, int], backend: str, *, fps=None) -> np.ndarray:
    api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[backend]
    print("đang mở thiết bị", file=sys.stderr, flush=True)
    camera = cv2.VideoCapture(index, api)
    try:
        if not camera.isOpened():
            raise ValueError("Không mở được thiết bị. Kiểm tra chỉ số, quyền camera và ứng dụng đang dùng camera.")
        print("đang đặt độ phân giải", file=sys.stderr, flush=True)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if fps is not None and not camera.set(cv2.CAP_PROP_FPS, fps):
            raise ValueError(f"Camera không chấp nhận chế độ {fps} fps.")
        for i in range(5):
            print(f"đang đọc khung {i + 1}/5", file=sys.stderr, flush=True)
            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                raise FrameReadError(f"Không đọc được khung {i + 1}/5. Kiểm tra kết nối camera.")
        if frame.shape[1::-1] != size:
            raise ValueError(f"Camera trả về {frame.shape[1]} × {frame.shape[0]}, V4 cần {size[0]} × {size[1]}.")
        return frame
    finally:
        print("đang giải phóng camera", file=sys.stderr, flush=True)
        camera.release()


def capture_pixels(index: int, size: tuple[int, int], backend: str) -> np.ndarray:
    try:
        return read_camera(index, size, backend)
    except FrameReadError as exc:
        if backend != "msmf":
            raise
        # Reopen after release, keeping the calibrated resolution and the same device.
        print(f"{exc} Đang mở lại MSMF ở 5 fps.", file=sys.stderr, flush=True)
        time.sleep(0.4)
        return read_camera(index, size, backend, fps=5)


if __name__ == "__main__":
    index, width, height, backend = sys.argv[1:]
    try:
        image = capture_pixels(int(index), (int(width), int(height)), backend)
        sys.stdout.buffer.write(image.tobytes())
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
