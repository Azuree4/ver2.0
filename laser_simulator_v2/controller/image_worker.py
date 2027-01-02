from __future__ import annotations
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

class ImageLoadWorker(QObject):
    loaded = Signal(object, str, int, int)
    failed = Signal(str, str)
    finished = Signal()

    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path

    @Slot()
    def run(self) -> None:
        try:
            file_path = Path(self.path)
            encoded = np.fromfile(file_path, dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Tệp không phải ảnh được hỗ trợ hoặc ảnh bị hỏng.")
            height, width = image.shape[:2]
            self.loaded.emit(image, str(file_path), width, height)
        except (OSError, ValueError, cv2.error) as exc:
            self.failed.emit(self.path, str(exc))
        finally:
            self.finished.emit()


def _read_frame(index: int, size: tuple[int, int], backend: str, timeout: float, log=None) -> np.ndarray:
    helper = Path(__file__).with_name("camera_capture.py")
    command = [sys.executable, "-X", "utf8", str(helper), str(index), str(size[0]), str(size[1]), backend]
    env = os.environ.copy()
    if backend == "msmf":
        # Hardware transforms can stall UGREEN initialization before the first frame.
        env["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        progress = (exc.stderr or b"").decode("utf-8", errors="replace").splitlines()
        stage = progress[-1] if progress else "đang khởi động tiến trình camera"
        raise ValueError(f"Quá {timeout:g} giây khi {stage}.") from exc
    diagnostics = (result.stderr or b"").decode("utf-8", errors="replace")
    if log and "Đang mở lại MSMF" in diagnostics:
        log("MSMF không đọc được khung hình ở lần đầu. Đã thử lại cùng camera ở 5 fps.")
    if result.returncode:
        lines = diagnostics.splitlines()
        reason = lines[-1] if lines else f"Tiến trình camera dừng với mã {result.returncode}."
        if "-1072875772" in diagnostics or "0xc00d3704" in diagnostics.lower():
            reason += ("\nMSMF 0xC00D3704 (-1072875772): thiết bị thiếu tài nguyên để bắt đầu truyền hình. "
                       "Đóng các cửa sổ V2 cũ và ứng dụng dùng camera, rồi thử lại. "
                       "Nếu vẫn lỗi, cắm lại camera trực tiếp vào cổng USB khác.")
        raise ValueError(reason)
    width, height = size
    if len(result.stdout) != width * height * 3:
        raise ValueError("Dữ liệu ảnh BGR từ camera không đúng kích thước.")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 3).copy()


def capture_frame(index: int, size: tuple[int, int], backend="auto", timeout=6, log=None) -> tuple[np.ndarray, str]:
    if index < 0 or min(size) <= 0 or not 0 < timeout <= 60:
        raise ValueError("Kiểm tra camera.index, kích thước ảnh và timeout_s (0–60 giây).")
    if backend not in ("auto", "dshow", "msmf"):
        raise ValueError("camera.backend phải là auto, dshow hoặc msmf.")
    backends = ("msmf", "dshow") if backend == "auto" and sys.platform == "win32" else (backend,)
    errors = []
    for api in backends:
        title = f"Camera {index} / {api.upper()}"
        if log:
            log(f"{title} · {size[0]} × {size[1]} · tối đa {timeout:g} giây")
        try:
            frame = _read_frame(index, size, api, timeout, log)
            break
        except ValueError as exc:
            errors.append(f"{title} — {exc}")
            if log and api != backends[-1]:
                log(errors[-1])
    else:
        raise ValueError("\n".join(errors) + "\nKiểm tra camera.index và camera.backend trong config/app_config.yaml.")

    folder = Path(__file__).resolve().parents[1] / "output" / "captures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / datetime.now().strftime("capture-%Y%m%d-%H%M%S-%f.png")
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("Không mã hóa được ảnh chụp.")
    path.write_bytes(encoded.tobytes())
    return frame, str(path)
