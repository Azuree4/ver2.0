from __future__ import annotations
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

