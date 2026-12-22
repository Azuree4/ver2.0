from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from vision.vision_adapter import VisionAdapter


class VisionWorker(QObject):
    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, image: np.ndarray) -> None:
        super().__init__()
        self.image = image

    @Slot()
    def run(self) -> None:
        try:
            # Model loading, inference, contour extraction and pose stay off the GUI thread.
            adapter = VisionAdapter()
            self.completed.emit(adapter.process_image(self.image))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()
