from __future__ import annotations
from pathlib import Path
from PySide6.QtCore import QObject, QThread, Signal, Slot
from controller.image_worker import ImageLoadWorker
from vision.vision_worker import VisionWorker
from controller.function_worker import FunctionWorker

class AppController(QObject):
    """Coordinates UI requests with asynchronous image loading."""
    image_loaded = Signal(object, str, int, int)
    image_load_failed = Signal(str, str)
    workpieces_ready = Signal(object)
    log_message = Signal(str)
    busy_changed = Signal(bool)
    task_completed = Signal(str, object)
    task_failed = Signal(str, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: QObject | None = None
        self._current_image = None
        self.workpieces = []

    @Slot(str)
    def open_image(self, path: str) -> None:
        if self._thread is not None and self._thread.isRunning():
            self.log_message.emit("Đang xử lý yêu cầu trước; vui lòng đợi.")
            return
        image_path = Path(path)
        thread = QThread(self)
        worker = ImageLoadWorker(str(image_path))
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.loaded.connect(self._on_image_loaded)
        worker.failed.connect(self._on_image_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread, self._worker = thread, worker
        self.busy_changed.emit(True)
        self.log_message.emit(f"Đang mở ảnh: {image_path.name}")
        thread.start()

    def run_task(self, task_id: str, function) -> None:
        """Run CPU/file work away from the GUI thread and report its result by signal."""
        if self._thread is not None and self._thread.isRunning():
            self.log_message.emit("Đang xử lý yêu cầu trước; vui lòng đợi.")
            return
        thread = QThread(self)
        worker = FunctionWorker(task_id, function)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self.task_completed.emit)
        worker.failed.connect(self.task_failed.emit)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread, self._worker = thread, worker
        self.busy_changed.emit(True)
        self.log_message.emit(f"Đang xử lý tác vụ {task_id} trên worker thread…")
        thread.start()

    @Slot()
    def detect_workpieces(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self.log_message.emit("Đang xử lý yêu cầu trước; vui lòng đợi.")
            return
        if self._current_image is None:
            self.log_message.emit("Chưa có ảnh. Hãy mở ảnh trước khi nhận diện.")
            return
        thread = QThread(self)
        worker = VisionWorker(self._current_image.copy())
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._on_workpieces_ready)
        worker.failed.connect(self._on_vision_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread, self._worker = thread, worker
        self.busy_changed.emit(True)
        self.log_message.emit("Đang tách phôi khu_shade v3 và hiệu chỉnh tọa độ trên worker thread…")
        thread.start()

    @Slot(object, str, int, int)
    def _on_image_loaded(self, image: object, path: str, width: int, height: int) -> None:
        self._current_image = image.copy()
        self.workpieces = []
        self.image_loaded.emit(image, path, width, height)
        self.log_message.emit(f"Đã mở ảnh {Path(path).name} ({width} × {height}).")

    @Slot(str, str)
    def _on_image_failed(self, path: str, reason: str) -> None:
        self.image_load_failed.emit(path, reason)
        self.log_message.emit(f"Không mở được ảnh: {reason}")

    @Slot(object)
    def _on_workpieces_ready(self, workpieces: object) -> None:
        self.workpieces = list(workpieces)
        self.workpieces_ready.emit(self.workpieces)
        if not self.workpieces:
            self.log_message.emit("Không tìm thấy phôi trong ảnh.")
            return
        counts = {}
        for workpiece in self.workpieces:
            counts[workpiece.status] = counts.get(workpiece.status, 0) + 1
            if workpiece.status != "OK":
                self.log_message.emit(
                    f"{workpiece.instance_id} ({workpiece.class_name}): "
                    f"{workpiece.status} — {workpiece.error}"
                )
        summary = ", ".join(f"{status}: {count}" for status, count in counts.items())
        self.log_message.emit(f"Nhận diện xong {len(self.workpieces)} instance. {summary}")

    @Slot(str)
    def _on_vision_failed(self, reason: str) -> None:
        self.workpieces = []
        self.workpieces_ready.emit([])
        self.log_message.emit(f"Lỗi pipeline nhận diện: {reason}")

    @Slot()
    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self.busy_changed.emit(False)

    def shutdown(self) -> None:
        thread = self._thread
        if thread is not None and thread.isRunning():
            thread.quit()
            # Avoid destroying a running QThread while the application exits.
            thread.wait()
