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
            self.log_message.emit("Äang xá»­ lÃ½ yÃªu cáº§u trÆ°á»›c; vui lÃ²ng Ä‘á»£i.")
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
        self.log_message.emit(f"Äang má»Ÿ áº£nh: {image_path.name}")
        thread.start()

    def run_task(self, task_id: str, function) -> None:
        """Run CPU/file work away from the GUI thread and report its result by signal."""
        if self._thread is not None and self._thread.isRunning():
            self.log_message.emit("?ang x? l? y?u c?u tr??c; vui l?ng ??i.")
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
        self.log_message.emit(f"?ang x? l? t?c v? {task_id} tr?n worker thread?")
        thread.start()

    @Slot()
    def detect_workpieces(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self.log_message.emit("Äang xá»­ lÃ½ yÃªu cáº§u trÆ°á»›c; vui lÃ²ng Ä‘á»£i.")
            return
        if self._current_image is None:
            self.log_message.emit("ChÆ°a cÃ³ áº£nh. HÃ£y má»Ÿ áº£nh trÆ°á»›c khi nháº­n diá»‡n.")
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
        self.log_message.emit("Äang cháº¡y YOLO11-seg vÃ  Æ°á»›c lÆ°á»£ng pose trÃªn worker threadâ€¦")
        thread.start()

    @Slot(object, str, int, int)
    def _on_image_loaded(self, image: object, path: str, width: int, height: int) -> None:
        self._current_image = image.copy()
        self.workpieces = []
        self.image_loaded.emit(image, path, width, height)
        self.log_message.emit(f"ÄÃ£ má»Ÿ áº£nh {Path(path).name} ({width} Ã— {height}).")

    @Slot(str, str)
    def _on_image_failed(self, path: str, reason: str) -> None:
        self.image_load_failed.emit(path, reason)
        self.log_message.emit(f"KhÃ´ng má»Ÿ Ä‘Æ°á»£c áº£nh: {reason}")

    @Slot(object)
    def _on_workpieces_ready(self, workpieces: object) -> None:
        self.workpieces = list(workpieces)
        self.workpieces_ready.emit(self.workpieces)
        if not self.workpieces:
            self.log_message.emit("KhÃ´ng tÃ¬m tháº¥y phÃ´i trong áº£nh.")
            return
        counts = {}
        for workpiece in self.workpieces:
            counts[workpiece.status] = counts.get(workpiece.status, 0) + 1
            if workpiece.status != "OK":
                self.log_message.emit(
                    f"{workpiece.instance_id} ({workpiece.class_name}): "
                    f"{workpiece.status} â€” {workpiece.error}"
                )
        summary = ", ".join(f"{status}: {count}" for status, count in counts.items())
        self.log_message.emit(f"Nháº­n diá»‡n xong {len(self.workpieces)} instance. {summary}")

    @Slot(str)
    def _on_vision_failed(self, reason: str) -> None:
        self.workpieces = []
        self.workpieces_ready.emit([])
        self.log_message.emit(f"Lá»—i pipeline nháº­n diá»‡n: {reason}")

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
