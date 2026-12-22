from PySide6.QtCore import QObject, Signal, Slot

class FunctionWorker(QObject):
    completed = Signal(str, object)
    failed = Signal(str, str)
    finished = Signal()
    def __init__(self, task_id, function):
        super().__init__(); self.task_id, self.function = task_id, function
    @Slot()
    def run(self):
        try: self.completed.emit(self.task_id, self.function())
        except Exception as exc: self.failed.emit(self.task_id, str(exc))
        finally: self.finished.emit()
