from __future__ import annotations
import sys
from PySide6.QtWidgets import QApplication
from controller.app_controller import AppController
from ui.main_window import MainWindow

def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Laser Simulator V2 · Vision V4")
    controller = AppController()
    window = MainWindow(controller)
    window.show()
    return app.exec()

if __name__ == "__main__":
    raise SystemExit(main())

