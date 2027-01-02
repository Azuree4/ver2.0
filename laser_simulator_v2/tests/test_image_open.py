from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from controller.app_controller import AppController
from ui.main_window import MainWindow
from workpiece.models import Workpiece


class ImageOpenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_capture_timeout_returns_to_ready_and_allows_retry(self):
        import subprocess
        from unittest.mock import patch

        controller = AppController()
        failures = []
        loop = QEventLoop()
        controller.image_load_failed.connect(lambda path, reason: failures.append(reason))
        controller.busy_changed.connect(lambda busy: None if busy else loop.quit())
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("camera", 6)):
            for attempt in (1, 2):
                controller.capture_image()
                QTimer.singleShot(5000, loop.quit)
                loop.exec()
                self.assertEqual(len(failures), attempt)
                self.assertIn("Quá 6 giây", failures[-1])
                self.assertIsNone(controller._thread)
        controller.shutdown()

    def test_window_loads_image_asynchronously(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            source = np.zeros((24, 32, 3), dtype=np.uint8)
            source[:, :, 1] = 180
            self.assertTrue(cv2.imwrite(str(image_path), source))

            controller = AppController()
            window = MainWindow(controller)
            window.show()
            loop = QEventLoop()
            result = {}

            def image_received(image, path, width, height):
                result.update(image=image, path=path, width=width, height=height)
                loop.quit()

            controller.image_loaded.connect(image_received)
            controller.open_image(str(image_path))
            QTimer.singleShot(5000, loop.quit)
            loop.exec()

            self.assertEqual(result.get("width"), 32)
            self.assertEqual(result.get("height"), 24)
            self.assertEqual(window.current_image_path, str(image_path))
            self.assertFalse(window.image_view._item.pixmap().isNull())

            item = Workpiece(
                "WP-001", "hinh_chu_nhat", confidence=0.91,
                center_xy_px=(12.0, 10.0), angle_deg=22.5,
                contour=np.array([[[3, 3]], [[20, 3]], [[20, 18]], [[3, 18]]], dtype=np.int32),
                axis_endpoints_xy_px=((12.0, 10.0), (24.0, 10.0)), status="OK",
            )
            controller.workpieces_ready.emit([item])
            self.assertEqual(window.object_list.count(), 1)
            self.assertEqual(window.property_name.text(), "WP-001")
            self.assertIn("22.50", window.property_angle.text())
            self.assertFalse(window.image_view._item.pixmap().isNull())

            controller.shutdown()
            window.close()


if __name__ == "__main__":
    unittest.main()
