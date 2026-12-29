import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
import numpy as np
from shapely.geometry import LineString
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from controller.app_controller import AppController
from unittest.mock import patch
from controller.workflow_service import auto_fit_all, load_app_config
from design.design_model import VectorEngravingDesign
from ui.main_window import MainWindow
from workpiece.models import Workpiece

class DesktopWorkflowUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app=QApplication.instance() or QApplication([])
    def test_workspace_controls_selection_and_per_workpiece_assignment(self):
        controller=AppController(); window=MainWindow(controller)
        a=Workpiece("wp-a","hinh_chu_nhat",center_xy_px=(10,10),angle_deg=0,contour=np.array([[[1,1]],[[20,1]],[[20,10]],[[1,10]]]),status="OK")
        b=Workpiece("wp-b","mo_bia",center_xy_px=(30,30),angle_deg=45,contour=np.array([[[21,21]],[[40,21]],[[40,40]],[[21,40]]]),status="OK")
        controller.workpieces_ready.emit([a,b])
        self.assertEqual(window.object_list.count(),2)
        self.assertEqual(window.workspace_tabs.count(),4)
        self.assertTrue(window.auto_fit_button.isEnabled())
        self.assertTrue(window.machine_view.has_image)
        self.assertTrue(window.simulation_view.has_image)
        self.assertIn("px",window.property_geometry.text())
        design=VectorEngravingDesign("d-test","test",LineString([(0,0),(1,1)]))
        window._register_design(design)
        window.object_list.setCurrentRow(1)
        window.design_assignment.setCurrentIndex(window.design_assignment.findData("d-test"))
        self.assertEqual(window._assignments["wp-b"],"d-test")
        controller.shutdown(); window.close()

    def test_design_preview_and_fit_view_do_not_replace_camera_scene(self):
        controller=AppController(); window=MainWindow(controller)
        window.show()
        image=np.full((480,640,3), 30, dtype=np.uint8)
        window._show_image(image, "source.jpg", 640, 480)
        window._show_workpieces([
            Workpiece("wp-1", "hinh_chu_nhat", contour=np.array([[[10,10]],[[40,10]],[[40,30]],[[10,30]]]), status="OK"),
            Workpiece("wp-2", "hinh_chu_nhat", contour=np.array([[[80,10]],[[110,10]],[[110,30]],[[80,30]]]), status="OK"),
        ])
        camera_transform=window.image_view.transform().m11()
        design=VectorEngravingDesign("d-preview","hust",LineString([(0,0),(8,3)]))

        window._register_design(design)
        self.app.processEvents()
        self.assertEqual(window.workspace_tabs.currentWidget(), window.design_before_view)
        self.assertTrue(np.array_equal(window.image_view._source_image, image))
        self.assertAlmostEqual(window.image_view.transform().m11(), camera_transform)

        design_view_scale=window.design_before_view.transform().m11()
        window.fit_button.click()
        self.assertTrue(window.design_before_view.is_fitted)
        self.assertAlmostEqual(window.image_view.transform().m11(), camera_transform)
        self.assertGreater(design_view_scale, 0)

        window.workspace_tabs.setCurrentWidget(window.image_view)
        self.assertTrue(np.array_equal(window.image_view._source_image, image))
        window.fit_button.click()
        fitted_scale=window.image_view.transform().m11()
        window.fit_button.click()
        self.assertAlmostEqual(window.image_view.transform().m11(), fitted_scale)
        viewport=window.image_view.viewport()
        point=viewport.rect().center()
        wheel=QWheelEvent(
            QPointF(point), QPointF(viewport.mapToGlobal(point)), QPoint(), QPoint(0,120),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False,
        )
        QApplication.sendEvent(viewport, wheel)
        zoomed_scale=window.image_view.transform().m11()
        self.assertGreater(zoomed_scale, fitted_scale)
        self.assertFalse(window.image_view.is_fitted)
        window.object_list.setCurrentRow(1)
        self.app.processEvents()
        self.assertAlmostEqual(window.image_view.transform().m11(), zoomed_scale)
        window.workspace_tabs.setCurrentWidget(window.design_before_view)
        window.workspace_tabs.setCurrentWidget(window.image_view)
        self.assertAlmostEqual(window.image_view.transform().m11(), zoomed_scale)
        window.resize(1200, 800)
        self.app.processEvents()
        self.assertAlmostEqual(window.image_view.transform().m11(), zoomed_scale)
        center_before=window.image_view.mapToScene(window.image_view.viewport().rect().center())
        drag_start=window.image_view.viewport().rect().center()
        QTest.mousePress(window.image_view.viewport(), Qt.MouseButton.LeftButton, pos=drag_start)
        QTest.mouseMove(window.image_view.viewport(), drag_start + QPoint(35, 20), 20)
        QTest.mouseRelease(window.image_view.viewport(), Qt.MouseButton.LeftButton, pos=drag_start + QPoint(35, 20))
        center_after=window.image_view.mapToScene(window.image_view.viewport().rect().center())
        self.assertNotEqual(center_before, center_after)
        controller.shutdown(); window.close()

    def test_auto_fit_reports_missing_calibration_without_creating_machine_pose(self):
        wp=Workpiece("wp-cal", "hinh_chu_nhat", status="OK")
        design=VectorEngravingDesign("d-cal", "test", LineString([(0,0),(1,1)]))

        config = load_app_config()
        config["calibration"]["enabled"] = False
        with patch("controller.workflow_service.load_app_config", return_value=config):
            result=auto_fit_all([wp], {wp.instance_id: design.design_id}, {design.design_id: design}, {})

        self.assertTrue(result["blocked"])
        self.assertEqual(result["jobs"], [])
        self.assertIn("Chưa hiệu chuẩn", result["failures"][wp.instance_id][0])

if __name__=="__main__": unittest.main()
