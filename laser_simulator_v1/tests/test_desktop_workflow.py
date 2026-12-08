import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
import numpy as np
from shapely.geometry import LineString
from PySide6.QtWidgets import QApplication
from controller.app_controller import AppController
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
        self.assertIn("px",window.property_geometry.text())
        design=VectorEngravingDesign("d-test","test",LineString([(0,0),(1,1)]))
        window._register_design(design)
        window.object_list.setCurrentRow(1)
        window.design_assignment.setCurrentIndex(window.design_assignment.findData("d-test"))
        self.assertEqual(window._assignments["wp-b"],"d-test")
        controller.shutdown(); window.close()

if __name__=="__main__": unittest.main()
