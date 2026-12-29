import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shapely.geometry import box

from controller.app_controller import AppController
from controller.workflow_service import auto_fit_all
from design.design_model import DesignRepository, VectorEngravingDesign
from design.layout_store import read_layout
from design.local_placement import LocalPlacement
from ui.main_window import MainWindow
from workpiece.models import Workpiece


class PlacementWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.window = MainWindow(AppController())
        self.addCleanup(self.window.close)
        self.window.design_repository = DesignRepository(Path(self.temp.name) / "designs")
        self.window.show()
        image = np.zeros((1080, 1920, 3), np.uint8)
        self.window._show_image(image, str(Path(self.temp.name) / "camera.jpg"), 1920, 1080)
        self.wp = Workpiece("a", "hinh_chu_nhat", center_xy_px=(900, 540),
                            axis_endpoints_xy_px=((900, 540), (925, 540)), status="OK",
                            contour=np.int32([[[750,480]], [[1050,480]], [[1050,600]], [[750,600]]]),
                            metadata={"image_size_px": (1920,1080)})
        self.window._show_workpieces([self.wp])
        self.design = VectorEngravingDesign("vector", "Logo", box(-4, -2, 4, 2))
        self.window._register_design(self.design)
        self.app.processEvents()

    def test_both_views_edit_one_pose_and_detach(self):
        w = self.window
        for view in w._views:
            w.workspace_tabs.setCurrentWidget(view)
            self.app.processEvents()
            view.scale(4, 4)
            polygon = view.overlays["a"][1]
            center = polygon.boundingRect().center()
            view.centerOn(center)
            self.app.processEvents()

            def drag(start, end):
                QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
                QTest.mouseMove(view.viewport(), end)
                QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)

            pose = w._placements["a"]
            p = view.mapFromScene(center)
            drag(p, p + QPoint(8, 5))
            self.assertNotEqual(pose.dx, w._placements["a"].dx)
            corners, _, rotate, _ = view.handles(view.overlays["a"][1])
            p = corners[0].toPoint()
            drag(p, p + QPoint(-12, -8))
            self.assertNotEqual(pose.scale, w._placements["a"].scale)
            _, _, rotate, _ = view.handles(view.overlays["a"][1])
            p = rotate.toPoint()
            drag(p, p + QPoint(18, 3))
            self.assertNotEqual(pose.angle, w._placements["a"].angle)
            self.assertAlmostEqual(w.relative_angle.value(), w._placements["a"].angle, places=2)
        w.pose_fields["dx"].setValue(100)
        self.assertEqual(w.bounds_label.text(), "Out of Bounds")
        self.assertFalse(w.design_before_view.overlays["a"][2])
        w.pose_fields["scale"].setValue(1)
        w._align("Center")
        self.assertTrue(w.machine_view.overlays["a"][2])
        w._align("Right")
        self.assertGreater(w._placements["a"].dx, 0)
        self.assertTrue(w.machine_view.overlays["a"][2])
        _, _, _, delete = view.handles(view.overlays["a"][1])
        QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=delete.toPoint())
        self.assertNotIn("a", w._assignments)
        self.assertIn("vector", w.design_repository.designs)

    def test_saved_local_pose_reprojects_and_validates_without_refitting(self):
        w = self.window
        pose = LocalPlacement(2, 1, 28, .65)
        w._set_pose("a", pose)
        w._save_layout()
        self.assertEqual(read_layout(w.design_repository, w.current_image_path, [self.wp])["a"][1], pose)
        self.wp.axis_endpoints_xy_px = ((900,540), (920,525))
        result = auto_fit_all([self.wp], {"a":"vector"}, {"vector":self.design}, {}, {"a":pose})
        fit = next(iter(result["fits"].values()))
        self.assertTrue(fit.success)
        wp = result["workpieces"]["a"]
        self.assertAlmostEqual(fit.angle_deg, wp.angle_deg + 28)
        np.testing.assert_allclose(fit.position_xy_mm, pose.world_center(wp))
        self.assertTrue(fit.geometry_mm.equals(pose.project(self.design.geometry, wp)[0]))


    def test_curved_vector_follows_band_and_excludes_locator_and_center(self):
        from shapely.geometry import Point
        from design.local_placement import fit_annular, frame_fits
        from geometry.safe_region import SafeRegionResult

        origin = (100, 120)
        outer = Point(origin).buffer(25)
        hole = Point(origin).buffer(21)
        locator = Point(100, 143).buffer(1)
        design = box(0, 0, 200, 8)
        for kind in ("mo_bia", "vanh_khuyen"):
            with self.subTest(kind=kind):
                wp = Workpiece("a", kind, origin_xy_mm=origin, angle_deg=45,
                               metadata={"measurements": {"d_trong_mm": 42, "d_ngoai_mm": 50}})
                body = outer.union(Point(118, 138).buffer(9)) if kind == "mo_bia" else outer
                region = body.difference(hole).difference(locator)
                safe = SafeRegionResult("a", kind, body, (hole,), region, (locator,), 0, True)
                pose = fit_annular(design, wp, safe)
                self.assertIsNotNone(pose)
                curved, frame = pose.project(design, wp)
                self.assertTrue(frame_fits(frame, safe))
                self.assertTrue(region.covers(curved))
                self.assertTrue(curved.convex_hull.contains(Point(origin)))
                self.assertFalse(LocalPlacement(scale=pose.scale).fits(design, wp, safe))
