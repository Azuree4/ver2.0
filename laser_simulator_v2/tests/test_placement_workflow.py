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

    def test_individual_saves_and_class_template_keep_layers_in_local_coordinates(self):
        from dataclasses import replace
        from design.text_generator import text_to_design
        font = next((f for f in (Path("C:/Windows/Fonts/arial.ttf"),
                                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
                     if f.is_file()), None)
        if not font:
            self.skipTest("No test font installed")
        w = self.window
        second = replace(self.wp, instance_id="b", center_xy_px=(900, 740),
                         axis_endpoints_xy_px=((900, 740), (925, 730)),
                         contour=self.wp.contour + [0, 200])
        invalid = replace(self.wp, instance_id="bad", status="ERROR")
        other = replace(self.wp, instance_id="c", class_name="tron_dac")
        pieces = [self.wp, second, invalid, other]
        w._show_workpieces(pieces)
        self.assertIn("b", w._surfaces)
        w.layer_selector.setCurrentIndex(1)
        w._register_design(text_to_design("Original", font_path=font, font_size_mm=6))
        w.text_properties.content.setPlainText("A01\nHUST")
        w._set_pose("a", LocalPlacement(-10, 1, 18, .5))
        w._set_pose("a::2", LocalPlacement(8, 0, 2, .6))
        w.save_piece_button.click()
        w.text_properties.content.clear()
        w._apply_template()
        self.assertNotIn("b", w._assignments)
        w.text_properties.content.setPlainText("A01\nHUST")
        w.apply_class_button.menu().actions()[0].trigger()
        self.assertEqual(set(w._assignments), {"a", "a::2", "b", "b::2"})
        self.assertEqual(w._placements["a"], w._placements["b"])
        self.assertEqual(w._placements["a::2"], w._placements["b::2"])
        self.assertFalse(np.allclose(w._placements["a"].world_center(w._surfaces["a"][0]),
                                     w._placements["b"].world_center(w._surfaces["b"][0])))
        self.assertEqual(w._design("b::2").metadata["text"], "A01\nHUST")
        w._canvas_select("b::2")
        w.text_properties.content.setPlainText("B02")
        w.save_piece_button.click()
        w._canvas_select("a::2")
        w.text_properties.content.setPlainText("UNSAVED")
        w.apply_class_button.menu().actions()[0].trigger()
        self.assertEqual(w._design("b::2").metadata["text"], "B02")
        w.apply_class_button.menu().actions()[1].trigger()
        self.assertEqual(w._design("b::2").metadata["text"], "UNSAVED")
        w._show_image(w.image_view._source_image, w.current_image_path, 1920, 1080)
        w._show_workpieces(pieces)
        self.assertEqual(w._design("a::2").metadata["text"], "A01\nHUST")
        self.assertEqual(w._design("b::2").metadata["text"], "B02")
        w._detach("a::2")
        w.save_piece_button.click()
        saved = read_layout(w.design_repository, w.current_image_path, pieces)
        self.assertEqual(set(saved), {"a", "b", "b::2"})

    def test_simulation_requires_all_valid_pieces_and_resets_on_edit(self):
        from dataclasses import replace
        w = self.window
        w._show_workpieces([self.wp, replace(self.wp, instance_id="b"),
                            replace(self.wp, instance_id="bad", status="ERROR")])
        w.controller.run_task = lambda key, fn: w._task_completed(key, fn())
        w._set_pose("a", LocalPlacement())
        w._auto_fit_all()
        w._simulate()
        self.assertIsNone(w._simulation)
        w._apply_template()
        w._auto_fit_all()
        w._simulate()
        self.app.processEvents()
        v = w.simulation_view
        self.assertEqual(v.algorithm.count(), 3)
        self.assertEqual(set(w._simulation.workpiece_order), {"a", "b"})
        self.assertEqual(w.workspace_tabs.currentWidget(), v)
        v.seek(v.timeline.ends[0] + .01)
        self.assertTrue(v.frame.laser_on)
        v.grab()
        v.slider.setValue(v.slider.maximum())
        self.assertFalse(v.frame.laser_on)
        v.algorithm.setCurrentIndex(2)
        self.assertEqual(w._simulation.workpiece_order, ["a", "b"])
        self.assertEqual(v.elapsed, 0)
        v.play.click()
        self.assertTrue(v.timer.isActive())
        w._set_pose("a", LocalPlacement(1, 2))
        self.assertIsNone(v.timeline)
        self.assertFalse(v.timer.isActive())
        self.assertIsNone(w._simulation)

    def test_camera_simulation_keeps_machine_timing_and_projects_each_surface(self):
        from dataclasses import replace

        w = self.window
        second = replace(self.wp, instance_id="b", center_xy_px=(900, 740),
                         axis_endpoints_xy_px=((900, 740), (925, 740)),
                         contour=self.wp.contour + [0, 200],
                         metadata={**self.wp.metadata, "measurements": {"chieu_day_danh_dinh_mm": 2.7}})
        w._show_workpieces([self.wp, second])
        w.controller.run_task = lambda key, fn: w._task_completed(key, fn())
        w._apply_template()
        w._auto_fit_all()
        w._simulate()
        self.app.processEvents()
        v = w.simulation_view
        v.algorithm.setCurrentIndex(2)
        plan = w._simulation
        v.seek(v.timeline.ends[0] + .025)
        before = v.frame
        v.mode.setCurrentText("Camera View")
        self.assertTrue(v.camera_active)
        self.assertIs(w._simulation, plan)
        self.assertEqual(v.frame, before)
        self.assertEqual(v.algorithm.currentIndex(), 2)
        self.assertIsNotNone(v._bed_bounds)
        np.testing.assert_array_equal(v._source_image, w.image_view._source_image)
        head = w._mapper.machine_to_pixel([before.xy_mm], thickness_mm=2.)[0]
        np.testing.assert_allclose(v.head.toTuple(), head)
        self.assertTrue(before.laser_on)
        for i, step in enumerate(plan.steps):
            height = 2. if step.workpiece_id == "a" else 2.7
            expected = w._mapper.machine_to_pixel([step.path_xy_mm[-1]], thickness_mm=height)[0]
            np.testing.assert_allclose(v.paths[i].last().toTuple(), expected)
            if i:
                np.testing.assert_allclose(v.paths[i-1].last().toTuple(), v.paths[i].first().toTuple())
            if not step.laser_expected_on and step.workpiece_id == "b":
                v.seek((v.timeline.ends[i-1] + v.timeline.ends[i]) / 2)
                self.assertFalse(v.frame.laser_on)
                expected = w._mapper.machine_to_pixel([v.frame.xy_mm], thickness_mm=2.35)[0]
                np.testing.assert_allclose(v.head.toTuple(), expected)
                self.assertGreater(v.prefix, 1)
        w.safe_region_toggle.click()
        self.assertFalse(v.show_regions)
        v.grab()
        v.play.click()
        saved_time = v.elapsed
        v.mode.setCurrentIndex(0)
        self.assertTrue(v.timer.isActive())
        self.assertEqual(v.elapsed, saved_time)
        np.testing.assert_allclose(v.head.toTuple(), w._machine_workspace.to_canvas(v.frame.xy_mm))
        v.mode.setCurrentIndex(1)
        v.seek(v.timeline.duration)
        self.assertFalse(v.timer.isActive())
        self.assertFalse(v.frame.laser_on)
        self.assertEqual(v.head, v.paths[-1].last())
        v.reset.click()
        self.assertEqual(v.head, v.paths[0].first())
        w._set_pose("a", LocalPlacement(1, 0))
        self.assertIsNone(v.camera_image)
        self.assertIsNone(v.timeline)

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

    def test_inspect_strokes_includes_unplayed_holes_without_rapid_lines(self):
        from PySide6.QtCore import QTimer
        from design.design_model import RasterEngravingDesign
        from ui.engraving_details import EngravingDetails

        w = self.window
        w.layer_selector.setCurrentIndex(1)
        pixels = np.zeros((50, 50, 4), np.uint8)
        pixels[3:47, 3:47, 3] = 255
        pixels[15:35, 15:35, 3] = 0
        logo = RasterEngravingDesign("test-logo", "Outlined", pixels, (15, 15), image_mode="RGBA")
        w._register_design(logo)
        w.controller.run_task = lambda key, fn: w._task_completed(key, fn())
        w._auto_fit_all()
        w._simulate()
        v = w.simulation_view
        v.show_rapid.click()
        v.only_strokes.click()
        self.assertTrue(v.legend.isHidden())
        self.assertTrue(v.show_rapid.isHidden())
        v.grab()
        v.only_strokes.click()
        self.assertFalse(v.show_rapid.isChecked())
        v.grab()
        self.assertEqual(v.elapsed, 0)
        dialog = EngravingDetails(w._simulation, w._fit_state["jobs"], v.active)
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        self.assertIn("Logo", dialog.layers.currentText())
        self.assertEqual(len(dialog.view.item.path().toSubpathPolygons()), 2)
        self.assertEqual(dialog.view.item.brush().color(), Qt.white)
        self.assertEqual(dialog.view.item.pen().style(), Qt.NoPen)
        dialog.scan_lines.click()
        self.assertGreater(len(dialog.view.item.path().toSubpathPolygons()), 20)
        self.assertTrue(dialog.view.item.pen().isCosmetic())
        initial = dialog.view.transform().m11()
        dialog.view.zoom(4)
        self.assertAlmostEqual(dialog.view.transform().m11(), 4 * initial)
        dialog.machine_angle.click()
        dialog.layers.setCurrentIndex(0)
        self.assertFalse(dialog.scan_lines.isEnabled())
        self.assertEqual(len(dialog.view.item.path().toSubpathPolygons()), 1)
        dialog.close()
        v.play.click()
        QTimer.singleShot(0, lambda: QApplication.activeModalWidget().accept())
        v.details.click()
        self.assertFalse(v.timer.isActive())
        self.assertEqual(v.elapsed, 0)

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


    def test_template_fits_smaller_rectangles_and_different_ring_radii(self):
        from design.local_placement import fit_template
        from geometry.safe_region import SafeRegionResult
        from shapely.geometry import Point

        def surface(kind, origin, outer, holes=()):
            wp = Workpiece("test", kind, origin_xy_mm=origin, angle_deg=0, status="OK")
            safe = outer.difference(holes[0]) if holes else outer
            return wp, SafeRegionResult("test", kind, outer, holes, safe, (), 0, True)

        a = surface("hinh_chu_nhat", (20, 10), box(0, 0, 40, 20))
        b = surface("hinh_chu_nhat", (55, 5), box(45, 0, 65, 10))
        layers = [(box(-4,-2,4,2), LocalPlacement(dx=x)) for x in (-12, 12)]
        poses = fit_template(layers, a, b)
        self.assertAlmostEqual(poses[0].scale, .625, places=4)
        self.assertAlmostEqual(poses[1].dx, -poses[0].dx)
        for (geometry, _), pose in zip(layers, poses):
            self.assertTrue(pose.fits(geometry, *b))

        a = surface("vanh_khuyen", (0, 0), Point(0, 0).buffer(30), (Point(0, 0).buffer(20),))
        b = surface("vanh_khuyen", (50, 50), Point(50, 50).buffer(20), (Point(50, 50).buffer(10),))
        a[0].metadata["measurements"] = {"d_trong_mm": 40, "d_ngoai_mm": 60}
        b[0].metadata["measurements"] = {"d_trong_mm": 20, "d_ngoai_mm": 40}
        b[0].angle_deg = 90
        pose, = fit_template([(box(-2,-1,2,1), LocalPlacement(dx=25))], a, b)
        np.testing.assert_allclose(pose.world_center(b[0]), (50, 65))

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
                self.assertAlmostEqual(pose.dy, 0.)
                self.assertAlmostEqual(abs(pose.dx), 23.)
                self.assertGreater(curved.convex_hull.area, curved.area)
                self.assertFalse(LocalPlacement(scale=pose.scale).fits(design, wp, safe))

    def test_rectangular_text_wraps_without_changing_library_content(self):
        from design.text_generator import text_to_design
        fonts = [Path("C:/Windows/Fonts/arial.ttf"),
                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
        font = next((path for path in fonts if path.exists()), None)
        if font is None:
            self.skipTest("No test font installed")
        content = "Hanoi University of Science and Technology"
        source = text_to_design(content, font_size_mm=10, font_path=font, letter_spacing_mm=1.8)
        self.window._register_design(source)
        instance = self.window._design("a")
        self.assertEqual(instance.metadata["text"], content)
        self.assertIsNone(source.metadata["wrap_width_mm"])
        self.assertGreater(instance.geometry.bounds[3] - instance.geometry.bounds[1], 15)
        self.assertTrue(self.window.machine_view.overlays["a"][2])

    def test_transparent_white_logo_is_editable_and_keeps_cutout(self):
        from design.design_model import RasterEngravingDesign
        pixels = np.full((40, 60, 4), 255, np.uint8)
        pixels[:, :, 3] = 0
        pixels[4:36, 5:55, 3] = 255
        pixels[12:28, 20:40, 3] = 0
        logo = RasterEngravingDesign("sample-logo", "Logo", pixels, (60, 40), image_mode="RGBA")
        self.window._register_design(logo)
        design = self.window._design("a")
        self.assertEqual(len(design.geometry.interiors), 1)
        self.assertTrue(self.window.machine_view.overlays["a"][2])
        self.assertIs(self.window.design_repository.designs["sample-logo"], logo)

    def test_independent_layers_keep_manual_lines_and_both_jobs(self):
        from design.text_generator import text_to_design
        from controller.workflow_service import validate_all
        fonts = [Path("C:/Windows/Fonts/arial.ttf"),
                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
        font = next((f for f in fonts if f.is_file()), None)
        if font is None:
            self.skipTest("No test font installed")
        w = self.window
        w.layer_selector.setCurrentIndex(1)
        w._register_design(text_to_design("University of Science", font_size_mm=8, font_path=font))
        logo_pose = w._placements["a"]
        w.text_properties.content.setPlainText("HANOI\nUNIVERSITY OF\nSCIENCE AND\nTECHNOLOGY")
        self.assertEqual(w._design("a::2").metadata["text"].splitlines()[1], "UNIVERSITY OF")
        self.assertEqual(logo_pose, w._placements["a"])
        self.assertLess(logo_pose.dx, w._placements["a::2"].dx)
        w._canvas_select("a")
        self.assertTrue(w.text_properties.isHidden())
        w._canvas_select("a::2")
        self.assertFalse(w.text_properties.isHidden())
        w._save_layout()
        layout = read_layout(w.design_repository, w.current_image_path, [self.wp])
        self.assertEqual(layout["a"][1], logo_pose)
        self.assertEqual(layout["a::2"][2].metadata["text"], w.text_properties.content.toPlainText())
        w.controller.run_task = lambda key, fn: w._task_completed(key, fn())
        w._auto_fit_all()
        self.assertEqual(len(w._fit_state["jobs"]), 2)
        validation = validate_all(w._fit_state, [self.wp])["a"]
        self.assertTrue(validation["valid"], validation)
        w._detach("a")
        self.assertEqual(set(w._assignments), {"a::2"})
        w._auto_fit_all()
        self.assertEqual(len(w._fit_state["jobs"]), 1)

class CaptureTests(unittest.TestCase):
    def test_msmf_reopens_at_lower_fps_after_failed_stream_start(self):
        from unittest.mock import MagicMock, patch
        import cv2
        from controller.camera_capture import capture_pixels

        first, second = MagicMock(), MagicMock()
        first.read.return_value = False, None
        pixels = np.full((1080, 1920, 3), 28, np.uint8)
        second.read.return_value = True, pixels
        with patch("cv2.VideoCapture", side_effect=[first, second]) as factory, patch("time.sleep"):
            self.assertIs(capture_pixels(1, (1920, 1080), "msmf"), pixels)
        self.assertEqual([c.args for c in factory.call_args_list], [(1, cv2.CAP_MSMF)] * 2)
        first.release.assert_called_once()
        second.release.assert_called_once()
        second.set.assert_any_call(cv2.CAP_PROP_FPS, 5)

    def test_msmf_diagnostic_is_preserved_in_gui_error(self):
        import subprocess
        from unittest.mock import patch
        from controller.image_worker import _read_frame

        error = b"OnReadSample status: -1072875772\nread failed\n"
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1, stderr=error)):
            with self.assertRaisesRegex(ValueError, "0xC00D3704"):
                _read_frame(1, (1920, 1080), "msmf", 6)

    def test_capture_keeps_original_pixels_and_releases_camera(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from controller.camera_capture import read_camera
        from controller.image_worker import capture_frame
        import cv2
        with TemporaryDirectory() as folder, patch("controller.image_worker.__file__",
                str(Path(folder) / "controller" / "image_worker.py")), patch("cv2.VideoCapture") as factory, \
                patch("controller.image_worker._read_frame", side_effect=lambda i, s, b, t, log: read_camera(i, s, b)):
            device = factory.return_value
            frame = np.full((1080, 1920, 3), 92, np.uint8)
            device.read.return_value = True, frame
            image, path = capture_frame(1, (1920, 1080), backend="dshow")
            factory.assert_called_once_with(1, cv2.CAP_DSHOW)
            device.release.assert_called_once()
            np.testing.assert_array_equal(image, cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR))
            device.read.return_value = False, None
            with self.assertRaisesRegex(ValueError, "khung 1/5"):
                capture_frame(1, (1920, 1080), backend="dshow")
            self.assertEqual(device.release.call_count, 2)

    def test_auto_retries_same_index_after_timeout(self):
        import subprocess
        from unittest.mock import patch
        from controller.image_worker import capture_frame

        messages = []
        timeout = subprocess.TimeoutExpired("camera", 6, stderr="đang đọc khung 2/5".encode())
        result = subprocess.CompletedProcess([], 0, stdout=bytes(range(12)))
        with TemporaryDirectory() as folder, patch("controller.image_worker.__file__",
                str(Path(folder) / "controller" / "image_worker.py")), patch("sys.platform", "win32"), \
                patch("subprocess.run", side_effect=[timeout, result]) as run:
            image, path = capture_frame(1, (2, 2), log=messages.append)
            self.assertEqual(image.tobytes(), result.stdout)
            self.assertTrue(Path(path).is_file())
            self.assertIn("đang đọc khung 2/5", messages[1])
            self.assertEqual([call.args[0][-4:] for call in run.call_args_list],
                             [["1", "2", "2", "msmf"], ["1", "2", "2", "dshow"]])
            self.assertEqual(run.call_args_list[0].kwargs["env"]["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"], "0")
