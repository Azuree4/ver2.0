"""Regression tests for the V4 measurement entry point, setup gate and SE(2)."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from do_bien_dang_v4 import main, measure
from geometry_v4 import (ROOT, load_calibration, plane_to_pixels, project_to_top_plane, read_json,
                         marker_origin, register_origin)


class V4GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.K, cls.D, cls.H, _, cls.C = load_calibration()
        cls.geom = cls.K, cls.D, cls.H, cls.C
        cls.cal = read_json(ROOT / "homography_machine.json")

    def test_round_trip(self):
        xy = np.array([[0, 0], [0, 298], [295, 299], [298, 0], [148, 109]])
        for z in (0, 2, 2.7):
            raw = plane_to_pixels(xy, *self.geom, z)
            np.testing.assert_allclose(project_to_top_plane(raw, *self.geom, z), xy, atol=1e-6)

    def test_machine_axes_and_origin(self):
        pixels = plane_to_pixels([[0, 0], [50, 0], [0, 50]], *self.geom, 0)
        np.testing.assert_allclose(pixels[0], self.cal["registration"]["origin_raw_px"])
        self.assertGreater(pixels[1, 0], pixels[0, 0])
        self.assertLess(pixels[2, 1], pixels[0, 1])

    def test_white_corner_and_height_compensation(self):
        image = np.full((1080, 1920, 3), 100, np.uint8)
        estimate = [590, 912]
        self.assertIsNone(marker_origin(image, estimate))
        cv2.fillConvexPoly(image, np.array([[589, 880], [589, 917], [626, 917]]), (190, 190, 190))
        marker = marker_origin(image, estimate)
        np.testing.assert_allclose(marker, [588.5, 917.5], atol=.01)
        adjusted = register_origin(self.geom, marker)
        np.testing.assert_allclose(project_to_top_plane([marker], *adjusted, 0), [[0, 0]], atol=1e-6)
        points = [[730, 820], [1150, 300]]
        shift = project_to_top_plane([marker], *self.geom, 0)
        for z in (0, 2, 2.7):
            expected = project_to_top_plane(points, *self.geom, z) - shift
            np.testing.assert_allclose(project_to_top_plane(points, *adjusted, z), expected, atol=1e-6)
            np.testing.assert_allclose(plane_to_pixels(expected, *adjusted, z), points, atol=1e-5)

    def synthetic(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        green, white = (65, 130, 25), (190, 190, 190)
        plate = self.cal["registration"]["plate_corners_raw_px"]
        cv2.fillConvexPoly(image, np.rint(plate).astype(np.int32), green)
        theta = np.deg2rad(31)
        u = np.array([np.cos(theta), np.sin(theta)])
        v = np.array([-u[1], u[0]])
        angles = np.linspace(0, 2*np.pi, 360, endpoint=False)
        unit = np.column_stack((np.cos(angles), np.sin(angles)))

        def fill(xy, z, color):
            px = plane_to_pixels(xy, *self.geom, z)
            cv2.fillPoly(image, [np.rint(px*16).astype(np.int32)], color, cv2.LINE_AA, shift=4)

        for center, z, radius, color in [
                ([70, 70], 2, 20, white), ([200, 200], 2, 29, white),
                ([200, 200], 2, 21, green), ([225, 200], 2, 1.5, green)]:
            fill(center + radius*unit, z, color)
        box = np.array([[a,b] for a,b in ((-36,-18),(36,-18),(36,18),(-36,18))])
        fill([70, 200] + box[:, :1]*u + box[:, 1:]*v, 2.7, white)
        fill([[177,45],[234,54],[195,106]], 0, white)
        return image

    def test_complete_pipeline_and_model_rejection(self):
        image = self.synthetic()
        for mode in (False, True):
            parts, _ = measure(image, *self.geom, compensate_parallax=mode)
            models = {r["loai"]: r for r, _ in parts}
            self.assertEqual(set(models), {"tron_dac","chu_nhat","vanh_khuyen","khong_xac_dinh"})
            self.assertNotIn("se2", models["tron_dac"])
            for kind in ("chu_nhat","vanh_khuyen"):
                r = models[kind]
                T = np.array(json.loads(r["se2"]))
                np.testing.assert_allclose(T[:2,:2].T @ T[:2,:2], np.eye(2), atol=1e-9)
                np.testing.assert_allclose(T[:2, 2], [r["tam_x_may_mm"],r["tam_y_may_mm"]])
                self.assertAlmostEqual(np.linalg.det(T), 1)
            rect = models["chu_nhat"]
            self.assertAlmostEqual(rect["goc_may_do"], 31, delta=1)
            self.assertAlmostEqual(models["vanh_khuyen"]["goc_may_do"], 0, delta=2)
            if mode:
                self.assertAlmostEqual(rect["chieu_dai_mm"], 72, delta=.65)
                self.assertAlmostEqual(rect["chieu_rong_mm"], 36, delta=.65)
                self.assertAlmostEqual(models["tron_dac"]["d_ngoai_mm"], 40, delta=.65)

    def test_default_run_checks_each_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            f = base / "synthetic.png"
            self.assertTrue(cv2.imwrite(str(f), self.synthetic()))
            dest = base / "out"
            main([f, ROOT.parent / "raw/CIR_P01_R1.jpg"], dest, True)
            with (dest / "kiem_tra_anh.csv").open(encoding="utf-8-sig") as stream:
                a, b = list(csv.DictReader(stream))
            self.assertEqual((a["hieu_chuan"], b["status"]), ("H9", "excluded"))
            self.assertFalse((dest / "CIR_P01_R1_ketqua.png").exists())


if __name__ == "__main__":
    unittest.main()
