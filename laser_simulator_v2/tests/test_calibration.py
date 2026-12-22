from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from calibration.camera_calibration import CameraCalibration
from calibration.coordinate_transform import (
    CalibrationNotAvailableError,
    CoordinateTransformer,
)
from calibration.distortion import undistort_image, undistort_points
from calibration.homography import HomographyCalibration, fit_homography
from workpiece.models import Workpiece


class CalibrationTests(unittest.TestCase):
    @staticmethod
    def known_correspondences():
        # Measured control points for this test fixture, expressed in bottom-left machine mm.
        source_px = np.array([
            [100, 100], [400, 100], [400, 400], [100, 400], [250, 200], [150, 300]
        ], dtype=np.float64)
        target_mm = np.array([
            [0, 300], [300, 300], [300, 0], [0, 0], [150, 200], [50, 100]
        ], dtype=np.float64)
        return source_px, target_mm

    @staticmethod
    def identity_distortion_calibration():
        return CameraCalibration(
            camera_matrix=np.array([[1000, 0, 500], [0, 1000, 500], [0, 0, 1]], dtype=float),
            dist_coeffs=np.zeros(5), image_size=(1000, 1000), reprojection_error_px=0.0,
        )

    def test_camera_calibration_json_round_trips(self):
        calibration = self.identity_distortion_calibration()
        with tempfile.TemporaryDirectory() as folder:
            path = calibration.save(Path(folder) / "camera.json")
            loaded = CameraCalibration.load(path)
        np.testing.assert_allclose(loaded.camera_matrix, calibration.camera_matrix)
        np.testing.assert_allclose(loaded.dist_coeffs, calibration.dist_coeffs)
        self.assertEqual(loaded.image_size, (1000, 1000))

    def test_distortion_correction_matches_known_radial_point(self):
        calibration = CameraCalibration(
            camera_matrix=np.array([[1000, 0, 500], [0, 1000, 500], [0, 0, 1]], dtype=float),
            dist_coeffs=np.array([0.1, 0, 0, 0, 0], dtype=float),
            image_size=(1000, 1000), reprojection_error_px=0.0,
        )
        # Ideal normalized point (0.2, 0.1), distorted by k1=0.1 (r²=0.05).
        distorted_px = np.array([701.0, 600.5])
        corrected = undistort_points(distorted_px, calibration)
        np.testing.assert_allclose(corrected, [700.0, 600.0], atol=1e-3)

        image = np.zeros((1000, 1000, 3), dtype=np.uint8)
        undistorted = undistort_image(image, calibration)
        self.assertEqual(undistorted.shape, image.shape)

    def test_homography_control_points_and_saved_reprojection_error(self):
        source, target = self.known_correspondences()
        calibration = fit_homography(source, target, method="direct", image_size=(640, 480))
        transformed = calibration.transform_points(source)
        np.testing.assert_allclose(transformed, target, atol=1e-7)
        self.assertEqual(calibration.pixel_space, "raw")
        self.assertLess(calibration.reprojection_rms_mm, 1e-7)
        self.assertLess(calibration.max_reprojection_error_mm, 1e-7)

        with tempfile.TemporaryDirectory() as folder:
            path = calibration.save(Path(folder) / "homography.json")
            loaded = HomographyCalibration.load(path)
        np.testing.assert_allclose(loaded.matrix, calibration.matrix)
        self.assertAlmostEqual(loaded.reprojection_rms_mm, calibration.reprojection_rms_mm)

    def test_distortion_aware_homography_marks_its_pixel_space(self):
        camera = self.identity_distortion_calibration()
        source, target = self.known_correspondences()
        calibration = fit_homography(
            source, target, camera_calibration=camera, image_size=(1000, 1000), method="direct"
        )
        self.assertEqual(calibration.pixel_space, "undistorted")
        transformer = CoordinateTransformer(calibration, camera, enabled=True)
        mapped = transformer.transform_points(source[:2], image_size=(1000, 1000))
        np.testing.assert_allclose(mapped, target[:2], atol=1e-7)

    def test_full_contour_center_and_axis_transform_to_machine_frame(self):
        source, target = self.known_correspondences()
        homography = fit_homography(source, target, method="direct", image_size=(640, 480))
        contour = np.array([[[100, 100]], [[400, 100]], [[400, 400]], [[100, 400]]], dtype=np.int32)
        workpiece = Workpiece(
            instance_id="WP-001", class_name="hinh_chu_nhat",
            center_xy_px=(250, 200), contour=contour,
            axis_endpoints_xy_px=((250, 200), (270, 200)), status="OK",
            metadata={"image_size_px": (640, 480)},
        )
        transformer = CoordinateTransformer(homography, enabled=True)
        result = transformer.transform_workpiece(workpiece)

        self.assertEqual(result.units, "mm")
        self.assertEqual(result.coordinate_frame, "machine_bottom_left")
        self.assertEqual(result.angle_convention, "machine_x_ccw")
        np.testing.assert_allclose(result.center_xy, (150, 200), atol=1e-7)
        np.testing.assert_allclose(
            result.contour_xy,
            [[0, 300], [300, 300], [300, 0], [0, 0]],
            atol=1e-7,
        )
        np.testing.assert_allclose(result.direction_vector_xy, (20, 0), atol=1e-7)
        self.assertAlmostEqual(result.angle_deg, 0.0, places=7)
        self.assertTrue(result.within_machine_bed)
        self.assertTrue(result.validation.valid)
        self.assertEqual(len(result.contour_xy), len(contour))

    def test_transform_toggle_keeps_pixels_explicit_and_never_guesses_mm(self):
        source, target = self.known_correspondences()
        homography = fit_homography(source, target, method="direct")
        workpiece = Workpiece(
            instance_id="WP-002", class_name="mo_bia", center_xy_px=(250, 200),
            contour=np.array([[[240, 190]], [[260, 190]], [[260, 210]], [[240, 210]]]),
            axis_endpoints_xy_px=((250, 200), (250, 180)), angle_deg=90.0,
        )
        transformer = CoordinateTransformer(homography, enabled=False)
        raw = transformer.transform_workpiece(workpiece)
        self.assertEqual(raw.units, "px")
        self.assertEqual(raw.coordinate_frame, "camera_image_top_left")
        self.assertFalse(raw.calibration_applied)
        self.assertIsNone(raw.within_machine_bed)
        np.testing.assert_allclose(raw.center_xy, workpiece.center_xy_px)
        np.testing.assert_allclose(raw.contour_xy, workpiece.contour.reshape(-1, 2))

        transformer.set_enabled(True)
        calibrated = transformer.transform_workpiece(workpiece)
        self.assertEqual(calibrated.units, "mm")
        self.assertTrue(calibrated.calibration_applied)
        self.assertAlmostEqual(calibrated.angle_deg, 90.0, places=7)

    def test_out_of_bed_contour_is_reported_without_clamping(self):
        source, target = self.known_correspondences()
        homography = fit_homography(source, target, method="direct")
        transformer = CoordinateTransformer(homography, enabled=True)
        mapped = transformer.transform_points(np.array([[90, 200]], dtype=float))
        np.testing.assert_allclose(mapped, [[-10, 200]], atol=1e-7)
        workpiece = Workpiece(
            instance_id="WP-003", class_name="hinh_chu_nhat",
            center_xy_px=(90, 200), contour=np.array([[[90, 200]], [[110, 200]], [[110, 220]]]),
        )
        result = transformer.transform_workpiece(workpiece)
        self.assertFalse(result.within_machine_bed)
        self.assertFalse(result.validation.valid)
        self.assertTrue(result.validation.errors)
        self.assertLess(result.center_xy[0], 0.0)

    def test_enabled_transform_without_homography_fails_explicitly(self):
        transformer = CoordinateTransformer(enabled=True)
        with self.assertRaises(CalibrationNotAvailableError):
            transformer.transform_points(np.array([[10, 20]], dtype=float))

    def test_transformer_uses_machine_config_and_requires_declared_frame(self):
        transformer = CoordinateTransformer.from_config({
            "machine": {
                "bed_width_mm": 300, "bed_height_mm": 300,
                "origin": "bottom_left", "x_positive": "right", "y_positive": "up",
                "units": "mm",
            },
            "calibration": {"enabled": False},
        })
        self.assertFalse(transformer.enabled)
        self.assertEqual((transformer.bed_width_mm, transformer.bed_height_mm), (300, 300))
        with self.assertRaises(ValueError):
            CoordinateTransformer.from_config({
                "machine": {"origin": "top_left"}, "calibration": {"enabled": False}
            })
        with self.assertRaises(CalibrationNotAvailableError):
            CoordinateTransformer.from_config({
                "machine": {"origin": "bottom_left", "units": "mm"},
                "calibration": {"enabled": True},
            })

    def test_homography_image_size_mismatch_is_rejected(self):
        source, target = self.known_correspondences()
        homography = fit_homography(source, target, method="direct", image_size=(640, 480))
        transformer = CoordinateTransformer(homography, enabled=True)
        with self.assertRaises(ValueError):
            transformer.transform_points(np.array([[200, 200]], dtype=float))
        with self.assertRaises(ValueError):
            transformer.transform_points(np.array([[200, 200]], dtype=float), image_size=(1280, 720))

    def test_fit_rejects_collinear_control_points(self):
        points = np.array([[0, 0], [10, 0], [20, 0], [30, 0]], dtype=float)
        with self.assertRaises(ValueError):
            fit_homography(points, points)


if __name__ == "__main__":
    unittest.main()
