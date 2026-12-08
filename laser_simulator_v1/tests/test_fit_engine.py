from __future__ import annotations

import unittest

from shapely.geometry import GeometryCollection, LineString, box

from design.design_model import VectorEngravingDesign
from geometry.collision_checker import CollisionChecker
from geometry.geometry_transform import transform_design_geometry
from geometry.safe_region import SafeRegionResult
from jobs.fit_engine import (
    AutoFitEngine,
    FitRequest,
    FitStatus,
    FittingStrategy,
    UserSettings,
)
from jobs.models import EngravingJob
from workpiece.models import Workpiece


def safe_result(instance_id, class_name, geometry, *, forbidden=()):
    return SafeRegionResult(
        instance_id=instance_id,
        class_name=class_name,
        outer_contour=geometry,
        inner_contours=(),
        safe_region=geometry,
        forbidden_regions=tuple(forbidden),
        safety_margin_mm=0.0,
        valid=not geometry.is_empty and geometry.is_valid,
    )


def make_workpiece(instance_id, class_name, center, angle):
    return Workpiece(
        instance_id=instance_id,
        class_name=class_name,
        origin_xy_mm=center,
        angle_deg=angle,
        status="OK",
    )


def make_design(design_id, geometry):
    return VectorEngravingDesign(design_id, design_id, geometry=geometry)


class AutoFitEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = AutoFitEngine()

    def test_center_fit_finds_maximum_for_rectangle_phoi(self):
        workpiece = make_workpiece("WP-rect", "hinh_chu_nhat", (50, 40), 0)
        safe = safe_result("WP-rect", "hinh_chu_nhat", box(0, 0, 100, 80))
        design = make_design("D-rect", box(-20, -5, 20, 5))

        result = self.engine.fit(
            workpiece, safe, design, UserSettings(strategy="CENTER_FIT")
        )

        self.assertEqual(result.status, FitStatus.FITTED)
        self.assertAlmostEqual(result.scale, 2.5, delta=0.002)
        self.assertEqual(result.position_xy_mm, (50.0, 40.0))
        self.assertTrue(safe.safe_region.covers(result.geometry_mm))

    def test_max_size_fit_searches_ring_safe_region_away_from_hole(self):
        safe_geometry = box(0, 0, 100, 100).difference(box(40, 40, 60, 60))
        workpiece = make_workpiece("WP-ring", "vanh_khuyen", (50, 50), 0)
        safe = safe_result("WP-ring", "vanh_khuyen", safe_geometry)
        design = make_design("D-ring", box(-10, -5, 10, 5))

        result = self.engine.fit(
            workpiece,
            safe,
            design,
            UserSettings(
                strategy=FittingStrategy.MAX_SIZE_FIT,
                position_step_mm=2.5,
                max_position_candidates=1600,
            ),
        )

        self.assertEqual(result.status, FitStatus.FITTED)
        self.assertGreater(result.scale, 1.0)
        self.assertFalse(result.geometry_mm.intersects(box(40, 40, 60, 60)))
        self.assertTrue(safe_geometry.covers(result.geometry_mm))

    def test_center_fit_can_find_large_valid_scale_when_min_scale_does_not_fit(self):
        safe_geometry = box(0, 0, 100, 100).difference(box(30, 30, 70, 70))
        design_geometry = box(-10, -10, 10, 10).difference(
            box(-5, -5, 5, 5)
        )
        workpiece = make_workpiece("WP-donut", "vanh_khuyen", (50, 50), 0)
        safe = safe_result("WP-donut", "vanh_khuyen", safe_geometry)
        design = make_design("D-donut", design_geometry)

        result = self.engine.fit(
            workpiece,
            safe,
            design,
            UserSettings(strategy="CENTER_FIT", min_scale=0.01),
        )

        self.assertTrue(result.success, result.errors)
        self.assertAlmostEqual(result.scale, 5.0, delta=0.002)
        self.assertTrue(safe_geometry.covers(result.geometry_mm))

    def test_center_fit_rotates_relative_to_mo_bia_pose_and_subtracts_forbidden(self):
        outer = box(0, 0, 100, 80)
        hole = box(45, 30, 55, 50)
        forbidden = box(0, 0, 8, 8)
        safe_geometry = outer.difference(hole).difference(forbidden)
        workpiece = make_workpiece("WP-tab", "mo_bia", (75, 40), 30)
        safe = safe_result("WP-tab", "mo_bia", safe_geometry, forbidden=(hole, forbidden))
        design = make_design("D-tab", box(-8, -3, 8, 3))

        result = self.engine.fit(
            workpiece,
            safe,
            design,
            UserSettings(
                strategy="CENTER_FIT",
                relative_angle_deg=15,
                max_scale=2.0,
            ),
        )

        self.assertEqual(result.status, FitStatus.FITTED)
        self.assertAlmostEqual(result.angle_deg, 45.0)
        self.assertTrue(safe_geometry.covers(result.geometry_mm))
        self.assertFalse(result.geometry_mm.intersects(forbidden))

    def test_user_position_fit_uses_requested_center(self):
        workpiece = make_workpiece("WP-user", "hinh_chu_nhat", (50, 50), 0)
        safe = safe_result("WP-user", "hinh_chu_nhat", box(0, 0, 100, 100))
        design = make_design("D-user", box(-5, -4, 5, 4))

        result = self.engine.fit(
            workpiece,
            safe,
            design,
            UserSettings(
                strategy="USER_POSITION_FIT",
                user_position_xy_mm=(20, 30),
                relative_angle_deg=90,
            ),
        )

        self.assertEqual(result.status, FitStatus.FITTED)
        self.assertEqual(result.position_xy_mm, (20.0, 30.0))
        self.assertAlmostEqual(result.angle_deg, 90.0)
        self.assertTrue(safe.safe_region.covers(result.geometry_mm))

    def test_no_fit_returns_explicit_status_and_never_clips_geometry(self):
        workpiece = make_workpiece("WP-small", "hinh_chu_nhat", (5, 5), 0)
        safe = safe_result("WP-small", "hinh_chu_nhat", box(0, 0, 10, 10))
        oversized = make_design("D-large", box(-100, -50, 100, 50))

        result = self.engine.fit(
            workpiece,
            safe,
            oversized,
            UserSettings(strategy="CENTER_FIT", min_scale=0.1),
        )

        self.assertEqual(result.status, FitStatus.NO_VALID_PLACEMENT)
        self.assertIsNone(result.geometry_mm)
        self.assertIsNone(result.scale)
        self.assertTrue(result.errors)

    def test_user_position_outside_safe_region_is_rejected(self):
        workpiece = make_workpiece("WP-off", "hinh_chu_nhat", (5, 5), 0)
        safe = safe_result("WP-off", "hinh_chu_nhat", box(0, 0, 10, 10))
        design = make_design("D-off", box(-1, -1, 1, 1))

        result = self.engine.fit(
            workpiece,
            safe,
            design,
            UserSettings(
                strategy="USER_POSITION_FIT", user_position_xy_mm=(20, 20)
            ),
        )

        self.assertEqual(result.status, FitStatus.NO_VALID_PLACEMENT)
        self.assertIsNone(result.geometry_mm)

    def test_missing_machine_pose_fails_instead_of_guessing_center(self):
        workpiece = Workpiece(
            "WP-no-pose", "hinh_chu_nhat", angle_deg=0, status="OK"
        )
        safe = safe_result("WP-no-pose", "hinh_chu_nhat", box(0, 0, 100, 100))
        design = make_design("D-pose", box(-5, -5, 5, 5))
        result = self.engine.fit(workpiece, safe, design, UserSettings())
        self.assertEqual(result.status, FitStatus.NO_VALID_PLACEMENT)
        self.assertIn("machine-mm", result.errors[0])

    def test_user_position_fit_does_not_require_unneeded_workpiece_center(self):
        workpiece = Workpiece(
            "WP-manual", "hinh_chu_nhat", angle_deg=0, status="OK"
        )
        safe = safe_result("WP-manual", "hinh_chu_nhat", box(0, 0, 30, 30))
        design = make_design("D-manual", box(-2, -2, 2, 2))
        result = self.engine.fit(
            workpiece,
            safe,
            design,
            UserSettings(
                strategy="USER_POSITION_FIT", user_position_xy_mm=(10, 15)
            ),
        )
        self.assertTrue(result.success, result.errors)
        self.assertEqual(result.position_xy_mm, (10.0, 15.0))

    def test_same_design_is_reused_across_multiple_jobs_and_per_part_designs_work(self):
        first = make_workpiece("WP-1", "hinh_chu_nhat", (20, 20), 0)
        second = make_workpiece("WP-2", "hinh_chu_nhat", (80, 80), 90)
        safe_first = safe_result("WP-1", first.class_name, box(0, 0, 40, 40))
        safe_second = safe_result("WP-2", second.class_name, box(60, 60, 100, 100))
        shared = make_design("D-shared", box(-4, -2, 4, 2))
        individual = make_design("D-own", box(-3, -3, 3, 3))
        jobs = [
            EngravingJob("J-1", first, shared, 20, 25),
            EngravingJob("J-2", second, shared, 20, 25),
            EngravingJob("J-3", first, individual, 20, 25),
        ]
        settings = {
            "J-1": UserSettings(strategy="CENTER_FIT", max_scale=1.0),
            "J-2": UserSettings(strategy="CENTER_FIT", max_scale=1.0),
            "J-3": UserSettings(
                strategy="USER_POSITION_FIT",
                user_position_xy_mm=(10, 10),
                max_scale=1.0,
            ),
        }

        results = self.engine.fit_jobs(
            jobs,
            {"WP-1": safe_first, "WP-2": safe_second},
            settings,
        )

        self.assertEqual(set(results), {"J-1", "J-2", "J-3"})
        self.assertTrue(all(result.success for result in results.values()))
        self.assertEqual(results["J-1"].design_id, results["J-2"].design_id)
        self.assertNotEqual(results["J-1"].design_id, results["J-3"].design_id)
        self.assertAlmostEqual(results["J-2"].angle_deg, 90.0)
        self.assertFalse(results["J-1"].geometry_mm.intersects(results["J-3"].geometry_mm))

    def test_jobs_on_same_workpiece_do_not_overlap(self):
        workpiece = make_workpiece("WP-jobs", "hinh_chu_nhat", (20, 20), 0)
        safe = safe_result("WP-jobs", workpiece.class_name, box(0, 0, 40, 40))
        design = make_design("D-reused", box(-5, -5, 5, 5))
        jobs = [
            EngravingJob("J-first", workpiece, design, 20, 25),
            EngravingJob("J-second", workpiece, design, 20, 25),
        ]
        results = self.engine.fit_jobs(
            jobs,
            {"WP-jobs": safe},
            {
                job.job_id: UserSettings(
                    strategy="CENTER_FIT", max_scale=1.0, min_scale=0.1
                )
                for job in jobs
            },
        )
        self.assertTrue(results["J-first"].success)
        self.assertEqual(
            results["J-second"].status, FitStatus.NO_VALID_PLACEMENT
        )

    def test_missing_job_configuration_returns_no_valid_placement_per_job(self):
        workpiece = make_workpiece("WP-missing", "hinh_chu_nhat", (5, 5), 0)
        design = make_design("D-missing", box(-1, -1, 1, 1))
        job = EngravingJob("J-missing", workpiece, design, 20, 25)
        result = self.engine.fit_jobs([job], {}, {})["J-missing"]
        self.assertEqual(result.status, FitStatus.NO_VALID_PLACEMENT)
        self.assertIn("SafeRegion", result.errors[0])

    def test_transform_helper_preserves_shape_and_applies_rotation_and_position(self):
        source = box(0, 0, 20, 10)
        placed = transform_design_geometry(
            source, scale_factor=2, rotation_deg=90, position_xy_mm=(40, 50)
        )
        min_x, min_y, max_x, max_y = placed.bounds
        self.assertAlmostEqual(max_x - min_x, 20)
        self.assertAlmostEqual(max_y - min_y, 40)
        self.assertAlmostEqual((min_x + max_x) / 2, 40)
        self.assertAlmostEqual((min_y + max_y) / 2, 50)

    def test_collision_checker_rejects_any_line_outside_safe_region(self):
        safe_geometry = box(0, 0, 10, 10)
        safe = safe_result("WP-line", "hinh_chu_nhat", safe_geometry)
        line = LineString([(-1e-8, 5), (5, 5)])
        result = CollisionChecker().check(line, safe)
        self.assertFalse(result.valid)
        self.assertFalse(result.fully_inside_safe_region)
        self.assertFalse(result.outside_geometry.is_empty)

    def test_empty_design_fails_without_fabricating_geometry(self):
        workpiece = make_workpiece("WP-empty", "hinh_chu_nhat", (5, 5), 0)
        safe = safe_result("WP-empty", workpiece.class_name, box(0, 0, 10, 10))
        design = make_design("D-empty", GeometryCollection())
        result = self.engine.fit(workpiece, safe, design, UserSettings())
        self.assertEqual(result.status, FitStatus.NO_VALID_PLACEMENT)
        self.assertIsNone(result.geometry_mm)


if __name__ == "__main__":
    unittest.main()
