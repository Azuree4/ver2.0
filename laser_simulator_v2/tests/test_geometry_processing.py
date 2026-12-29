from __future__ import annotations

import unittest

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from calibration.coordinate_transform import CoordinateTransformer
from calibration.homography import HomographyCalibration
from geometry.collision_checker import CollisionChecker
from geometry.contour_builder import ContourBuilder
from geometry.polygon_operations import GeometryProcessingError
from geometry.polygon_operations import make_valid_polygonal
from geometry.preview import draw_safe_region_preview
from geometry.safe_region import SafeRegionBuilder
from workpiece.models import Workpiece


class GeometryProcessingTests(unittest.TestCase):
    def setUp(self):
        self.transformer = CoordinateTransformer(
            HomographyCalibration(
                matrix=np.eye(3),
                pixel_space="raw",
                reprojection_rms_mm=0,
                max_reprojection_error_mm=0,
                inlier_count=4,
                point_errors_mm=(0, 0, 0, 0),
                image_size=(100, 100),
            ),
            enabled=True,
        )
        self.outer = np.array([[[10, 10]], [[30, 10]], [[30, 30]], [[10, 30]]])
        self.hole = np.array([[[15, 15]], [[25, 15]], [[25, 25]], [[15, 25]]])
        self.margin = {
            "tron_dac": 1.0,
            "vanh_khuyen": 1.0,
            "mo_bia": 1.0,
            "hinh_chu_nhat": 1.0,
        }

    def build_workpiece(self, class_name, holes=()):
        workpiece = Workpiece(
            instance_id="WP-001",
            class_name=class_name,
            contour=self.outer.copy(),
            metadata={"image_size_px": (100, 100)},
        )
        return ContourBuilder(self.transformer).build(
            workpiece, inner_contours_px=holes
        )

    def test_contour_builder_converts_outer_and_inner_contours_to_mm(self):
        result = self.build_workpiece("vanh_khuyen", [self.hole])
        self.assertEqual(result.units, "mm")
        self.assertAlmostEqual(result.outer_contour_mm.area, 400.0)
        self.assertEqual(len(result.inner_contours_mm), 1)
        self.assertAlmostEqual(result.inner_contours_mm[0].area, 100.0)
        self.assertAlmostEqual(result.complete_geometry_mm.area, 300.0)
        self.assertTrue(result.complete_geometry_mm.is_valid)

    def test_ring_safe_region_uses_boolean_difference_and_margin(self):
        result = SafeRegionBuilder(self.margin).build(
            self.build_workpiece("vanh_khuyen", [self.hole])
        )
        self.assertTrue(result.valid, result.errors)
        self.assertAlmostEqual(result.safe_region.area, 180.0)
        self.assertFalse(result.safe_region.contains(Point(20, 20)))
        self.assertEqual(len(result.inner_contours), 1)

    def test_mo_bia_removes_hole_and_forbidden_region(self):
        forbidden = box(11, 11, 14, 14)
        builder = SafeRegionBuilder(
            self.margin, forbidden_regions_mm={"mo_bia": [forbidden]}
        )
        result = builder.build(self.build_workpiece("mo_bia", [self.hole]))
        self.assertTrue(result.valid, result.errors)
        self.assertFalse(result.safe_region.contains(Point(20, 20)))
        self.assertFalse(result.safe_region.contains(Point(12, 12)))
        self.assertLess(result.safe_region.area, 180.0)

    def test_ring_safe_region_accepts_inside_line_and_rejects_hole_or_margin_crossing(self):
        safe = SafeRegionBuilder(self.margin).build(
            self.build_workpiece("vanh_khuyen", [self.hole])
        )
        checker = CollisionChecker()

        inside = checker.check(LineString([(11.5, 12), (13.0, 12)]), safe)
        through_hole = checker.check(LineString([(12, 20), (28, 20)]), safe)
        too_close_to_outer_edge = checker.check(LineString([(10.5, 12), (12, 12)]), safe)

        self.assertTrue(inside.valid, inside.errors)
        self.assertFalse(through_hole.valid)
        self.assertFalse(too_close_to_outer_edge.valid)

    def test_forbidden_regions_accept_yaml_coordinate_rings(self):
        builder = SafeRegionBuilder.from_config({
            "safety_margin_mm": self.margin,
            "forbidden_regions_mm": {
                "mo_bia": [[[11, 11], [14, 11], [14, 14], [11, 14]]]
            },
        })
        result = builder.build(self.build_workpiece("mo_bia", [self.hole]))
        self.assertTrue(result.valid, result.errors)
        self.assertEqual(len(result.forbidden_regions), 1)
        self.assertFalse(result.safe_region.contains(Point(12, 12)))

    def test_rectangle_uses_inward_buffer(self):
        result = SafeRegionBuilder(self.margin).build(
            self.build_workpiece("hinh_chu_nhat")
        )
        self.assertTrue(result.valid, result.errors)
        self.assertAlmostEqual(result.safe_region.area, 18.0 * 18.0)
        self.assertTrue(result.safe_region.equals(box(11, 11, 29, 29)))

    def test_rectangle_also_subtracts_forbidden_regions(self):
        builder = SafeRegionBuilder(
            self.margin,
            forbidden_regions_mm={"hinh_chu_nhat": [box(15, 15, 20, 20)]},
        )
        result = builder.build(self.build_workpiece("hinh_chu_nhat"))
        self.assertTrue(result.valid, result.errors)
        self.assertFalse(result.safe_region.contains(Point(17, 17)))

    def test_safe_region_keeps_both_material_parts_after_a_cut_splits_it(self):
        builder = SafeRegionBuilder(
            self.margin,
            forbidden_regions_mm={"hinh_chu_nhat": [box(19, 0, 21, 40)]},
        )
        result = builder.build(self.build_workpiece("hinh_chu_nhat"))

        self.assertTrue(result.valid, result.errors)
        self.assertEqual(len(result.safe_region.geoms), 2)
        self.assertTrue(result.safe_region.contains(Point(12, 20)))
        self.assertTrue(result.safe_region.contains(Point(28, 20)))

    def test_required_hole_missing_fails_closed(self):
        result = SafeRegionBuilder(self.margin).build(
            self.build_workpiece("vanh_khuyen")
        )
        self.assertFalse(result.valid)
        self.assertTrue(result.safe_region.is_empty)
        self.assertTrue(result.errors)

    def test_empty_geometry_after_large_margin_is_reported(self):
        large_margin = {**self.margin, "hinh_chu_nhat": 11.0}
        result = SafeRegionBuilder(large_margin).build(
            self.build_workpiece("hinh_chu_nhat")
        )
        self.assertFalse(result.valid)
        self.assertTrue(result.safe_region.is_empty)

    def test_self_intersecting_polygon_is_repaired_to_valid_area(self):
        bow_tie = Polygon([(0, 0), (10, 10), (0, 10), (10, 0)])
        repaired = make_valid_polygonal(bow_tie)
        self.assertTrue(repaired.is_valid)
        self.assertFalse(repaired.is_empty)
        self.assertGreater(repaired.area, 0.0)

    def test_empty_polygon_is_rejected_by_operations(self):
        with self.assertRaises(GeometryProcessingError):
            make_valid_polygonal(Polygon())

    def test_collision_checker_uses_exact_polygons_not_bounding_boxes(self):
        safe = SafeRegionBuilder(self.margin).build(
            self.build_workpiece("hinh_chu_nhat")
        )
        # The polygon's axis-aligned bounds overlap the safe region, but its corner
        # is clipped; the actual geometry check must detect the part outside.
        design = Polygon([(10, 10), (20, 12), (12, 20)])
        result = CollisionChecker().check(design, safe)
        self.assertFalse(result.valid)
        self.assertFalse(result.fully_inside_safe_region)
        self.assertGreater(result.outside_geometry.area, 0)

    def test_preview_renders_outer_inner_and_safe_region(self):
        safe = SafeRegionBuilder(self.margin).build(
            self.build_workpiece("vanh_khuyen", [self.hole])
        )
        source = np.full((100, 100, 3), 80, dtype=np.uint8)
        preview = draw_safe_region_preview(source, safe, self.transformer)
        self.assertEqual(preview.shape, source.shape)
        self.assertGreater(int(cv2.countNonZero(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))), 0)
        self.assertFalse(np.array_equal(preview, source))
        self.assertTrue(np.array_equal(preview[20, 20], source[20, 20]))
        self.assertFalse(np.array_equal(preview[12, 12], source[12, 12]))

    def test_pixel_to_mm_requires_enabled_calibration(self):
        transformer = CoordinateTransformer(enabled=False)
        workpiece = Workpiece("WP-002", "hinh_chu_nhat", contour=self.outer)
        with self.assertRaises(GeometryProcessingError):
            ContourBuilder(transformer).build(workpiece)


if __name__ == "__main__":
    unittest.main()
