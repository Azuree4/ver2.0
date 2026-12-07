import unittest
from shapely.geometry import box

from geometry.validation import validate_design_bounds


class GeometryValidationTests(unittest.TestCase):
    def test_design_inside_machine_bed_is_valid(self):
        result = validate_design_bounds(box(5, 5, 20, 15), 100, 80)
        self.assertTrue(result.valid)
        self.assertEqual(result.errors, ())

    def test_design_outside_machine_bed_is_rejected(self):
        result = validate_design_bounds(box(-1, 0, 20, 15), 100, 80)
        self.assertFalse(result.valid)
        self.assertTrue(result.errors)
