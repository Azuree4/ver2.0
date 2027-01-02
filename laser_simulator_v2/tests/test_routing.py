from dataclasses import replace
from itertools import groupby, permutations, product
from math import dist
import unittest

from shapely.geometry import LineString, box

from design.design_model import VectorEngravingDesign
from geometry.safe_region import SafeRegionResult
from jobs.fit_engine import FitResult, FitStatus
from jobs.models import EngravingJob
from simulation.playback import Timeline
from simulation.routing import EXACT_LIMIT, HOME, HELD_KARP, NEAREST, DETECTION, routes
from simulation.simulator import LaserSimulator
from workpiece.models import Workpiece


class RouteTests(unittest.TestCase):
    def test_open_held_karp_matches_exhaustive_orders_and_directions(self):
        endpoints = [((33, 3), (26, 5)), ((12, 8), (4, 7)), ((7, 18), (6, 19)),
                     ((21, 1), (20, 3)), ((12, 10), (11, 12))]

        def length(route):
            current, total = HOME, 0.
            for i, d in route:
                total += dist(current, endpoints[i][d])
                current = endpoints[i][1-d]
            return total

        n = len(endpoints)
        optimum = min(length(zip(order, directions)) for order in permutations(range(n))
                      for directions in product((0, 1), repeat=n))
        paths = routes(endpoints)
        self.assertAlmostEqual(length(paths[HELD_KARP]), optimum)
        self.assertEqual(paths[NEAREST][0], (1, 1))
        self.assertEqual(paths[DETECTION], [(i, 0) for i in range(n)])

    def test_large_batch_is_labelled_and_complete(self):
        endpoints = [((i, 2), (i+1, 2)) for i in range(EXACT_LIMIT + 1)]
        label, route = next(iter(routes(endpoints).items()))
        self.assertIn("xấp xỉ", label)
        self.assertEqual(sorted(i for i, _ in route), list(range(len(endpoints))))

    def setUp(self):
        self.sim = LaserSimulator(100, 100, rapid_speed_mm_s=5)
        region = box(0, 0, 100, 100)
        self.safe = {}
        self.jobs, self.fits = [], {}
        for k, (key, points) in enumerate([
                ("a", [(3, 4), (6, 4), (6, 8)]),
                ("b", [(21, 22), (22, 22)]),
                ("a", [(8, 9), (9, 9)])]):
            wp = Workpiece(key, "hinh_chu_nhat", status="OK")
            design = VectorEngravingDesign(str(k), "line", LineString(points))
            job = EngravingJob(str(k), wp, design, 1, 25)
            self.jobs.append(job)
            self.fits[job.job_id] = FitResult(FitStatus.FITTED, key, str(k), geometry_mm=design.geometry)
            self.safe[key] = SafeRegionResult(key, wp.class_name, region, (), region, (), 0, True)

    def test_layers_and_passes_stay_together_for_every_method(self):
        self.jobs[0].passes = 2
        plans = self.sim.compare(self.jobs, self.fits, self.safe, required_ids=["b", "a"])
        self.assertEqual(len(plans), 3)
        self.assertEqual(plans[-1].workpiece_order, ["b", "a"])
        for result in plans:
            self.assertEqual([k for k, _ in groupby(s.workpiece_id for s in result.steps)],
                             result.workpiece_order)
            self.assertEqual(result.steps[0].path_xy_mm[0], HOME)
            self.assertEqual(result.engraving_mm, 16.)
            self.assertAlmostEqual(result.duration_s, 16. + result.rapid_mm/5)
            self.assertEqual(sum(s.laser_expected_on for s in result.steps), 4)
            for a, b in zip(result.steps, result.steps[1:]):
                self.assertEqual(a.path_xy_mm[-1], b.path_xy_mm[0])
            self.assertLessEqual(plans[0].rapid_mm, result.rapid_mm + 1e-9)

    def test_no_partial_route_on_missing_piece_or_failed_layer(self):
        result = self.sim.simulate(self.jobs, self.fits, self.safe, required_ids=["a", "b", "c"])
        self.assertIn("c", result.errors)
        self.assertFalse(result.steps)
        self.fits["2"] = replace(self.fits["2"], status=FitStatus.NO_VALID_PLACEMENT)
        result = self.sim.simulate(self.jobs, self.fits, self.safe)
        self.assertFalse(result.valid)
        self.assertFalse(result.steps)
        self.assertIn("a", result.errors)

    def test_timing_and_laser_state_at_boundaries(self):
        result = self.sim.simulate(self.jobs[:1], self.fits, self.safe)
        timeline = Timeline(result)
        self.assertEqual(timeline.at(.5).xy_mm, (1.5, 2.))
        self.assertFalse(timeline.at(.5).laser_on)
        self.assertTrue(timeline.at(1.).laser_on)
        self.assertEqual(timeline.at(2.).xy_mm, (4., 4.))
        self.assertEqual(timeline.at(6.).xy_mm, (6., 6.))
        self.assertEqual(timeline.at(8.).xy_mm, (6., 8.))
        self.assertFalse(timeline.at(8.).laser_on)

    def test_white_regions_are_scanned_with_laser_off_across_holes(self):
        shape = box(10, 10, 20, 16).difference(box(12, 12, 18, 14))
        self.fits["0"].geometry_mm = shape
        for kind in ("logo-outline", "text-outline"):
            self.jobs[0].design.metadata["format"] = kind
            plans = LaserSimulator(100, 100, line_interval_mm=1.).compare(
                self.jobs[:1], self.fits, self.safe)
            for plan in plans:
                self.assertTrue(plan.valid)
                self.assertAlmostEqual(plan.engraving_mm, shape.area)
                self.assertIn("0", plan.fill_regions)
                spans = [s for s in plan.steps if s.laser_expected_on]
                self.assertEqual(len(spans), 8)
                for span in spans:
                    self.assertTrue(shape.covers(LineString(span.path_xy_mm)))
                    self.assertEqual(span.path_xy_mm[0][1], span.path_xy_mm[1][1])
                self.assertEqual(sum(s.kind == "rapid" and s.length_mm == 6. for s in plan.steps), 2)
            initial = plans[-1]
            self.assertEqual(initial.steps[1].path_xy_mm, ((10., 10.5), (20., 10.5)))
            self.assertEqual(initial.steps[3].path_xy_mm, ((20., 11.5), (10., 11.5)))

    def test_fine_spacing_and_small_detached_accent(self):
        shape = box(5, 5, 10, 8).union(box(7, 8.02, 8, 8.04))
        self.fits["0"].geometry_mm = shape
        self.jobs[0].design.metadata["format"] = "text-outline"
        results = [LaserSimulator(100, 100, line_interval_mm=interval).simulate(
            self.jobs[:1], self.fits, self.safe) for interval in (.2, .1)]
        self.assertGreater(results[1].engraving_mm, results[0].engraving_mm)
        for result in results:
            self.assertTrue(any(s.laser_expected_on and s.path_xy_mm[0][1] > 8 for s in result.steps))
        for invalid in (0., -1., float("nan")):
            with self.assertRaises(ValueError):
                LaserSimulator(100, 100, line_interval_mm=invalid)

    def test_rotated_logo_hole_and_island_are_not_bridged(self):
        from shapely.affinity import rotate
        from simulation.area_fill import scan_paths
        outer = box(5, 5, 22, 20)
        ring = outer.difference(box(8, 7, 20, 17))
        artwork = rotate(ring.union(box(10, 10, 12, 13)), 31)
        strokes = [LineString(path) for path in scan_paths(artwork, .1)]
        tolerance = artwork.buffer(1e-9)
        self.assertTrue(all(tolerance.covers(stroke) for stroke in strokes))
        pitch = strokes[1].coords[0][1] - strokes[0].coords[0][1]
        self.assertAlmostEqual(pitch * sum(s.length for s in strokes), artwork.area, delta=.1)
