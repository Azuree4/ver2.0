"""Independent Phase 3B geometry and pixel-coordinate regression tests."""
import unittest
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from vision.boundary.phase3b import aligned_prior, ray_plane_intersection, float_circle_fit, refine_prior
from vision.boundary.refine import resample_closed


class Phase3BTests(unittest.TestCase):
    def test_prior_is_evaluated_at_resampled_coordinates(self):
        t = np.linspace(0, 2*np.pi, 97, endpoint=False)
        p = np.c_[80+25*np.cos(t), 70+18*np.sin(t)]
        # Deliberately nonuniform point density.
        p = p[np.r_[np.zeros(25, dtype=int), np.arange(len(p))]]
        fn = lambda q: np.c_[q[:, 0]*.01, q[:, 1]*-.02]
        for step in (.7, 1.5, 2.3):
            P, T, N, prior = aligned_prior(p, fn, step)
            self.assertEqual(len(P), len(T)); self.assertEqual(len(P), len(N)); self.assertEqual(len(P), len(prior))
            np.testing.assert_allclose(prior, fn(P), atol=0, rtol=0)

    def test_prior_correspondence_survives_reversal_start_and_polygon_shapes(self):
        shapes = [np.array([[20,20],[80,20],[80,55],[20,55]],float),
                  np.array([[50,15],[85,50],[50,85],[15,50]],float)]
        fn = lambda q: np.c_[np.sin(q[:,0]/17), np.cos(q[:,1]/19)]
        for shape in shapes:
            for points in (shape, np.roll(shape, 2, axis=0), shape[::-1]):
                for step in (.8, 1.7):
                    P,T,N,prior=aligned_prior(points,fn,step)
                    self.assertEqual(len(P),len(T));self.assertEqual(len(P),len(N));self.assertEqual(len(P),len(prior))
                    np.testing.assert_allclose(prior,fn(P),atol=0,rtol=0)

    def test_start_and_direction_changes_preserve_geometry(self):
        t = np.linspace(0, 2*np.pi, 140, endpoint=False)
        p = np.c_[40+19*np.cos(t), 50+19*np.sin(t)]
        fit = float_circle_fit(p)
        for q in (np.roll(p, 31, axis=0), p[::-1]):
            c, d, rmse = float_circle_fit(q)
            self.assertAlmostEqual(d, fit[1], places=8)
            self.assertAlmostEqual(rmse, fit[2], places=8)
        self.assertAlmostEqual(fit[1], 38, places=8)

    def test_pixel_cell_edges_are_half_pixel_from_centers(self):
        # Pixel centers are integer coordinates; cells extend half a pixel either side.
        x = np.arange(32)
        occupancy = x < 12.5
        self.assertEqual(np.flatnonzero(occupancy)[-1], 12)
        self.assertAlmostEqual((12+13)/2, 12.5)
        # Supersampled area coverage estimates the analytic boundary across subpixel phase.
        phases = np.arange(10)/10
        ss = 100
        estimates = []
        for phase in phases:
            edge = 12 + phase
            xx = np.arange(8, 18)[:, None] - .5 + (np.arange(ss)[None, :] + .5)/ss
            coverage = np.mean(xx < edge, axis=1)
            partial = np.flatnonzero((coverage > 0) & (coverage < 1))
            if len(partial):
                i = int(partial[0]); estimates.append(8+i-.5+coverage[i])
            else:
                i = int(np.flatnonzero(coverage == 1)[-1]); estimates.append(8+i+.5)
        np.testing.assert_allclose(estimates, 12+phases, atol=.02)

    def test_ray_plane_intersection(self):
        hit = ray_plane_intersection([0, 0, 100], [1, 2, -10], 2)
        np.testing.assert_allclose(hit, [9.8, 19.6, 2.0])
        with self.assertRaises(ValueError):
            ray_plane_intersection([0, 0, 1], [1, 0, 0], 2)

    def test_m4r_m5r_keep_shared_float_samples_and_fixed_mask(self):
        yy,xx=np.mgrid[:128,:128]; radius=np.sqrt((xx-63.2)**2+(yy-61.7)**2)
        mask=np.where(radius<30,255,0).astype(np.uint8)
        image=cv2.GaussianBlur(np.where(radius<30,210.,80.).astype(np.float32),(0,0),.8)
        contour=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0].reshape(-1,2).astype(float)
        cfg={'resample_step_px':1.5,'tangent_window_px':5.,'search_px':5.,'sample_step_px':.25,
             'minimum_gradient':1.,'ambiguity_ratio':.82,'ambiguity_separation_px':.75,
             'erf_fit_half_width_px':2.,'erf_min_r2':.55,'max_edge_candidates':4,
             'm4_prior_scale_px':1.25,'min_frame_confidence':.25,'m5_min_confidence':.3,'m5_mad_scale':4.5}
        prior=lambda p:np.zeros_like(p)
        a=refine_prior(contour,image,mask,cfg,prior,'M4R');b=refine_prior(contour,image,mask,cfg,prior,'M5R')
        self.assertEqual(len(a['initial_points']),len(a['prior']))
        np.testing.assert_allclose(a['initial_points'],b['initial_points'])
        np.testing.assert_allclose(a['prior'],b['prior'])
        np.testing.assert_array_equal(a['refined_points'][~a['valid']],a['initial_points'][~a['valid']])
        np.testing.assert_array_equal(b['refined_points'][~b['valid']],b['initial_points'][~b['valid']])


if __name__ == '__main__':
    unittest.main(verbosity=2)
