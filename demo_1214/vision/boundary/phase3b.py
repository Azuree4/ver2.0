"""Phase 3B helpers: float contour handling and index-safe geometric priors."""
from __future__ import annotations

import cv2
import numpy as np

from .refine import contour_frame, normal_profiles, resample_closed, _gradient_candidates, _quadratic_peak, _erf_fit


def aligned_prior(points: np.ndarray, prior_fn, step_px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample once and evaluate a geometric prior at those exact coordinates."""
    P = resample_closed(np.asarray(points, np.float64), step_px)
    if len(P) < 3:
        raise ValueError("closed contour needs at least three points")
    T, N = tangent_normal(P)
    prior = np.asarray(prior_fn(P), np.float64).reshape(-1, 2)
    if not (len(P) == len(T) == len(N) == len(prior)):
        raise ValueError("P, tangent, normal, and prior must have identical correspondence")
    return P, T, N, prior


def tangent_normal(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geometric tangent and normal, independent of mask polarity."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    tangent = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return tangent, normal


def float_circle_fit(points: np.ndarray):
    """Algebraic circle fit; returns center, diameter, radial RMSE."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < 3:
        return None
    A = np.column_stack((2*p[:, 0], 2*p[:, 1], np.ones(len(p))))
    sol, *_ = np.linalg.lstsq(A, np.sum(p*p, axis=1), rcond=None)
    c = sol[:2]
    r = np.linalg.norm(p-c, axis=1)
    radius = float(np.mean(r))
    return c, 2*radius, float(np.sqrt(np.mean((r-radius)**2)))


def refine_prior(points, image, mask, config, prior_fn, method="M4R"):
    """M4R/M5R: prior, normals, and profiles all share the same resampled P."""
    P = resample_closed(np.asarray(points, np.float64), float(config['resample_step_px']))
    P, T, N, frame_conf = contour_frame(P, mask, float(config['tangent_window_px']))
    prior = np.asarray(prior_fn(P), np.float64).reshape(-1, 2)
    if len(P) != len(T) or len(P) != len(N) or len(P) != len(prior):
        raise ValueError("geometric prior correspondence mismatch")
    ts, profiles = normal_profiles(image, P, N, float(config['search_px']), float(config['sample_step_px']))
    disp = np.zeros(len(P)); valid = np.ones(len(P), bool); amb = np.zeros(len(P), bool)
    confidence = np.zeros(len(P)); peak_count = np.zeros(len(P), int); out = P.copy()
    prior_normal = np.einsum('ij,ij->i', prior, N)
    for i, profile in enumerate(profiles):
        peaks, mag = _gradient_candidates(profile, ts, float(config.get('minimum_gradient', 0.)))
        order = peaks[np.argsort(mag[peaks])[::-1]]
        peak_count[i] = len(peaks)
        if len(order) > 1:
            amb[i] = (mag[order[1]] >= float(config['ambiguity_ratio'])*mag[order[0]] and
                      abs(ts[order[1]]-ts[order[0]]) > float(config['ambiguity_separation_px']))
        cand = order[:int(config['max_edge_candidates'])]
        locs = np.array([_quadratic_peak(ts, mag, int(j)) for j in cand])
        if method in ('M4R', 'M5R'):
            scale = float(config['m4_prior_scale_px'])
            strengths = np.array([mag[np.argmin(abs(ts-v))]/(mag[order[0]]+1e-12) for v in locs])
            scores = strengths - np.abs(locs-prior_normal[i])/scale
            loc = float(locs[int(np.argmax(scores))])
            q = float(np.exp(-abs(loc-prior_normal[i])/scale))
        else:
            loc = float(locs[0]); q = float(mag[order[0]]/(np.max(mag)+1e-12))
        if method == 'M5R':
            loc, r2, sigma = _erf_fit(ts, profile, loc, float(config['erf_fit_half_width_px']))
            q *= max(0., r2)
            valid[i] &= r2 >= float(config['erf_min_r2']) and np.isfinite(sigma)
        if amb[i] or frame_conf[i] < float(config['min_frame_confidence']):
            valid[i] = False
        disp[i] = loc
        confidence[i] = q * frame_conf[i]
        if valid[i]: out[i] = P[i] + loc*N[i]
    if method == 'M5R':
        # Local robust consistency in arc order, with coverage retained for explicit fallback.
        accepted = valid.copy()
        win = max(2, int(round(6.0/max(float(config['resample_step_px']), 1e-6))))
        for i in np.flatnonzero(valid):
            ids = (np.arange(i-win, i+win+1) % len(P))
            local = disp[ids][valid[ids]]
            if len(local) < 5:
                accepted[i] = False; continue
            med = np.median(local); mad = np.median(np.abs(local-med)) + 1e-9
            accepted[i] &= abs(disp[i]-med) <= float(config['m5_mad_scale'])*1.4826*mad
        valid = accepted
        out[~valid] = P[~valid]
    return {'initial_points': P, 'refined_points': out, 'tangent': T, 'normal': N,
            'prior': prior, 'prior_normal_px': prior_normal, 'normal_displacement_px': disp,
            'confidence': confidence, 'valid': valid, 'ambiguous': amb,
            'gradient_peak_count': peak_count, 'frame_confidence': frame_conf,
            'profiles_t': ts, 'profiles': profiles}


def ray_plane_intersection(camera_center, ray_direction, z_mm):
    """Intersect C + lambda*d with a horizontal plane Z=z_mm."""
    C = np.asarray(camera_center, float); d = np.asarray(ray_direction, float)
    if abs(d[2]) < 1e-12:
        raise ValueError("ray parallel to requested plane")
    lam = (float(z_mm)-C[2])/d[2]
    if lam <= 0:
        raise ValueError("plane intersection is behind camera")
    return C + lam*d
