"""Locate the four green edges in undistorted pixels, independently of parts."""
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v4"))
from geometry_v4 import (intersection, marker_origin, plane_to_pixels, read_json,
                         register_origin, undistort, warp)
from fit_parts_v4 import fit_line_ransac

BG_H = ROOT / "WIN_20261229_16_19_35_Pro.json"
PART_H = ROOT / "homography_machine.json"
MAX_DRIFT_PX = 4.0


def calibration(path=ROOT / "homography_machine.json"):
    h = read_json(path)
    kd = read_json(path.parent / h["camera_calibration"])
    if h["image_size"] != [kd["image_width"], kd["image_height"]] or h["z_mm"] != 0:
        raise ValueError("Inconsistent camera and table calibration")
    return (np.array(kd["camera_matrix"]), np.array(kd["distortion_coefficients"]),
            np.array(h["homography_undistorted_pixel_to_machine_mm"]),
            np.array(h["pose"]["camera_center_C_xyz_mm"]))


def plate(img, geometry):
    """Search across each expected edge, from wood/clamp towards the green plate."""
    if img.shape[:2] != (1080, 1920):
        raise ValueError("Expected raw 1920x1080")
    # Rough search only. No nominal size constraint on the measured corners.
    guess = plane_to_pixels([[0, 300], [300, 300], [300, 0], [0, 0]], *geometry, 0)
    lines = []
    for a, b in zip(guess, np.roll(guess, -1, axis=0)):
        tangent = (b-a) / np.linalg.norm(b-a)
        normal = np.array([-tangent[1], tangent[0]])
        xy = a + np.arange(60, int(np.linalg.norm(b-a))-60, 2)[:, None] * tangent
        coords = xy[:, None] + np.arange(-20, 21)[:, None] * normal
        samples = cv.remap(img, coords.astype('f'), None, cv.INTER_LINEAR).astype(float)
        green = samples[..., 1] - samples[..., 2]
        # Interpolate the half-contrast crossing, including dim sections.
        level = .5 * np.median(green[:, -7:], axis=1)
        k = (green >= level[:, None]).argmax(1)
        i = np.flatnonzero((level > 20) & (k > 0))
        if len(i) < .55*len(xy):
            raise ValueError("Green plate not found")
        k = k[i]
        low = green[i, k-1]
        frac = (level[i] - low) / (green[i, k] - low)
        points = undistort(xy[i] + (k-21+frac)[:, None]*normal, *geometry[:2])
        n, c, _ = fit_line_ransac(points, tol=1.2, iters=80)
        ok = np.abs(points @ n - c) < 1.2
        if ok.sum() < .55*len(xy) or np.ptp(points[ok] @ tangent) < 500:
            raise ValueError("Insufficient green edge support")
        lines.append((n, c))
    return np.array([intersection(lines[i-1], lines[i]) for i in range(4)])


def dimensions(corners):
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    return (edges[:2] + edges[2:]) / 2


def read_image(path):
    img = cv.imread(str(path))
    if img is None:
        raise ValueError(f"Unreadable image {path}")
    return img


def raw_corners(u, geometry):
    return plane_to_pixels(warp(u, geometry[2]), *geometry, 0)


def transform(src, dst):
    return cv.getPerspectiveTransform(src.astype('f'), dst.astype('f'))


@dataclass
class Background:
    size: np.ndarray
    corners: np.ndarray
    image: np.ndarray
    measurements: list

    @classmethod
    def build(cls, paths, geometry):
        if not paths:
            raise ValueError("Need at least one empty bg*.jpg")
        measurements = []
        for path in paths:
            img = read_image(path)
            u = plate(img, geometry)
            raw = raw_corners(u, geometry)
            size = dimensions(warp(u, geometry[2]))
            if not measurements:
                reference = raw
                total = np.zeros_like(img, dtype=np.float32)
            total += cv.warpPerspective(img, transform(raw, reference), img.shape[1::-1])
            measurements.append(dict(anh=path.name, xy_mm=size.tolist(), goc_px=raw.tolist()))
        sizes = np.array([m["xy_mm"] for m in measurements])
        if np.ptp(sizes, axis=0).max() > 1:
            raise ValueError("Inconsistent background sizes. Check camera mounting")
        return cls(sizes.mean(0), reference, np.rint(total/len(paths)).astype('uint8'), measurements)


def estimate_pose(u, target, geometry):
    """Approximate an unmatched setup from a rectangular plate of the measured size."""
    K, D = geometry[:2]
    xyz = np.column_stack((target, np.zeros(4)))
    ok, rvec, t = cv.solvePnP(xyz, u, K, None)
    if not ok:
        raise ValueError("Cannot estimate camera pose")
    center = -cv.Rodrigues(rvec)[0].T @ t.ravel()
    if abs(center[2] / geometry[3][2] - 1) > .05:
        raise ValueError("Camera height outside fixture range")
    return K, D, transform(u, target), center


def register(img, geometry, size):
    u = plate(img, geometry)
    raw = raw_corners(u, geometry)
    observed = dimensions(warp(u, geometry[2]))
    w, h = size
    target = np.array([[0, h], [w, h], [w, 0], [0, 0]])
    predicted = warp(target, np.linalg.inv(geometry[2]))
    drift = np.linalg.norm(u - predicted, axis=1).max()
    if drift > MAX_DRIFT_PX:
        geometry = estimate_pose(u, target, geometry)
    marker = marker_origin(img, raw[3])
    geometry = register_origin(geometry, marker)
    return geometry, raw, dict(lech_max_px=drift, x_ban_mm=observed[0], y_ban_mm=observed[1],
                               goc_O="tam_giac" if marker is not None else "H",
                               uoc_luong=bool(drift > MAX_DRIFT_PX))
