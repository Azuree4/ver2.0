"""Project a millimetre path onto the calibrated, distorted camera image."""
from dataclasses import dataclass

import numpy as np


@dataclass
class CameraPath:
    pixels: np.ndarray
    distances: np.ndarray
    start_height: float
    end_height: float


class CameraProjection:
    def __init__(self, mapper, heights):
        self.mapper = mapper
        self.heights = heights

    def point(self, xy, height):
        return self.mapper.machine_to_pixel([xy], thickness_mm=height)[0]

    def path(self, step, previous_height):
        """Sample long segments so lens distortion also affects their interiors."""
        end = self.heights[step.workpiece_id]
        start = end if step.laser_expected_on else previous_height
        xy = np.asarray(step.path_xy_mm, dtype=float)
        lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        distances = np.r_[0., np.cumsum(lengths)]
        if lengths.max() > 3.:
            # Keep original corners, including sharp turns in text and logos.
            extra = np.arange(3., step.length_mm, 3.)
            samples = np.union1d(distances, extra)
            xy = np.column_stack([np.interp(samples, distances, axis) for axis in xy.T])
            distances = samples
        if start == end:
            pixels = self.mapper.machine_to_pixel(xy, thickness_mm=end)
        else:
            # A rapid move joins two surfaces. Interpolation is display-only.
            heights = start + (end - start) * distances / distances[-1]
            pixels = np.array([self.point(p, z) for p, z in zip(xy, heights)])
        return CameraPath(pixels, distances, start, end)

    def cursor(self, path, xy_mm, travel):
        """Project the true XY position, preserving physical timing on the image."""
        fraction = np.clip(travel / path.distances[-1], 0., 1.)
        height = path.start_height + fraction * (path.end_height - path.start_height)
        count = int(np.searchsorted(path.distances, travel, side="right"))
        return self.point(xy_mm, height), count
