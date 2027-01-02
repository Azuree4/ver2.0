"""Time-based interpolation along the actual engraving polylines."""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from math import dist

from simulation.simulator import SimulationResult


@dataclass(frozen=True, slots=True)
class Frame:
    step_index: int
    segment_index: int
    xy_mm: tuple[float, float]
    laser_on: bool


class Timeline:
    def __init__(self, result: SimulationResult):
        if not result.valid or not result.steps:
            raise ValueError("Không có đường chạy hợp lệ.")
        self.steps = result.steps
        self.ends = list(accumulate(step.duration_s for step in self.steps))
        self.duration = self.ends[-1]
        self.distances = [list(accumulate(map(dist, s.path_xy_mm, s.path_xy_mm[1:])))
                          for s in self.steps]

    def at(self, time_s):
        if time_s >= self.duration:
            return Frame(len(self.steps), 0, self.steps[-1].path_xy_mm[-1], False)
        time_s = max(0., time_s)
        i = bisect_right(self.ends, time_s)
        step = self.steps[i]
        travel = (time_s - (self.ends[i-1] if i else 0.)) * step.speed_mm_s
        lengths = self.distances[i]
        j = bisect_right(lengths, travel)
        if j == len(lengths):
            return Frame(i, j, step.path_xy_mm[-1], step.laser_expected_on)
        prev = lengths[j-1] if j else 0.
        fraction = (travel - prev) / (lengths[j] - prev)
        a, b = step.path_xy_mm[j:j+2]
        xy = tuple(x + (y-x)*fraction for x, y in zip(a, b))
        return Frame(i, j, xy, step.laser_expected_on)
