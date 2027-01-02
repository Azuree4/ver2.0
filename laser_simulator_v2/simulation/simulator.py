from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable, Mapping
from math import dist, isfinite
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from design.design_model import is_area_design
from simulation.area_fill import scan_paths
from geometry.collision_checker import CollisionChecker
from geometry.validation import validate_design_bounds
from jobs.fit_engine import FitResult
from jobs.models import EngravingJob
from simulation.routing import HOME, routes

@dataclass(frozen=True, slots=True)
class SimulationStep:
    sequence: int
    job_id: str
    workpiece_id: str
    kind: str  # rapid | engrave
    path_xy_mm: tuple[tuple[float, float], ...]
    laser_expected_on: bool
    speed_mm_s: float
    length_mm: float

    @property
    def duration_s(self):
        return self.length_mm / self.speed_mm_s

@dataclass(slots=True)
class SimulationResult:
    valid: bool
    steps: list[SimulationStep]
    workpiece_order: list[str]
    errors: dict[str, tuple[str, ...]]
    algorithm: str = ""
    fill_regions: dict[str, BaseGeometry] = field(default_factory=dict)
    line_interval_mm: float = .1

    @property
    def rapid_mm(self):
        return sum(s.length_mm for s in self.steps if not s.laser_expected_on)

    @property
    def engraving_mm(self):
        return sum(s.length_mm for s in self.steps if s.laser_expected_on)

    @property
    def duration_s(self):
        return sum(s.duration_s for s in self.steps)

class LaserSimulator:
    """Builds a display-only path plan. It has no machine or laser interface."""
    def __init__(self, bed_width_mm: float, bed_height_mm: float, rapid_speed_mm_s=100., line_interval_mm=.1):
        self.bed_width_mm, self.bed_height_mm = bed_width_mm, bed_height_mm
        if not isfinite(rapid_speed_mm_s) or rapid_speed_mm_s <= 0:
            raise ValueError("Tốc độ chạy không phải lớn hơn 0.")
        self.rapid_speed_mm_s = rapid_speed_mm_s
        if not isfinite(line_interval_mm) or line_interval_mm <= 0:
            raise ValueError("Bước quét phải lớn hơn 0 mm.")
        self.line_interval_mm = line_interval_mm
        self.collision_checker = CollisionChecker()

    def simulate(self, jobs, fits, safe_regions, **options) -> SimulationResult:
        return self.compare(jobs, fits, safe_regions, **options)[0]

    def compare(self, jobs: Iterable[EngravingJob], fits: Mapping[str, FitResult],
                safe_regions: Mapping, *, required_ids=None, failures=None) -> list[SimulationResult]:
        jobs = list(jobs)
        ids = list(dict.fromkeys(required_ids if required_ids is not None else
                                 (job.workpiece.instance_id for job in jobs)))
        blocks = {key: [] for key in ids}
        fill_regions = {}
        errors = dict(failures or {})
        for job in jobs:
            key = job.workpiece.instance_id
            if key not in blocks:
                continue
            fit = fits.get(job.job_id)
            if fit is None or not fit.success or fit.geometry_mm is None:
                errors[key] = (fit and fit.errors) or ("Chưa có kết quả Auto-Fit hợp lệ.",)
                continue
            safe = safe_regions.get(key)
            if safe is None:
                errors[key] = ("Thiếu vùng khắc.",)
                continue
            if not isfinite(job.speed_mm_s) or job.speed_mm_s <= 0 or job.passes < 1:
                errors[key] = ("Tốc độ hoặc số lượt khắc không hợp lệ.",)
                continue
            checked = self.collision_checker.check(fit.geometry_mm, safe)
            bounds = validate_design_bounds(fit.geometry_mm, self.bed_width_mm, self.bed_height_mm)
            if not checked.valid or not bounds.valid:
                errors[job.workpiece.instance_id] = tuple(checked.errors + bounds.errors)
                continue
            strokes = []
            if is_area_design(job.design):
                fill_regions[job.job_id] = fit.geometry_mm
                paths = scan_paths(fit.geometry_mm, self.line_interval_mm)
            else:
                paths = _line_paths(fit.geometry_mm)
            for path in paths:
                length = sum(map(dist, path, path[1:]))
                if length > 0:
                    strokes.append((job, tuple(path), length))
            if not strokes:
                errors[key] = ("Design không có đường vector để mô phỏng.",)
                continue
            blocks[key].extend(strokes * job.passes)

        for key, strokes in blocks.items():
            if not strokes:
                errors.setdefault(key, ("Chưa gán thiết kế.",))
        if not blocks:
            errors["Simulation"] = ("Không có phôi hợp lệ.",)
        if errors:
            return [SimulationResult(False, [], [], errors)]

        endpoints = [(strokes[0][1][0], strokes[-1][1][-1]) for strokes in blocks.values()]
        return [self._build(label, [(ids[i], d) for i, d in route], blocks, fill_regions)
                for label, route in routes(endpoints).items()]

    def _build(self, label, route, blocks, fill_regions):
        steps = []
        current = HOME
        order = []
        for key, reverse in route:
            order.append(key)
            strokes = blocks[key]
            for job, path, length in (reversed(strokes) if reverse else strokes):
                if reverse:
                    path = path[::-1]
                if current != path[0]:
                    steps.append(SimulationStep(len(steps)+1, job.job_id, key, "rapid",
                                                (current, path[0]), False, self.rapid_speed_mm_s,
                                                dist(current, path[0])))
                steps.append(SimulationStep(len(steps)+1, job.job_id, key, "engrave",
                                            path, True, job.speed_mm_s, length))
                current = path[-1]
        return SimulationResult(True, steps, order, {}, label, fill_regions, self.line_interval_mm)

def _line_paths(geometry: BaseGeometry) -> list[list[tuple[float, float]]]:
    out: list[list[tuple[float, float]]] = []
    def visit(g):
        if isinstance(g, Polygon):
            visit(g.boundary)
        elif isinstance(g, LineString):
            points = [(float(x), float(y)) for x, y in g.coords]
            if len(points) > 1: out.append(points)
        elif hasattr(g, "geoms"):
            for child in g.geoms: visit(child)
    visit(geometry)
    return out
