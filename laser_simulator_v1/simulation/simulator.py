from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Mapping
from shapely.geometry import LineString, MultiLineString, Polygon, MultiPolygon, GeometryCollection
from shapely.geometry.base import BaseGeometry
from geometry.collision_checker import CollisionChecker
from geometry.validation import validate_design_bounds
from jobs.fit_engine import FitResult
from jobs.models import EngravingJob

@dataclass(frozen=True, slots=True)
class SimulationStep:
    sequence: int
    job_id: str
    workpiece_id: str
    kind: str  # rapid | engrave
    path_xy_mm: tuple[tuple[float, float], ...]
    laser_expected_on: bool

@dataclass(slots=True)
class SimulationResult:
    valid: bool
    steps: list[SimulationStep]
    workpiece_order: list[str]
    errors: dict[str, tuple[str, ...]]

class LaserSimulator:
    """Builds a display-only path plan. It has no machine or laser interface."""
    def __init__(self, bed_width_mm: float, bed_height_mm: float):
        self.bed_width_mm, self.bed_height_mm = bed_width_mm, bed_height_mm
        self.collision_checker = CollisionChecker()

    def simulate(self, jobs: Iterable[EngravingJob], fits: Mapping[str, FitResult], safe_regions: Mapping) -> SimulationResult:
        steps: list[SimulationStep] = []
        errors: dict[str, tuple[str, ...]] = {}
        order: list[str] = []
        sequence = 0
        current: tuple[float, float] | None = None
        for job in jobs:
            fit = fits.get(job.job_id)
            if fit is None or not fit.success or fit.geometry_mm is None:
                errors[job.workpiece.instance_id] = tuple(fit.errors if fit else ("Chưa có kết quả Auto-Fit.",))
                continue
            safe = safe_regions.get(job.workpiece.instance_id)
            if safe is None:
                errors[job.workpiece.instance_id] = ("Thiếu safe region.",)
                continue
            checked = self.collision_checker.check(fit.geometry_mm, safe)
            bounds = validate_design_bounds(fit.geometry_mm, self.bed_width_mm, self.bed_height_mm)
            if not checked.valid or not bounds.valid:
                errors[job.workpiece.instance_id] = tuple(checked.errors + bounds.errors)
                continue
            paths = _line_paths(fit.geometry_mm)
            if not paths:
                errors[job.workpiece.instance_id] = ("Design không có đường vector để mô phỏng.",)
                continue
            order.append(job.workpiece.instance_id)
            for coords in paths:
                if current is not None and current != coords[0]:
                    sequence += 1
                    steps.append(SimulationStep(sequence, job.job_id, job.workpiece.instance_id, "rapid", (current, coords[0]), False))
                sequence += 1
                steps.append(SimulationStep(sequence, job.job_id, job.workpiece.instance_id, "engrave", tuple(coords), True))
                current = coords[-1]
        return SimulationResult(not errors and bool(steps), steps, order, errors)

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
