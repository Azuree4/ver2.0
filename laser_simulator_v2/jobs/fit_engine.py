from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from math import ceil, hypot, isfinite
from typing import Iterable, Mapping

import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from design.design_model import RasterEngravingDesign, VectorEngravingDesign
from geometry.collision_checker import CollisionChecker, CollisionResult
from geometry.geometry_transform import transform_design_geometry
from geometry.safe_region import SafeRegionResult
from jobs.models import EngravingJob
from workpiece.models import Workpiece


class FittingStrategy(str, Enum):
    CENTER_FIT = "CENTER_FIT"
    MAX_SIZE_FIT = "MAX_SIZE_FIT"
    USER_POSITION_FIT = "USER_POSITION_FIT"


class FitStatus(str, Enum):
    FITTED = "FITTED"
    NO_VALID_PLACEMENT = "NO_VALID_PLACEMENT"


@dataclass(slots=True)
class UserSettings:
    """Per-fit user controls; all positions are machine-mm and angles are CCW degrees."""

    strategy: FittingStrategy | str = FittingStrategy.CENTER_FIT
    relative_angle_deg: float = 0.0
    user_position_xy_mm: tuple[float, float] | None = None
    workpiece_position_xy_mm: tuple[float, float] | None = None
    workpiece_angle_deg: float | None = None
    anchor_mode: str = "CENTER"
    min_scale: float = 0.01
    max_scale: float | None = None
    scale_tolerance: float = 1e-3
    scale_iterations: int = 32
    scale_scan_steps: int = 32
    position_step_mm: float | None = None
    max_position_candidates: int = 1600
    job_clearance_mm: float = 0.0

    def __post_init__(self) -> None:
        try:
            self.strategy = FittingStrategy(self.strategy)
        except ValueError as exc:
            raise ValueError(f"Fit strategy không hợp lệ: {self.strategy!r}") from exc
        numeric = [
            self.relative_angle_deg, self.min_scale, self.scale_tolerance,
            self.job_clearance_mm,
        ]
        if self.max_scale is not None:
            numeric.append(self.max_scale)
        if self.position_step_mm is not None:
            numeric.append(self.position_step_mm)
        if not np.isfinite(numeric).all():
            raise ValueError("Thông số fit phải là số hữu hạn.")
        for position in (self.user_position_xy_mm, self.workpiece_position_xy_mm):
            if position is not None and (
                len(position) != 2 or not np.isfinite(position).all()
            ):
                raise ValueError("Tọa độ đặt phải có đúng hai số hữu hạn.")
        if self.workpiece_angle_deg is not None and not isfinite(self.workpiece_angle_deg):
            raise ValueError("Góc pose phôi phải hữu hạn.")
        if self.anchor_mode not in {"CENTER", "X-", "X+", "Y-", "Y+"}:
            raise ValueError("anchor_mode must be CENTER, X-, X+, Y-, or Y+.")
        if self.min_scale <= 0 or self.scale_tolerance <= 0:
            raise ValueError("min_scale và scale_tolerance phải lớn hơn 0.")
        if self.max_scale is not None and self.max_scale < self.min_scale:
            raise ValueError("max_scale phải lớn hơn hoặc bằng min_scale.")
        if (
            self.scale_iterations < 1
            or self.scale_scan_steps < 1
            or self.max_position_candidates < 1
        ):
            raise ValueError("Số vòng lặp và số candidate phải là số nguyên dương.")
        if self.position_step_mm is not None and self.position_step_mm <= 0:
            raise ValueError("position_step_mm phải lớn hơn 0.")
        if self.job_clearance_mm < 0:
            raise ValueError("job_clearance_mm không thể âm.")


@dataclass(slots=True)
class FitRequest:
    workpiece: Workpiece
    safe_region: SafeRegionResult
    design: VectorEngravingDesign | RasterEngravingDesign
    settings: UserSettings
    job_id: str | None = None


@dataclass(slots=True)
class FitResult:
    status: FitStatus
    workpiece_id: str
    design_id: str
    job_id: str | None = None
    geometry_mm: BaseGeometry | None = None
    position_xy_mm: tuple[float, float] | None = None
    scale: float | None = None
    angle_deg: float | None = None
    strategy: FittingStrategy | None = None
    collision: CollisionResult | None = None
    errors: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.status == FitStatus.FITTED


class AutoFitEngine:
    """Fit vector design geometry into a workpiece safe region without clipping."""

    def __init__(self, collision_checker: CollisionChecker | None = None) -> None:
        self.collision_checker = collision_checker or CollisionChecker()

    def fit(
        self,
        workpiece: Workpiece,
        safe_region: SafeRegionResult,
        design: VectorEngravingDesign | RasterEngravingDesign,
        settings: UserSettings,
        *,
        job_id: str | None = None,
    ) -> FitResult:
        strategy = settings.strategy
        failure = lambda *errors: FitResult(
            FitStatus.NO_VALID_PLACEMENT,
            workpiece_id=workpiece.instance_id,
            design_id=design.design_id,
            job_id=job_id,
            strategy=strategy,
            errors=tuple(errors),
        )
        if isinstance(design, RasterEngravingDesign):
            return failure("Raster engraving chưa được hỗ trợ bởi vector Auto-Fit.")
        if not isinstance(design, VectorEngravingDesign):
            return failure("Design không thuộc VectorEngravingDesign.")
        if str(workpiece.status).upper() != "OK":
            return failure(f"Workpiece chưa ở trạng thái OK: {workpiece.status}.")
        if design.units != "mm":
            return failure("Vector design phải được chuẩn hóa sang mm trước khi fit.")
        if design.geometry is None or design.geometry.is_empty:
            return failure("Design geometry rỗng.")
        if not design.geometry.is_valid:
            return failure("Design geometry không hợp lệ.")
        if not safe_region.valid or safe_region.safe_region.is_empty:
            return failure(
                "SafeRegion không hợp lệ hoặc rỗng.",
                *safe_region.errors,
            )
        if safe_region.instance_id != workpiece.instance_id:
            return failure("SafeRegion không thuộc Workpiece đang fit.")
        if safe_region.class_name != workpiece.class_name:
            return failure("Class của Workpiece không khớp SafeRegion.")

        angle = self._workpiece_angle(workpiece, settings)
        if angle is None:
            return failure(
                "Thiếu góc pose hữu hạn; cung cấp Workpiece.angle_deg hoặc góc machine trong UserSettings."
            )
        center = self._workpiece_position(workpiece, settings)
        if settings.strategy == FittingStrategy.CENTER_FIT and center is None:
            return failure(
                "CENTER_FIT cần tâm Workpiece machine-mm trong origin_xy_mm, metadata hoặc UserSettings."
            )
        if settings.strategy == FittingStrategy.USER_POSITION_FIT:
            if settings.user_position_xy_mm is None:
                return failure("USER_POSITION_FIT cần user_position_xy_mm.")
        if settings.strategy == FittingStrategy.MAX_SIZE_FIT and center is None:
            safe_point = safe_region.safe_region.representative_point()
            center = (float(safe_point.x), float(safe_point.y))
        if center is None:
            # USER_POSITION_FIT does not use a workpiece position for placement.
            center = settings.user_position_xy_mm
        target_angle = angle + settings.relative_angle_deg
        try:
            rotated = transform_design_geometry(
                design.geometry, rotation_deg=target_angle
            )
            strategy_result = self._fit_with_strategy(
                rotated, safe_region, center, target_angle, settings
            )
        except Exception as exc:
            return failure(f"Lỗi xử lý geometry khi fit: {exc}")
        if strategy_result is None:
            return failure(
                f"Không tìm được vị trí hợp lệ theo chiến lược {strategy.value}."
            )
        geometry, position, scale_value, collision = strategy_result
        # Final exact check guards every strategy and every numerical search boundary.
        final_collision = self.collision_checker.check(geometry, safe_region)
        if not final_collision.valid:
            return failure(
                "Candidate cuối không nằm hoàn toàn trong SafeRegion.",
                *final_collision.errors,
            )
        return FitResult(
            status=FitStatus.FITTED,
            workpiece_id=workpiece.instance_id,
            design_id=design.design_id,
            job_id=job_id,
            geometry_mm=geometry,
            position_xy_mm=(float(position[0]), float(position[1])),
            scale=float(scale_value),
            angle_deg=float(target_angle),
            strategy=strategy,
            collision=final_collision,
            metadata={
                "safe_region_id": safe_region.instance_id,
                "design_bbox_mm": tuple(map(float, design.geometry.bounds)),
                "strategy_collision_verified": collision.valid,
            },
        )

    def fit_many(self, requests: Iterable[FitRequest]) -> list[FitResult]:
        """Fit independent Workpiece/Design assignments; designs may be reused."""
        return [
            self.fit(
                request.workpiece,
                request.safe_region,
                request.design,
                request.settings,
                job_id=request.job_id,
            )
            for request in requests
        ]

    def fit_jobs(
        self,
        jobs: Iterable[EngravingJob],
        safe_regions: Mapping[str, SafeRegionResult],
        user_settings: Mapping[str, UserSettings],
    ) -> dict[str, FitResult]:
        """Fit multiple jobs; multiple jobs may reference the same design instance."""
        results: dict[str, FitResult] = {}
        occupied: dict[str, list[BaseGeometry]] = {}
        for job in jobs:
            if job.job_id in results:
                raise ValueError(f"EngravingJob ID không duy nhất: {job.job_id}")
            safe_region = safe_regions.get(job.workpiece.instance_id)
            settings = user_settings.get(job.job_id)
            if safe_region is None or settings is None:
                missing = []
                if safe_region is None:
                    missing.append("SafeRegion")
                if settings is None:
                    missing.append("UserSettings")
                results[job.job_id] = FitResult(
                    status=FitStatus.NO_VALID_PLACEMENT,
                    workpiece_id=job.workpiece.instance_id,
                    design_id=job.design.design_id,
                    job_id=job.job_id,
                    errors=("Thiếu " + " và ".join(missing) + " cho job.",),
                )
                continue
            prior_jobs = occupied.get(job.workpiece.instance_id, [])
            fit_safe_region = safe_region
            if prior_jobs:
                blocked = [
                    geometry.buffer(settings.job_clearance_mm)
                    if settings.job_clearance_mm > 0 else geometry
                    for geometry in prior_jobs
                ]
                blocked_union = unary_union(blocked)
                available = safe_region.safe_region.difference(blocked_union)
                fit_safe_region = replace(
                    safe_region,
                    safe_region=available,
                    forbidden_regions=(*safe_region.forbidden_regions, *blocked),
                    valid=(
                        safe_region.valid
                        and available.is_valid
                        and not available.is_empty
                    ),
                    errors=(
                        safe_region.errors
                        if not available.is_empty
                        else (*safe_region.errors, "Không còn vùng trống sau các job đã đặt.")
                    ),
                )
            results[job.job_id] = self.fit(
                job.workpiece,
                fit_safe_region,
                job.design,
                settings,
                job_id=job.job_id,
            )
            if results[job.job_id].success:
                occupied.setdefault(job.workpiece.instance_id, []).append(
                    results[job.job_id].geometry_mm
                )
        return results

    def _fit_with_strategy(
        self,
        rotated_design: BaseGeometry,
        safe_region: SafeRegionResult,
        workpiece_center: tuple[float, float],
        angle_deg: float,
        settings: UserSettings,
    ) -> tuple[BaseGeometry, tuple[float, float], float, CollisionResult] | None:
        if settings.strategy == FittingStrategy.CENTER_FIT:
            positions = [workpiece_center]
            return self._maximum_scale_at_positions(
                rotated_design, safe_region, positions, settings
            )
        if settings.strategy == FittingStrategy.USER_POSITION_FIT:
            if settings.user_position_xy_mm is None:
                return None
            return self._maximum_scale_at_positions(
                rotated_design, safe_region, [settings.user_position_xy_mm], settings
            )
        positions = self._candidate_positions(
            safe_region.safe_region,
            workpiece_center,
            settings,
        )
        return self._maximum_scale_at_positions(
            rotated_design, safe_region, positions, settings
        )

    def _maximum_scale_at_positions(
        self,
        rotated_design: BaseGeometry,
        safe_region: SafeRegionResult,
        positions: list[tuple[float, float]],
        settings: UserSettings,
    ) -> tuple[BaseGeometry, tuple[float, float], float, CollisionResult] | None:
        if not positions:
            return None
        min_x, min_y, max_x, max_y = rotated_design.bounds
        design_width, design_height = max_x - min_x, max_y - min_y
        if design_width <= 1e-12 and design_height <= 1e-12:
            return None
        safe_min_x, safe_min_y, safe_max_x, safe_max_y = safe_region.safe_region.bounds
        ratios = []
        if design_width > 1e-12:
            ratios.append((safe_max_x - safe_min_x) / design_width)
        if design_height > 1e-12:
            ratios.append((safe_max_y - safe_min_y) / design_height)
        if not ratios:
            return None
        theoretical_max = min(ratios)
        upper = theoretical_max if settings.max_scale is None else min(
            theoretical_max, settings.max_scale
        )
        if upper < settings.min_scale:
            return None

        def find_candidate(scale_value):
            for position in positions:
                candidate = transform_design_geometry(
                    rotated_design,
                    scale_factor=scale_value,
                    position_xy_mm=position,
                )
                collision = self.collision_checker.check(candidate, safe_region)
                if collision.valid:
                    return candidate, position, collision
            return None

        high = upper
        top_candidate = find_candidate(high)
        if top_candidate is not None:
            geometry, position, collision = top_candidate
            return geometry, position, high, collision

        # Feasibility is not always monotone in scale for concave safe regions or
        # designs with holes. Scan from large to small before binary-refining the
        # highest sampled feasible interval; do not assume min_scale must fit.
        previous_invalid = high
        for scale_value in np.linspace(
            upper, settings.min_scale, settings.scale_scan_steps + 1
        )[1:]:
            low = float(scale_value)
            candidate = find_candidate(low)
            if candidate is None:
                previous_invalid = low
                continue
            best_geometry, best_position, best_collision = candidate
            high = previous_invalid
            for _ in range(settings.scale_iterations):
                if high - low <= settings.scale_tolerance:
                    break
                midpoint = (low + high) / 2.0
                refined = find_candidate(midpoint)
                if refined is None:
                    high = midpoint
                else:
                    low = midpoint
                    best_geometry, best_position, best_collision = refined
            return best_geometry, best_position, low, best_collision
        return None

    @staticmethod
    def _candidate_positions(
        safe_geometry: BaseGeometry,
        preferred: tuple[float, float],
        settings: UserSettings,
    ) -> list[tuple[float, float]]:
        min_x, min_y, max_x, max_y = safe_geometry.bounds
        width, height = max_x - min_x, max_y - min_y
        step = settings.position_step_mm or max(width, height) / 40.0
        if step <= 0:
            step = 1.0
        columns = max(2, min(41, int(ceil(width / step)) + 1))
        rows = max(2, min(41, int(ceil(height / step)) + 1))
        x_values = np.linspace(min_x, max_x, columns)
        y_values = np.linspace(min_y, max_y, rows)
        points: set[tuple[float, float]] = set()
        preferred_point = Point(preferred)
        if safe_geometry.covers(preferred_point):
            points.add((float(preferred[0]), float(preferred[1])))
        for x in x_values:
            for y in y_values:
                if safe_geometry.covers(Point(float(x), float(y))):
                    points.add((float(x), float(y)))

        polygons = []
        if isinstance(safe_geometry, Polygon):
            polygons = [safe_geometry]
        elif isinstance(safe_geometry, MultiPolygon):
            polygons = list(safe_geometry.geoms)
        elif isinstance(safe_geometry, GeometryCollection):
            polygons = [part for part in safe_geometry.geoms if isinstance(part, Polygon)]
        for polygon in polygons:
            for representative in (polygon.representative_point(), polygon.centroid):
                if safe_geometry.covers(representative):
                    points.add((float(representative.x), float(representative.y)))
        return sorted(
            points,
            key=lambda point: (
                hypot(point[0] - preferred[0], point[1] - preferred[1]),
                point[1], point[0],
            ),
        )[:settings.max_position_candidates]

    @staticmethod
    def _workpiece_position(
        workpiece: Workpiece, settings: UserSettings
    ) -> tuple[float, float] | None:
        value = settings.workpiece_position_xy_mm
        if value is None:
            machine_pose = workpiece.metadata.get("machine_pose", {})
            if not isinstance(machine_pose, Mapping):
                machine_pose = {}
            value = machine_pose.get(
                "center_xy_mm",
                workpiece.metadata.get("center_xy_mm", workpiece.origin_xy_mm),
            )
        if value is None or len(value) != 2 or not np.isfinite(value).all():
            return None
        return float(value[0]), float(value[1])

    @staticmethod
    def _workpiece_angle(
        workpiece: Workpiece, settings: UserSettings
    ) -> float | None:
        value = settings.workpiece_angle_deg
        if value is None:
            machine_pose = workpiece.metadata.get("machine_pose", {})
            if not isinstance(machine_pose, Mapping):
                machine_pose = {}
            value = machine_pose.get(
                "angle_deg",
                workpiece.metadata.get("angle_deg_machine", workpiece.angle_deg),
            )
        if value is None or not isfinite(float(value)):
            return None
        return float(value)

