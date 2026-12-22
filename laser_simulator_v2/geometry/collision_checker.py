from __future__ import annotations

from dataclasses import dataclass

from shapely import make_valid
from shapely.geometry.base import BaseGeometry

from geometry.safe_region import SafeRegionResult


@dataclass(slots=True)
class CollisionResult:
    valid: bool
    fully_inside_safe_region: bool
    intersects_forbidden_region: bool
    outside_geometry: BaseGeometry | None
    collision_regions: tuple[BaseGeometry, ...]
    errors: tuple[str, ...] = ()


class CollisionChecker:
    """Check exact Shapely coverage/intersection for polygon and line engraving paths."""

    def check(self, design: BaseGeometry, safe_region: SafeRegionResult) -> CollisionResult:
        if design is None:
            return CollisionResult(
                False, False, False, None, (), ("Design geometry không tồn tại.",)
            )
        if not safe_region.valid:
            return CollisionResult(
                False, False, False, design, (),
                ("Safe region không hợp lệ: " + "; ".join(safe_region.errors),),
            )
        if design.is_empty:
            return CollisionResult(False, False, False, design, (), ("Design geometry rỗng.",))
        if not design.is_valid:
            design = make_valid(design)

        outside = design.difference(safe_region.safe_region)
        collisions = tuple(
            design.intersection(forbidden)
            for forbidden in safe_region.forbidden_regions
            if design.intersects(forbidden)
        )
        # Do not apply area tolerances: even a line or a thin sliver outside fails.
        fully_inside = outside.is_empty
        hits_forbidden = any(not geometry.is_empty for geometry in collisions)
        errors = []
        if not fully_inside:
            errors.append("Design vượt ra ngoài safe region.")
        if hits_forbidden:
            errors.append("Design giao với vùng cấm.")
        return CollisionResult(
            valid=fully_inside and not hits_forbidden,
            fully_inside_safe_region=fully_inside,
            intersects_forbidden_region=hits_forbidden,
            outside_geometry=outside,
            collision_regions=collisions,
            errors=tuple(errors),
        )

