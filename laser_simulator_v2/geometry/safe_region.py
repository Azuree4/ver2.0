from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from shapely.geometry import GeometryCollection
from shapely.geometry.base import BaseGeometry

from geometry.contour_builder import WorkpieceGeometry
from geometry.polygon_operations import (
    GeometryProcessingError,
    inward_buffer,
    make_valid_polygonal,
    polygon_from_rings,
    safe_difference,
)

SUPPORTED_WORKPIECES = {"vanh_khuyen", "mo_bia", "hinh_chu_nhat", "tron_dac"}


@dataclass(slots=True)
class SafeRegionResult:
    instance_id: str
    class_name: str
    outer_contour: BaseGeometry
    inner_contours: tuple[BaseGeometry, ...]
    safe_region: BaseGeometry
    forbidden_regions: tuple[BaseGeometry, ...]
    safety_margin_mm: float
    valid: bool
    errors: tuple[str, ...] = ()


class SafeRegionBuilder:
    """Construct per-class safe engraving areas in calibrated machine millimetres."""

    def __init__(
        self,
        safety_margin_mm: Mapping[str, float],
        *,
        forbidden_regions_mm: Mapping[str, Sequence[BaseGeometry]] | None = None,
    ) -> None:
        missing = SUPPORTED_WORKPIECES.difference(safety_margin_mm)
        if missing:
            raise ValueError(f"Thiếu safety_margin_mm cho: {', '.join(sorted(missing))}.")
        self.margins = {name: float(safety_margin_mm[name]) for name in SUPPORTED_WORKPIECES}
        if any(value < 0 for value in self.margins.values()):
            raise ValueError("safety_margin_mm không thể âm.")
        self.forbidden = {
            name: tuple(
                region if isinstance(region, BaseGeometry) else polygon_from_rings(region)
                for region in regions
            )
            for name, regions in (forbidden_regions_mm or {}).items()
        }

    @classmethod
    def from_config(cls, geometry_config: Mapping) -> SafeRegionBuilder:
        return cls(
            geometry_config.get("safety_margin_mm", {}),
            forbidden_regions_mm=geometry_config.get("forbidden_regions_mm", {}),
        )

    def build(
        self,
        workpiece: WorkpieceGeometry,
        *,
        inner_contours_mm: Sequence[BaseGeometry] | None = None,
        forbidden_regions_mm: Sequence[BaseGeometry] | None = None,
    ) -> SafeRegionResult:
        class_name = workpiece.class_name
        if class_name not in SUPPORTED_WORKPIECES:
            raise GeometryProcessingError(f"Không hỗ trợ geometry cho loại phôi {class_name!r}.")
        margin = self.margins[class_name]
        outer = make_valid_polygonal(workpiece.outer_contour_mm)
        inner = tuple(make_valid_polygonal(g) for g in (
            workpiece.inner_contours_mm if inner_contours_mm is None else inner_contours_mm
        ))
        forbidden = tuple(make_valid_polygonal(g) for g in (
            self.forbidden.get(class_name, ()) if forbidden_regions_mm is None else forbidden_regions_mm
        ))
        errors: list[str] = []

        if class_name in {"vanh_khuyen", "mo_bia"} and not inner:
            errors.append(f"{class_name} cần inner contour để loại trừ vùng lỗ.")
        if class_name == "vanh_khuyen" and len(inner) != 1:
            errors.append("vanh_khuyen cần đúng một contour lỗ để tạo vành khuyên.")

        try:
            if errors:
                safe = GeometryCollection()
            else:
                outer_safe = inward_buffer(outer, margin)
                if class_name == "hinh_chu_nhat":
                    cuts = [
                        geometry.buffer(margin, join_style="mitre")
                        for geometry in forbidden
                    ]
                else:
                    cuts = [geometry.buffer(margin, join_style="mitre") for geometry in inner]
                    cuts.extend(geometry.buffer(margin, join_style="mitre") for geometry in forbidden)
                safe = safe_difference(outer_safe, cuts, allow_empty=True)
            if safe.is_empty and not errors:
                errors.append("Safe region rỗng sau inward buffer/Boolean Difference.")
        except (GeometryProcessingError, ValueError) as exc:
            safe = GeometryCollection()
            errors.append(str(exc))

        return SafeRegionResult(
            instance_id=workpiece.instance_id,
            class_name=class_name,
            outer_contour=outer,
            inner_contours=inner,
            safe_region=safe,
            forbidden_regions=forbidden,
            safety_margin_mm=margin,
            valid=not errors and safe.is_valid and not safe.is_empty,
            errors=tuple(errors),
        )

