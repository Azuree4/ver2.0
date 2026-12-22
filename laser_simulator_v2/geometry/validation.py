from __future__ import annotations

from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from geometry.models import ValidationResult


def validate_design_bounds(
    geometry: BaseGeometry,
    bed_width_mm: float,
    bed_height_mm: float,
) -> ValidationResult:
    """Check design bounds against a bottom-left-origin machine bed."""
    if geometry.is_empty:
        return ValidationResult(False, errors=("Design geometry is empty.",))
    if bed_width_mm <= 0 or bed_height_mm <= 0:
        return ValidationResult(False, errors=("Machine bed dimensions must be positive.",))

    min_x, min_y, max_x, max_y = geometry.bounds
    machine_bed = box(0.0, 0.0, float(bed_width_mm), float(bed_height_mm))
    inside = machine_bed.covers(geometry)
    return ValidationResult(
        valid=inside,
        errors=() if inside else ("Design extends outside the machine bed.",),
        details={
            "min_x_mm": float(min_x),
            "min_y_mm": float(min_y),
            "max_x_mm": float(max_x),
            "max_y_mm": float(max_y),
        },
    )
