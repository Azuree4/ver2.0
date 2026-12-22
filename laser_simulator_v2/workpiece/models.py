from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass(slots=True, eq=False)
class Workpiece:
    """One image instance; center/contour use OpenCV top-left image pixels."""
    instance_id: str
    class_name: str
    confidence: float | None = None
    pose_confidence: float | None = None
    bbox_xyxy_px: tuple[float, float, float, float] | None = None
    center_xy_px: tuple[float, float] | None = None
    origin_xy_mm: tuple[float, float] | None = None
    angle_deg: float | None = None
    contour: Any = None
    mask: Any = None
    axis_endpoints_xy_px: tuple[tuple[float, float], tuple[float, float]] | None = None
    status: str = "unprocessed"
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

