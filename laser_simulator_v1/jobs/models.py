from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
if TYPE_CHECKING:
    from design.models import EngravingDesign
    from workpiece.models import Workpiece

@dataclass(slots=True)
class EngravingJob:
    job_id: str
    workpiece: Workpiece
    design: EngravingDesign
    speed_mm_s: float
    power_percent: float
    passes: int = 1
    status: str = "draft"
    metadata: dict[str, Any] = field(default_factory=dict)

