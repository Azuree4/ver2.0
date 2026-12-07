from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass(slots=True)
class EngravingDesign:
    design_id: str
    name: str
    geometry: Any = None
    source_path: str | None = None
    units: str = "mm"
    metadata: dict[str, Any] = field(default_factory=dict)

