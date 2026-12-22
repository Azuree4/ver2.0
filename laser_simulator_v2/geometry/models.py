from __future__ import annotations
from dataclasses import dataclass, field

@dataclass(slots=True)
class ValidationResult:
    valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    details: dict[str, float | str | bool] = field(default_factory=dict)

