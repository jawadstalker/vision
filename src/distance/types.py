from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DistanceEstimate:
    """Output of one distance method.

    range_m : straight-line distance camera -> target (meters), None if invalid.
    weight  : validity score in [0, 1] used later by the fusion step.
    """
    method: str
    range_m: float | None
    weight: float
    info: dict = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.range_m is not None and self.weight > 0.0
