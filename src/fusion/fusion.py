"""Weighted fusion of independent distance estimates.

d = sum(d_i * w_i) / sum(w_i) over methods that are valid and above min_weight.
Disagreement between methods is returned as its own signal for the confidence index.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ..distance.types import DistanceEstimate


@dataclass(frozen=True)
class FusionResult:
    range_m: float | None
    support: float                  # P(at least one method is reliable), in [0, 1]
    n_used: int
    disagreement: float | None      # (max - min) / mean among used; None if < 2 methods
    methods: tuple[str, ...] = ()


def fuse(estimates: Iterable[DistanceEstimate], min_weight: float = 0.05) -> FusionResult:
    used = [e for e in estimates if e.valid and e.weight >= min_weight]
    if not used:
        return FusionResult(None, 0.0, 0, None)

    d = np.array([e.range_m for e in used], dtype=np.float64)
    w = np.array([e.weight for e in used], dtype=np.float64)
    mean = float(np.sum(d * w) / np.sum(w))
    disagreement = None if len(used) < 2 else float((d.max() - d.min()) / mean)
    support = float(1.0 - np.prod(1.0 - np.clip(w, 0.0, 1.0)))
    return FusionResult(mean, support, len(used), disagreement, tuple(e.method for e in used))
