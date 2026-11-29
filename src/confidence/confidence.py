"""Confidence index for each distance estimate.

Weighted geometric mean of independent factors in [0, 1]: any single very bad
factor drags the score down (unlike an arithmetic mean). Weights/thresholds live in
config.yaml, are tuned on the VALIDATION set, then frozen before touching Test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULT_PARAMS: dict = {
    "weights": {"det": 1.0, "size": 1.5, "visibility": 1.0, "support": 1.0,
                "agreement": 1.0, "sharpness": 0.5, "temporal": 1.0},
    "size_half_px": 20.0,
    "agreement_ref": 0.15,
    "temporal_ref": 0.05,
    "min_track_frames": 5,
    "sharpness_ref": 100.0,
    "level_high": 0.6,
    "level_medium": 0.35,
}

FACTOR_KEYS = ("det", "size", "visibility", "support", "agreement", "sharpness", "temporal")

NEUTRAL_SHARPNESS = 0.7   # used when the frame is unavailable (missing info must not inflate)
SINGLE_METHOD_AGREEMENT = 0.5


@dataclass(frozen=True)
class ConfidenceInputs:
    det_conf: float
    h_px: float
    truncated: bool
    support: float
    disagreement: float | None
    sharpness: float | None
    temporal_rel_std: float | None
    track_frames: int


@dataclass(frozen=True)
class ConfidenceResult:
    score: float
    level: str
    factors: dict = field(default_factory=dict)


def _half(x: float, ref: float) -> float:
    """Smooth decay: 1 at x=0, 0.5 at x=ref, -> 0 as x grows."""
    return 1.0 / (1.0 + (x / ref) ** 2)


def bbox_sharpness(frame: np.ndarray, bbox_xyxy, ref: float = 100.0) -> float | None:
    """Laplacian-variance sharpness of the bbox crop, mapped to [0, 1].

    The crop is resized to a fixed size first so the value does not depend on bbox size.
    `ref` must be tuned on real footage (Validation).
    """
    x1, y1, x2, y2 = (int(round(v)) for v in bbox_xyxy)
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return var / (var + ref)


def geometric_score(factors, weights) -> np.ndarray:
    """Same combination as score(), vectorized: factors (n, 7) or (7,) in FACTOR_KEYS order."""
    f = np.clip(np.asarray(factors, dtype=float), 1e-3, 1.0)
    w = np.asarray(weights, dtype=float)
    return np.exp((np.log(f) @ w) / w.sum())


def score(inp: ConfidenceInputs, params: dict | None = None) -> ConfidenceResult:
    p = {**DEFAULT_PARAMS, **(params or {})}

    temporal = NEUTRAL_SHARPNESS if inp.temporal_rel_std is None else \
        _half(inp.temporal_rel_std, p["temporal_ref"])
    temporal *= min(1.0, inp.track_frames / max(p["min_track_frames"], 1))

    factors = {
        "det": float(np.clip(inp.det_conf, 0.0, 1.0)),
        "size": inp.h_px / (inp.h_px + p["size_half_px"]) if inp.h_px > 0 else 0.0,
        "visibility": 0.4 if inp.truncated else 1.0,
        "support": float(np.clip(inp.support, 0.0, 1.0)),
        "agreement": SINGLE_METHOD_AGREEMENT if inp.disagreement is None
        else _half(inp.disagreement, p["agreement_ref"]),
        "sharpness": NEUTRAL_SHARPNESS if inp.sharpness is None else float(inp.sharpness),
        "temporal": float(temporal),
    }
    w = p["weights"]
    total = sum(w[k] for k in factors)
    log_sum = sum(w[k] * np.log(max(f, 1e-3)) for k, f in factors.items())
    s = float(np.exp(log_sum / total))

    level = "high" if s >= p["level_high"] else "medium" if s >= p["level_medium"] else "low"
    return ConfidenceResult(s, level, factors)
