"""Per-track temporal stabilization of the distance.

Three interchangeable filters (same interface) so they can be compared on the
Validation set as the proposal requires: Median, EMA, Kalman (constant velocity).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class FilterOutput:
    value: float
    accepted: bool          # False -> measurement rejected as outlier
    std: float              # uncertainty of `value` in meters
    rate_mps: float | None = None


class MedianFilter:
    def __init__(self, window: int = 5):
        self.buf: deque[float] = deque(maxlen=window)

    def update(self, t: float, z: float, w: float = 1.0) -> FilterOutput:
        self.buf.append(z)
        arr = np.asarray(self.buf)
        med = float(np.median(arr))
        return FilterOutput(med, True, float(1.4826 * np.median(np.abs(arr - med))))


class EmaFilter:
    def __init__(self, alpha: float = 0.3):
        self.alpha, self.x, self.var = alpha, None, 0.0

    def update(self, t: float, z: float, w: float = 1.0) -> FilterOutput:
        if self.x is None:
            self.x = z
            return FilterOutput(z, True, 0.0)
        a = self.alpha * float(np.clip(w, 0.0, 1.0))
        diff = z - self.x
        self.x += a * diff
        self.var = (1 - a) * (self.var + a * diff * diff)
        return FilterOutput(self.x, True, float(np.sqrt(self.var)))


class KalmanDistanceFilter:
    """Constant-velocity Kalman filter on [distance, rate].

    * Measurement noise grows as the measurement weight drops: R = (sigma_rel*z)^2 / w.
    * Innovation gating rejects outliers; after `max_rejects` consecutive rejections
      the filter re-initializes (the target really did jump / track was swapped).
    * Lock-in protection: if the last `consistent_rejects` REJECTED measurements agree with each other
      (spread below `consistency_tol` of their mean) while disagreeing with the state, the state itself
      was probably wrong (e.g. a bad first measurement), so the filter restarts on them immediately.
    """

    def __init__(self, accel_sigma: float = 3.0, sigma_rel: float = 0.05, gate: float = 3.5,
                 max_rejects: int = 5, w_min: float = 0.05, v0_sigma: float = 10.0,
                 consistent_rejects: int = 2, consistency_tol: float = 0.25):
        self.q = accel_sigma ** 2
        self.sigma_rel, self.gate = sigma_rel, gate
        self.max_rejects, self.w_min, self.v0_sigma = max_rejects, w_min, v0_sigma
        self.consistent_rejects, self.consistency_tol = consistent_rejects, consistency_tol
        self.reject_buf: list[float] = []
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.t_last: float | None = None
        self.rejects = 0

    def _r(self, z: float, w: float) -> float:
        return (self.sigma_rel * z) ** 2 / max(w, self.w_min)

    def _init(self, t: float, z: float, w: float) -> FilterOutput:
        self.x = np.array([z, 0.0])
        self.P = np.diag([self._r(z, w), self.v0_sigma ** 2])
        self.t_last, self.rejects = t, 0
        self.reject_buf = []
        return FilterOutput(z, True, float(np.sqrt(self.P[0, 0])), 0.0)

    def update(self, t: float, z: float, w: float = 1.0) -> FilterOutput:
        if self.x is None:
            return self._init(t, z, w)

        dt = max(t - self.t_last, 0.0)
        self.t_last = t
        if dt > 0:
            F = np.array([[1.0, dt], [0.0, 1.0]])
            Q = self.q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q

        R = self._r(z, w)
        y = z - self.x[0]
        S = self.P[0, 0] + R
        if y * y / S > self.gate ** 2:
            self.rejects += 1
            self.reject_buf = (self.reject_buf + [z])[-self.consistent_rejects:]
            if self.consistent_rejects > 1 and len(self.reject_buf) == self.consistent_rejects:
                buf = np.asarray(self.reject_buf)
                if (buf.max() - buf.min()) / buf.mean() < self.consistency_tol:
                    return self._init(t, float(buf.mean()), w)       # the state was the outlier
            if self.rejects >= self.max_rejects:
                return self._init(t, z, w)
            return FilterOutput(float(self.x[0]), False, float(np.sqrt(self.P[0, 0])),
                                float(self.x[1]))

        K = self.P[:, 0] / S
        self.x = self.x + K * y
        self.P = self.P - np.outer(K, self.P[0, :])
        self.rejects = 0
        self.reject_buf = []
        return FilterOutput(float(self.x[0]), True, float(np.sqrt(self.P[0, 0])),
                            float(self.x[1]))


class TrackFilterBank:
    """One filter per Track ID; stale tracks are pruned automatically."""

    def __init__(self, factory: Callable[[], object], max_age_s: float = 2.0):
        self.factory, self.max_age_s = factory, max_age_s
        self.filters: dict[int, object] = {}
        self.last_seen: dict[int, float] = {}
        self.frames: dict[int, int] = {}

    def update(self, track_id: int, t: float, z: float, w: float = 1.0) -> FilterOutput:
        self.prune(t)
        if track_id not in self.filters:
            self.filters[track_id] = self.factory()
            self.frames[track_id] = 0
        self.last_seen[track_id] = t
        self.frames[track_id] += 1
        return self.filters[track_id].update(t, z, w)

    def age_frames(self, track_id: int) -> int:
        return self.frames.get(track_id, 0)

    def prune(self, t: float) -> None:
        for tid in [k for k, ts in self.last_seen.items() if t - ts > self.max_age_s]:
            for d in (self.filters, self.last_seen, self.frames):
                d.pop(tid, None)
