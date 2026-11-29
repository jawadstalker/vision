"""Processing speed of the pipeline (the proposal targets 5-15 FPS and < 2 s response).

Latency here = processing time of ONE frame (detection + tracking + distance, no video
decoding, no drawing). Warm-up frames (model load, CUDA init) are excluded.
"""
from __future__ import annotations

import time
from typing import Iterable

import numpy as np

from ..detection.tracker import TrackedDetection
from ..pipeline import DistancePipeline

TARGET_MIN_FPS = 5.0
TARGET_MAX_LATENCY_MS = 2000.0


class TimedBackend:
    def __init__(self, inner):
        self.inner, self.times = inner, []

    def process(self, frame):
        t0 = time.perf_counter()
        out = self.inner.process(frame)
        self.times.append(time.perf_counter() - t0)
        return out

    def __getattr__(self, name):          # reset(), etc.
        return getattr(self.inner, name)


class FixedBackend:
    """Detector stand-in: one fixed box. Measures only the distance module's overhead."""

    def __init__(self, image_size: tuple[int, int]):
        w, h = image_size
        self.box = (0.46 * w, 0.46 * h, 0.54 * w, 0.58 * h)

    def process(self, frame):
        return [TrackedDetection(1, self.box, 0.9, 0)]


def benchmark_frames(pipe: DistancePipeline, frames: Iterable[np.ndarray], warmup: int = 10,
                     fps: float = 30.0) -> dict:
    timed = TimedBackend(pipe.backend)
    pipe.backend = timed
    totals = []
    try:
        for i, frame in enumerate(frames):
            t0 = time.perf_counter()
            pipe.process_frame(frame, i, i / fps)
            totals.append(time.perf_counter() - t0)
    finally:
        pipe.backend = timed.inner
    total = np.array(totals[warmup:])
    detect = np.array(timed.times[warmup:])
    if len(total) == 0:
        raise ValueError(f"Need more than {warmup} frames (warm-up) to benchmark")
    rest = np.clip(total - detect, 0.0, None)
    ms = total * 1000.0
    return {
        "frames": int(len(total)),
        "fps_mean": float(1.0 / total.mean()),
        "latency_ms_mean": float(ms.mean()),
        "latency_ms_p50": float(np.percentile(ms, 50)),
        "latency_ms_p95": float(np.percentile(ms, 95)),
        "latency_ms_max": float(ms.max()),
        "detect_track_ms_mean": float(detect.mean() * 1000.0),
        "distance_and_rest_ms_mean": float(rest.mean() * 1000.0),
        "meets_fps_target": bool(1.0 / total.mean() >= TARGET_MIN_FPS),
        "meets_latency_target": bool(np.percentile(ms, 95) < TARGET_MAX_LATENCY_MS),
    }
