"""Build a ground-truth distance csv (t,distance_m) from a few reference marks.

While recording, note the video time at which the car passes known distances (cones,
surveyed marks, laser readings). The marks are linearly interpolated to every frame time,
which is only valid if the car moves smoothly between marks (keep marks close in time).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def parse_time(text: str) -> float:
    """'12.5' | '1:05' | '1:05.5' | '0:01:05'  ->  seconds."""
    total = 0.0
    for part in text.strip().split(":"):
        total = total * 60.0 + float(part)
    return total


def load_marks(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    ts, ds = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith("#"):
                continue
            try:
                t, d = parse_time(row[0]), float(row[1])
            except ValueError:
                if ts:
                    raise
                continue                      # header line
            ts.append(t)
            ds.append(d)
    if not ts:
        raise ValueError(f"No marks found in {path}")
    order = np.argsort(ts)
    t, d = np.array(ts)[order], np.array(ds)[order]
    if np.any(np.diff(t) <= 0):
        raise ValueError("Mark times must be strictly increasing (duplicate time found)")
    return t, d


def ground_to_range(d_ground, camera_height_m: float, target_height_m: float):
    """Horizontal ground distance from the point under the camera -> straight-line
    distance to the car center (what the pipeline estimates)."""
    dz = camera_height_m - target_height_m / 2.0
    return np.hypot(np.asarray(d_ground, dtype=float), dz)


def build_gt(t: np.ndarray, d: np.ndarray, fps: float = 10.0, max_gap_s: float = 10.0,
             interpolate: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    warnings = [f"gap of {t[i + 1] - t[i]:.1f}s between marks at t={t[i]:.1f}s and "
                f"t={t[i + 1]:.1f}s: interpolation may be inaccurate"
                for i in range(len(t) - 1) if t[i + 1] - t[i] > max_gap_s]
    if not interpolate:
        return t, d, warnings
    if len(t) < 2:
        raise ValueError("Need at least 2 marks to interpolate")
    t_out = np.arange(t[0], t[-1] + 0.5 / fps, 1.0 / fps)
    t_out = t_out[t_out <= t[-1] + 1e-9]
    return t_out, np.interp(t_out, t, d), warnings


def write_gt(path: str | Path, t: np.ndarray, d: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "distance_m"])
        for a, b in zip(t, d):
            w.writerow([f"{a:.3f}", f"{b:.3f}"])
