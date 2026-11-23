"""Extrinsic calibration: camera pitch (and optionally height) from ground markers.

Place markers on the ground along the road at known horizontal distances from
the point directly below the camera, click their contact pixel in a frame, and
write a CSV:  u,v,distance_m   (with a header line)

Usage:
    python -m src.calibration.extrinsic --calib configs/calibration.yaml \
        --markers data/markers.csv --height 6.2
Add --fit-height to also fit the height (needs >= 4 well-spread markers).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .camera_model import CameraCalib
from ..distance.ground_plane import ground_range


def fit_extrinsic(calib: CameraCalib, markers: np.ndarray, fix_height: bool = True) -> tuple[CameraCalib, dict]:
    markers = np.asarray(markers, dtype=np.float64)
    if len(markers) < (2 if fix_height else 4):
        raise ValueError("Not enough markers")
    uv = calib.undistort_points(markers[:, :2])
    dist = markers[:, 2]

    def model(h: float, pitch: float) -> np.ndarray:
        c = replace(calib, height_m=h, pitch_deg=pitch)
        out = []
        for (u, v) in uv:
            r = ground_range(c, u, v)
            out.append(np.nan if r is None else r[1])  # horizontal ground distance
        return np.array(out)

    def residuals(x: np.ndarray) -> np.ndarray:
        h, pitch = (calib.height_m, x[0]) if fix_height else (x[0], x[1])
        res = (model(h, pitch) - dist) / dist  # relative: far markers must not dominate
        return np.where(np.isnan(res), 1.0, res)

    # Residuals are flat when markers fall above the horizon, so a local solver
    # started at a bad pitch gets stuck. Coarse grid search first, then refine.
    pitches = np.arange(-5.0, 30.01, 0.25)
    if fix_height:
        if calib.height_m <= 0:
            raise ValueError("Set a measured camera height (--height) or use --fit-height")
        costs = [np.sum(residuals(np.array([p])) ** 2) for p in pitches]
        x0, lb, ub = [float(pitches[int(np.argmin(costs))])], [-10.0], [45.0]
    else:
        heights = np.geomspace(1.0, 50.0, 25)
        grid = [(h, p) for h in heights for p in pitches]
        costs = [np.sum(residuals(np.array([h, p])) ** 2) for h, p in grid]
        x0 = list(grid[int(np.argmin(costs))])
        lb, ub = [0.5, -10.0], [100.0, 45.0]

    sol = least_squares(residuals, x0, bounds=(lb, ub))
    h = calib.height_m if fix_height else float(sol.x[0])
    pitch = float(sol.x[0] if fix_height else sol.x[1])
    out = replace(calib, height_m=h, pitch_deg=pitch)

    rel = residuals(sol.x)
    report = {
        "height_m": h,
        "pitch_deg": pitch,
        "mean_abs_rel_err_pct": float(np.mean(np.abs(rel)) * 100),
        "per_marker_rel_err_pct": (rel * 100).tolist(),
    }
    return out, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=Path, default=Path("configs/calibration.yaml"))
    ap.add_argument("--markers", type=Path, required=True)
    ap.add_argument("--height", type=float, help="measured camera height in meters")
    ap.add_argument("--fit-height", action="store_true")
    args = ap.parse_args()

    calib = CameraCalib.load(args.calib)
    if args.height is not None:
        calib.height_m = args.height
    markers = np.loadtxt(args.markers, delimiter=",", skiprows=1)
    new, rep = fit_extrinsic(calib, markers, fix_height=not args.fit_height)
    new.save(args.calib)

    print(f"height = {rep['height_m']:.3f} m | pitch = {rep['pitch_deg']:.3f} deg")
    print(f"mean |rel err| on markers = {rep['mean_abs_rel_err_pct']:.2f} %")
    for m, e in zip(markers, rep["per_marker_rel_err_pct"]):
        print(f"  D={m[2]:7.1f} m  err={e:+.2f} %")
    print(f"Saved -> {args.calib}")


if __name__ == "__main__":
    main()
