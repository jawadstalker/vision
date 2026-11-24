"""Compare predictions.csv with ground-truth distances of ONE target vehicle.

Ground-truth CSV (header required):  t,distance_m
  t           seconds from video start (same clock as predictions.csv `t`)
  distance_m  straight-line distance camera -> target measured independently
              (laser rangefinder / surveyed marks / GPS)
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .metrics import band_report, confidence_report, summary, valid_rate


def load_gt(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t"]) for r in rows])
    d = np.array([float(r["distance_m"]) for r in rows])
    order = np.argsort(t)
    return t[order], d[order]


def _f(x: str) -> float:
    return float(x) if x not in ("", None) else float("nan")


def load_predictions(path: str | Path, track_id: int) -> dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["track_id"]) == track_id]
    rows.sort(key=lambda r: float(r["t"]))
    return {
        "t": np.array([float(r["t"]) for r in rows]),
        "range": np.array([_f(r["range_m"]) for r in rows]),
        "raw": np.array([_f(r["raw_range_m"]) for r in rows]),
        "conf": np.array([_f(r["confidence"]) for r in rows]),
    }


def match(gt_t, gt_d, pred: dict[str, np.ndarray], tol_s: float = 0.1) -> dict[str, np.ndarray]:
    """Nearest prediction (in time) for every GT row, within tol_s."""
    if len(pred["t"]) == 0:
        raise ValueError("No predictions for this track id")
    idx = np.clip(np.searchsorted(pred["t"], gt_t), 1, len(pred["t"]) - 1) if len(pred["t"]) > 1 \
        else np.zeros(len(gt_t), int)
    if len(pred["t"]) > 1:
        left = idx - 1
        idx = np.where(np.abs(pred["t"][left] - gt_t) <= np.abs(pred["t"][idx] - gt_t), left, idx)
    near = np.abs(pred["t"][idx] - gt_t) <= tol_s
    return {"gt": gt_d, "range": pred["range"][idx], "raw": pred["raw"][idx],
            "conf": pred["conf"][idx], "near": near}


def evaluate(gt_csv, pred_csv, track_id: int, bands=((50, 200), (200, 500)),
             tol_s: float = 0.1) -> dict:
    gt_t, gt_d = load_gt(gt_csv)
    m = match(gt_t, gt_d, load_predictions(pred_csv, track_id), tol_s)
    ok = m["near"] & np.isfinite(m["range"])
    report = {
        "gt_rows": int(len(gt_d)),
        "valid_rate": valid_rate(ok),     # GT rows that got a usable distance
        "filtered": summary(m["gt"][ok], m["range"][ok]),
        "raw_fused": summary(m["gt"][ok], m["raw"][ok]),
        "bands_filtered": band_report(m["gt"][ok], m["range"][ok], bands),
    }
    if ok.sum() >= 10:
        report["confidence"] = confidence_report(m["conf"][ok], m["gt"][ok], m["range"][ok])
    return report
