"""Compare temporal filters offline on saved predictions (choose on VALIDATION only).

Uses the raw fused distance and fusion support stored in the prediction csv files, so no
re-detection is needed. For every prediction that overlaps a ground-truth object (IoU
match) the filtered value is compared with the true range.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np

from ..filtering.temporal import EmaFilter, KalmanDistanceFilter, MedianFilter
from .match_eval import DEFAULT_BANDS, load_gt, load_pred, match_boxes
from .metrics import summary


def default_filters(filter_cfg: dict | None = None) -> dict[str, Callable[[], object] | None]:
    kal = {k: v for k, v in (filter_cfg or {}).items() if k != "max_age_s"}
    out: dict[str, Callable[[], object] | None] = {
        "none": None,
        "median5": lambda: MedianFilter(5),
        "median9": lambda: MedianFilter(9),
        "ema0.5": lambda: EmaFilter(0.5),
        "ema0.3": lambda: EmaFilter(0.3),
        "ema0.15": lambda: EmaFilter(0.15),
        "kalman": lambda: KalmanDistanceFilter(**kal),
    }
    for accel in (1.0, 6.0):
        out[f"kalman_a{accel:g}"] = lambda a=accel: KalmanDistanceFilter(**{**kal, "accel_sigma": a})
    return out


def collect_sequences(gt_csv: Path, pred_csv: Path, iou_thr: float = 0.5) -> list[dict]:
    """One entry per predicted track: time-ordered raw range, support and matched GT range."""
    gt, pr = load_gt(gt_csv), load_pred(pred_csv)
    tracks: dict[int, list[tuple[float, float, float, float]]] = {}
    for frame, prs in pr.items():
        gts = gt.get(frame, [])
        pairs = {pi: gi for gi, pi in match_boxes([g["box"] for g in gts],
                                                  [p["box"] for p in prs], iou_thr)}
        for pi, p in enumerate(prs):
            if not np.isfinite(p["raw"]):
                continue                                   # fusion gave no distance this frame
            sup = p["support"] if np.isfinite(p["support"]) else 1.0
            g = gts[pairs[pi]]["range"] if pi in pairs else float("nan")
            tracks.setdefault(p["track"], []).append((p["t"], p["raw"], sup, g))
    seqs = []
    for rows in tracks.values():
        rows.sort(key=lambda r: r[0])
        a = np.array(rows)
        seqs.append({"t": a[:, 0], "raw": a[:, 1], "support": a[:, 2], "gt": a[:, 3]})
    return seqs


def apply_filter(seq: dict, factory: Callable[[], object] | None) -> np.ndarray:
    if factory is None:
        return seq["raw"].copy()
    f = factory()
    return np.array([f.update(t, z, w).value for t, z, w in zip(seq["t"], seq["raw"], seq["support"])])


def evaluate_filters(gt_dir: Path, pred_dir: Path, videos: list[str] | None = None,
                     iou_thr: float = 0.5, bands=DEFAULT_BANDS,
                     filters: dict | None = None, filter_cfg: dict | None = None) -> dict:
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    names = videos or sorted(p.stem for p in gt_dir.glob("*.csv"))
    seqs = []
    for v in names:
        if (pred_dir / f"{v}.csv").exists():
            seqs += collect_sequences(gt_dir / f"{v}.csv", pred_dir / f"{v}.csv", iou_thr)
    return evaluate_sequences(seqs, bands, filters, filter_cfg)


def collect_single_target(gt_csv: Path, pred_csv: Path, track_id: int) -> list[dict]:
    """Single-target ground truth (t,distance_m) and one predicted track (own recordings).
    GT is interpolated to the prediction times inside the GT time range."""
    from .evaluate import load_gt as load_gt_time
    gt_t, gt_d = load_gt_time(gt_csv)
    with open(pred_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["track_id"]) == track_id and r["raw_range_m"] != ""]
    rows.sort(key=lambda r: float(r["t"]))
    if not rows:
        raise ValueError("No usable predictions for this track id")
    t = np.array([float(r["t"]) for r in rows])
    raw = np.array([float(r["raw_range_m"]) for r in rows])
    sup = np.array([float(r["support"]) if r.get("support") not in (None, "") else 1.0 for r in rows])
    g = np.where((t >= gt_t[0]) & (t <= gt_t[-1]), np.interp(t, gt_t, gt_d), np.nan)
    return [{"t": t, "raw": raw, "support": sup, "gt": g}]


def evaluate_sequences(seqs: list[dict], bands=DEFAULT_BANDS, filters: dict | None = None,
                       filter_cfg: dict | None = None) -> dict:
    filters = filters or default_filters(filter_cfg)

    report = {}
    for name, factory in filters.items():
        g, p = [], []
        for s in seqs:
            filt = apply_filter(s, factory)
            m = np.isfinite(s["gt"])
            g.append(s["gt"][m]); p.append(filt[m])
        g = np.concatenate(g) if g else np.array([])
        p = np.concatenate(p) if p else np.array([])
        bands_out = {}
        for i, (lo, hi) in enumerate(bands):
            m = (g >= lo if i == 0 else g > lo) & (g <= hi)
            bands_out[f"{lo}-{hi}m"] = summary(g[m], p[m])
        report[name] = {"overall": summary(g, p), "bands": bands_out}
    return report
