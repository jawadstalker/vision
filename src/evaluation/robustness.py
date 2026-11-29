"""Reference vs unstable-condition evaluation on one video with a single-target GT."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..pipeline import DistancePipeline
from .evaluate import evaluate, load_predictions
from .perturb import Perturbation
from .records import PredictionWriter


def longest_track(pred_csv: Path) -> int:
    counts: dict[int, int] = {}
    with open(pred_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["range_m"] != "":
                counts[int(r["track_id"])] = counts.get(int(r["track_id"]), 0) + 1
    if not counts:
        raise ValueError("No track with a valid distance in the predictions")
    return max(counts, key=counts.get)


def run_condition(pipe: DistancePipeline, video: Path, perturb: Perturbation, pred_csv: Path,
                  max_frames: int | None = None) -> int:
    n = 0
    with PredictionWriter(pred_csv) as rec:
        for _, result in pipe.run_video(video, max_frames, transform=perturb):
            rec.write(result)
            n += 1
    return n


def summarize_condition(gt_csv: Path, pred_csv: Path, track_id: int | None = None) -> dict:
    try:
        tid = track_id if track_id is not None else longest_track(pred_csv)
        rep = evaluate(gt_csv, pred_csv, tid)
    except ValueError:
        return {"track_id": track_id, "n": 0}
    pred = load_predictions(pred_csv, tid)
    conf = pred["conf"][np.isfinite(pred["range"])]
    s = rep["filtered"]
    return {"track_id": tid, "n": s.get("n", 0), "valid_rate": rep["valid_rate"],
            "mape_pct": s.get("mape_pct"), "bias_pct": s.get("bias_pct"),
            "median_ape_pct": s.get("median_ape_pct"),
            "mean_confidence": float(conf.mean()) if len(conf) else None}
