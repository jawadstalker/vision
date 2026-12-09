"""Fit the box-looseness factor of the size method (`distance.size_method.box_scale`).

The size method gives Z = fy * H * box_scale / h_px, so for a fixed set of boxes the raw range is exactly
proportional to box_scale. If the predictions in `pred_dir` were made with `current_scale`, the factor that
removes the median bias is

    new_scale = current_scale * median(gt_range / raw_range)         (matched objects, gt in [min, max] m)

Valid when the size method is the only distance method (TruckDrive: the ground method is off). With the
ground method on, the fused range is not proportional to box_scale and the fit is only approximate.

Because one scene gives one number that can be overfitted, `fit_report` also runs leave-one-scene-out:
the factor is fitted on the other scenes and applied to the held-out one. A scene is the part of the video
name before `__` (all cameras of a scene stay together). Use Validation data only, never the Test set.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .match_eval import evaluate_video
from .metrics import summary


def scene_of(video: str) -> str:
    return video.split("__")[0]


def collect(gt_dir: Path, pred_dir: Path, videos: list[str] | None = None, iou_thr: float = 0.5,
            min_range: float = 0.0, max_range: float = float("inf")) -> dict[str, dict[str, np.ndarray]]:
    """scene -> {'gt': ranges, 'raw': raw fused ranges} of matched objects with a valid raw range."""
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    names = videos or sorted(p.stem for p in gt_dir.glob("*.csv"))
    if not names:
        raise ValueError(f"No ground-truth csv files in {gt_dir}")
    out: dict[str, dict[str, list]] = {}
    for v in names:
        r = evaluate_video(gt_dir / f"{v}.csv", pred_dir / f"{v}.csv", iou_thr)
        ok = (r["matched"] & np.isfinite(r["raw"]) & (r["raw"] > 0)
              & (r["gt"] >= min_range) & (r["gt"] <= max_range))
        d = out.setdefault(scene_of(v), {"gt": [], "raw": []})
        d["gt"].append(r["gt"][ok])
        d["raw"].append(r["raw"][ok])
    return {s: {k: np.concatenate(v) for k, v in d.items()} for s, d in out.items()}


def _ratio(d: dict[str, np.ndarray]) -> np.ndarray:
    return d["gt"] / d["raw"]


def fit_report(data: dict[str, dict[str, np.ndarray]], current_scale: float = 1.0) -> dict:
    scenes = sorted(s for s, d in data.items() if len(d["gt"]) > 0)
    if not scenes:
        raise ValueError("No matched objects with a valid raw range; run run_samples first")
    pooled = np.concatenate([_ratio(data[s]) for s in scenes])
    k = float(np.median(pooled))
    rep: dict = {
        "current_scale": float(current_scale),
        "n": int(len(pooled)),
        "k_pooled": k,
        "recommended_scale": float(current_scale * k),
        "per_scene": {s: {"n": int(len(data[s]["gt"])), "k": float(np.median(_ratio(data[s])))}
                      for s in scenes},
        "loso": [],
    }
    if len(scenes) >= 2:
        for held in scenes:
            train = np.concatenate([_ratio(data[s]) for s in scenes if s != held])
            kt = float(np.median(train))
            g, raw = data[held]["gt"], data[held]["raw"]
            rep["loso"].append({"scene": held, "k_train": kt,
                                "before": summary(g, raw), "after": summary(g, raw * kt)})
    return rep
