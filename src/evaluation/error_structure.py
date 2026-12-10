"""Where does the distance error live: between tracks (a constant error per object) or within a track (jitter)?

For every predicted track matched to ground truth, the signed relative error of the RAW fused range
e = (raw - gt) / gt is split into the track's mean error and the residual around it:

    mean(e^2) = between + within         (exact, both as shares of the total)

A temporal filter can only remove the WITHIN part (jitter), and only if the residual is not itself correlated
from sample to sample. If most of the error is BETWEEN tracks, smoothing cannot help: the fix has to come from
better per-object information (box height, calibration), not from filtering.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .filter_compare import collect_sequences


def error_structure(seqs: list[dict], min_len: int = 5, min_range: float = 50.0,
                    max_range: float = 500.0) -> dict:
    n = nt = 0
    between = within = num = den = 0.0
    for s in seqs:
        ok = (np.isfinite(s["gt"]) & (s["gt"] >= min_range) & (s["gt"] <= max_range)
              & np.isfinite(s["raw"]) & (s["raw"] > 0))
        if int(ok.sum()) < min_len:
            continue
        e = (s["raw"][ok] - s["gt"][ok]) / s["gt"][ok]
        m = float(e.mean())
        r = e - m
        n += len(e)
        nt += 1
        between += len(e) * m * m
        within += float((r * r).sum())
        num += float((r[1:] * r[:-1]).sum())
        den += float((r * r).sum())
    if n == 0:
        raise ValueError(f"No track with at least {min_len} matched samples in {min_range:g}-{max_range:g} m")
    total = between + within
    return {
        "tracks": nt, "n": n,
        "rms_total_pct": 100 * float(np.sqrt(total / n)),
        "rms_between_pct": 100 * float(np.sqrt(between / n)),
        "rms_within_pct": 100 * float(np.sqrt(within / n)),
        "between_share": between / total if total > 0 else float("nan"),
        "lag1_autocorr": num / den if den > 0 else float("nan"),
    }


def collect_all(gt_dir: Path, pred_dir: Path, videos: list[str] | None = None, iou_thr: float = 0.5) -> list[dict]:
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    names = videos or sorted(p.stem for p in gt_dir.glob("*.csv"))
    if not names:
        raise ValueError(f"No ground-truth csv files in {gt_dir}")
    seqs: list[dict] = []
    for v in names:
        seqs += collect_sequences(gt_dir / f"{v}.csv", pred_dir / f"{v}.csv", iou_thr)
    return seqs
