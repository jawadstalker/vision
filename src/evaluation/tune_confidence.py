"""Fit the confidence-index weights on VALIDATION data (never on Test).

Goal: higher confidence must mean lower real error, i.e. maximize the Spearman
correlation between the confidence score and -|relative error|. A leave-one-video-out
cross-validation guards against over-fitting; adopt the tuned weights only if the
cross-validated correlation beats the current weights.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import spearmanr

from ..confidence.confidence import DEFAULT_PARAMS, FACTOR_KEYS, geometric_score
from .evaluate import load_gt as load_gt_time
from .match_eval import evaluate_video
from .metrics import rel_errors


@dataclass
class VideoRows:
    name: str
    err: np.ndarray      # |relative error| of the filtered distance
    F: np.ndarray        # (n, 7) confidence factors in FACTOR_KEYS order


def weights_from_cfg(cfg: dict | None) -> np.ndarray:
    w = {**DEFAULT_PARAMS["weights"], **((cfg or {}).get("confidence", {}).get("weights", {}))}
    return np.array([w[k] for k in FACTOR_KEYS], dtype=float)


def rows_from_multi(gt_dir: Path, pred_dir: Path, videos: list[str] | None = None,
                    iou_thr: float = 0.5) -> list[VideoRows]:
    names = videos or sorted(p.stem for p in Path(gt_dir).glob("*.csv"))
    out = []
    for v in names:
        pred = Path(pred_dir) / f"{v}.csv"
        if not pred.exists():
            continue
        r = evaluate_video(Path(gt_dir) / f"{v}.csv", pred, iou_thr)
        m = r["matched"] & np.isfinite(r["range"]) & np.all(np.isfinite(r["factors"]), axis=1)
        if m.any():
            out.append(VideoRows(v, np.abs(rel_errors(r["gt"][m], r["range"][m])), r["factors"][m]))
    return out


def rows_from_single(gt_csv: Path, pred_csv: Path, track_id: int, name: str | None = None
                     ) -> VideoRows:
    gt_t, gt_d = load_gt_time(gt_csv)
    with open(pred_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if int(r["track_id"]) == track_id and r["range_m"] != ""]
    if rows and f"f_{FACTOR_KEYS[0]}" not in rows[0]:
        raise ValueError("Predictions have no factor columns; re-run the pipeline with this version")
    t = np.array([float(r["t"]) for r in rows])
    rng = np.array([float(r["range_m"]) for r in rows])
    F = np.array([[float(r[f"f_{k}"]) if r[f"f_{k}"] != "" else np.nan for k in FACTOR_KEYS]
                  for r in rows]).reshape(-1, len(FACTOR_KEYS))
    inside = (t >= gt_t[0]) & (t <= gt_t[-1]) & np.all(np.isfinite(F), axis=1)
    g = np.interp(t[inside], gt_t, gt_d)
    return VideoRows(name or Path(pred_csv).stem, np.abs(rel_errors(g, rng[inside])), F[inside])


def _rho(F: np.ndarray, w: np.ndarray, err: np.ndarray) -> float:
    if w.sum() < 1e-9 or len(err) < 3:
        return 0.0
    r = spearmanr(geometric_score(F, w), -err).statistic
    return 0.0 if not np.isfinite(r) else float(r)


def _fit(F: np.ndarray, err: np.ndarray, bounds: tuple[float, float], seed: int,
         maxiter: int, popsize: int) -> np.ndarray:
    res = differential_evolution(lambda w: -_rho(F, w, err), [bounds] * F.shape[1], seed=seed,
                                 maxiter=maxiter, popsize=popsize, tol=1e-7, polish=False)
    w = np.asarray(res.x, dtype=float)
    return w * (len(w) / max(w.sum(), 1e-9))              # mean weight = 1 (scale is irrelevant)


def tune(rows: list[VideoRows], baseline_w: np.ndarray, bounds=(0.0, 3.0), seed: int = 0,
         maxiter: int = 40, popsize: int = 8) -> dict:
    F = np.concatenate([r.F for r in rows])
    err = np.concatenate([r.err for r in rows])
    w = _fit(F, err, bounds, seed, maxiter, popsize)
    out = {"weights": dict(zip(FACTOR_KEYS, map(float, w))), "n": int(len(err)),
           "videos": [r.name for r in rows],
           "baseline_rho": _rho(F, baseline_w, err), "train_rho": _rho(F, w, err),
           "cv_rho": None, "cv_baseline_rho": None, "adopt": False}
    if len(rows) >= 3:                                    # leave-one-video-out
        scores, errs = [], []
        for i, held in enumerate(rows):
            rest = [r for j, r in enumerate(rows) if j != i]
            wi = _fit(np.concatenate([r.F for r in rest]), np.concatenate([r.err for r in rest]),
                      bounds, seed + i + 1, maxiter, popsize)
            scores.append(geometric_score(held.F, wi))
            errs.append(held.err)
        s, e = np.concatenate(scores), np.concatenate(errs)
        out["cv_rho"] = float(spearmanr(s, -e).statistic)
        out["cv_baseline_rho"] = out["baseline_rho"]
        out["adopt"] = bool(out["cv_rho"] > out["baseline_rho"] + 0.02)
    return out


def suggest_thresholds(scores: np.ndarray, err: np.ndarray, high_target: float = 0.10,
                       medium_target: float = 0.20) -> dict:
    """Lowest score threshold whose group (score >= threshold) has mean |error| <= target."""
    order = np.argsort(-scores)
    s, e = scores[order], err[order]
    cum = np.cumsum(e) / np.arange(1, len(e) + 1)

    def pick(target: float) -> float | None:
        ok = np.where(cum <= target)[0]
        return float(s[ok.max()]) if len(ok) else None

    return {"level_high": pick(high_target), "level_medium": pick(medium_target)}
