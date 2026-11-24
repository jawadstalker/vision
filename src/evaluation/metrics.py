"""Distance and confidence evaluation metrics (report per distance band)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def rel_errors(gt, pred) -> np.ndarray:
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    return (pred - gt) / gt


def summary(gt, pred) -> dict:
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    if len(gt) == 0:
        return {"n": 0}
    rel = rel_errors(gt, pred)
    return {
        "n": int(len(gt)),
        "mae_m": float(np.mean(np.abs(pred - gt))),
        "mape_pct": float(np.mean(np.abs(rel)) * 100),
        "median_ape_pct": float(np.median(np.abs(rel)) * 100),
        "std_rel_pct": float(np.std(rel) * 100),
        "bias_pct": float(np.mean(rel) * 100),
    }


def band_report(gt, pred, bands=((50, 200), (200, 500))) -> dict:
    """Separate report per band so far-range errors are not hidden by an overall mean.

    A band (lo, hi) covers lo <= gt <= hi for the first band and lo < gt <= hi after.
    """
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    out = {}
    for i, (lo, hi) in enumerate(bands):
        m = (gt >= lo if i == 0 else gt > lo) & (gt <= hi)
        out[f"{lo}-{hi}m"] = summary(gt[m], pred[m])
    return out


def valid_rate(is_valid) -> float:
    is_valid = np.asarray(is_valid, bool)
    return float(is_valid.mean()) if len(is_valid) else 0.0


def confidence_report(conf, gt, pred, n_bins: int = 3) -> dict:
    """Does higher confidence really mean lower error? (proposal's acceptance check)

    Returns Spearman(conf, -|rel err|) and MAPE per confidence quantile bin
    (bin 0 = lowest confidence). Expect MAPE to decrease with the bin index.
    """
    conf = np.asarray(conf, float)
    err = np.abs(rel_errors(gt, pred))
    rho = float(spearmanr(conf, -err).statistic) if len(conf) > 2 else float("nan")
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        m = idx == b
        bins.append({"bin": b, "n": int(m.sum()),
                     "conf_mean": float(conf[m].mean()) if m.any() else None,
                     "mape_pct": float(err[m].mean() * 100) if m.any() else None})
    return {"spearman": rho, "bins": bins}
