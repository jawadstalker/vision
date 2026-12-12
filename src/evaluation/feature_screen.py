"""Screen candidate confidence features: which ones actually rank |relative error|?

For every GT object matched to a prediction we compute candidate features from the prediction CSV alone
(no YOLO re-run) and report the Spearman correlation of each feature with |relative error| of the filtered
range, per scene and pooled. A useful confidence feature has a SAME-SIGN correlation in every scene;
features whose sign flips between scenes must not be used. Validation data only, never the Test set.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..confidence.confidence import FACTOR_KEYS
from .box_scale import scene_of
from .match_eval import load_gt, load_pred, match_boxes

BASE = ("h_px", "aspect", "det_conf", "age", "h_jitter", "closing_speed", "raw_range", "support", "confidence")
FEATURES = BASE + tuple("f_" + k for k in FACTOR_KEYS)


def _track_stats(rows: list[dict]) -> dict:
    """rows: prediction rows of one track sorted by time."""
    t = np.array([r["t"] for r in rows])
    h = np.array([r["box"][3] - r["box"][1] for r in rows])
    raw = np.array([r["raw"] for r in rows])
    lh = np.log(np.maximum(h, 1.0))
    jit = float(np.median(np.abs(np.diff(lh)))) if len(rows) > 2 else np.nan
    ok = np.isfinite(raw) & (raw > 0)
    speed = np.nan
    if ok.sum() >= 3 and np.ptp(t[ok]) > 0:
        speed = abs(float(np.polyfit(t[ok], raw[ok], 1)[0]))
    return {"jit": jit, "speed": speed}


def collect_features(gt_dir: Path, pred_dir: Path, videos: list[str] | None = None,
                     iou_thr: float = 0.5, min_range: float = 50.0, max_range: float = 500.0
                     ) -> dict[str, dict[str, np.ndarray]]:
    """scene -> {'err': |rel err|, feature_name: values} over matched objects (GT inside [min, max])."""
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    names = videos or sorted(p.stem for p in gt_dir.glob("*.csv"))
    acc: dict[str, list[dict]] = {}
    for v in names:
        pc = pred_dir / f"{v}.csv"
        if not pc.exists():
            continue
        gt, pr = load_gt(gt_dir / f"{v}.csv"), load_pred(pc)
        tracks: dict[int, list[dict]] = {}
        for frame in sorted(pr):
            for p in pr[frame]:
                tracks.setdefault(p["track"], []).append(p)
        stats, rank = {}, {}
        for tid, rows in tracks.items():
            rows.sort(key=lambda r: r["t"])
            stats[tid] = _track_stats(rows)
            for i, r in enumerate(rows):
                rank[id(r)] = i
        for frame, gts in gt.items():
            prs = pr.get(frame, [])
            for gi, pi in match_boxes([g["box"] for g in gts], [p["box"] for p in prs], iou_thr):
                g, p = gts[gi], prs[pi]
                if not (min_range <= g["range"] <= max_range) or not np.isfinite(p["range"]):
                    continue
                w, h = p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]
                st = stats[p["track"]]
                rec = {"err": abs(p["range"] - g["range"]) / g["range"], "h_px": h,
                       "aspect": w / max(h, 1e-9), "det_conf": float("nan"), "age": rank[id(p)],
                       "h_jitter": st["jit"], "closing_speed": st["speed"], "raw_range": p["raw"],
                       "support": p["support"], "confidence": p["conf"]}
                rec.update({"f_" + k: x for k, x in zip(FACTOR_KEYS, p["factors"])})
                rec["det_conf"] = rec.get("f_det", float("nan"))
                acc.setdefault(scene_of(v), []).append(rec)
    return {s: {k: np.array([r[k] for r in rows], float) for k in ("err",) + FEATURES}
            for s, rows in acc.items() if rows}


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10 or np.ptp(x[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok])[0])


def screen(data: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    """Per feature: Spearman with |err| per scene + pooled, and whether the sign agrees in all scenes."""
    scenes = sorted(data)
    out = []
    for f in FEATURES:
        per = {s: _rho(data[s][f], data[s]["err"]) for s in scenes}
        pooled = _rho(np.concatenate([data[s][f] for s in scenes]),
                      np.concatenate([data[s]["err"] for s in scenes]))
        vals = [v for v in per.values() if np.isfinite(v)]
        stable = len(vals) == len(scenes) and (all(v > 0 for v in vals) or all(v < 0 for v in vals))
        out.append({"feature": f, "per_scene": per, "pooled": pooled, "stable": stable,
                    "min_abs": min((abs(v) for v in vals), default=float("nan"))})
    return sorted(out, key=lambda r: -(r["min_abs"] if r["stable"] else 0.0))
