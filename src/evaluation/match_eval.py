"""Evaluate predictions on multi-object sequences by matching boxes (IoU) per frame.

GT csv   (data/gt/<video>.csv, from export_samples): t,frame,obj_id,cls,x1..y2,range_m,...
Pred csv (outputs/preds/<video>.csv, from run_samples / run_demo): frame,t,track_id,x1..y2,
          det_conf,range_m,raw_range_m,confidence,level,accepted

Every GT object counts as one sample. If no prediction overlaps it (IoU < thr) it is a
MISS (hurts recall) and is excluded from the distance error; unmatched predictions are
false positives (they include real cars the dataset did not annotate).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..confidence.confidence import FACTOR_KEYS
from .metrics import confidence_report, rel_errors, summary

DEFAULT_BANDS = ((0, 100), (100, 200), (200, 300), (300, 400), (400, 1000))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    out = np.zeros((len(a), len(b)))
    for i, p in enumerate(a):
        ix1, iy1 = np.maximum(p[0], b[:, 0]), np.maximum(p[1], b[:, 1])
        ix2, iy2 = np.minimum(p[2], b[:, 2]), np.minimum(p[3], b[:, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        union = (p[2] - p[0]) * (p[3] - p[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
        out[i] = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
    return out


def match_boxes(gt_boxes, pred_boxes, thr: float = 0.5) -> list[tuple[int, int]]:
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    iou = iou_matrix(gt_boxes, pred_boxes)
    gi, pi = linear_sum_assignment(-iou)
    return [(int(g), int(p)) for g, p in zip(gi, pi) if iou[g, p] >= thr]


def _f(x: str) -> float:
    return float(x) if x not in ("", None) else float("nan")


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_gt(path: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in _read(path):
        out.setdefault(int(r["frame"]), []).append({
            "box": [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])],
            "range": float(r["range_m"])})
    return out


def load_pred(path: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in _read(path):
        out.setdefault(int(r["frame"]), []).append({
            "box": [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])],
            "range": _f(r["range_m"]), "raw": _f(r["raw_range_m"]), "conf": _f(r["confidence"]),
            "track": int(r["track_id"]), "t": float(r["t"]), "support": _f(r.get("support", "")),
            "factors": [_f(r.get("f_" + k, "")) for k in FACTOR_KEYS]})
    return out


def evaluate_video(gt_csv: Path, pred_csv: Path | None, iou_thr: float = 0.5) -> dict:
    gt = load_gt(gt_csv)
    pr = load_pred(pred_csv) if pred_csv and Path(pred_csv).exists() else {}
    gt_r, p_r, raw_r, conf, matched, fac = [], [], [], [], [], []
    fp = 0
    for frame, gts in gt.items():
        prs = pr.get(frame, [])
        pairs = dict(match_boxes([g["box"] for g in gts], [p["box"] for p in prs], iou_thr))
        for gi, g in enumerate(gts):
            gt_r.append(g["range"])
            if gi in pairs:
                p = prs[pairs[gi]]
                p_r.append(p["range"]); raw_r.append(p["raw"]); conf.append(p["conf"])
                fac.append(p["factors"])
                matched.append(True)
            else:
                p_r.append(np.nan); raw_r.append(np.nan); conf.append(np.nan)
                fac.append([np.nan] * len(FACTOR_KEYS))
                matched.append(False)
        fp += len(prs) - len(pairs)
    fp += sum(len(v) for f, v in pr.items() if f not in gt)
    return {"gt": np.array(gt_r), "range": np.array(p_r), "raw": np.array(raw_r),
            "conf": np.array(conf), "matched": np.array(matched, bool), "fp": fp,
            "factors": np.array(fac, dtype=float).reshape(-1, len(FACTOR_KEYS))}


def evaluate_dataset(gt_dir: Path, pred_dir: Path, videos: list[str] | None = None,
                     iou_thr: float = 0.5, bands=DEFAULT_BANDS) -> dict:
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    names = videos or sorted(p.stem for p in gt_dir.glob("*.csv"))
    parts = [evaluate_video(gt_dir / f"{v}.csv", pred_dir / f"{v}.csv", iou_thr) for v in names]
    if not parts:
        raise ValueError(f"No ground-truth csv files in {gt_dir}")
    cat = {k: np.concatenate([p[k] for p in parts]) for k in ("gt", "range", "raw", "conf", "matched")}
    fp = sum(p["fp"] for p in parts)

    ok = cat["matched"] & np.isfinite(cat["range"])
    report: dict = {
        "videos": names, "n_gt": int(len(cat["gt"])),
        "recall": float(cat["matched"].mean()) if len(cat["gt"]) else 0.0,
        "false_positives": int(fp),
        "valid_rate_of_matched": float(ok.sum() / max(cat["matched"].sum(), 1)),
        "filtered": summary(cat["gt"][ok], cat["range"][ok]),
        "raw_fused": summary(cat["gt"][ok], cat["raw"][ok]),
        "bands": {},
    }
    for i, (lo, hi) in enumerate(bands):
        in_band = (cat["gt"] >= lo if i == 0 else cat["gt"] > lo) & (cat["gt"] <= hi)
        n = int(in_band.sum())
        m = in_band & ok
        report["bands"][f"{lo}-{hi}m"] = {
            "n_gt": n,
            "recall": float((in_band & cat["matched"]).sum() / n) if n else None,
            "filtered": summary(cat["gt"][m], cat["range"][m]),
            "raw_fused": summary(cat["gt"][m], cat["raw"][m]),
        }
    if ok.sum() >= 10:
        report["confidence"] = confidence_report(cat["conf"][ok], cat["gt"][ok], cat["range"][ok])
        rel = np.abs(rel_errors(cat["gt"][ok], cat["range"][ok]))
        report["p90_ape_pct"] = float(np.quantile(rel, 0.9) * 100)
    return report
