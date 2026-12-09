"""Where do the errors come from? Breakdown of the dataset evaluation by cause.

Needs the ground-truth csv files (data/gt) and the prediction csv files (outputs/preds).
Optional: samples.jsonl (focal length per video) to separate "box looseness" from
"height assumption" using the true object heights stored in the gt files.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .match_eval import match_boxes

SPEED_BINS = ((0, 5), (5, 15), (15, 30), (30, 60), (60, 1e9))
NAN = float("nan")


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def fy_by_video(samples_jsonl: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(samples_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                out.setdefault(s["video"], float(s["K"][1][1]))
    return out


def load_records(gt_dir: Path, pred_dir: Path, videos: list[str] | None = None, iou_thr: float = 0.5,
                 fy: dict[str, float] | None = None, assumed_height: float = 1.5) -> list[dict]:
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    names = videos or sorted(p.stem for p in gt_dir.glob("*.csv"))
    recs: list[dict] = []
    for v in names:
        with open(gt_dir / f"{v}.csv", newline="", encoding="utf-8") as f:
            gt_rows = list(csv.DictReader(f))
        pred_rows = []
        if (pred_dir / f"{v}.csv").exists():
            with open(pred_dir / f"{v}.csv", newline="", encoding="utf-8") as f:
                pred_rows = list(csv.DictReader(f))

        speed = [NAN] * len(gt_rows)                       # |d range / dt| of each object (m/s)
        by_obj: dict[str, list[int]] = {}
        for i, r in enumerate(gt_rows):
            by_obj.setdefault(r["obj_id"], []).append(i)
        for idxs in by_obj.values():
            if len(idxs) >= 3:
                idxs.sort(key=lambda i: float(gt_rows[i]["t"]))
                t = np.array([float(gt_rows[i]["t"]) for i in idxs])
                d = np.array([float(gt_rows[i]["range_m"]) for i in idxs])
                if np.all(np.diff(t) > 0):
                    for i, sp in zip(idxs, np.abs(np.gradient(d, t))):
                        speed[i] = float(sp)

        preds: dict[int, list[dict]] = {}
        for r in pred_rows:
            preds.setdefault(int(r["frame"]), []).append(r)
        gts: dict[int, list[int]] = {}
        for i, r in enumerate(gt_rows):
            gts.setdefault(int(r["frame"]), []).append(i)

        base = {"t", "frame", "obj_id", "cls", "x1", "y1", "x2", "y2", "range_m", "depth_m",
                "visibility", "height_m"}
        for frame, gis in gts.items():
            prs = preds.get(frame, [])
            box = lambda r: [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]  # noqa: E731
            pairs = dict(match_boxes([box(gt_rows[i]) for i in gis], [box(p) for p in prs], iou_thr))
            for k, gi in enumerate(gis):
                g = gt_rows[gi]
                rec = {"video": v, "scene": v.split("__")[0], "camera": v.split("__")[-1], "frame": frame, "t": float(g["t"]), "obj_id": g["obj_id"], "gt": float(g["range_m"]),
                       "depth": float(g["depth_m"]), "h_px": float(g["y2"]) - float(g["y1"]),
                       "height_m": _num(g.get("height_m", "")) if g.get("height_m", "") != "" else NAN,
                       "speed": speed[gi], "matched": k in pairs, "pred": NAN, "raw": NAN,
                       "conf": NAN, "accepted": NAN}
                rec["height_m"] = float(rec["height_m"]) if isinstance(rec["height_m"], float) else NAN
                if k in pairs:
                    p = prs[pairs[k]]
                    rec["pred"] = float(p["range_m"]) if p["range_m"] != "" else NAN
                    rec["raw"] = float(p["raw_range_m"]) if p["raw_range_m"] != "" else NAN
                    rec["conf"] = float(p["confidence"]) if p["confidence"] != "" else NAN
                    rec["accepted"] = float(p["accepted"]) if p.get("accepted", "") != "" else NAN
                if fy and v in fy and rec["h_px"] > 0:
                    rec["est_true_h"] = fy[v] * rec["height_m"] / rec["h_px"] if not math.isnan(rec["height_m"]) else NAN
                    rec["est_assumed_h"] = fy[v] * assumed_height / rec["h_px"]
                for c, val in g.items():
                    if c not in base and c is not None:
                        rec["attr_" + c] = _num(val) if val != "" else NAN
                recs.append(rec)
    return recs


def _stats(rows: list[dict]) -> dict:
    ok = [r for r in rows if not math.isnan(r["pred"])]
    out = {"n": len(rows), "matched": sum(r["matched"] for r in rows), "valid": len(ok)}
    if ok:
        for name, key in (("filt", "pred"), ("raw", "raw")):
            rel = np.array([(r[key] - r["gt"]) / r["gt"] for r in ok if not math.isnan(r[key])])
            if len(rel):
                out[f"{name}_mape"] = float(np.mean(np.abs(rel)) * 100)
                out[f"{name}_median"] = float(np.median(np.abs(rel)) * 100)
                out[f"{name}_bias"] = float(np.mean(rel) * 100)
        acc = [r["accepted"] for r in ok if not math.isnan(r["accepted"])]
        if acc:
            out["held_pct"] = float((1 - np.mean(acc)) * 100)
    return out


def by_bins(recs: list[dict], key: str, edges: list[tuple[float, float]]) -> list[tuple[str, dict]]:
    rows = []
    for i, (lo, hi) in enumerate(edges):
        sel = [r for r in recs if not math.isnan(r[key]) and (r[key] >= lo if i == 0 else r[key] > lo) and r[key] <= hi]
        rows.append((f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}", _stats(sel)))
    return rows


def by_attribute(recs: list[dict], key: str, max_categories: int = 8) -> list[tuple[str, dict]]:
    """Groups by the values of a gt column. Text or few distinct values -> one group per value; a numeric
    column dominated by one value (e.g. score == 1) -> '== value' / 'other'; otherwise quartiles
    (non-overlapping). Columns that do not exist in the data give []."""
    def val(r):
        v = r.get(key)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else v

    vals = [val(r) for r in recs if val(r) is not None]
    if not vals:
        return []
    uniq = sorted({str(v) for v in vals})
    numeric = all(isinstance(v, float) for v in vals)
    if not numeric or len(uniq) <= max_categories:
        return [(u, _stats([r for r in recs if val(r) is not None and str(val(r)) == u])) for u in uniq]
    arr = np.array(vals, dtype=float)
    mode = float(np.bincount(np.unique(arr, return_inverse=True)[1]).argmax())
    mode_val = float(np.unique(arr)[int(mode)])
    if np.mean(arr == mode_val) >= 0.5:
        return [(f"== {mode_val:.3g}", _stats([r for r in recs if val(r) == mode_val])),
                ("other", _stats([r for r in recs if val(r) is not None and val(r) != mode_val]))]
    edges = np.unique(np.quantile(arr, [0, .25, .5, .75, 1.0]))
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == len(edges) - 2
        sel = [r for r in recs if isinstance(val(r), float) and lo <= val(r) and (val(r) <= hi if last else val(r) < hi)]
        out.append((f"{lo:.2g}..{hi:.2g}", _stats(sel)))
    return out


def looseness(recs: list[dict], bands) -> list[tuple[str, dict]]:
    """Per distance band: median of (size-method depth with TRUE height) / (true depth), and the
    same with the ASSUMED height. 1.00 = perfect; <1 means the 2D box is taller than the object
    (distance underestimated); the gap between the two numbers is the height-assumption error."""
    rows = []
    for i, (lo, hi) in enumerate(bands):
        sel = [r for r in recs if "est_true_h" in r and (r["gt"] >= lo if i == 0 else r["gt"] > lo) and r["gt"] <= hi]
        th = [r["est_true_h"] / r["depth"] for r in sel if not math.isnan(r["est_true_h"])]
        ah = [r["est_assumed_h"] / r["depth"] for r in sel]
        rows.append((f"{lo:g}-{hi:g}", {"n": len(sel),
                                        "true_h_ratio": float(np.median(th)) if th else NAN,
                                        "assumed_h_ratio": float(np.median(ah)) if ah else NAN}))
    return rows


def worst(recs: list[dict], n: int = 10) -> list[dict]:
    ok = [r for r in recs if not math.isnan(r["pred"])]
    return sorted(ok, key=lambda r: -abs(r["pred"] - r["gt"]) / r["gt"])[:n]
