"""Break the dataset errors down by cause (distance, speed, truncation/occlusion, box looseness).

    python -m src.cli.diagnose_errors --gt data\\gt --pred outputs\\preds --samples data\\samples.jsonl --assumed-height 1.5
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..evaluation.diagnose import (SPEED_BINS, by_attribute, by_bins, fy_by_video, load_records,
                                   looseness, worst)
from ..evaluation.match_eval import DEFAULT_BANDS


def _f(x, fmt="{:6.1f}"):
    return " " * 6 if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def _table(title: str, rows: list[tuple[str, dict]]) -> None:
    print(f"\n{title}")
    print(f"  {'group':<16}{'n':>6}{'found':>7}{'raw MAPE':>10}{'raw bias':>10}{'filt MAPE':>11}"
          f"{'filt med':>10}{'filt bias':>11}{'held%':>7}")
    for name, s in rows:
        if s["n"] == 0:
            continue
        print(f"  {name:<16}{s['n']:>6}{s['matched']:>7}{_f(s.get('raw_mape')):>10}{_f(s.get('raw_bias')):>10}"
              f"{_f(s.get('filt_mape')):>11}{_f(s.get('filt_median')):>10}{_f(s.get('filt_bias')):>11}"
              f"{_f(s.get('held_pct'), '{:5.0f}'):>7}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, default=Path("data/gt"))
    ap.add_argument("--pred", type=Path, default=Path("outputs/preds"))
    ap.add_argument("--samples", type=Path, default=None, help="samples.jsonl (for focal lengths)")
    ap.add_argument("--assumed-height", type=float, default=1.5, help="height given to run_samples")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--attrs", default="attr_truncation,attr_occlusion,attr_calculated_truncation,"
                                       "attr_interpolated,attr_class_id")
    ap.add_argument("--worst", type=int, default=10)
    a = ap.parse_args()

    fy = fy_by_video(a.samples) if a.samples else None
    recs = load_records(a.gt, a.pred, None, a.iou, fy, a.assumed_height)
    print(f"{len(recs)} ground-truth objects, {sum(r['matched'] for r in recs)} matched to a prediction")
    print("MAPE/bias in %, 'raw' = fused distance before the temporal filter, 'held%' = frames where the "
          "filter rejected the measurement and kept its prediction")

    bands = ((0, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 1000))
    _table("by true distance (m)", by_bins(recs, "gt", list(bands)))
    _table("by closing speed of the object (m/s, from the gt ranges)", by_bins(recs, "speed", list(SPEED_BINS)))
    times: dict[str, set] = defaultdict(set)
    for r in recs:
        times[r["video"]].add(r["t"])
    dts = {v: round(float(np.median(np.diff(sorted(t)))), 3) for v, t in times.items() if len(t) > 1}
    print(f"time between consecutive annotated frames (median, s) per video: {dts}")
    print("  (the temporal filter assumes roughly 0.05-0.2 s; much larger gaps make its results meaningless)")
    _table("by scene", by_attribute(recs, "scene"))
    _table("by camera", by_attribute(recs, "camera"))
    for key in [k.strip() for k in a.attrs.split(",") if k.strip()]:
        rows = by_attribute(recs, key)
        if rows:
            _table(f"by {key[5:]}", rows)

    if fy:
        print("\nsize method with the TRUE height vs the ASSUMED height (median of estimated depth / true depth)")
        print(f"  {'band (m)':<12}{'n':>6}{'true height':>14}{'assumed ' + str(a.assumed_height) + ' m':>16}")
        for name, s in looseness(recs, DEFAULT_BANDS):
            if s["n"]:
                print(f"  {name:<12}{s['n']:>6}{_f(s['true_h_ratio'], '{:.3f}'):>14}{_f(s['assumed_h_ratio'], '{:.3f}'):>16}")
        print("  < 1.00 with the true height => the dataset 2D box is taller than the object itself;")
        print("  the gap between the two columns is the error caused by assuming one height for all cars.")

    print(f"\nworst {a.worst} objects by filtered error")
    for r in worst(recs, a.worst):
        extra = " ".join(f"{k[5:]}={r[k]}" for k in r if k.startswith("attr_") and k in ("attr_truncation", "attr_occlusion"))
        print(f"  {r['video'].split('__')[-1]:<22} frame {r['frame']:>4} {r['obj_id']:<6} true {r['gt']:7.1f} m  "
              f"filtered {r['pred']:7.1f}  raw {r['raw']:7.1f}  h_px {r['h_px']:6.1f}  "
              f"height {r['height_m']:.2f}  speed {r['speed']:5.1f}  {extra}")


if __name__ == "__main__":
    main()
