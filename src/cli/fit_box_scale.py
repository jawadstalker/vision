"""Fit `distance.size_method.box_scale` (box looseness) from predictions and ground truth.

    python -m src.cli.fit_box_scale --gt data/gt --pred outputs/preds --min-range 50 --max-range 500

Run it on VALIDATION scenes only (never the Test set). The predictions must come from `run_samples`
or `run_demo` made with the box_scale that is currently in the config (or pass --current-scale).
The command prints the factor per scene, a leave-one-scene-out check, and the line to put in
configs/config.yaml. Re-run `run_samples` + `evaluate_dataset` afterwards to measure the effect.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import load_config
from ..evaluation.box_scale import collect, fit_report


def _row(s: dict) -> str:
    return f"n={s['n']:<5} MAPE={s['mape_pct']:6.2f}%  bias={s['bias_pct']:+6.2f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, default=Path("data/gt"))
    ap.add_argument("--pred", type=Path, default=Path("outputs/preds"))
    ap.add_argument("--video", action="append", default=[])
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-range", type=float, default=50.0)
    ap.add_argument("--max-range", type=float, default=500.0)
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--current-scale", type=float, default=None,
                    help="box_scale used when the predictions were made (default: from the config)")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    cur = a.current_scale
    if cur is None:
        cur = float(load_config(a.config).get("distance", {}).get("size_method", {}).get("box_scale", 1.0))
    data = collect(a.gt, a.pred, a.video or None, a.iou, a.min_range, a.max_range)
    r = fit_report(data, cur)

    print(f"matched objects used: {r['n']} (gt {a.min_range:g}-{a.max_range:g} m), "
          f"predictions made with box_scale={cur:g}")
    print("factor k = median(gt range / raw range) per scene (k > 1: estimates too short):")
    for s, v in r["per_scene"].items():
        print(f"  {s:<24} n={v['n']:<5} k={v['k']:.3f}")
    print(f"pooled k = {r['k_pooled']:.3f}  ->  recommended box_scale = {r['recommended_scale']:.3f}")
    if r["loso"]:
        print("\nleave-one-scene-out (fit on the other scenes, apply to the held-out one; raw fused range):")
        for row in r["loso"]:
            print(f"  held-out {row['scene']:<20} k_train={row['k_train']:.3f}")
            print(f"      before: {_row(row['before'])}")
            print(f"      after : {_row(row['after'])}")
    else:
        print("\nonly one scene: no held-out check is possible, treat the factor as a rough estimate")
    print("\nTo use it, set in configs/config.yaml:")
    print("  distance:\n    size_method:\n      box_scale: " + f"{r['recommended_scale']:.3f}")
    print("then re-run run_samples + evaluate_dataset. This is a geometry sanity check, not an acceptance test.")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(r, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
