"""Evaluate predictions against ground truth for one target track.

    python -m src.cli.evaluate --gt data/gt_test1.csv --pred outputs/predictions.csv \
        --track-id 1 [--json outputs/report.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..evaluation.evaluate import evaluate


def _line(name: str, s: dict) -> str:
    if s.get("n", 0) == 0:
        return f"  {name:<10} no samples"
    return (f"  {name:<10} n={s['n']:<5} MAPE={s['mape_pct']:.2f}%  median={s['median_ape_pct']:.2f}%  "
            f"MAE={s['mae_m']:.2f} m  bias={s['bias_pct']:+.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--track-id", type=int, required=True)
    ap.add_argument("--tol", type=float, default=0.1, help="max time gap (s) when matching")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    rep = evaluate(args.gt, args.pred, args.track_id, tol_s=args.tol)
    print(f"GT rows: {rep['gt_rows']} | valid rate: {rep['valid_rate'] * 100:.1f}%")
    print(_line("filtered", rep["filtered"]))
    print(_line("raw fused", rep["raw_fused"]))
    for band, s in rep["bands_filtered"].items():
        print(_line(band, s))
    if "confidence" in rep:
        c = rep["confidence"]
        print(f"  confidence vs error: Spearman={c['spearman']:+.2f} (want > 0)")
        for b in c["bins"]:
            print(f"    bin {b['bin']} conf~{b['conf_mean']:.2f} -> MAPE {b['mape_pct']:.2f}%")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
