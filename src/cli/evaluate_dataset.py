"""Evaluate predictions on a dataset (multi-object, matched by IoU) per distance band.

    python -m src.cli.evaluate_dataset --gt data/gt --pred outputs/preds
    python -m src.cli.evaluate_dataset --gt data/gt --pred outputs/preds --bands 0-100,100-250,250-500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..evaluation.match_eval import DEFAULT_BANDS, evaluate_dataset


def _bands(text: str):
    return tuple(tuple(int(v) for v in b.split("-")) for b in text.split(","))


def _row(name: str, s: dict) -> str:
    if s.get("n", 0) == 0:
        return f"{name:<10} no samples"
    return (f"{name:<10} n={s['n']:<6} MAPE={s['mape_pct']:6.2f}%  median={s['median_ape_pct']:6.2f}%  "
            f"MAE={s['mae_m']:7.2f} m  bias={s['bias_pct']:+6.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, default=Path("data/gt"))
    ap.add_argument("--pred", type=Path, default=Path("outputs/preds"))
    ap.add_argument("--video", action="append", default=[])
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--bands", type=_bands, default=DEFAULT_BANDS)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    r = evaluate_dataset(a.gt, a.pred, a.video or None, a.iou, a.bands)
    print(f"videos: {len(r['videos'])} | GT objects: {r['n_gt']} | recall: {r['recall'] * 100:.1f}% | "
          f"false positives: {r['false_positives']} | valid range on matched: "
          f"{r['valid_rate_of_matched'] * 100:.1f}%")
    print(_row("filtered", r["filtered"]))
    print(_row("raw fused", r["raw_fused"]))
    if "p90_ape_pct" in r:
        print(f"90% of errors are below {r['p90_ape_pct']:.1f}%")
    print("\nper distance band (recall = share of GT objects the detector found):")
    for name, b in r["bands"].items():
        rec = "n/a" if b["recall"] is None else f"{b['recall'] * 100:5.1f}%"
        print(f"  {name:<10} GT={b['n_gt']:<6} recall={rec}")
        print("    " + _row("filtered", b["filtered"]))
    if "confidence" in r:
        c = r["confidence"]
        print(f"\nconfidence vs error: Spearman={c['spearman']:+.2f} (want clearly > 0)")
        for b in c["bins"]:
            print(f"  bin {b['bin']}: conf~{b['conf_mean']:.2f} -> MAPE {b['mape_pct']:.2f}%")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(r, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
