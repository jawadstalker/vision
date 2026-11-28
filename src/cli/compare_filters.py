"""Compare temporal filters (none / median / EMA / Kalman variants) on saved predictions.

    python -m src.cli.compare_filters --gt data\\gt --pred outputs\\preds
    python -m src.cli.compare_filters --gt data\\gt_test1.csv --pred outputs\\predictions.csv --track-id 1
Run it on VALIDATION videos only; then freeze the chosen filter in config.yaml (distance.filter).
Needs prediction csv files that contain the `support` column (written by this version).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import load_config
from ..evaluation.filter_compare import (collect_single_target, evaluate_filters,
                                         evaluate_sequences)
from ..evaluation.match_eval import DEFAULT_BANDS


def _bands(text: str):
    return tuple(tuple(int(v) for v in b.split("-")) for b in text.split(","))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, default=Path("data/gt"),
                    help="folder of multi-object gt csv files, OR one single-target csv (t,distance_m)")
    ap.add_argument("--pred", type=Path, default=Path("outputs/preds"),
                    help="folder of prediction csv files, OR one predictions.csv (single target)")
    ap.add_argument("--track-id", type=int, default=None, help="single-target mode only")
    ap.add_argument("--video", action="append", default=[])
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--bands", type=_bands, default=DEFAULT_BANDS)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    fcfg = cfg.get("distance", {}).get("filter")
    if a.gt.is_file():
        if a.track_id is None or not a.pred.is_file():
            raise SystemExit("Single-target mode: --gt file, --pred file and --track-id are required")
        rep = evaluate_sequences(collect_single_target(a.gt, a.pred, a.track_id), a.bands,
                                 filter_cfg=fcfg)
    else:
        rep = evaluate_filters(a.gt, a.pred, a.video or None, a.iou, a.bands, filter_cfg=fcfg)
    ranked = sorted(rep.items(), key=lambda kv: kv[1]["overall"].get("mape_pct", float("inf")))
    band_names = list(next(iter(rep.values()))["bands"])
    print(f"{'filter':<12}{'n':>7}{'MAPE%':>8}{'bias%':>8}" + "".join(f"{b:>14}" for b in band_names))
    for name, r in ranked:
        o = r["overall"]
        if o.get("n", 0) == 0:
            print(f"{name:<12} no samples")
            continue
        cells = "".join(
            f"{r['bands'][b]['mape_pct']:>14.2f}" if r["bands"][b].get("n") else f"{'-':>14}"
            for b in band_names)
        print(f"{name:<12}{o['n']:>7}{o['mape_pct']:>8.2f}{o['bias_pct']:>+8.2f}{cells}")
    print("\n(per-band columns are MAPE %). Pick on Validation, then freeze before Test.")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
