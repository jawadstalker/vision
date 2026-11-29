"""Tune the confidence-index weights on VALIDATION predictions.

Multi-object dataset (gt/pred folders):
    python -m src.cli.tune_confidence --gt data\\gt --pred outputs\\preds
Own recordings (repeat --single for every validation video; track id from the output video):
    python -m src.cli.tune_confidence --single data\\gt_a.csv outputs\\pred_a.csv 1 --single data\\gt_b.csv outputs\\pred_b.csv 1 --single ...

It only PRINTS/SAVES a suggestion (outputs/confidence_tuned.yaml). Copy it into
configs/config.yaml (confidence: ...) yourself, and only if the cross-validated gain is real.
NEVER run this on Test videos.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from ..config import load_config
from ..confidence.confidence import geometric_score
from ..evaluation.tune_confidence import (rows_from_multi, rows_from_single, suggest_thresholds,
                                          tune, weights_from_cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, default=Path("data/gt"))
    ap.add_argument("--pred", type=Path, default=Path("outputs/preds"))
    ap.add_argument("--single", nargs=3, action="append", default=[],
                    metavar=("GT_CSV", "PRED_CSV", "TRACK_ID"))
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--high-target", type=float, default=0.10, help="max mean |error| of 'high'")
    ap.add_argument("--medium-target", type=float, default=0.20)
    ap.add_argument("--out", type=Path, default=Path("outputs/confidence_tuned.yaml"))
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.single:
        rows = [rows_from_single(Path(g), Path(p), int(t), name=Path(p).stem)
                for g, p, t in a.single]
    else:
        rows = rows_from_multi(a.gt, a.pred)
    if not rows:
        raise SystemExit("No usable rows (need predictions with factor columns and ground truth)")

    base = weights_from_cfg(cfg)
    res = tune(rows, base, maxiter=a.maxiter)
    print(f"videos: {len(rows)} | samples: {res['n']}")
    print(f"Spearman(confidence, -error):  current weights {res['baseline_rho']:+.3f} | "
          f"tuned (train) {res['train_rho']:+.3f}")
    if res["cv_rho"] is None:
        print("[warn] fewer than 3 videos: no cross-validation, the gain may be over-fitting")
    else:
        print(f"  leave-one-video-out: tuned {res['cv_rho']:+.3f} vs current {res['cv_baseline_rho']:+.3f}"
              f"  ->  {'ADOPT' if res['adopt'] else 'keep the current weights'}")

    w = np.array(list(res["weights"].values()))
    F = np.concatenate([r.F for r in rows])
    err = np.concatenate([r.err for r in rows])
    th = suggest_thresholds(geometric_score(F, w), err, a.high_target, a.medium_target)
    print("\nsuggested weights:", {k: round(v, 2) for k, v in res["weights"].items()})
    print("suggested level thresholds:", th, "(None = target not reachable on this data)")
    if th["level_high"] is not None and th["level_high"] == th["level_medium"]:
        print("[note] every sample already meets both error targets, so both thresholds equal the "
              "lowest score; use stricter --high-target/--medium-target or more varied data")

    snippet = {"confidence": {"weights": {k: round(v, 3) for k, v in res["weights"].items()},
                              **{k: round(v, 3) for k, v in th.items() if v is not None}}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(yaml.safe_dump(snippet, sort_keys=False), encoding="utf-8")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
