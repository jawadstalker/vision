"""Reference vs unstable conditions (light, blur, noise, compression, low resolution, shake).

    python -m src.cli.robustness --video data\\test1.mp4 --gt data\\gt_test1.csv --weights best.pt
    python -m src.cli.robustness --video ... --gt ... --conditions ref,blur:2,blur:4,shake:2 --stabilize

The target track is chosen automatically (longest track with a distance) unless --track-id.
Each condition's predictions are saved to outputs/robustness/<condition>.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import load_config
from ..distance.estimator import DistanceEstimator
from ..evaluation.perturb import DEFAULT_CONDITIONS, make_perturbation
from ..evaluation.robustness import run_condition, summarize_condition
from ..pipeline import DistancePipeline, build_pipeline, make_stabilizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True, help="csv with header t,distance_m")
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    ap.add_argument("--track-id", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--stabilize", action="store_true")
    ap.add_argument("--stabilize-ref", type=Path, default=None,
                    help="zero-shake reference image (implies --stabilize)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/robustness"))
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    base = build_pipeline(cfg, a.weights)
    calib, height = base.estimator.calib, base.estimator.H
    rows = {}
    for spec in [c.strip() for c in a.conditions.split(",") if c.strip()]:
        perturb = make_perturbation(spec, a.seed)
        if hasattr(base.backend, "reset"):
            base.backend.reset()
        pipe = DistancePipeline(base.backend, DistanceEstimator(calib, height, cfg),
                                make_stabilizer(cfg, a.stabilize_ref, calib.image_size)
                                if (a.stabilize or a.stabilize_ref) else None)
        csv_path = a.out_dir / f"{spec.replace(':', '_')}.csv"
        n = run_condition(pipe, a.video, perturb, csv_path, a.max_frames)
        rows[spec] = summarize_condition(a.gt, csv_path, a.track_id)
        print(f"[{spec}] {n} frames done")

    print(f"\n{'condition':<12}{'n':>6}{'valid%':>8}{'MAPE%':>9}{'bias%':>8}{'mean conf':>11}")
    for spec, r in rows.items():
        if not r.get("n"):
            print(f"{spec:<12} no valid samples")
            continue
        print(f"{spec:<12}{r['n']:>6}{r['valid_rate'] * 100:>8.1f}{r['mape_pct']:>9.2f}"
              f"{r['bias_pct']:>+8.2f}{r['mean_confidence']:>11.3f}")
    print("\nA good confidence index drops under degraded conditions where the error grows.")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rows, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
