"""Rank candidate confidence features by how well they predict |relative error| (per scene + pooled).

  python -m src.cli.screen_features --gt data/gt_all --pred outputs/preds_all_kh --video a --video b ...

rho > 0: larger value -> larger error (use inverted); rho < 0: larger value -> smaller error.
Only features with the SAME sign in every scene (stable=yes) are candidates for the confidence index.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..evaluation.feature_screen import collect_features, screen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, default=Path("data/gt"))
    ap.add_argument("--pred", type=Path, default=Path("outputs/preds"))
    ap.add_argument("--video", action="append", default=[])
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-range", type=float, default=50.0)
    ap.add_argument("--max-range", type=float, default=500.0)
    a = ap.parse_args()
    data = collect_features(a.gt, a.pred, a.video or None, a.iou, a.min_range, a.max_range)
    if not data:
        raise SystemExit("no matched objects; check --gt/--pred/--video")
    scenes = sorted(data)
    print("matched samples: " + ", ".join(f"{s}={len(data[s]['err'])}" for s in scenes))
    print(f"{'feature':<16}" + "".join(f"{s[-9:]:>11}" for s in scenes) + f"{'pooled':>9}  stable")
    for r in screen(data):
        print(f"{r['feature']:<16}" + "".join(f"{r['per_scene'][s]:>+11.2f}" for s in scenes)
              + f"{r['pooled']:>+9.2f}  {'yes' if r['stable'] else 'no'}")


if __name__ == "__main__":
    main()
