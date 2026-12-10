"""Split the raw distance error into 'between tracks' (constant per object) and 'within a track' (jitter).

    python -m src.cli.error_structure --gt data/gt --pred outputs/preds_yolo_kh --video a --video b

Reading the result:
  * between share high (say > 0.7): the error is a constant offset per object; temporal filters cannot remove it.
    Look at per-object information instead (box height, calibration, height of the target).
  * within share high and lag-1 autocorrelation of the residual low: it is jitter; smoothing should help
    (then check compare_filters: a filter that lags behind a closing car adds its own bias).
Use VALIDATION scenes only. Tracks shorter than --min-len matched samples are ignored.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..evaluation.error_structure import collect_all, error_structure


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, default=Path("data/gt"))
    ap.add_argument("--pred", type=Path, default=Path("outputs/preds"))
    ap.add_argument("--video", action="append", default=[])
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--min-range", type=float, default=50.0)
    ap.add_argument("--max-range", type=float, default=500.0)
    a = ap.parse_args()
    r = error_structure(collect_all(a.gt, a.pred, a.video or None, a.iou), a.min_len, a.min_range, a.max_range)
    print(f"{r['tracks']} tracks, {r['n']} matched samples (raw fused range, gt {a.min_range:g}-{a.max_range:g} m)")
    print(f"rms relative error: total {r['rms_total_pct']:.1f} %  =  between tracks {r['rms_between_pct']:.1f} %  "
          f"+  within a track {r['rms_within_pct']:.1f} %  (combined in quadrature)")
    print(f"share of the squared error that is BETWEEN tracks: {r['between_share']:.2f}")
    print(f"lag-1 autocorrelation of the within-track residual: {r['lag1_autocorr']:+.2f} "
          "(near 0 = jitter, near +1 = slow drift; short tracks bias it slightly negative)")


if __name__ == "__main__":
    main()
