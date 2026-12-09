"""Suggest the horizon band (detection.roi) from the ground-truth boxes of the far cars.

    python -m src.cli.suggest_roi --samples data/samples.jsonl --gt data/gt --min-range 50 --max-range 500

Prints, per video and for the union, the rows (as fractions of the image height) that contain the boxes of cars
in the given range, with a margin. Use VALIDATION scenes only. The band is cut by rows only (x = 0..1); a box cut
by the band edge is dropped by the detector backend, so keep a margin of at least one car height.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..sequence import load_samples


def band_for_video(gt_csv: Path, image_h: int, min_range: float, max_range: float,
                   margin: float = 0.05, q: float = 0.01) -> tuple[float, float, int] | None:
    y1, y2 = [], []
    with open(gt_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rng = float(r["range_m"])
            if min_range <= rng <= max_range:
                y1.append(float(r["y1"])); y2.append(float(r["y2"]))
    if not y1:
        return None
    top = float(np.quantile(y1, q)) / image_h
    bottom = float(np.quantile(y2, 1 - q)) / image_h
    return max(0.0, top - margin), min(1.0, bottom + margin), len(y1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--gt", type=Path, default=Path("data/gt"))
    ap.add_argument("--min-range", type=float, default=50.0)
    ap.add_argument("--max-range", type=float, default=500.0)
    ap.add_argument("--margin", type=float, default=0.05, help="extra rows above and below, fraction of the height")
    ap.add_argument("--video", action="append", default=[])
    a = ap.parse_args()

    videos = load_samples(a.samples)
    names = a.video or sorted(videos)
    tops, bottoms = [], []
    for v in names:
        gt = a.gt / f"{v}.csv"
        if v not in videos or not gt.exists():
            print(f"{v}: [SKIPPED] no samples or no gt csv")
            continue
        res = band_for_video(gt, int(videos[v][0]["image_size"][1]), a.min_range, a.max_range, a.margin)
        if res is None:
            print(f"{v}: no objects in {a.min_range:g}-{a.max_range:g} m")
            continue
        t, b, n = res
        tops.append(t); bottoms.append(b)
        print(f"{v:<40} n={n:<5} rows {t:.3f} - {b:.3f}  (height share {b - t:.2f})")
    if tops:
        t, b = min(tops), max(bottoms)
        print(f"\nunion band: y {t:.3f} - {b:.3f}  (share {b - t:.2f} of the frame height)")
        print(f"use:  --roi 0,{t:.3f},1,{b:.3f}   or in configs/config.yaml  detection.roi: [0, {t:.3f}, 1, {b:.3f}]")
        print("a larger imgsz (e.g. 2560) is what makes the band useful; check recall per band afterwards")


if __name__ == "__main__":
    main()
