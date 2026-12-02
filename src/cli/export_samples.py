"""samples.jsonl (from a dataset adapter) -> YOLO labels + ground-truth distance csv.

    python -m src.cli.export_samples --samples data/samples.jsonl --class car=0
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..datasets.export import convert_samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/labeled"))
    ap.add_argument("--gt", type=Path, default=Path("data/gt"))
    ap.add_argument("--class", dest="classes", action="append", default=[],
                    help="name=id, repeatable (default car=0)")
    ap.add_argument("--min-h-px", type=float, default=6.0)
    ap.add_argument("--min-visibility", type=float, default=0.5)
    ap.add_argument("--max-range", type=float, default=None)
    ap.add_argument("--min-range", type=float, default=None,
                    help="drop objects closer than this (m); the project range starts at 50 m")
    ap.add_argument("--no-copy-images", action="store_true",
                    help="write labels and gt only (enough for oracle runs; saves disk space)")
    a = ap.parse_args()

    class_ids = dict((n, int(i)) for n, i in (c.split("=") for c in a.classes)) or {"car": 0}
    stats = convert_samples(a.samples, a.out, a.gt, class_ids, a.min_h_px,
                            a.min_visibility, a.max_range, copy_images=not a.no_copy_images, min_range_m=a.min_range)
    print(stats)
    print(f"labels -> {a.out}\nground truth -> {a.gt}")


if __name__ == "__main__":
    main()
