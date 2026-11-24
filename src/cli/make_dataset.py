"""Build the YOLO dataset (split by video) from data/labeled.

    python -m src.cli.make_dataset --labeled data/labeled --out data/yolo
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..data.dataset import SPLITS, build_yolo_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", type=Path, default=Path("data/labeled"))
    ap.add_argument("--out", type=Path, default=Path("data/yolo"))
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15),
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rep = build_yolo_dataset(a.labeled, a.out, tuple(a.ratios), seed=a.seed)
    for s in SPLITS:
        c = rep["splits"][s]
        vids = sorted(v for v, k in rep["assignment"].items() if k == s)
        print(f"{s:<5} {c['videos']} videos, {c['images']} images  {vids}")
    if rep["unlabeled_skipped"]:
        print(f"[note] {rep['unlabeled_skipped']} images without a label file were skipped")
    print(f"\ndataset.yaml -> {a.out / 'dataset.yaml'}\n"
          f"Split assignment is frozen in {a.out / 'split_manifest.json'} "
          "(new videos never move existing ones).")


if __name__ == "__main__":
    main()
