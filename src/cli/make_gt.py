"""Ground-truth distance csv from reference marks.

marks file (header optional, '#' comments allowed):   time,distance_m
    0:05,500
    0:21.5,400
    0:38,300

    python -m src.cli.make_gt --marks data\\marks_test1.csv --out data\\gt_test1.csv --fps 10
If your distances are measured ON THE GROUND from the point under the camera:
    ... --ground-distances --camera-height 6.2 --target-height 1.432
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..data.groundtruth import build_gt, ground_to_range, load_marks, write_gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--marks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-gap", type=float, default=10.0, help="warn above this gap (s)")
    ap.add_argument("--marks-only", action="store_true", help="no interpolation")
    ap.add_argument("--ground-distances", action="store_true")
    ap.add_argument("--camera-height", type=float, default=0.0)
    ap.add_argument("--target-height", type=float, default=1.432)
    a = ap.parse_args()

    t, d = load_marks(a.marks)
    if a.ground_distances:
        if a.camera_height <= 0:
            raise SystemExit("--ground-distances needs --camera-height")
        d = ground_to_range(d, a.camera_height, a.target_height)
    t_out, d_out, warns = build_gt(t, d, a.fps, a.max_gap, not a.marks_only)
    write_gt(a.out, t_out, d_out)
    for w in warns:
        print("[warn]", w)
    print(f"{len(t)} marks -> {len(t_out)} rows -> {a.out}")


if __name__ == "__main__":
    main()
