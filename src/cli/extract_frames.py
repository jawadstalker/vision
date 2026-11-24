"""Sample frames for labeling.

    python -m src.cli.extract_frames --dir data/raw --every-sec 1
    python -m src.cli.extract_frames --video data/raw/a.mp4 --video data/raw/b.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..data.frames import VIDEO_EXT, extract_frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, action="append", default=[])
    ap.add_argument("--dir", type=Path, help="folder with videos")
    ap.add_argument("--out", type=Path, default=Path("data/labeled"))
    ap.add_argument("--every-sec", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=None, help="per video")
    ap.add_argument("--min-sharpness", type=float, default=0.0,
                    help="skip blurry frames (Laplacian variance); 0 = off")
    a = ap.parse_args()

    videos = list(a.video)
    if a.dir:
        videos += sorted(p for p in a.dir.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit("Give --video or --dir")
    for v in videos:
        n = extract_frames(v, a.out, a.every_sec, a.max_frames, a.min_sharpness)
        print(f"{v.name}: {n} frames -> {a.out / v.stem / 'images'}")
    print("\nNext: label the images (YOLO format, class 0 = car) and save the .txt files in "
          "each video's `labels` folder.")


if __name__ == "__main__":
    main()
