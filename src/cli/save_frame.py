"""Save one frame of a video as an image (e.g. the reference frame for shake compensation).

    python -m src.cli.save_frame --video data\\static.mp4 --time 2.0 --out data\\ref.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ..data.marking import load_frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--time", type=float, default=0.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    frame = load_frame(a.video, a.time)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(a.out.suffix or ".png", frame)
    if not ok:
        raise SystemExit(f"Cannot encode {a.out}")
    buf.tofile(str(a.out))
    print(f"saved {frame.shape[1]}x{frame.shape[0]} frame -> {a.out}")


if __name__ == "__main__":
    main()
