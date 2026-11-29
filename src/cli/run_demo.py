"""Run the full pipeline on a video.

    python -m src.cli.run_demo --video data/test1.mp4 --out outputs/demo.mp4 \
        --csv outputs/predictions.csv [--weights runs/detect/train/weights/best.pt]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ..config import load_config
from ..evaluation.records import PredictionWriter
from ..pipeline import build_pipeline
from ..visualization.draw import draw_frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/demo.mp4"))
    ap.add_argument("--csv", type=Path, default=Path("outputs/predictions.csv"))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--stabilize", action="store_true",
                    help="camera-shake compensation (fixed camera only)")
    ap.add_argument("--stabilize-ref", type=Path, default=None,
                    help="image = zero-shake reference (the frame used for marker calibration)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pipe = build_pipeline(cfg, args.weights, stabilize=True if args.stabilize else None,
                          stabilize_ref=args.stabilize_ref)

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer, n = None, 0
    with PredictionWriter(args.csv) as rec:
        for frame, result in pipe.run_video(args.video, args.max_frames):
            rec.write(result)
            vis = draw_frame(frame, result)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (w, h))
            writer.write(vis)
            n += 1
            if n % 50 == 0:
                print(f"{n} frames...")
    if writer is not None:
        writer.release()
    print(f"Done: {n} frames\n  video -> {args.out}\n  csv   -> {args.csv}")


if __name__ == "__main__":
    main()
