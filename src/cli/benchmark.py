"""Measure FPS and per-frame latency.

    python -m src.cli.benchmark --video data\\test1.mp4 --weights yolov8s.pt --max-frames 200
    python -m src.cli.benchmark --video data\\test1.mp4 --no-detector     # distance module only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from ..config import load_config
from ..evaluation.benchmark import FixedBackend, benchmark_frames
from ..pipeline import build_pipeline


def _frames(path: Path, max_frames: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    try:
        n = 0
        while n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
            n += 1
    finally:
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--no-detector", action="store_true")
    ap.add_argument("--stabilize", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    pipe = build_pipeline(cfg, a.weights, stabilize=True if a.stabilize else None,
                          backend=FixedBackend(_calib_size(cfg)) if a.no_detector else None)
    r = benchmark_frames(pipe, _frames(a.video, a.max_frames), a.warmup)
    ok = lambda b: "OK" if b else "BELOW TARGET"  # noqa: E731
    print(f"frames measured : {r['frames']} (after {a.warmup} warm-up)")
    print(f"FPS (mean)      : {r['fps_mean']:.1f}   target >= 5      [{ok(r['meets_fps_target'])}]")
    print(f"latency / frame : mean {r['latency_ms_mean']:.0f} ms, p50 {r['latency_ms_p50']:.0f}, "
          f"p95 {r['latency_ms_p95']:.0f}, max {r['latency_ms_max']:.0f} ms   "
          f"target p95 < 2000 ms [{ok(r['meets_latency_target'])}]")
    print(f"  detection+tracking : {r['detect_track_ms_mean']:.1f} ms / frame")
    print(f"  distance + rest    : {r['distance_and_rest_ms_mean']:.1f} ms / frame")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(r, indent=2), encoding="utf-8")


def _calib_size(cfg: dict):
    from ..calibration.camera_model import CameraCalib
    return CameraCalib.load(cfg["paths"]["calibration"]).image_size


if __name__ == "__main__":
    main()
