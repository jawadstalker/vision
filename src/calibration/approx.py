"""Quick, APPROXIMATE calibration for first tests (no chessboard needed).

Builds a pinhole camera from the video resolution and the horizontal field of view
(or focal length in pixels). Lens distortion is assumed zero.

    python -m src.calibration.approx --video data/test1.mp4 --hfov 70
    python -m src.calibration.approx --width 1920 --height 1080 --focal-px 1500 \
        --camera-height 6.2 --pitch 3

Without --camera-height only the size method runs (the ground-plane method needs the
camera height and pitch). Replace this file with a real calibration for real accuracy.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .camera_model import CameraCalib


def approx_calib(width: int, height: int, hfov_deg: float | None = None,
                 focal_px: float | None = None, camera_height_m: float = 0.0,
                 pitch_deg: float = 0.0) -> CameraCalib:
    if (hfov_deg is None) == (focal_px is None):
        raise ValueError("Give exactly one of hfov_deg or focal_px")
    f = focal_px if focal_px is not None else (width / 2) / np.tan(np.deg2rad(hfov_deg) / 2)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)
    return CameraCalib((width, height), K, np.zeros(5), height_m=camera_height_m,
                       pitch_deg=pitch_deg, extra={"approximate": True})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, help="read resolution from this video")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--hfov", type=float, help="horizontal field of view in degrees")
    ap.add_argument("--focal-px", type=float, help="focal length in pixels")
    ap.add_argument("--camera-height", type=float, default=0.0, help="meters; 0 = size method only")
    ap.add_argument("--pitch", type=float, default=0.0, help="degrees, positive = looking down")
    ap.add_argument("--out", type=Path, default=Path("configs/calibration.yaml"))
    a = ap.parse_args()

    if a.video:
        cap = cv2.VideoCapture(str(a.video))
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {a.video}")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    elif a.width and a.height:
        w, h = a.width, a.height
    else:
        raise SystemExit("Give --video or both --width and --height")

    c = approx_calib(w, h, a.hfov, a.focal_px, a.camera_height, a.pitch)
    c.save(a.out)
    print(f"Saved approximate calibration -> {a.out}")
    print(f"  resolution {w}x{h}, fx=fy={c.fx:.1f}px")
    print("  ground-plane method:", "ON" if c.height_m > 0 else "OFF (no camera height)")


if __name__ == "__main__":
    main()
