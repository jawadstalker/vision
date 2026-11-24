"""Sample frames from videos for labeling.

Output layout (one folder per video, so splits can be made per video):
    data/labeled/<video_stem>/images/<video_stem>_<frame:06d>.jpg
Put YOLO label files (same stem, .txt) in data/labeled/<video_stem>/labels/.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def _sharpness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _save_jpg(path: Path, frame: np.ndarray, quality: int) -> None:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    buf.tofile(str(path))          # works with non-ASCII Windows paths (cv2.imwrite does not)


def extract_frames(video: Path, labeled_root: Path, every_sec: float = 1.0,
                   max_frames: int | None = None, min_sharpness: float = 0.0,
                   jpg_quality: int = 95) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    step = max(int(round(every_sec * fps)), 1)

    img_dir = labeled_root / video.stem / "images"
    (labeled_root / video.stem / "labels").mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    saved, idx = 0, 0
    try:
        while max_frames is None or saved < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0 and (min_sharpness <= 0 or _sharpness(frame) >= min_sharpness):
                _save_jpg(img_dir / f"{video.stem}_{idx:06d}.jpg", frame, jpg_quality)
                saved += 1
            idx += 1
    finally:
        cap.release()
    return saved
