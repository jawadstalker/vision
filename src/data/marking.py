"""Helpers for the interactive ground-marker tool (kept GUI-free so they can be tested)."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


def zoom_to_image_coords(mx: float, my: float, x0: int, y0: int, zoom: int) -> tuple[float, float]:
    """Click in an enlarged (nearest-neighbour) crop -> original image coordinates.

    OpenCV puts the CENTER of pixel i at coordinate i, while an enlarged pixel spans
    [i*zoom, (i+1)*zoom), hence the -0.5.
    """
    return x0 + mx / zoom - 0.5, y0 + my / zoom - 0.5


def save_markers(path: str | Path, markers: list[tuple[float, float, float]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["u", "v", "distance_m"])
        for u, v, d in markers:
            w.writerow([f"{u:.2f}", f"{v:.2f}", f"{d:.3f}"])


def load_frame(source: Path, time_s: float | None = None) -> np.ndarray:
    """An image file, or one frame of a video at `time_s` seconds."""
    source = Path(source)
    if source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        img = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {source}")
        return img
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {source}")
    if time_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Could not read a frame at t={time_s}s from {source}")
    return frame
