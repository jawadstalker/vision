"""Detection + tracking backend (Ultralytics YOLO with built-in ByteTrack).

The rest of the pipeline only depends on `TrackerBackend`, so another detector or
tracker can be plugged in (and tests can use a fake one).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TrackedDetection:
    track_id: int
    bbox: tuple[float, float, float, float]   # x1, y1, x2, y2 in raw pixels
    conf: float
    cls: int


class TrackerBackend(Protocol):
    def process(self, frame: np.ndarray) -> list[TrackedDetection]: ...


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


def parse_ultralytics_result(result) -> list[TrackedDetection]:
    """Ultralytics `Results` -> list of TrackedDetection (only boxes that have a track id)."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "id", None) is None:
        return []
    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    conf = _to_numpy(boxes.conf).reshape(-1)
    cls = _to_numpy(boxes.cls).reshape(-1)
    ids = _to_numpy(boxes.id).reshape(-1)
    return [
        TrackedDetection(int(i), tuple(float(v) for v in b), float(c), int(k))
        for i, b, c, k in zip(ids, xyxy, conf, cls)
    ]


class UltralyticsByteTrack:
    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.25, iou: float = 0.7,
                 classes: list[int] | None = None, device: str | None = None,
                 tracker: str = "bytetrack.yaml"):
        from ultralytics import YOLO  # lazy: tests and calibration do not need it

        self.weights = weights
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=device,
                       tracker=tracker, persist=True, verbose=False)
        self.model = YOLO(weights)

    def process(self, frame: np.ndarray) -> list[TrackedDetection]:
        results = self.model.track(frame, **self.kw)
        return parse_ultralytics_result(results[0])

    def reset(self) -> None:
        """Forget all tracks (call between unrelated videos)."""
        from ultralytics import YOLO

        self.model = YOLO(self.weights)
