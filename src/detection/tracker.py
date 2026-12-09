"""Detection + tracking backend (Ultralytics YOLO with built-in ByteTrack).

The rest of the pipeline only depends on `TrackerBackend`, so another detector or
tracker can be plugged in (and tests can use a fake one).

Horizon band (`roi`): far cars occupy a thin band of rows around the horizon. Running the detector on that band
only, with a larger `imgsz`, gives a far car 2-3x more pixels for about the same compute as the whole frame at the
default size. Boxes are mapped back to full-frame pixels, so everything downstream is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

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


def parse_ultralytics_result(result, offset: tuple[float, float] = (0.0, 0.0)) -> list[TrackedDetection]:
    """Ultralytics `Results` -> list of TrackedDetection (only boxes that have a track id).

    offset = (dx, dy) is added to the boxes (the position of a cropped image inside the full frame)."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "id", None) is None:
        return []
    dx, dy = offset
    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    conf = _to_numpy(boxes.conf).reshape(-1)
    cls = _to_numpy(boxes.cls).reshape(-1)
    ids = _to_numpy(boxes.id).reshape(-1)
    return [
        TrackedDetection(int(i), (float(b[0]) + dx, float(b[1]) + dy, float(b[2]) + dx, float(b[3]) + dy),
                         float(c), int(k))
        for i, b, c, k in zip(ids, xyxy, conf, cls)
    ]


def roi_pixels(roi: Sequence[float], width: int, height: int, min_side: int = 32) -> tuple[int, int, int, int]:
    """roi = (x0, y0, x1, y1) as FRACTIONS of the frame (0..1) -> integer pixel rectangle (x0, y0, x1, y1)."""
    if len(roi) != 4:
        raise ValueError(f"roi needs 4 numbers x0,y0,x1,y1 (fractions of the frame), got {roi}")
    x0, y0, x1, y1 = (float(v) for v in roi)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"roi must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {tuple(roi)}")
    px = (int(round(x0 * width)), int(round(y0 * height)), int(round(x1 * width)), int(round(y1 * height)))
    if px[2] - px[0] < min_side or px[3] - px[1] < min_side:
        raise ValueError(f"roi {tuple(roi)} is smaller than {min_side}px on a {width}x{height} frame")
    return px


def drop_roi_cut(dets: list[TrackedDetection], rect: tuple[int, int, int, int], frame_hw: tuple[int, int],
                 edge_px: float = 3.0) -> list[TrackedDetection]:
    """Remove boxes cut by the TOP or BOTTOM edge of the band (their height is wrong). Edges that are also
    the frame border are left to the size method (it already treats those as clipped)."""
    _, y0, _, y1 = rect
    H = frame_hw[0]
    out = []
    for d in dets:
        cut_top = y0 > 0 and d.bbox[1] <= y0 + edge_px
        cut_bottom = y1 < H and d.bbox[3] >= y1 - edge_px
        if not (cut_top or cut_bottom):
            out.append(d)
    return out


class UltralyticsByteTrack:
    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.25, iou: float = 0.7,
                 classes: list[int] | None = None, device: str | None = None,
                 tracker: str = "bytetrack.yaml", roi: Sequence[float] | None = None,
                 edge_px: float = 3.0, model=None):
        """roi: optional horizon band (x0, y0, x1, y1) as fractions of the frame; the detector only sees it.
        model: inject an already-built model (tests); default loads `weights` with ultralytics."""
        self.weights = weights
        self.roi = tuple(roi) if roi is not None else None
        self.edge_px = edge_px
        if self.roi is not None:
            roi_pixels(self.roi, 4096, 4096)                      # fail early on a bad roi
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=device,
                       tracker=tracker, persist=True, verbose=False)
        if model is None:
            from ultralytics import YOLO  # lazy: tests and calibration do not need it
            model = YOLO(weights)
        self.model = model

    def process(self, frame: np.ndarray) -> list[TrackedDetection]:
        if self.roi is None:
            results = self.model.track(frame, **self.kw)
            return parse_ultralytics_result(results[0])
        h, w = frame.shape[:2]
        rect = roi_pixels(self.roi, w, h)
        x0, y0, x1, y1 = rect
        results = self.model.track(np.ascontiguousarray(frame[y0:y1, x0:x1]), **self.kw)
        dets = parse_ultralytics_result(results[0], offset=(x0, y0))
        return drop_roi_cut(dets, rect, (h, w), self.edge_px)

    def reset(self) -> None:
        """Forget all tracks (call between unrelated videos)."""
        from ultralytics import YOLO

        self.model = YOLO(self.weights)
