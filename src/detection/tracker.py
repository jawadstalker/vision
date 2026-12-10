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


def parse_ultralytics_result(result, offset: tuple[float, float] = (0.0, 0.0),
                             id_start: int | None = None) -> list[TrackedDetection]:
    """Ultralytics `Results` -> list of TrackedDetection (only boxes that have a track id).

    offset = (dx, dy) is added to the boxes (the position of a cropped image inside the full frame).
    id_start: detect-only mode (no tracker): give every box a fresh id id_start, id_start+1, ..."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    if getattr(boxes, "id", None) is None and id_start is None:
        return []
    dx, dy = offset
    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    conf = _to_numpy(boxes.conf).reshape(-1)
    cls = _to_numpy(boxes.cls).reshape(-1)
    ids = (np.arange(id_start, id_start + len(xyxy)) if id_start is not None
           else _to_numpy(boxes.id).reshape(-1))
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


def iou_xyxy(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class IoUAssociator:
    """Greedy IoU association for SPARSE samples (frames far apart in time).

    ByteTrack confirms a new object only after a second matching frame, which loses cars when the samples are
    0.2 s apart. Here an object gets its id on the first frame it is seen; a box is matched to the previous box
    of a track by IoU (best pairs first, one-to-one); a track is forgotten after `max_missed` calls without a
    match. Use it for evaluation on sparse samples; on a continuous video ByteTrack is the better choice."""

    def __init__(self, iou_thr: float = 0.3, max_missed: int = 3):
        self.iou_thr, self.max_missed = iou_thr, max_missed
        self.tracks: dict[int, list] = {}          # id -> [last bbox, calls without a match]
        self._next = 0

    def update(self, dets: list[TrackedDetection]) -> list[TrackedDetection]:
        old = list(self.tracks)
        pairs = sorted(((iou_xyxy(d.bbox, self.tracks[t][0]), i, t)
                        for i, d in enumerate(dets) for t in old), reverse=True)
        assign: dict[int, int] = {}
        used_t: set[int] = set()
        for v, i, t in pairs:
            if v < self.iou_thr:
                break
            if i not in assign and t not in used_t:
                assign[i] = t
                used_t.add(t)
        out = []
        for i, d in enumerate(dets):
            tid = assign.get(i)
            if tid is None:
                tid, self._next = self._next, self._next + 1
            self.tracks[tid] = [d.bbox, 0]
            out.append(TrackedDetection(tid, d.bbox, d.conf, d.cls))
        for t in old:
            if t not in used_t:
                self.tracks[t][1] += 1
                if self.tracks[t][1] > self.max_missed:
                    del self.tracks[t]
        return out


TRACKING_MODES = ("bytetrack", "none", "iou")


class UltralyticsByteTrack:
    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.25, iou: float = 0.7,
                 classes: list[int] | None = None, device: str | None = None,
                 tracker: str = "bytetrack.yaml", roi: Sequence[float] | None = None,
                 edge_px: float = 3.0, model=None, tracking: str = "bytetrack",
                 assoc_iou: float = 0.3, assoc_max_missed: int = 3):
        """roi: optional horizon band (x0, y0, x1, y1) as fractions of the frame; the detector only sees it.
        model: inject an already-built model (tests); default loads `weights` with ultralytics.
        tracking: 'bytetrack' (Ultralytics ByteTrack; for continuous video), 'iou' (IoUAssociator; for sparse
        samples) or 'none' (detector only, every box gets a new id in every frame; measures the detector's own
        recall, the temporal filter is meaningless then)."""
        if tracking not in TRACKING_MODES:
            raise ValueError(f"tracking must be one of {TRACKING_MODES}, got {tracking!r}")
        self.weights, self.tracking, self._next_id = weights, tracking, 0
        self.assoc = IoUAssociator(assoc_iou, assoc_max_missed) if tracking == "iou" else None
        self._assoc_args = (assoc_iou, assoc_max_missed)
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

    def _run(self, img: np.ndarray, offset: tuple[float, float]) -> list[TrackedDetection]:
        if self.tracking == "bytetrack":
            res = self.model.track(img, **self.kw)[0]
            return parse_ultralytics_result(res, offset)
        kw = {k: v for k, v in self.kw.items() if k not in ("tracker", "persist")}
        dets = parse_ultralytics_result(self.model.predict(img, **kw)[0], offset, id_start=self._next_id)
        self._next_id += len(dets)
        return dets

    def process(self, frame: np.ndarray) -> list[TrackedDetection]:
        if self.roi is None:
            dets = self._run(frame, (0.0, 0.0))
        else:
            h, w = frame.shape[:2]
            rect = roi_pixels(self.roi, w, h)
            x0, y0, _, _ = rect
            dets = drop_roi_cut(self._run(np.ascontiguousarray(frame[y0:rect[3], x0:rect[2]]), (x0, y0)),
                                rect, (h, w), self.edge_px)
        return self.assoc.update(dets) if self.assoc is not None else dets

    def reset(self) -> None:
        """Forget all tracks (call between unrelated videos)."""
        self._next_id = 0
        if self.assoc is not None:
            self.assoc = IoUAssociator(*self._assoc_args)
        if self.tracking == "bytetrack":
            from ultralytics import YOLO

            self.model = YOLO(self.weights)
