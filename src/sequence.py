"""Run the distance pipeline on image sequences described by samples.jsonl.

Two detection sources:
  * oracle : boxes/ids taken from the ground-truth csv (optionally with pixel noise and
             dropped detections). Evaluates the DISTANCE part (size method, fusion,
             filter, confidence) in isolation from detector quality.
  * yolo   : the real detector + ByteTrack (needs ultralytics + weights).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .calibration.camera_model import CameraCalib
from .detection.tracker import TrackedDetection, TrackerBackend, iou_xyxy
from .distance.estimator import DistanceEstimator
from .pipeline import DistancePipeline, FrameResult


def load_samples(path: str | Path) -> dict[str, list[dict]]:
    videos: dict[str, list[dict]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                videos.setdefault(s["video"], []).append(s)
    for v in videos.values():
        v.sort(key=lambda s: int(s["frame"]))
    return videos


def calib_from_sample(s: dict, camera_height_m: float = 0.0, pitch_deg: float = 0.0) -> CameraCalib:
    """Camera model of a sample. Height 0 => ground-plane method is OFF (size method only):
    the road is not flat/level for a moving vehicle, so it is opt-in."""
    dist = s.get("dist") or [0.0] * 5
    return CameraCalib(tuple(s["image_size"]), np.array(s["K"], float), np.array(dist, float),
                       height_m=camera_height_m, pitch_deg=pitch_deg)


def read_image(path: str | Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


class OracleBackend:
    """Detections from ground truth. obj_id becomes a stable integer track id."""

    def __init__(self, gt_csv: str | Path, noise_px: float = 0.0, drop_prob: float = 0.0,
                 conf: float = 0.9, seed: int = 0):
        self.noise_px, self.drop_prob, self.conf = noise_px, drop_prob, conf
        self.rng = np.random.default_rng(seed)
        rows = []
        with open(gt_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ids = sorted({r["obj_id"] for r in rows})
        hs: dict[str, list[float]] = {}
        for r in rows:
            try:
                hs.setdefault(r["obj_id"], []).append(float(r["height_m"]))
            except (KeyError, ValueError):
                pass
        if "" in ids:
            raise ValueError("Oracle mode needs an obj_id for every ground-truth object")
        self.id_map = {o: i + 1 for i, o in enumerate(ids)}
        # real height of every object (median over its frames), when the gt file has `height_m`
        self.heights = {self.id_map[o]: float(np.median(v)) for o, v in hs.items() if v}
        self.by_frame: dict[int, list[tuple[int, np.ndarray]]] = {}
        for r in rows:
            box = np.array([float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])])
            self.by_frame.setdefault(int(r["frame"]), []).append((self.id_map[r["obj_id"]], box))

    def match_height(self, frame_idx: int, bbox, iou_thr: float = 0.5) -> float | None:
        """True height (m) of the gt object that a detected box overlaps most (IoU >= iou_thr), else None."""
        best, height = iou_thr, None
        for tid, box in self.by_frame.get(frame_idx, []):
            v = iou_xyxy(bbox, box)
            if v >= best and tid in self.heights:
                best, height = v, self.heights[tid]
        return height

    def detections(self, frame_idx: int) -> list[TrackedDetection]:
        out = []
        for tid, box in self.by_frame.get(frame_idx, []):
            if self.drop_prob > 0 and self.rng.random() < self.drop_prob:
                continue
            b = box + (self.rng.normal(0.0, self.noise_px, 4) if self.noise_px > 0 else 0.0)
            out.append(TrackedDetection(tid, tuple(float(v) for v in b), self.conf, 0))
        return out


class _NoBackend:
    def process(self, frame):  # pragma: no cover
        raise RuntimeError("no detector configured")


def run_sequence(samples: list[dict], estimator: DistanceEstimator, *,
                 oracle: OracleBackend | None = None,
                 backend: TrackerBackend | None = None,
                 object_heights: bool = False,
                 gt_heights: OracleBackend | None = None) -> Iterator[FrameResult]:
    """object_heights (oracle only): give every object its TRUE height instead of one assumed
    height. This models the intended use case (a target whose height is known, e.g. one car model).
    gt_heights (real detector only): the same idea for detected boxes: each box takes the true height of the
    gt object it overlaps (IoU >= 0.5); boxes that overlap no gt object (false positives) keep the assumed height."""
    if (oracle is None) == (backend is None):
        raise ValueError("Give exactly one of oracle or backend")
    if gt_heights is not None and (backend is None or not gt_heights.heights):
        raise ValueError("gt_heights needs a real detector backend and a gt file with a height_m column")
    if object_heights and (oracle is None or not oracle.heights):
        raise ValueError("object_heights needs oracle mode and a gt file with a height_m column")
    pipe = DistancePipeline(backend or _NoBackend(), estimator)
    for s in samples:
        idx, t = int(s["frame"]), float(s["t"])
        if oracle is not None:
            yield pipe.process_detections(oracle.detections(idx), idx, t, None,
                                          heights=oracle.heights if object_heights else None)
        else:
            hf = None if gt_heights is None else (lambda d, i=idx: gt_heights.match_height(i, d.bbox))
            yield pipe.process_frame(read_image(s["image"]), idx, t, height_for=hf)
