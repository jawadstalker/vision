"""Video -> detections/tracks -> distance (+ confidence) for every tracked car."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .calibration.camera_model import CameraCalib
from .detection.tracker import TrackerBackend
from .distance.estimator import DistanceEstimator, DistanceOutput


@dataclass(frozen=True)
class TrackResult:
    track_id: int
    bbox: tuple[float, float, float, float]
    det_conf: float
    cls: int
    output: DistanceOutput


@dataclass(frozen=True)
class FrameResult:
    frame_idx: int
    t: float
    tracks: list[TrackResult]


class DistancePipeline:
    def __init__(self, backend: TrackerBackend, estimator: DistanceEstimator):
        self.backend, self.estimator = backend, estimator

    def process_detections(self, dets, frame_idx: int, t: float,
                           frame: np.ndarray | None = None) -> FrameResult:
        """Distance for already-detected/tracked objects (frame is optional: only used
        for the sharpness term of the confidence index)."""
        tracks = []
        for d in dets:
            out = self.estimator.update(d.track_id, t, d.bbox, d.conf, frame)
            tracks.append(TrackResult(d.track_id, d.bbox, d.conf, d.cls, out))
        return FrameResult(frame_idx, t, tracks)

    def process_frame(self, frame: np.ndarray, frame_idx: int, t: float) -> FrameResult:
        w, h = self.estimator.calib.image_size
        if frame.shape[1] != w or frame.shape[0] != h:
            raise ValueError(
                f"Frame is {frame.shape[1]}x{frame.shape[0]} but the camera was calibrated at "
                f"{w}x{h}. Use the same resolution or recalibrate.")
        return self.process_detections(self.backend.process(frame), frame_idx, t, frame)

    def run_video(self, path: str | Path, max_frames: int | None = None
                  ) -> Iterator[tuple[np.ndarray, FrameResult]]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        try:
            idx = 0
            while max_frames is None or idx < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, self.process_frame(frame, idx, idx / fps)
                idx += 1
        finally:
            cap.release()


def build_pipeline(cfg: dict, weights: str | None = None) -> DistancePipeline:
    from .detection.tracker import UltralyticsByteTrack

    calib_path = Path(cfg["paths"]["calibration"])
    if not calib_path.exists():
        raise SystemExit(
            f"Calibration file not found: {calib_path}\n"
            "Create one first:\n"
            "  quick test : python -m src.calibration.approx --video <video> --hfov 70\n"
            "  real       : python -m src.calibration.intrinsic --images data/calib_images "
            "--board 9x6 --square 0.025")
    calib = CameraCalib.load(calib_path)
    det = cfg["detection"]
    backend = UltralyticsByteTrack(
        weights or det["weights"], imgsz=det["imgsz"], conf=det["conf"], iou=det["iou"],
        classes=det.get("classes"), device=det.get("device"), tracker=det["tracker"])
    estimator = DistanceEstimator(calib, cfg["target"]["height_m"], cfg)
    return DistancePipeline(backend, estimator)
