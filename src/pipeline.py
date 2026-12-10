"""Video -> detections/tracks -> distance (+ confidence) for every tracked car."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .calibration.camera_model import CameraCalib
from .detection.tracker import TrackedDetection, TrackerBackend
from .distance.estimator import DistanceEstimator, DistanceOutput
from .stabilization.shake import ShakeEstimator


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
    def __init__(self, backend: TrackerBackend, estimator: DistanceEstimator,
                 stabilizer: ShakeEstimator | None = None):
        self.backend, self.estimator, self.stabilizer = backend, estimator, stabilizer

    def process_detections(self, dets, frame_idx: int, t: float,
                           frame: np.ndarray | None = None,
                           shift: tuple[float, float] = (0.0, 0.0),
                           heights: dict[int, float] | None = None) -> FrameResult:
        """Distance for already-detected/tracked objects.

        frame : optional, only used for the sharpness term of the confidence index.
        shift : camera-shake shift (dx, dy) of this frame; boxes are moved back by it before
                the distance is computed (the returned bbox stays in raw image coordinates).
        heights : optional {track_id: real object height in m} (evaluation with known heights).
        """
        sx, sy = shift
        tracks = []
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            bbox = (x1 - sx, y1 - sy, x2 - sx, y2 - sy) if (sx or sy) else d.bbox
            h = heights.get(d.track_id) if heights else None
            out = self.estimator.update(d.track_id, t, bbox, d.conf, frame, h)
            tracks.append(TrackResult(d.track_id, d.bbox, d.conf, d.cls, out))
        return FrameResult(frame_idx, t, tracks)

    def process_frame(self, frame: np.ndarray, frame_idx: int, t: float,
                      height_for: Callable[[TrackedDetection], float | None] | None = None) -> FrameResult:
        """height_for: optional function detection -> real height in m (None = use the configured height)."""
        w, h = self.estimator.calib.image_size
        if frame.shape[1] != w or frame.shape[0] != h:
            raise ValueError(
                f"Frame is {frame.shape[1]}x{frame.shape[0]} but the camera was calibrated at "
                f"{w}x{h}. Use the same resolution or recalibrate.")
        dets = self.backend.process(frame)
        shift = (0.0, 0.0)
        if self.stabilizer is not None:
            shift = self.stabilizer.update(frame, [d.bbox for d in dets])
        heights = None
        if height_for is not None:
            heights = {d.track_id: h for d in dets if (h := height_for(d)) is not None}
        return self.process_detections(dets, frame_idx, t, frame, shift, heights)

    def run_video(self, path: str | Path, max_frames: int | None = None,
                  transform: Callable[[np.ndarray, int], np.ndarray] | None = None
                  ) -> Iterator[tuple[np.ndarray, FrameResult]]:
        """`transform(frame, idx)` (optional) is applied before processing, e.g. to simulate
        blur/shake for robustness tests; the transformed frame is what gets yielded."""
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
                if transform is not None:
                    frame = transform(frame, idx)
                yield frame, self.process_frame(frame, idx, idx / fps)
                idx += 1
        finally:
            cap.release()


def make_stabilizer(cfg: dict, ref_image: str | Path | None = None,
                    image_size: tuple[int, int] | None = None) -> ShakeEstimator:
    """Shake estimator; ref_image = zero-shake reference (e.g. the calibration frame)."""
    stab = ShakeEstimator(**(cfg.get("stabilization") or {}).get("params", {}))
    if ref_image is not None:
        ref = cv2.imdecode(np.fromfile(str(ref_image), dtype=np.uint8), cv2.IMREAD_COLOR)
        if ref is None:
            raise SystemExit(f"Cannot read reference image: {ref_image}")
        if image_size is not None and (ref.shape[1], ref.shape[0]) != tuple(image_size):
            raise SystemExit(f"Reference image is {ref.shape[1]}x{ref.shape[0]}, "
                             f"calibration is {image_size[0]}x{image_size[1]}")
        stab.set_reference(ref)
    return stab


def build_pipeline(cfg: dict, weights: str | None = None, stabilize: bool | None = None,
                   backend: TrackerBackend | None = None,
                   stabilize_ref: str | Path | None = None) -> DistancePipeline:
    """stabilize: None = follow config (`stabilization.enabled`, default off).
    stabilize_ref: image used as the zero-shake reference (the frame the extrinsic
    calibration was made on); implies stabilize=True."""
    calib_path = Path(cfg["paths"]["calibration"])
    if not calib_path.exists():
        raise SystemExit(
            f"Calibration file not found: {calib_path}\n"
            "Create one first:\n"
            "  quick test : python -m src.calibration.approx --video <video> --hfov 70\n"
            "  real       : python -m src.calibration.intrinsic --images data/calib_images "
            "--board 9x6 --square 0.025")
    calib = CameraCalib.load(calib_path)
    if backend is None:
        from .detection.tracker import UltralyticsByteTrack

        det = cfg["detection"]
        backend = UltralyticsByteTrack(
            weights or det["weights"], imgsz=det["imgsz"], conf=det["conf"], iou=det["iou"],
            classes=det.get("classes"), device=det.get("device"), tracker=det["tracker"],
            roi=det.get("roi"), tracking=det.get("tracking", "bytetrack"))
    estimator = DistanceEstimator(calib, cfg["target"]["height_m"], cfg)
    if stabilize_ref is not None:
        stabilize = True
    if stabilize is None:
        stabilize = bool((cfg.get("stabilization") or {}).get("enabled", False))
    stab = make_stabilizer(cfg, stabilize_ref, calib.image_size) if stabilize else None
    return DistancePipeline(backend, estimator, stab)
