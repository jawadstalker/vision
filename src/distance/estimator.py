"""One-call distance engine: methods A+B -> fusion -> temporal filter -> confidence."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..calibration.camera_model import CameraCalib
from ..confidence import confidence as conf_mod
from ..filtering.temporal import KalmanDistanceFilter, TrackFilterBank
from ..fusion.fusion import fuse
from . import geometry_size, ground_plane
from .types import DistanceEstimate


@dataclass(frozen=True)
class DistanceOutput:
    track_id: int
    t: float
    range_m: float | None            # filtered distance (what the user sees)
    raw_range_m: float | None        # fused distance before temporal filtering
    confidence: float
    level: str
    accepted: bool                   # False -> frame rejected as outlier by the filter
    estimates: tuple[DistanceEstimate, ...] = ()
    factors: dict = field(default_factory=dict)
    support: float = 0.0             # fusion support in [0, 1] (input weight of the filter)


class DistanceEstimator:
    def __init__(self, calib: CameraCalib, target_height_m: float, cfg: dict | None = None):
        cfg = cfg or {}
        d = cfg.get("distance", {})
        self.calib, self.H = calib, target_height_m
        self.size_kw = d.get("size_method", {})
        self.ground_kw = d.get("ground_method", {})
        self.min_weight = d.get("fusion", {}).get("min_weight", 0.05)
        f = dict(d.get("filter", {}))
        max_age = f.pop("max_age_s", 2.0)
        self.bank = TrackFilterBank(lambda: KalmanDistanceFilter(**f), max_age_s=max_age)
        self.conf_params = cfg.get("confidence")
        self.sharp_ref = (self.conf_params or {}).get("sharpness_ref", 100.0)

    def update(self, track_id: int, t: float, bbox_xyxy, det_conf: float,
               frame: np.ndarray | None = None,
               target_height_m: float | None = None) -> DistanceOutput:
        """target_height_m: real height of THIS object (default: the configured target height)."""
        size = geometry_size.estimate(self.calib, bbox_xyxy, det_conf, target_height_m or self.H,
                                      img_size=self.calib.image_size, **self.size_kw)
        ests = [size]
        if self.calib.height_m > 0:
            ests.append(ground_plane.estimate(self.calib, bbox_xyxy, det_conf,
                                              img_size=self.calib.image_size, **self.ground_kw))
        fused = fuse(ests, self.min_weight)
        if fused.range_m is None:
            return DistanceOutput(track_id, t, None, None, 0.0, "low", False, tuple(ests))

        out = self.bank.update(track_id, t, fused.range_m, fused.support)
        sharp = None if frame is None else conf_mod.bbox_sharpness(frame, bbox_xyxy, self.sharp_ref)
        h_px = float(bbox_xyxy[3] - bbox_xyxy[1])
        res = conf_mod.score(conf_mod.ConfidenceInputs(
            det_conf=det_conf, h_px=h_px,
            truncated=bool(size.info.get("truncated", False)),
            support=fused.support, disagreement=fused.disagreement, sharpness=sharp,
            temporal_rel_std=out.std / max(out.value, 1e-6),
            track_frames=self.bank.age_frames(track_id)), self.conf_params)
        return DistanceOutput(track_id, t, out.value, fused.range_m, res.score, res.level,
                              out.accepted, tuple(ests), res.factors, fused.support)
