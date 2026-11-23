"""Camera model shared by every distance method.

Conventions
-----------
Camera frame : x right, y down, z forward (OpenCV).
World frame  : X right, Y forward (on ground), Z up. Camera sits at (0, 0, height_m).
pitch_deg    : positive = camera looks DOWN toward the ground.
roll_deg     : rotation about the optical axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class CameraCalib:
    image_size: tuple[int, int]  # (width, height)
    K: np.ndarray
    dist: np.ndarray
    height_m: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    rms: float = float("nan")
    extra: dict = field(default_factory=dict)

    # ---- intrinsics shortcuts -------------------------------------------
    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    # ---- geometry --------------------------------------------------------
    def undistort_points(self, pts) -> np.ndarray:
        """Raw pixel points (N,2) -> ideal pinhole pixel points (N,2)."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.undistortPoints(pts, self.K, self.dist, P=self.K)
        return out.reshape(-1, 2)

    def pixel_ray_cam(self, u: float, v: float) -> np.ndarray:
        """Unit ray (camera frame) for an UNDISTORTED pixel."""
        d = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        return d / np.linalg.norm(d)

    def rotation_cam_to_world(self) -> np.ndarray:
        th, ph = np.deg2rad(self.pitch_deg), np.deg2rad(self.roll_deg)
        ct, st = np.cos(th), np.sin(th)
        cp, sp = np.cos(ph), np.sin(ph)
        r_pitch = np.array([[1, 0, 0], [0, -st, ct], [0, -ct, -st]])
        r_roll = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
        return r_pitch @ r_roll

    # ---- persistence -----------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = {
            "image_size": list(map(int, self.image_size)),
            "K": np.asarray(self.K).tolist(),
            "dist": np.asarray(self.dist).ravel().tolist(),
            "height_m": float(self.height_m),
            "pitch_deg": float(self.pitch_deg),
            "roll_deg": float(self.roll_deg),
            "rms": float(self.rms),
            "extra": self.extra,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "CameraCalib":
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return cls(
            image_size=tuple(d["image_size"]),
            K=np.array(d["K"], dtype=np.float64),
            dist=np.array(d["dist"], dtype=np.float64),
            height_m=d.get("height_m", 0.0),
            pitch_deg=d.get("pitch_deg", 0.0),
            roll_deg=d.get("roll_deg", 0.0),
            rms=d.get("rms", float("nan")),
            extra=d.get("extra") or {},
        )
