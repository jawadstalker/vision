"""Method B: distance from the ground-contact point of the target.

The pixel at the bottom-center of the bbox is back-projected as a ray and
intersected with the ground plane (Z = 0). Needs calibrated camera height/pitch.
"""
from __future__ import annotations

import numpy as np

from ..calibration.camera_model import CameraCalib
from .types import DistanceEstimate


def ground_range(calib: CameraCalib, u: float, v: float) -> tuple[float, float] | None:
    """Undistorted pixel -> (straight-line range, horizontal ground distance).

    Returns None if the ray does not hit the ground (at/above the horizon).
    """
    d_world = calib.rotation_cam_to_world() @ calib.pixel_ray_cam(u, v)
    if d_world[2] >= -1e-9:
        return None
    t = calib.height_m / -d_world[2]
    p = t * d_world
    return float(t), float(np.hypot(p[0], p[1]))


def estimate(calib: CameraCalib, bbox_xyxy, conf: float, *,
             img_size: tuple[int, int] | None = None, rel_ref: float = 0.03,
             bottom_margin_px: int = 3) -> DistanceEstimate:
    if calib.height_m <= 0:
        raise ValueError("calib.height_m must be set (run extrinsic calibration)")

    x1, y1, x2, y2 = map(float, bbox_xyxy)
    (u, v), = calib.undistort_points([[0.5 * (x1 + x2), y2]])

    r0 = ground_range(calib, u, v)
    r1 = ground_range(calib, u, v + 1.0)  # effect of a 1 px error at the contact point
    if r0 is None or r1 is None:
        return DistanceEstimate("ground", None, 0.0, {"reason": "above_horizon"})

    rel = abs(r1[0] - r0[0]) / r0[0]
    w_sens = 1.0 / (1.0 + (rel / rel_ref) ** 2)
    w_conf = float(np.clip(conf, 0.0, 1.0))
    cut = img_size is not None and y2 >= img_size[1] - bottom_margin_px
    if cut:                                   # the ground contact point is outside the image
        return DistanceEstimate("ground", None, 0.0, {"reason": "bottom_clipped"})
    w_cut = 1.0

    return DistanceEstimate(
        "ground", r0[0], float(w_sens * w_conf * w_cut),
        {"ground_m": r0[1], "rel_err_per_px": float(rel), "bottom_cut": bool(cut)},
    )
