"""Method A: distance from the real size of the target and its size in pixels.

Z = fy * H / h_px   (depth along optical axis)
range = Z * |ray|   (converted to straight-line distance so it is comparable
                     with the ground-plane method)

The weight models how much ONE pixel of bbox error changes the result:
relative error = 1 / h_px.

A box cut by the top/bottom image border has an unknown real height, so it gives NO estimate;
a box cut at the left/right border keeps a correct height and only gets a lower weight.
"""
from __future__ import annotations

import numpy as np

from ..calibration.camera_model import CameraCalib
from .types import DistanceEstimate


def estimate(calib: CameraCalib, bbox_xyxy, conf: float, target_height_m: float, *,
             img_size: tuple[int, int] | None = None, min_px: float = 8.0,
             rel_ref: float = 0.05, border_px: int = 2,
             box_scale: float = 1.0) -> DistanceEstimate:
    """box_scale = (box height in pixels) / (object height in pixels).

    Detector and dataset boxes are usually a little taller than the object (looseness), which makes
    the distance too short. The effective height is h_px / box_scale; fit the value with
    `python -m src.cli.fit_box_scale` on Validation data. 1.0 = boxes are exact.
    """
    if box_scale <= 0:
        raise ValueError(f"box_scale must be > 0, got {box_scale}")
    x1, y1, x2, y2 = map(float, bbox_xyxy)
    xc = 0.5 * (x1 + x2)
    (u_t, v_t), (u_b, v_b) = calib.undistort_points([[xc, y1], [xc, y2]])
    h_px = v_b - v_t

    if h_px < min_px:
        return DistanceEstimate("size", None, 0.0, {"reason": "too_small", "h_px": float(h_px)})

    z = calib.fy * target_height_m * box_scale / h_px      # = fy * H / (h_px / box_scale)
    uc, vc = 0.5 * (u_t + u_b), 0.5 * (v_t + v_b)
    ray_norm = float(np.sqrt(((uc - calib.cx) / calib.fx) ** 2
                             + ((vc - calib.cy) / calib.fy) ** 2 + 1.0))
    rng = z * ray_norm

    rel = 1.0 / h_px
    w_size = 1.0 / (1.0 + (rel / rel_ref) ** 2)
    w_conf = float(np.clip(conf, 0.0, 1.0))
    clipped_v = clipped_h = False
    if img_size is not None:
        W, H = img_size
        clipped_v = y1 <= border_px or y2 >= H - border_px      # top/bottom cut: the height is wrong
        clipped_h = x1 <= border_px or x2 >= W - border_px      # left/right cut: the height is still fine
    if clipped_v:
        return DistanceEstimate("size", None, 0.0, {"reason": "clipped_vertically", "h_px": float(h_px),
                                                    "truncated": True})
    truncated = clipped_h
    w_border = 0.7 if clipped_h else 1.0

    return DistanceEstimate(
        "size", float(rng), float(w_size * w_conf * w_border),
        {"h_px": float(h_px), "depth_m": float(z), "rel_err_per_px": float(rel),
         "truncated": bool(truncated), "box_scale": float(box_scale)},
    )
