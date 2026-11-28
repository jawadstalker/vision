"""3D cuboid (dataset annotation) -> 2D box + ground-truth range in a camera.

Conventions
-----------
Annotation frame : any right-handed frame where Z is up and the box `yaw` rotates about Z
                   (length along the box's local X axis).
Camera frame     : OpenCV optical frame (x right, y down, z forward).
T_cam_from_ann   : 4x4 matrix mapping annotation-frame points into that camera frame.
                   Dataset adapters are responsible for building it (incl. any
                   ROS-body -> optical-frame conversion).

Ground-truth range = straight-line distance from the camera origin to the box CENTER.
That is what the size/fusion pipeline estimates (a few cm of difference to the
ground-contact point at hundreds of meters).

NOTE: the 2D box is the projection of the 8 corners, so it is looser than a tight
detector box (more so for cars seen at an angle). Use it as approximate supervision and
expect a small bias in the size method when evaluating on it.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CuboidProjection:
    bbox_xyxy: tuple[float, float, float, float]      # clipped to the image
    bbox_full_xyxy: tuple[float, float, float, float]  # unclipped
    visibility: float                                  # clipped area / full area
    range_m: float
    depth_m: float
    h_px: float


def box_corners(center, size_lwh, yaw: float) -> np.ndarray:
    l, w, h = map(float, size_lwh)
    sx = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * l / 2
    sy = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * w / 2
    sz = np.array([1, -1, 1, -1, 1, -1, 1, -1]) * h / 2
    local = np.stack([sx, sy, sz], axis=1)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return local @ rot.T + np.asarray(center, dtype=np.float64)


def project_cuboid(center, size_lwh, yaw: float, T_cam_from_ann, K, dist,
                   image_size: tuple[int, int], min_visibility: float = 0.3,
                   min_depth: float = 0.5) -> CuboidProjection | None:
    T = np.asarray(T_cam_from_ann, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64)
    W, H = image_size

    corners = box_corners(center, size_lwh, yaw)
    pc = corners @ T[:3, :3].T + T[:3, 3]
    ctr = T[:3, :3] @ np.asarray(center, dtype=np.float64) + T[:3, 3]
    if ctr[2] <= min_depth or np.any(pc[:, 2] <= min_depth):
        return None                                   # (partly) behind the camera

    pts, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    pts = pts.reshape(-1, 2)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    full_area = (x2 - x1) * (y2 - y1)
    if full_area <= 0:
        return None

    cx1, cy1, cx2, cy2 = max(x1, 0.0), max(y1, 0.0), min(x2, float(W)), min(y2, float(H))
    if cx2 - cx1 < 1.0 or cy2 - cy1 < 1.0:
        return None
    vis = float((cx2 - cx1) * (cy2 - cy1) / full_area)
    if vis < min_visibility:
        return None

    return CuboidProjection(
        bbox_xyxy=(float(cx1), float(cy1), float(cx2), float(cy2)),
        bbox_full_xyxy=(float(x1), float(y1), float(x2), float(y2)),
        visibility=vis, range_m=float(np.linalg.norm(ctr)), depth_m=float(ctr[2]),
        h_px=float(y2 - y1))
