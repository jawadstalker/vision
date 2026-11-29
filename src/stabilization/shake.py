"""Camera-shake compensation for a FIXED camera.

The global image shift of every frame relative to the first (reference) frame is measured
by phase correlation (sub-pixel). Detections are then moved back into reference
coordinates before the distance is computed, which matters most for the ground-plane
method (a 2 px vertical shake at 400 m changes the range by tens of percent).

Assumes a static background. Do NOT use it on a moving camera (vehicle dataset).
Moving objects (the detected cars) are masked out of the estimation with a SOFT mask that
is applied identically to the reference and the current frame, so the mask itself does not
bias the estimate.
"""
from __future__ import annotations

import cv2
import numpy as np


class ShakeEstimator:
    def __init__(self, scale: float = 0.5, max_shift_px: float = 40.0, min_response: float = 0.05,
                 mask_pad: float = 0.15):
        self.scale, self.max_shift_px = scale, max_shift_px
        self.min_response, self.mask_pad = min_response, mask_pad
        self.reset()

    def reset(self) -> None:
        self.ref: np.ndarray | None = None          # mean-subtracted, down-scaled reference
        self.ref_boxes: list[tuple[float, float, float, float]] = []
        self.window: np.ndarray | None = None
        self.last = (0.0, 0.0)

    def _small(self, frame: np.ndarray) -> np.ndarray:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=self.scale, fy=self.scale,
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        return small - float(small.mean())

    def _weights(self, shape: tuple[int, int], boxes) -> np.ndarray:
        h, w = shape
        wgt = np.ones((h, w), np.float32)
        for x1, y1, x2, y2 in boxes:
            px, py = (x2 - x1) * self.mask_pad, (y2 - y1) * self.mask_pad
            a, b = int(max((x1 - px) * self.scale, 0)), int(max((y1 - py) * self.scale, 0))
            c, d = int(min((x2 + px) * self.scale + 1, w)), int(min((y2 + py) * self.scale + 1, h))
            if c > a and d > b:
                wgt[b:d, a:c] = 0.0
        if boxes:
            wgt = cv2.GaussianBlur(wgt, (0, 0), 3.0)   # soft edges: no artificial hard borders
        return wgt

    def set_reference(self, frame: np.ndarray, boxes=()) -> None:
        """Use this frame as the zero-shake reference, e.g. the frame the extrinsic
        calibration (markers) was made on. Without it the first processed frame is used."""
        cur = self._small(frame)
        self.ref, self.ref_boxes = cur, [tuple(map(float, b)) for b in boxes]
        self.window = cv2.createHanningWindow((cur.shape[1], cur.shape[0]), cv2.CV_32F)
        self.last = (0.0, 0.0)

    def update(self, frame: np.ndarray, boxes=()) -> tuple[float, float]:
        """Shift (dx, dy) in pixels of this frame relative to the reference frame
        (positive dx = content moved right, positive dy = content moved down)."""
        cur = self._small(frame)
        boxes = [tuple(map(float, b)) for b in boxes]
        if self.ref is None:
            self.set_reference(frame, boxes)
            return self.last
        if cur.shape != self.ref.shape:
            raise ValueError("Frame size changed; call reset()")
        wgt = self._weights(cur.shape, self.ref_boxes + boxes)   # same mask on both images
        (dx, dy), response = cv2.phaseCorrelate(self.ref * wgt, cur * wgt, self.window)
        sx, sy = dx / self.scale, dy / self.scale
        if response < self.min_response or float(np.hypot(sx, sy)) > self.max_shift_px:
            return self.last                      # unreliable estimate: keep the previous one
        self.last = (float(sx), float(sy))
        return self.last
