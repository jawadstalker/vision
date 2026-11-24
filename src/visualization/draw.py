from __future__ import annotations

import cv2
import numpy as np

from ..pipeline import FrameResult

COLORS = {"high": (60, 200, 60), "medium": (0, 200, 255), "low": (60, 60, 230)}  # BGR


def draw_frame(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    img = frame.copy()
    scale = max(img.shape[0] / 1080.0, 0.5)
    thick = max(int(round(2 * scale)), 1)
    for tr in result.tracks:
        o = tr.output
        x1, y1, x2, y2 = (int(round(v)) for v in tr.bbox)
        color = COLORS.get(o.level, (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        if o.range_m is None:
            label = f"#{tr.track_id} --"
        else:
            label = f"#{tr.track_id} {o.range_m:.0f} m  {o.level} {o.confidence:.2f}"
            if not o.accepted:
                label += " (held)"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, thick)
        ytop = max(y1 - th - base - 4, 0)
        cv2.rectangle(img, (x1, ytop), (x1 + tw + 6, ytop + th + base + 4), color, -1)
        cv2.putText(img, label, (x1 + 3, ytop + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, (0, 0, 0), thick, cv2.LINE_AA)
    return img
