"""Reproducible image degradations for the "unstable environment" tests.

spec strings (name:value):
    ref               unchanged reference condition
    dark:0.5          brightness gain (<1 darker)       bright:1.6   gain (>1 brighter)
    gamma:0.6         gamma correction
    blur:3            Gaussian blur, sigma in px
    noise:12          Gaussian noise, sigma in gray levels
    jpeg:20           JPEG re-compression, quality 1-100
    lowres:0.5        down-scale then up-scale (loss of resolution)
    shake:3           camera shake, random-walk offset with sigma in px per frame
"""
from __future__ import annotations

import cv2
import numpy as np


class Perturbation:
    def __init__(self, name: str, value: float | None = None, seed: int = 0):
        self.name, self.value = name, value
        self.rng = np.random.default_rng(seed)
        self.offset = np.zeros(2)

    def __call__(self, frame: np.ndarray, idx: int = 0) -> np.ndarray:
        n, v = self.name, self.value
        if n == "ref":
            return frame
        if n in ("dark", "bright"):
            return np.clip(frame.astype(np.float32) * v, 0, 255).astype(np.uint8)
        if n == "gamma":
            lut = (255.0 * (np.arange(256) / 255.0) ** v).astype(np.uint8)
            return cv2.LUT(frame, lut)
        if n == "blur":
            return cv2.GaussianBlur(frame, (0, 0), v)
        if n == "noise":
            noisy = frame.astype(np.float32) + self.rng.normal(0.0, v, frame.shape)
            return np.clip(noisy, 0, 255).astype(np.uint8)
        if n == "jpeg":
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(v)])
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if n == "lowres":
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (max(int(w * v), 1), max(int(h * v), 1)),
                               interpolation=cv2.INTER_AREA)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if n == "shake":
            self.offset = 0.8 * self.offset + self.rng.normal(0.0, v, 2)
            m = np.float32([[1, 0, self.offset[0]], [0, 1, self.offset[1]]])
            return cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]),
                                  borderMode=cv2.BORDER_REPLICATE)
        raise ValueError(f"Unknown perturbation: {n}")


KNOWN = {"ref", "dark", "bright", "gamma", "blur", "noise", "jpeg", "lowres", "shake"}


def make_perturbation(spec: str, seed: int = 0) -> Perturbation:
    name, _, val = spec.strip().partition(":")
    if name not in KNOWN:
        raise ValueError(f"Unknown condition '{spec}'. Known: {sorted(KNOWN)}")
    if name == "ref":
        return Perturbation("ref")
    if not val:
        raise ValueError(f"Condition '{name}' needs a value, e.g. {name}:3")
    return Perturbation(name, float(val), seed)


DEFAULT_CONDITIONS = ("ref", "dark:0.5", "bright:1.6", "gamma:0.6", "blur:3", "noise:12",
                      "jpeg:20", "lowres:0.5", "shake:3")
