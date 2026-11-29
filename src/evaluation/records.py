"""CSV records of pipeline predictions."""
from __future__ import annotations

import csv
from pathlib import Path

from ..confidence.confidence import FACTOR_KEYS
from ..pipeline import FrameResult

FIELDS = ["frame", "t", "track_id", "x1", "y1", "x2", "y2", "det_conf", "range_m",
          "raw_range_m", "confidence", "level", "accepted", "support"] + [f"f_{k}" for k in FACTOR_KEYS]


def _fmt(v) -> str:
    return "" if v is None else f"{v:.4f}"


class PredictionWriter:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(FIELDS)

    def write(self, fr: FrameResult) -> None:
        for tr in fr.tracks:
            o = tr.output
            self._w.writerow([fr.frame_idx, f"{fr.t:.4f}", tr.track_id,
                              *(f"{v:.1f}" for v in tr.bbox), f"{tr.det_conf:.3f}",
                              _fmt(o.range_m), _fmt(o.raw_range_m), f"{o.confidence:.4f}",
                              o.level, int(o.accepted), f"{o.support:.4f}",
                              *(f"{o.factors[k]:.4f}" if k in o.factors else "" for k in FACTOR_KEYS)])

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
