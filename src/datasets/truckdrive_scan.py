"""Find TruckDrive scenes that actually contain cars at long range, BEFORE downloading their images.

Each scene has a tiny annotations.zip (about 4-5 MB) next to its multi-GB camera.zip. Scanning many
annotation files is cheap, so we rank scenes by how many car instances they have at 300-500 m
(and how many of those are seen by a narrow forward camera) and download only the best ones.

Range here = distance from the lidar origin to the 3D box center (the camera is a few meters away,
irrelevant at hundreds of meters); the exact camera range is computed later by the adapter.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np

from .truckdrive import DEFAULT_CLASS_MAP

BANDS = ((0, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 500), (500, 10 ** 9))
NARROW = ("forward_left_narrow", "forward_right_narrow")


def band_names() -> list[str]:
    return [f"{lo}-{hi}" if hi < 10 ** 8 else f">{lo}" for lo, hi in BANDS]


def _band(r: float) -> int | None:
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= r < hi:
            return i
    return None


def scan_annotations_zip(zip_path: Path, class_map: dict | None = None,
                         min_height: float = 1.1, max_height: float = 2.2) -> dict:
    class_map = DEFAULT_CLASS_MAP if class_map is None else class_map
    n = len(BANDS)
    inst, narrow = [0] * n, [0] * n
    tracks: list[set] = [set() for _ in range(n)]
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(m for m in z.namelist() if "bounding_boxes/" in m and m.endswith(".json"))
        for name in names:
            try:
                objs = json.loads(z.read(name).decode("utf-8"))
            except Exception:  # noqa: BLE001
                continue
            for o in objs if isinstance(objs, list) else []:
                if class_map.get(o.get("class-id")) is None:
                    continue
                try:
                    if not (min_height <= float(o["h"]) <= max_height):
                        continue
                    b = _band(float(np.sqrt(o["x"] ** 2 + o["y"] ** 2 + o["z"] ** 2)))
                except (KeyError, TypeError, ValueError):
                    continue
                if b is None:
                    continue
                inst[b] += 1
                tracks[b].add(o.get("Tracking_ID"))
                if any(isinstance(o.get(c), dict) and "x0" in o[c] for c in NARROW):
                    narrow[b] += 1
    return {"frames": len(names), "instances": inst, "tracks": [len(t) for t in tracks],
            "narrow_instances": narrow}


def scan_scenes(scene_names: list[str], fetch_annotations: Callable[[str], Path],
                class_map: dict | None = None, progress: Callable[[int, int, str], None] | None = None
                ) -> tuple[list[dict], list[str]]:
    rows, failed = [], []
    for i, name in enumerate(scene_names):
        try:
            rep = scan_annotations_zip(fetch_annotations(name), class_map)
        except Exception as e:  # noqa: BLE001
            failed.append(f"{name}: {e}")
            continue
        rows.append({"scene": name, **rep})
        if progress:
            progress(i + 1, len(scene_names), name)
    return rows, failed


def rank_scenes(rows: list[dict], lo: float = 300, hi: float = 500) -> list[dict]:
    """Most car instances seen by a narrow forward camera in [lo, hi) first, then all instances there."""
    idx = [i for i, (a, b) in enumerate(BANDS) if a >= lo and b <= hi]

    def key(r):
        return (-sum(r["narrow_instances"][i] for i in idx), -sum(r["instances"][i] for i in idx))
    return sorted(rows, key=key)
