"""Print the real structure of a downloaded dataset scene (folders + JSON schemas).

Used to write/verify a dataset adapter against the ACTUAL files instead of guessing.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def describe(obj, depth: int = 0, max_depth: int = 5, max_items: int = 8) -> list[str]:
    pad = "  " * depth
    if isinstance(obj, dict):
        out = [f"{pad}dict({len(obj)} keys)"]
        if depth >= max_depth:
            return out
        for i, (k, v) in enumerate(obj.items()):
            if i >= max_items:
                out.append(f"{pad}  ... {len(obj) - max_items} more keys: "
                           f"{list(obj)[max_items:max_items + 6]}")
                break
            sub = describe(v, depth + 2, max_depth, max_items)
            out.append(f"{pad}  {k!r}: {sub[0].strip()}")
            out.extend(sub[1:])
        return out
    if isinstance(obj, list):
        out = [f"{pad}list(len={len(obj)})"]
        if obj and all(isinstance(x, (int, float)) for x in obj) and len(obj) <= 16:
            out[0] += f" values={obj}"
        elif obj and depth < max_depth:
            sub = describe(obj[0], depth + 2, max_depth, max_items)
            out.append(f"{pad}  [0]: {sub[0].strip()}")
            out.extend(sub[1:])
        return out
    if isinstance(obj, str):
        return [f"{pad}str {obj[:60]!r}"]
    return [f"{pad}{type(obj).__name__} {obj!r}"]


def _first_json(files: list[Path]) -> tuple[Path, object] | None:
    for p in files:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data not in ({}, [], None):
            return p, data
    return None


def inspect_scene(scene: Path, max_json_files: int = 3, max_other_folders: int = 8) -> str:
    scene = Path(scene)
    lines = [f"SCENE: {scene}", ""]

    lines.append("== folder summary (files per folder) ==")
    counts: dict[str, int] = {}
    for p in scene.rglob("*"):
        if p.is_file():
            counts[str(p.parent.relative_to(scene)).replace("\\", "/")] = \
                counts.get(str(p.parent.relative_to(scene)).replace("\\", "/"), 0) + 1
    for folder in sorted(counts):
        lines.append(f"  {folder or '.'}: {counts[folder]} files")

    calib_dir = scene / "calibrations"
    if calib_dir.is_dir():
        lines += ["", "== calibrations =="]
        for p in sorted(calib_dir.glob("*.json"))[:max_json_files + 1]:
            lines.append(f"-- {p.name}")
            try:
                lines += ["   " + s for s in describe(json.loads(p.read_text(encoding="utf-8")))]
            except Exception as e:  # noqa: BLE001
                lines.append(f"   (could not parse: {e})")

    ann_dir = scene / "annotations" / "bounding_boxes"
    if ann_dir.is_dir():
        lines += ["", "== annotations/bounding_boxes (first non-empty file) =="]
        found = _first_json(sorted(ann_dir.glob("*.json")))
        if found:
            lines.append(f"-- {found[0].name}")
            lines += ["   " + s for s in describe(found[1], max_depth=6)]
        else:
            lines.append("   (no non-empty json found)")

    shown = {calib_dir, ann_dir}
    others: dict[Path, list[Path]] = {}
    for p in sorted(scene.rglob("*.json")):
        if p.parent not in shown and p.stat().st_size <= 20_000_000:
            others.setdefault(p.parent, []).append(p)
    if others:
        lines += ["", "== other JSON files (first non-empty file of each folder, any dataset layout) =="]
        for folder, files in list(others.items())[:max_other_folders]:
            found = _first_json(files[:20])
            if found:
                lines.append(f"-- {found[0].relative_to(scene)}  ({len(files)} json files in this folder)")
                lines += ["   " + s for s in describe(found[1], max_depth=5)]
        if len(others) > max_other_folders:
            lines.append(f"... {len(others) - max_other_folders} more folders with json files not shown")

    images = sorted(scene.rglob("*.jpg"))[:1]
    if images:
        data = np.fromfile(str(images[0]), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        lines += ["", f"== first image: {images[0].relative_to(scene)}",
                  f"   shape (h,w,c) = {None if img is None else img.shape}"]
    return "\n".join(lines)
