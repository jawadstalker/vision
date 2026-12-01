"""Second-level inspection of a downloaded scene (what an adapter needs to know exactly).

Prints: file-name samples per folder, a compact table of all camera calibrations, the full
structure of every non-camera calibration json (e.g. the transform tree), ALL keys with
values of the first annotated objects, class counts, whether annotation indices line up
with image indices of every camera, and a preview of the pose files.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .inspect_scene import _first_json, describe

IMG_EXT = {".jpg", ".jpeg", ".png"}


def _short(v, n: int = 90) -> str:
    s = repr(v)
    return s if len(s) <= n else s[:n] + "..."


def _split_name(p: Path) -> tuple[str, str]:
    a, _, b = p.stem.partition("_")
    return a, b


def file_samples(scene: Path, per_folder: int = 4, max_folders: int = 30) -> list[str]:
    folders: dict[Path, list[Path]] = {}
    for p in sorted(scene.rglob("*")):
        if p.is_file():
            folders.setdefault(p.parent, []).append(p)
    out = []
    for folder, files in list(folders.items())[:max_folders]:
        names = [f.name for f in files]
        shown = names[:per_folder] + (["..."] + names[-2:] if len(names) > per_folder + 2 else [])
        out.append(f"  {folder.relative_to(scene).as_posix() or '.'}  ({len(files)} files): {shown}")
    return out


def camera_table(calib_dir: Path) -> list[str]:
    rows = [f"  {'camera':<34}{'WxH':>11}{'model':>13}{'fx':>9}{'fy':>9}{'cx':>8}{'cy':>8}{'hfov':>7}"]
    for p in sorted(calib_dir.glob("calib_camera_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            K = d["K"]
            fx, fy, cx, cy = K[0], K[4], K[2], K[5]
            hfov = math.degrees(2 * math.atan(d["width"] / 2 / fx))
            rows.append(f"  {p.stem.replace('calib_camera_', ''):<34}{d['width']}x{d['height']:<5}"
                        f"{d.get('distortion_model', '?'):>13}{fx:>9.0f}{fy:>9.0f}{cx:>8.0f}{cy:>8.0f}"
                        f"{hfov:>7.1f}  D={d.get('D')}")
        except Exception as e:  # noqa: BLE001
            rows.append(f"  {p.name}: could not parse ({e})")
    return rows


def annotation_report(ann_dir: Path, n_objects: int = 3) -> list[str]:
    out = []
    files = sorted(ann_dir.glob("*.json"))
    found = _first_json(files)
    if not found:
        return ["  (no non-empty annotation file)"]
    path, data = found
    objs = data if isinstance(data, list) else data.get("objects", [data])
    out.append(f"  file: {path.name}  objects: {len(objs)}")
    cls = Counter(str(o.get("class-id", o.get("class", "?"))) for o in objs if isinstance(o, dict))
    out.append(f"  class counts in this file: {dict(cls.most_common(12))}")
    keys2d = sorted({k for o in objs if isinstance(o, dict) for k in o
                     if any(t in k.lower() for t in ("2d", "bbox", "box", "camera", "image", "px"))})
    out.append(f"  keys that may hold 2D/camera info: {keys2d or 'none found'}")
    for i, o in enumerate(objs[:n_objects]):
        out.append(f"  --- object {i}: all {len(o)} keys ---")
        for k, v in o.items():
            out.append(f"    {k} = {_short(v)}")
    ranges = []
    for o in objs:
        try:
            ranges.append(math.hypot(o["x"], o["y"]))
        except Exception:  # noqa: BLE001
            pass
    if ranges:
        out.append(f"  horizontal distance of objects in this file: min {min(ranges):.0f} m, "
                   f"max {max(ranges):.0f} m")
    return out


def index_alignment(scene: Path, ann_dir: Path) -> list[str]:
    ann = {_split_name(p)[0]: _split_name(p)[1] for p in ann_dir.glob("*.json")}
    out = [f"  annotation files: {len(ann)}  (index -> timestamp), first 3: "
           f"{sorted(ann.items())[:3]}"]
    for imgdir in sorted(d for d in scene.rglob("images") if d.is_dir()):
        imgs = {_split_name(p)[0]: _split_name(p)[1] for p in imgdir.iterdir()
                if p.suffix.lower() in IMG_EXT}
        both = sorted(set(ann) & set(imgs))
        name = imgdir.parent.name
        ex = f", e.g. ann {both[0]}:{ann[both[0]]} vs image {both[0]}:{imgs[both[0]]}" if both else ""
        out.append(f"  {name:<30} images {len(imgs):>4} | same index as an annotation: {len(both):>4}{ex}")
    return out


def pose_preview(pose_dir: Path, lines: int = 6) -> list[str]:
    out = []
    for p in sorted(pose_dir.iterdir())[:3]:
        out.append(f"  -- {p.name} ({p.stat().st_size} bytes)")
        if p.suffix.lower() == ".json":
            try:
                out += ["     " + s for s in describe(json.loads(p.read_text(encoding="utf-8")), max_items=20)]
            except Exception as e:  # noqa: BLE001
                out.append(f"     could not parse: {e}")
        else:
            text = p.read_text(encoding="utf-8", errors="replace").splitlines()[:lines]
            out += ["     " + t[:160] for t in text]
    return out


def inspect_details(scene: Path) -> str:
    scene = Path(scene)
    out = [f"SCENE DETAILS: {scene}", "", "== file name samples =="]
    out += file_samples(scene)

    calib = scene / "calibrations"
    if calib.is_dir():
        out += ["", "== camera calibrations (all) =="] + camera_table(calib)
        for p in sorted(calib.glob("*.json")):
            if not p.name.startswith("calib_camera_"):
                out += ["", f"== {p.name} (full structure) =="]
                try:
                    out += ["  " + s for s in describe(json.loads(p.read_text(encoding="utf-8")),
                                                       max_depth=8, max_items=40)]
                except Exception as e:  # noqa: BLE001
                    out.append(f"  could not parse: {e}")

    ann = scene / "annotations" / "bounding_boxes"
    if ann.is_dir():
        out += ["", "== first annotated objects =="] + annotation_report(ann)
        out += ["", "== do annotation indices line up with images of each camera? =="]
        out += index_alignment(scene, ann)

    poses = scene / "poses"
    if poses.is_dir():
        out += ["", "== poses =="] + pose_preview(poses)
    return "\n".join(out)
