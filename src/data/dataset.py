"""Build a YOLO dataset with a split BY VIDEO (never by frame).

Frames of the same video are near-duplicates, so a random frame split leaks the test
set into training and inflates every metric. Here every video lands in exactly one of
train / val / test, and the assignment is stored in split_manifest.json. Videos that
are already in the manifest keep their split when you add data later, so the test set
stays frozen.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import yaml

SPLITS = ("train", "val", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def scan_labeled(root: Path) -> tuple[dict[str, list[Path]], int]:
    """video -> labeled images (an image counts only if its .txt label file exists;
    an EMPTY label file is a valid 'no car here' example). Returns (videos, n_unlabeled)."""
    videos: dict[str, list[Path]] = {}
    unlabeled = 0
    for vdir in sorted(p for p in root.iterdir() if p.is_dir()):
        img_dir, lbl_dir = vdir / "images", vdir / "labels"
        if not img_dir.is_dir():
            continue
        items = []
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            if (lbl_dir / f"{img.stem}.txt").exists():
                items.append(img)
            else:
                unlabeled += 1
        if items:
            videos[vdir.name] = items
    return videos, unlabeled


def group_of(video: str) -> str:
    """Videos named '<scene>__<camera>' belong to one scene: all cameras of a scene are
    recorded at the same time and place, so they must stay in the same split."""
    return video.split("__")[0]


def assign_splits(sizes: dict[str, int], ratios=(0.7, 0.15, 0.15),
                  existing: dict[str, str] | None = None, seed: int = 0) -> dict[str, str]:
    """Split by video AND by scene: videos sharing a '<scene>__' prefix go to the same split."""
    group_sizes: dict[str, int] = {}
    for v, n in sizes.items():
        group_sizes[group_of(v)] = group_sizes.get(group_of(v), 0) + n
    existing_groups: dict[str, str] = {}
    for v, sp in (existing or {}).items():
        if v in sizes:
            existing_groups.setdefault(group_of(v), sp)
    by_group = _assign_groups(group_sizes, ratios, existing_groups, seed)
    return {v: by_group[group_of(v)] for v in sizes}


def _assign_groups(sizes: dict[str, int], ratios=(0.7, 0.15, 0.15),
                   existing: dict[str, str] | None = None, seed: int = 0) -> dict[str, str]:
    """Greedy assignment of whole groups so image counts approach the ratios."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    assign = {v: s for v, s in (existing or {}).items() if v in sizes}
    new = [v for v in sizes if v not in assign]
    rng = random.Random(seed)
    new.sort()
    rng.shuffle(new)
    new.sort(key=lambda v: -sizes[v])            # stable: big videos first

    total = sum(sizes.values())
    target = {s: r * total for s, r in zip(SPLITS, ratios)}
    cur = {s: 0 for s in SPLITS}
    cnt = {s: 0 for s in SPLITS}
    for v, s in assign.items():
        cur[s] += sizes[v]
        cnt[s] += 1

    for i, v in enumerate(new):
        remaining = len(new) - i
        empties = [s for s in SPLITS if cnt[s] == 0]
        pool = empties if remaining <= len(empties) else list(SPLITS)   # keep all splits non-empty
        s = max(pool, key=lambda k: target[k] - cur[k])
        assign[v] = s
        cur[s] += sizes[v]
        cnt[s] += 1

    empty = [s for s in SPLITS if cnt[s] == 0]
    if empty:
        raise ValueError(f"Not enough videos: split(s) {empty} would be empty. "
                         "Record at least 3 separate videos/scenes (more is better).")
    return assign


def build_yolo_dataset(labeled_root: Path, out_dir: Path, ratios=(0.7, 0.15, 0.15),
                       class_names=("car",), seed: int = 0) -> dict:
    videos, unlabeled = scan_labeled(labeled_root)
    if not videos:
        raise ValueError(f"No labeled images found under {labeled_root}")

    manifest_path = out_dir / "split_manifest.json"
    existing = None
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))["videos"]
    assign = assign_splits({v: len(i) for v, i in videos.items()}, ratios, existing, seed)

    for sub in ("images", "labels"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
        for s in SPLITS:
            (out_dir / sub / s).mkdir(parents=True, exist_ok=True)

    counts = {s: {"videos": 0, "images": 0} for s in SPLITS}
    for v, imgs in videos.items():
        s = assign[v]
        counts[s]["videos"] += 1
        for img in imgs:
            name = f"{v}__{img.name}"
            shutil.copy2(img, out_dir / "images" / s / name)
            shutil.copy2(img.parent.parent / "labels" / f"{img.stem}.txt",
                         out_dir / "labels" / s / f"{Path(name).stem}.txt")
            counts[s]["images"] += 1

    manifest_path.write_text(json.dumps({"videos": assign}, indent=2, sort_keys=True),
                             encoding="utf-8")
    data_yaml = {
        "path": out_dir.resolve().as_posix(),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {i: n for i, n in enumerate(class_names)},
    }
    (out_dir / "dataset.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False),
                                          encoding="utf-8")
    return {"splits": counts, "unlabeled_skipped": unlabeled, "assignment": assign}
