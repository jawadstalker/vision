import json

import cv2
import numpy as np
import pytest

from src.data.dataset import SPLITS, assign_splits, build_yolo_dataset
from src.data.frames import extract_frames


def make_labeled(root, videos: dict[str, int], unlabeled: int = 0):
    for v, n in videos.items():
        (root / v / "images").mkdir(parents=True)
        (root / v / "labels").mkdir(parents=True)
        for i in range(n):
            (root / v / "images" / f"{v}_{i:03d}.jpg").write_bytes(b"x")
            (root / v / "labels" / f"{v}_{i:03d}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        for j in range(unlabeled):
            (root / v / "images" / f"{v}_u{j}.jpg").write_bytes(b"x")


def test_assign_splits_whole_videos_and_non_empty():
    sizes = {f"v{i}": 20 for i in range(6)}
    a = assign_splits(sizes)
    assert set(a) == set(sizes) and set(a.values()) == set(SPLITS)
    assert sum(1 for s in a.values() if s == "train") >= 3
    a3 = assign_splits({"a": 30, "b": 30, "c": 30})
    assert sorted(a3.values()) == sorted(SPLITS)


def test_too_few_videos_raises():
    with pytest.raises(ValueError, match="Not enough videos"):
        assign_splits({"a": 10, "b": 10})


def test_existing_assignment_is_frozen_when_adding_videos():
    sizes = {f"v{i}": 20 for i in range(6)}
    first = assign_splits(sizes)
    sizes.update({"v6": 20, "v7": 20})
    second = assign_splits(sizes, existing=first)
    assert all(second[v] == s for v, s in first.items())


def test_build_dataset(tmp_path):
    lab, out = tmp_path / "labeled", tmp_path / "yolo"
    make_labeled(lab, {f"vid{i}": 8 for i in range(6)}, unlabeled=2)
    rep = build_yolo_dataset(lab, out)
    assert rep["unlabeled_skipped"] == 12
    assert sum(c["images"] for c in rep["splits"].values()) == 48
    for s in SPLITS:
        imgs = sorted((out / "images" / s).iterdir())
        lbls = sorted((out / "labels" / s).iterdir())
        assert imgs and [p.stem for p in imgs] == [p.stem for p in lbls]
    # no video leaks across splits
    seen = {}
    for s in SPLITS:
        for p in (out / "images" / s).iterdir():
            seen.setdefault(p.name.split("__")[0], set()).add(s)
    assert all(len(v) == 1 for v in seen.values())
    assert "names" in (out / "dataset.yaml").read_text()

    # adding a video keeps old assignments
    before = json.loads((out / "split_manifest.json").read_text())["videos"]
    make_labeled(lab, {"vid_new": 8})
    build_yolo_dataset(lab, out)
    after = json.loads((out / "split_manifest.json").read_text())["videos"]
    assert all(after[v] == s for v, s in before.items()) and "vid_new" in after


def test_extract_frames(tmp_path):
    path = tmp_path / "clip.avi"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    rng = np.random.default_rng(0)
    for _ in range(50):
        wr.write((rng.random((120, 160, 3)) * 255).astype(np.uint8))
    wr.release()
    n = extract_frames(path, tmp_path / "labeled", every_sec=1.0)
    assert n == 5
    assert len(list((tmp_path / "labeled" / "clip" / "images").glob("*.jpg"))) == 5
    assert (tmp_path / "labeled" / "clip" / "labels").is_dir()
    assert extract_frames(path, tmp_path / "l2", every_sec=1.0, min_sharpness=1e12) == 0


def test_cameras_of_one_scene_share_a_split():
    from src.data.dataset import assign_splits, group_of
    sizes = {}
    for sc in range(6):
        for cam in ("camA", "camB", "camC"):
            sizes[f"scene{sc}__{cam}"] = 10
    a = assign_splits(sizes)
    assert group_of("scene3__camB") == "scene3"
    for sc in range(6):
        assert len({a[f"scene{sc}__{c}"] for c in ("camA", "camB", "camC")}) == 1
    assert set(a.values()) == {"train", "val", "test"}
    # adding a camera of a known scene keeps that scene's split
    sizes["scene2__camD"] = 10
    b = assign_splits(sizes, existing=a)
    assert b["scene2__camD"] == a["scene2__camA"]
    with pytest.raises(ValueError, match="Not enough"):
        assign_splits({"s1__a": 5, "s1__b": 5, "s2__a": 5})        # only 2 scenes
