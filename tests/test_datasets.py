import json

import cv2
import numpy as np
import pytest

from src.data.dataset import build_yolo_dataset
from src.datasets.cuboid import box_corners, project_cuboid
from src.datasets.export import convert_samples
from src.datasets.inspect_scene import describe, inspect_scene

W, H = 1920, 1080
K = [[3000, 0, 960], [0, 3000, 540], [0, 0, 1]]
CAM_H = 1.5
# annotation frame: x forward, y left, z up. camera optical: z fwd, x right, y down.
R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
T = np.eye(4)
T[:3, :3] = R
T[:3, 3] = -R @ np.array([0, 0, CAM_H])


def car(x, y=0.0):
    return dict(center=[x, y, 0.725], size_lwh=[4.0, 1.8, 1.45], yaw=0.0)


def test_box_corners_orientation():
    c0 = box_corners([0, 0, 0], [4, 2, 1], 0.0)
    assert c0[:, 0].max() == pytest.approx(2) and c0[:, 1].max() == pytest.approx(1)
    c90 = box_corners([0, 0, 0], [4, 2, 1], np.pi / 2)
    assert c90[:, 1].max() == pytest.approx(2) and c90[:, 0].max() == pytest.approx(1)


def test_projection_range_and_size():
    p = project_cuboid(**car(100.0), T_cam_from_ann=T, K=K, dist=None, image_size=(W, H))
    assert p is not None
    assert p.range_m == pytest.approx(np.hypot(100.0, CAM_H - 0.725), rel=1e-6)
    x1, y1, x2, y2 = p.bbox_xyxy
    assert abs((x1 + x2) / 2 - 960) < 5                      # car straight ahead
    assert p.h_px == pytest.approx(3000 * 1.45 / 100, rel=0.08)
    assert p.visibility == pytest.approx(1.0)


def test_projection_rejections():
    assert project_cuboid(**car(-20.0), T_cam_from_ann=T, K=K, dist=None, image_size=(W, H)) is None
    assert project_cuboid(**car(100.0, y=-200.0), T_cam_from_ann=T, K=K, dist=None,
                          image_size=(W, H)) is None          # far outside the image
    edge = project_cuboid(**car(60.0, y=-19.5), T_cam_from_ann=T, K=K, dist=None,
                          image_size=(W, H), min_visibility=0.05)
    assert edge is not None and edge.visibility < 1.0


def write_sample_set(tmp_path, n_scenes=3, n_frames=4):
    lines = []
    for s in range(n_scenes):
        for f in range(n_frames):
            img = tmp_path / f"raw_{s}_{f}.jpg"
            cv2.imwrite(str(img), np.full((H // 4, W // 4, 3), 100, np.uint8))
            lines.append(json.dumps({
                "video": f"scene{s}__camA", "frame": f, "t": f * 0.1, "image": str(img),
                "image_size": [W, H], "K": K, "dist": [0, 0, 0, 0, 0],
                "T_cam_from_ann": T.tolist(),
                "objects": [
                    {"id": "a", "cls": "car", **car(100.0 + 5 * f)},
                    {"id": "b", "cls": "car", **car(900.0)},        # far -> too small
                    {"id": "c", "cls": "pedestrian", **car(50.0)},  # class not exported
                    {"id": "d", "cls": "car", **car(-30.0)},        # behind camera
                ]}))
    p = tmp_path / "samples.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def test_convert_samples_and_dataset_split(tmp_path):
    samples = write_sample_set(tmp_path)
    lab, gt = tmp_path / "labeled", tmp_path / "gt"
    st = convert_samples(samples, lab, gt, {"car": 0}, min_h_px=6.0)
    assert st["frames"] == 12 and st["objects"] == 12
    assert st["dropped_too_small"] == 12 and st["dropped_class"] == 12
    assert st["dropped_not_visible"] == 12

    label = (lab / "scene0__camA" / "labels" / "scene0__camA_000000.txt").read_text().split()
    assert label[0] == "0" and len(label) == 5 and all(0 <= float(v) <= 1 for v in label[1:])

    rows = (gt / "scene0__camA.csv").read_text().strip().splitlines()
    assert rows[0].startswith("t,frame,obj_id") and len(rows) == 1 + 4
    assert float(rows[1].split(",")[8]) == pytest.approx(np.hypot(100.0, CAM_H - 0.725), rel=1e-3)

    rep = build_yolo_dataset(lab, tmp_path / "yolo")          # scenes are the split unit
    assert sorted(c["videos"] for c in rep["splits"].values()) == [1, 1, 1]


def test_inspector(tmp_path):
    scene = tmp_path / "scene_1"
    (scene / "calibrations").mkdir(parents=True)
    (scene / "annotations" / "bounding_boxes").mkdir(parents=True)
    (scene / "calibrations" / "calib_camera_x.json").write_text(
        json.dumps({"K": [1, 0, 2, 0, 1, 3, 0, 0, 1], "name": "cam"}))
    (scene / "annotations" / "bounding_boxes" / "0001_1.json").write_text(
        json.dumps([{"center": [1, 2, 3], "size": [4, 2, 1.5], "label": "car"}]))
    cv2.imwrite(str(scene / "frame.jpg"), np.zeros((20, 30, 3), np.uint8))
    rep = inspect_scene(scene)
    assert "calib_camera_x.json" in rep and "'center'" in rep and "shape (h,w,c) = (20, 30, 3)" in rep
    assert describe({"a": [1, 2]})[0].startswith("dict")


def test_inspector_generic_layout(tmp_path):
    seq = tmp_path / "seq_uuid"
    (seq / "meta").mkdir(parents=True)
    (seq / "labels").mkdir()
    (seq / "meta" / "calib.json").write_text(json.dumps({"camera_0": {"K": [1, 0, 2], "T": [[1, 0], [0, 1]]}}))
    (seq / "labels" / "0001.json").write_text(json.dumps({"boxes": [{"id": 3, "xyz": [1, 2, 3]}]}))
    (seq / "labels" / "0002.json").write_text("{}")
    rep = inspect_scene(seq)
    assert "other JSON files" in rep
    assert "meta" in rep and "'camera_0'" in rep
    assert "labels" in rep and "'boxes'" in rep and "2 json files" in rep


def test_hf_scene_size_summary():
    from types import SimpleNamespace as NS
    from src.cli.hf_scene_size import human, summarize
    entries = [NS(path="scene_1/camera", size=None),
               NS(path="scene_1/camera/a.zip", size=3_000_000_000),
               NS(path="scene_1/camera/b.zip", size=1_000_000_000),
               NS(path="scene_1/annotations/x.zip", size=50_000_000),
               NS(path="scene_1/readme.txt", size=1_000)]
    s = summarize(entries, "scene_1", top=2)
    assert s["total"] == 4_050_001_000 and s["n_files"] == 4
    assert s["groups"]["camera"] == 4_000_000_000 and s["groups"]["annotations"] == 50_000_000
    assert s["groups"]["(files directly here)"] == 1_000
    assert [p for _, p in s["largest"]] == ["scene_1/camera/a.zip", "scene_1/camera/b.zip"]
    assert human(4_050_001_000) == "4.05 GB" and human(512) == "512 B"
