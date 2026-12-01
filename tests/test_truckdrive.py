import csv
import json

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.datasets.export import convert_samples
from src.datasets.truckdrive import (build_samples, load_tf, quat_to_rot, t_cam_from_velodyne,
                                     transform_check, write_samples)
from src.distance.estimator import DistanceEstimator
from src.evaluation.match_eval import evaluate_dataset
from src.evaluation.records import PredictionWriter
from src.sequence import OracleBackend, calib_from_sample, load_samples, run_sequence

FX, CX, CY, W, H = 7303.0, 1920.0, 1054.0, 3848, 2168
CAM = "forward_left_narrow"


def tf_edge(parent, child, t, q):
    return {"header": {"seq": 0, "frame_id": parent}, "child_frame_id": child,
            "transform": {"translation": dict(zip("xyz", t)), "rotation": dict(zip("xyzw", q))}}


def box_for(x, y, z, h=1.5, w_m=1.8):
    """2D box (u0,v0,u1,v1) of a car whose lidar-frame center is (x, y, z); camera model as in
    the real scene: p_cam = (-y, -z, x - 3) for these transforms."""
    pc = np.array([-y, -z, x - 3.0])
    u, v = FX * pc[0] / pc[2] + CX, FX * pc[1] / pc[2] + CY
    hw, hh = FX * w_m / pc[2] / 2, FX * h / pc[2] / 2
    return [u - hw, v - hh, u + hw, v + hh], float(np.linalg.norm(pc)), pc[2]


def make_scene(tmp_path, frames=((63, 3172004958, 100.0), (65, 3272099583, 98.0))):
    s = tmp_path / "scene_t"
    for d in ("calibrations", "annotations/bounding_boxes", f"camera/leopard/{CAM}/images"):
        (s / d).mkdir(parents=True)
    cal = {"header": {}, "height": H, "width": W, "distortion_model": "plumb_bob", "D": [0, 0, 0, 0, 0],
           "K": [FX, 0, CX, 0, FX, CY, 0, 0, 1]}
    (s / "calibrations" / f"calib_camera_leopard_{CAM}.json").write_text(json.dumps(cal))
    wide = dict(cal, distortion_model="equidistant")
    (s / "calibrations" / "calib_camera_leopard_forward_left_wide.json").write_text(json.dumps(wide))
    tf = {"vehicle_cab": tf_edge("vehicle", "cab", (2.177, 0, -0.628), (0, 0, 0, 1)),
          "cab_velodyne": tf_edge("cab", "velodyne", (0, 0, -1.9), (1, 0, 0, 0)),
          f"cab_camera_leopard_{CAM}": tf_edge("cab", f"camera_leopard_{CAM}", (3.0, 0, -1.9),
                                               (0.5, 0.5, 0.5, 0.5))}
    (s / "calibrations" / "calib_tf_tree_full.json").write_text(json.dumps(tf))
    for idx, ts, X in frames:
        b, *_ = box_for(X, 0.0, -3.0)
        swapped = {"camera_name": CAM, "x0": b[2], "x1": b[0], "y0": b[1], "y1": b[3], "occluded": 0}
        objs = [
            {"Tracking_ID": 5, "class-id": "Vehicle-Passenger", "x": X, "y": 0.0, "z": -3.0, "l": 4.2,
             "w": 1.8, "h": 1.5, "yaw": 0.0, CAM: swapped},
            {"Tracking_ID": 6, "class-id": "Vehicle", "x": 150.0, "y": 0.0, "z": -2.0, "l": 14, "w": 2.5,
             "h": 3.8, CAM: swapped},                                    # tall -> dropped by height
            {"Tracking_ID": 7, "class-id": "Person", "x": 50.0, "y": 1.0, "z": -3.0, "l": 1, "w": 1,
             "h": 1.7, CAM: swapped},                                    # class not mapped
            {"Tracking_ID": 8, "class-id": "Vehicle-Passenger", "x": 70.0, "y": 0.0, "z": -3.0,
             "l": 4.2, "w": 1.8, "h": 1.5},                              # not seen by this camera
        ]
        (s / "annotations" / "bounding_boxes" / f"{idx:04d}_{ts}.json").write_text(json.dumps(objs))
        cv2.imwrite(str(s / "camera/leopard" / CAM / "images" / f"{idx:04d}_{ts + 115000}.jpg"),
                    np.zeros((8, 8, 3), np.uint8))
    cv2.imwrite(str(s / "camera/leopard" / CAM / "images" / "0061_3072000000.jpg"), np.zeros((8, 8, 3), np.uint8))
    return s


def test_quaternion_and_transform_chain():
    assert np.allclose(quat_to_rot(0.5, 0.5, 0.5, 0.5), [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    assert np.allclose(quat_to_rot(0, 0, 0, 1), np.eye(3))
    T = t_cam_from_velodyne(_edges(), CAM)
    p = T[:3, :3] @ np.array([100.0, 0.0, -3.0]) + T[:3, 3]
    assert p == pytest.approx([0.0, 3.0, 97.0])


def _edges():
    return {"cab": ("vehicle", np.eye(3), np.array([2.177, 0, -0.628])),
            "velodyne": ("cab", quat_to_rot(1, 0, 0, 0), np.array([0, 0, -1.9])),
            f"camera_leopard_{CAM}": ("cab", quat_to_rot(0.5, 0.5, 0.5, 0.5), np.array([3.0, 0, -1.9]))}


def test_build_samples(tmp_path):
    scene = make_scene(tmp_path)
    samples, rep = build_samples(scene, [CAM])
    assert [s["frame"] for s in samples] == [63, 65]                 # 0061 has no annotation
    s = samples[0]
    assert s["video"] == "scene_t__forward_left_narrow" and s["image_size"] == [W, H]
    assert s["t"] == pytest.approx(3.172004958) and s["K"][0][0] == FX
    assert len(s["objects"]) == 1                                    # truck, person, unseen car removed
    o = s["objects"][0]
    box, rng, depth = box_for(100.0, 0.0, -3.0)
    assert o["id"] == "T5" and o["cls"] == "car" and o["height_m"] == 1.5
    assert o["bbox_xyxy"] == pytest.approx(box) and o["bbox_xyxy"][0] < o["bbox_xyxy"][2]   # un-swapped
    assert o["range_m"] == pytest.approx(rng, abs=1e-6) and o["depth_m"] == pytest.approx(97.0)
    assert rep["stats"]["dropped_height_out_of_range"] == 2 and "occluded" in rep["camera_box_keys"]
    assert rep["check"]["ok"] and rep["check"]["median_px"] < 1.0


def test_rejects_distorted_camera_and_flags_wrong_boxes(tmp_path):
    scene = make_scene(tmp_path)
    with pytest.raises(ValueError, match="equidistant"):
        build_samples(scene, ["forward_left_wide"])
    bad = transform_check([(400.0, 100.0)] * 5)          # center 400 px away from a 100 px box
    assert not bad["ok"] and transform_check([])["ok"] is False


def test_end_to_end_adapter_export_oracle_evaluation(tmp_path):
    frames = [(2 * i + 1, 1_000_000_000 + i * 100_000_000, 330.0 - 2.0 * i) for i in range(60)]
    scene = make_scene(tmp_path, frames)
    samples, rep = build_samples(scene, [CAM])
    assert rep["check"]["ok"]
    out = tmp_path / "samples.jsonl"
    write_samples(samples, out)
    gt = tmp_path / "gt"
    st = convert_samples(out, tmp_path / "labeled", gt, {"car": 0}, min_h_px=6.0, copy_images=False)
    assert st["frames"] == 60 and st["objects"] == 60
    rows = list(csv.DictReader(open(gt / "scene_t__forward_left_narrow.csv")))
    assert rows[0]["obj_id"] == "T5" and rows[0]["height_m"] == "1.50"
    label = (tmp_path / "labeled/scene_t__forward_left_narrow/labels/scene_t__forward_left_narrow_000001.txt").read_text().split()
    assert label[0] == "0" and all(0 <= float(v) <= 1 for v in label[1:])

    cfg = load_config("configs/config.yaml")
    ss = load_samples(out)["scene_t__forward_left_narrow"]
    est = DistanceEstimator(calib_from_sample(ss[0]), 1.5, cfg)        # true height of the synthetic car
    oracle = OracleBackend(gt / "scene_t__forward_left_narrow.csv", noise_px=1.0, seed=1)
    pred = tmp_path / "pred"
    with PredictionWriter(pred / "scene_t__forward_left_narrow.csv") as rec:
        for fr in run_sequence(ss, est, oracle=oracle):
            rec.write(fr)
    r = evaluate_dataset(gt, pred, bands=((0, 200), (200, 400)))
    print(r["filtered"], {k: v["filtered"].get("mape_pct") for k, v in r["bands"].items()})
    assert r["recall"] == pytest.approx(1.0) and r["filtered"]["mape_pct"] < 5.0
