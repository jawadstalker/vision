import json

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.datasets.export import convert_samples
from src.distance.estimator import DistanceEstimator
from src.evaluation.match_eval import evaluate_dataset, iou_matrix, match_boxes
from src.evaluation.records import PredictionWriter
from src.sequence import OracleBackend, calib_from_sample, load_samples, run_sequence
from tests.test_datasets import H, K, T, W, car


def test_iou_and_matching():
    gt = [[0, 0, 10, 10], [100, 100, 120, 120]]
    pr = [[101, 101, 121, 121], [500, 500, 520, 520]]
    assert iou_matrix(gt, pr)[0, 0] == 0
    assert match_boxes(gt, pr, 0.5) == [(1, 0)]
    assert match_boxes([], pr) == []


def make_scene(tmp_path, n=60):
    img = tmp_path / "img.jpg"
    cv2.imwrite(str(img), np.full((20, 30, 3), 90, np.uint8))
    lines = []
    for f in range(n):
        lines.append(json.dumps({
            "video": "scene0__camA", "frame": f, "t": f * 0.1, "image": str(img),
            "image_size": [W, H], "K": K, "dist": [0, 0, 0, 0, 0], "T_cam_from_ann": T.tolist(),
            "objects": [
                {"id": "A", "cls": "car", **car(400.0 - 2.0 * f)},
                {"id": "B", "cls": "car", **car(200.0 - 2.0 * f, y=3.5)}]}))
    p = tmp_path / "samples.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def run_all(tmp_path, noise=0.8, drop=0.0, seed=0):
    samples = make_scene(tmp_path)
    lab, gt, pred = tmp_path / "labeled", tmp_path / "gt", tmp_path / "pred"
    convert_samples(samples, lab, gt, {"car": 0})
    cfg = load_config("configs/config.yaml")
    vids = load_samples(samples)
    for name, ss in vids.items():
        est = DistanceEstimator(calib_from_sample(ss[0]), cfg["target"]["height_m"], cfg)
        oracle = OracleBackend(gt / f"{name}.csv", noise, drop, seed=seed)
        with PredictionWriter(pred / f"{name}.csv") as rec:
            for fr in run_sequence(ss, est, oracle=oracle):
                rec.write(fr)
    return gt, pred


def test_oracle_pipeline_and_dataset_evaluation(tmp_path):
    gt, pred = run_all(tmp_path)
    r = evaluate_dataset(gt, pred, bands=((0, 200), (200, 500)))
    print(r["filtered"], r["raw_fused"], {k: v["filtered"].get("mape_pct") for k, v in r["bands"].items()})
    assert r["n_gt"] == 120 and r["recall"] == pytest.approx(1.0)
    assert r["false_positives"] == 0
    assert r["filtered"]["mape_pct"] < 6.0
    assert r["filtered"]["mape_pct"] <= r["raw_fused"]["mape_pct"]
    assert set(r["bands"]) == {"0-200m", "200-500m"}
    assert r["bands"]["200-500m"]["n_gt"] > 0 and "confidence" in r


def test_missed_detections_reduce_recall(tmp_path):
    gt, pred = run_all(tmp_path, drop=0.5, seed=1)
    r = evaluate_dataset(gt, pred)
    assert 0.3 < r["recall"] < 0.7
    matched = int(round(r["recall"] * r["n_gt"]))
    # a matched box can still have no distance (e.g. bbox noise pushes it under min_px)
    assert matched - 3 <= r["filtered"]["n"] <= matched
    assert r["valid_rate_of_matched"] == pytest.approx(r["filtered"]["n"] / matched)


def test_oracle_requires_ids(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("t,frame,obj_id,cls,x1,y1,x2,y2,range_m,depth_m,visibility\n"
                 "0,0,,car,1,1,5,5,100,100,1\n")
    with pytest.raises(ValueError, match="obj_id"):
        OracleBackend(p)
