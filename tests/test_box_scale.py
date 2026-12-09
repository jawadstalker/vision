import csv

import numpy as np
import pytest

from src.config import load_config
from src.distance import geometry_size
from src.distance.estimator import DistanceEstimator
from src.evaluation.box_scale import collect, fit_report
from tests.test_distance import CAR_H, car_bbox, make_calib


def test_box_scale_multiplies_the_size_range():
    c = make_calib()
    box = car_bbox(c, 200.0)
    base = geometry_size.estimate(c, box, 0.9, CAR_H)
    scaled = geometry_size.estimate(c, box, 0.9, CAR_H, box_scale=1.1)
    assert scaled.range_m == pytest.approx(1.1 * base.range_m, rel=1e-9)
    assert scaled.weight == pytest.approx(base.weight)         # looseness does not change the weight
    assert scaled.info["box_scale"] == 1.1
    with pytest.raises(ValueError):
        geometry_size.estimate(c, box, 0.9, CAR_H, box_scale=0.0)


def test_box_scale_from_config_reaches_the_estimator():
    box = car_bbox(make_calib(), 200.0)
    cfg = load_config("configs/config.yaml")
    c0 = make_calib(height=0.0)                              # ground method off: size method only
    a = DistanceEstimator(c0, CAR_H, cfg).update(1, 0.0, box, 0.9).raw_range_m
    cfg["distance"]["size_method"]["box_scale"] = 1.25
    b = DistanceEstimator(c0, CAR_H, cfg).update(1, 0.0, box, 0.9).raw_range_m
    assert a is not None and b == pytest.approx(1.25 * a, rel=1e-9)


def _write(tmp_path, scenes, looseness):
    """gt ranges 60..400 m; the predictions' raw range is gt / looseness[scene] (too short if > 1)."""
    gt_dir, pr_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir(); pr_dir.mkdir()
    rng = np.random.default_rng(0)
    for scene in scenes:
        name = f"{scene}__cam"
        with open(gt_dir / f"{name}.csv", "w", newline="") as fg, open(pr_dir / f"{name}.csv", "w", newline="") as fp:
            g, p = csv.writer(fg), csv.writer(fp)
            g.writerow(["t", "frame", "obj_id", "cls", "x1", "y1", "x2", "y2", "range_m"])
            p.writerow(["frame", "t", "track_id", "x1", "y1", "x2", "y2", "det_conf", "range_m",
                        "raw_range_m", "confidence", "level", "accepted"])
            for f in range(40):
                r = 60.0 + 340.0 * f / 39
                box = [100, 100, 140, 130]
                g.writerow([f * 0.1, f, 1, "car", *box, f"{r:.3f}"])
                raw = r / looseness[scene] * (1 + 0.01 * rng.standard_normal())
                p.writerow([f, f * 0.1, 1, *box, 0.9, f"{raw:.3f}", f"{raw:.3f}", 0.7, "high", 1])
    return gt_dir, pr_dir


def test_fit_recovers_looseness_and_loso_improves(tmp_path):
    gt, pr = _write(tmp_path, ["s1", "s2", "s3"], {"s1": 1.10, "s2": 1.12, "s3": 1.08})
    rep = fit_report(collect(gt, pr, min_range=50, max_range=500), current_scale=1.0)
    assert rep["k_pooled"] == pytest.approx(1.10, abs=0.02)
    assert rep["recommended_scale"] == pytest.approx(rep["k_pooled"])
    assert set(rep["per_scene"]) == {"s1", "s2", "s3"} and len(rep["loso"]) == 3
    for row in rep["loso"]:
        assert row["after"]["mape_pct"] < row["before"]["mape_pct"]
        assert abs(row["after"]["bias_pct"]) < 3.0 < abs(row["before"]["bias_pct"])


def test_fit_accounts_for_the_scale_used_to_make_the_predictions(tmp_path):
    gt, pr = _write(tmp_path, ["s1", "s2"], {"s1": 1.0, "s2": 1.0})     # predictions are already exact
    rep = fit_report(collect(gt, pr), current_scale=1.1)                  # but were made with 1.1
    assert rep["k_pooled"] == pytest.approx(1.0, abs=0.02)
    assert rep["recommended_scale"] == pytest.approx(1.1, abs=0.03)


def test_single_scene_has_no_loso_and_range_filter_works(tmp_path):
    gt, pr = _write(tmp_path, ["only"], {"only": 1.1})
    rep = fit_report(collect(gt, pr, min_range=200, max_range=300))
    assert rep["loso"] == [] and 0 < rep["n"] < 40
    with pytest.raises(ValueError):
        fit_report(collect(gt, pr, min_range=900, max_range=1000))
