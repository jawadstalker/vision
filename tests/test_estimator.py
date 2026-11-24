import numpy as np
import pytest

from src.config import load_config
from src.distance.estimator import DistanceEstimator
from src.evaluation.metrics import band_report, confidence_report, summary
from tests.test_distance import CAM_H, CAR_H, car_bbox, make_calib


def simulate(seed=0, px_noise=1.0, fps=10, v=15.0, y0=500.0, y1=60.0, outlier_every=37):
    cfg = load_config("configs/config.yaml")
    calib = make_calib()
    eng = DistanceEstimator(calib, CAR_H, cfg)
    rng = np.random.default_rng(seed)
    gt, raw, filt, conf = [], [], [], []
    n = int((y0 - y1) / v * fps)
    for i in range(n):
        t, Y = i / fps, y0 - v * i / fps
        bbox = np.array(car_bbox(calib, Y)) + rng.normal(0, px_noise, 4)
        if outlier_every and i % outlier_every == 20:      # corrupted detection
            bbox[1] -= 12
            bbox[3] += 12
        o = eng.update(1, t, bbox, det_conf=0.85)
        if o.range_m is None:
            continue
        gt.append(np.hypot(Y, CAM_H)); raw.append(o.raw_range_m)
        filt.append(o.range_m); conf.append(o.confidence)
    return map(np.array, (gt, raw, filt, conf))


def test_filter_improves_over_raw_fusion():
    gt, raw, filt, _ = simulate()
    s_raw, s_filt = summary(gt, raw), summary(gt, filt)
    print("raw", s_raw, "\nfiltered", s_filt, "\nbands", band_report(gt, filt))
    assert s_filt["mape_pct"] < s_raw["mape_pct"]
    assert s_filt["mape_pct"] < 10.0


def test_confidence_tracks_error():
    gt, raw, filt, conf = simulate(seed=3)
    cr = confidence_report(conf, gt, filt)
    print(cr)
    assert cr["spearman"] > 0.0


def test_far_confidence_lower_than_near():
    gt, _, _, conf = simulate(seed=1)
    assert conf[gt > 350].mean() < conf[gt < 150].mean()
