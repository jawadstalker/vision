import numpy as np
import pytest

from src.confidence.confidence import ConfidenceInputs, bbox_sharpness, score
from src.distance.types import DistanceEstimate
from src.evaluation.metrics import band_report, confidence_report, summary
from src.filtering.temporal import EmaFilter, KalmanDistanceFilter, MedianFilter, TrackFilterBank
from src.fusion.fusion import fuse


def est(m, d, w):
    return DistanceEstimate(m, d, w)


# ---------------- fusion ----------------
def test_fusion_weighted_mean():
    r = fuse([est("a", 100, 1.0), est("b", 110, 0.5)])
    assert r.range_m == pytest.approx((100 * 1.0 + 110 * 0.5) / 1.5)
    assert r.n_used == 2
    assert r.disagreement == pytest.approx(10 / r.range_m)


def test_fusion_drops_low_weight_and_invalid():
    r = fuse([est("a", 100, 0.8), est("b", 300, 0.01), DistanceEstimate("c", None, 0.0)])
    assert r.range_m == pytest.approx(100) and r.n_used == 1 and r.disagreement is None


def test_fusion_empty():
    assert fuse([]).range_m is None


# ---------------- filters ----------------
def test_kalman_rejects_outlier_and_tracks_ramp():
    f = KalmanDistanceFilter()
    for i in range(30):
        out = f.update(i * 0.1, 200 - 1.0 * i, 1.0)      # 10 m/s approach
    assert abs(out.value - (200 - 29)) < 2.0
    spike = f.update(3.0, 400.0, 1.0)
    assert not spike.accepted and abs(spike.value - 170) < 5
    after = f.update(3.1, 169.0, 1.0)
    assert after.accepted


def test_kalman_reinitializes_after_persistent_jump():
    f = KalmanDistanceFilter(max_rejects=3)
    for i in range(20):
        f.update(i * 0.1, 100.0, 1.0)
    outs = [f.update(2.0 + i * 0.1, 300.0, 1.0) for i in range(4)]
    assert outs[-1].value == pytest.approx(300.0, rel=0.01)


def test_low_weight_measurements_move_filter_less():
    a, b = KalmanDistanceFilter(), KalmanDistanceFilter()
    for i in range(10):
        a.update(i * 0.1, 100.0, 1.0)
        b.update(i * 0.1, 100.0, 1.0)
    va = a.update(1.0, 106.0, 1.0).value
    vb = b.update(1.0, 106.0, 0.1).value
    assert abs(vb - 100) < abs(va - 100)


def test_median_and_ema_interface():
    for f in (MedianFilter(5), EmaFilter(0.5)):
        outs = [f.update(i, 100.0 + (50 if i == 3 else 0), 1.0).value for i in range(8)]
        assert max(outs[4:]) < 130


def test_bank_prunes_stale_tracks():
    bank = TrackFilterBank(KalmanDistanceFilter, max_age_s=1.0)
    bank.update(1, 0.0, 100.0)
    bank.update(2, 5.0, 100.0)
    assert 1 not in bank.filters and 2 in bank.filters


# ---------------- confidence ----------------
def base(**kw):
    d = dict(det_conf=0.9, h_px=80, truncated=False, support=0.95, disagreement=0.03,
             sharpness=0.9, temporal_rel_std=0.01, track_frames=20)
    d.update(kw)
    return ConfidenceInputs(**d)


def test_confidence_monotonic():
    good = score(base()).score
    assert good > 0.6
    assert score(base(h_px=10)).score < good
    assert score(base(truncated=True)).score < good
    assert score(base(disagreement=0.5)).score < good
    assert score(base(det_conf=0.3)).score < good
    assert score(base(track_frames=1)).score < good
    bad = score(base(h_px=8, disagreement=0.5, det_conf=0.3, support=0.3, truncated=True))
    assert bad.level == "low"
    assert score(base()).level == "high"


def test_sharpness_blur_lowers_score():
    rng = np.random.default_rng(1)
    sharp = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
    import cv2
    blur = cv2.GaussianBlur(sharp, (0, 0), 6)
    box = [10, 10, 150, 110]
    assert bbox_sharpness(sharp, box) > bbox_sharpness(blur, box)
    assert bbox_sharpness(sharp, [5, 5, 7, 7]) is None


# ---------------- metrics ----------------
def test_metrics_bands_and_confidence_report():
    rng = np.random.default_rng(0)
    gt = rng.uniform(50, 500, 600)
    conf = rng.uniform(0, 1, 600)
    pred = gt * (1 + rng.normal(0, 0.2 * (1.2 - conf)))      # higher conf -> lower error
    rep = band_report(gt, pred)
    assert set(rep) == {"50-200m", "200-500m"}
    assert summary(gt, gt)["mape_pct"] == 0
    cr = confidence_report(conf, gt, pred)
    assert cr["spearman"] > 0.2
    assert cr["bins"][0]["mape_pct"] > cr["bins"][-1]["mape_pct"]
