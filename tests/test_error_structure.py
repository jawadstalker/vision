import numpy as np
import pytest

from src.evaluation.error_structure import error_structure


def seqs(bias_sd, noise_sd, n_tracks=40, n=30, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_tracks):
        gt = np.linspace(400, 100, n)
        e = rng.normal(0, bias_sd) + rng.normal(0, noise_sd, n) + drift * np.linspace(-1, 1, n)
        out.append({"t": np.arange(n) * 0.2, "raw": gt * (1 + e), "support": np.ones(n), "gt": gt})
    return out


def test_constant_error_per_track_is_between():
    r = error_structure(seqs(bias_sd=0.08, noise_sd=0.01))
    assert r["between_share"] > 0.9 and r["tracks"] == 40 and r["n"] == 1200
    assert r["rms_total_pct"] == pytest.approx(np.hypot(r["rms_between_pct"], r["rms_within_pct"]), rel=1e-9)


def test_pure_jitter_is_within_with_no_autocorrelation():
    r = error_structure(seqs(bias_sd=0.0, noise_sd=0.08))
    assert r["between_share"] < 0.2 and abs(r["lag1_autocorr"]) < 0.15


def test_slow_drift_shows_positive_autocorrelation():
    r = error_structure(seqs(bias_sd=0.0, noise_sd=0.005, drift=0.1))
    assert r["lag1_autocorr"] > 0.8


def test_filters_short_tracks_and_out_of_range_points():
    s = seqs(0.05, 0.01, n_tracks=3, n=4)                       # all shorter than min_len=5
    with pytest.raises(ValueError):
        error_structure(s)
    s = seqs(0.05, 0.01, n_tracks=3, n=30)
    for q in s:
        q["gt"][:] = 900.0                                      # outside 50-500 m
    with pytest.raises(ValueError):
        error_structure(s)
