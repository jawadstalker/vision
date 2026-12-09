import numpy as np
import pytest

from src.evaluation.diagnose import by_attribute
from src.filtering.temporal import KalmanDistanceFilter


def feed(f, zs, dt=0.1, w=1.0):
    return [f.update(i * dt, z, w).value for i, z in enumerate(zs)]


def test_bad_first_measurement_is_abandoned_after_two_consistent_rejects():
    f = KalmanDistanceFilter()
    out = feed(f, [208.0, 115.0, 113.0, 114.0, 113.5, 114.0])
    assert out[0] == 208.0 and out[1] == pytest.approx(208.0)         # first reject: held
    assert out[2] == pytest.approx(114.0, abs=1.5)                    # second consistent reject: restart
    assert all(abs(v - 114.0) < 3 for v in out[3:])
    old = KalmanDistanceFilter(consistent_rejects=1)                  # old behaviour: stuck
    stuck = feed(old, [208.0, 115.0, 113.0, 114.0, 113.5, 114.0])
    assert stuck[3] == pytest.approx(208.0, abs=1.0)


def test_drifting_box_sequence_recovers_within_three_samples():
    out = feed(KalmanDistanceFilter(), [230.0, 171.0, 131.0, 110.0, 98.0])       # real worst case T5
    assert out[1] == pytest.approx(230.0) and out[2] == pytest.approx(230.0)
    assert out[3] == pytest.approx(120.5, abs=0.6)                    # mean of the two agreeing rejects


def test_single_outlier_is_still_held_and_real_data_unaffected():
    f = KalmanDistanceFilter()
    out = feed(f, [100.0] * 10 + [300.0] + [100.0] * 5)
    assert out[10] == pytest.approx(100.0, abs=2.0)                   # spike rejected
    assert max(abs(v - 100) for v in out[11:]) < 3.0
    smooth = feed(KalmanDistanceFilter(), [200 - 2.0 * i for i in range(40)])
    assert abs(smooth[-1] - (200 - 78)) < 3.0                         # a normal ramp is tracked


def test_by_attribute_has_no_duplicate_bins():
    recs = [{"pred": 10.0, "raw": 10.0, "gt": 10.0, "matched": True, "accepted": 1.0,
             "attr_score": (1.0 if i % 10 else 0.4 + i / 1000)} for i in range(100)]
    rows = by_attribute(recs, "attr_score")
    assert [n for n, _ in rows] == ["== 1", "other"] and sum(s["n"] for _, s in rows) == 100
    recs2 = [{"pred": 1.0, "raw": 1.0, "gt": 1.0, "matched": True, "accepted": 1.0, "attr_x": float(i)}
             for i in range(40)]
    rows2 = by_attribute(recs2, "attr_x")
    assert len(rows2) == 4 and sum(s["n"] for _, s in rows2) == 40    # every row in exactly one bin
    assert [n for n, _ in by_attribute(
        [{"pred": 1.0, "raw": 1.0, "gt": 1.0, "matched": True, "accepted": 1.0, "scene": s}
         for s in ("a", "a", "b")], "scene")] == ["a", "b"]
