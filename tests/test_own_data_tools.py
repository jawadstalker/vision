import numpy as np
import pytest

from src.calibration.extrinsic import fit_extrinsic
from src.data.groundtruth import build_gt, ground_to_range, load_marks, parse_time, write_gt
from src.data.marking import load_frame, save_markers, zoom_to_image_coords
from src.evaluation.evaluate import load_gt
from src.evaluation.filter_compare import evaluate_filters
from tests.test_distance import make_calib, project
from tests.test_sequence_eval import run_all


def test_parse_time():
    assert parse_time("12.5") == 12.5
    assert parse_time("1:05") == 65.0
    assert parse_time("1:05.5") == 65.5
    assert parse_time("0:01:05") == 65.0


def test_marks_to_gt_interpolation(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("# comment\ntime,distance_m\n0:00,400\n0:10,200\n0:30,100\n")
    t, d = load_marks(f)
    assert list(d) == [400, 200, 100]
    to, do, warns = build_gt(t, d, fps=10, max_gap_s=15)
    assert do[0] == 400 and do[-1] == 100 and len(to) == 301
    assert np.interp(5.0, to, do) == pytest.approx(300.0)
    assert len(warns) == 1 and "20.0s" in warns[0]
    out = tmp_path / "gt.csv"
    write_gt(out, to, do)
    gt_t, gt_d = load_gt(out)                       # same reader the evaluation uses
    assert len(gt_t) == 301 and gt_d[0] == pytest.approx(400)
    t2, d2, _ = build_gt(t, d, interpolate=False)
    assert len(t2) == 3


def test_marks_validation(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("5,100\n5,90\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_marks(f)


def test_ground_to_range():
    assert ground_to_range(100.0, 6.0, 1.432) == pytest.approx(np.hypot(100.0, 6.0 - 0.716))


def test_zoom_coordinates():
    assert zoom_to_image_coords(55, 55, 100, 200, 10) == pytest.approx((105.0, 205.0))
    assert zoom_to_image_coords(0, 0, 100, 200, 10) == pytest.approx((99.5, 199.5))


def test_saved_markers_feed_extrinsic_fit(tmp_path):
    true = make_calib(pitch=3.0)
    marks = [(*project(true, (0, D, 0)), D) for D in (50, 100, 200, 300, 400, 500)]
    f = tmp_path / "markers.csv"
    save_markers(f, marks)
    arr = np.loadtxt(f, delimiter=",", skiprows=1)         # exactly how extrinsic.py reads it
    fitted, rep = fit_extrinsic(make_calib(pitch=0.0), arr, fix_height=True)
    assert fitted.pitch_deg == pytest.approx(3.0, abs=0.02)


def test_load_frame_image(tmp_path):
    import cv2
    p = tmp_path / "x.png"
    cv2.imwrite(str(p), np.full((10, 20, 3), 7, np.uint8))
    assert load_frame(p).shape == (10, 20, 3)
    with pytest.raises(FileNotFoundError):
        load_frame(tmp_path / "missing.mp4")


def test_filter_comparison(tmp_path):
    gt, pred = run_all(tmp_path, noise=1.5)
    rep = evaluate_filters(gt, pred, bands=((0, 200), (200, 500)))
    print({k: round(v["overall"]["mape_pct"], 2) for k, v in rep.items()})
    assert {"none", "median5", "ema0.3", "kalman"} <= set(rep)
    assert rep["none"]["overall"]["n"] == rep["kalman"]["overall"]["n"] > 50
    assert rep["kalman"]["overall"]["mape_pct"] <= rep["none"]["overall"]["mape_pct"]
    assert min(r["overall"]["mape_pct"] for r in rep.values()) < rep["none"]["overall"]["mape_pct"]


def test_filter_comparison_single_target(tmp_path):
    import csv
    from src.evaluation.filter_compare import collect_single_target, evaluate_sequences
    gt, pred = run_all(tmp_path, noise=1.5)
    rows = [r for r in csv.DictReader(open(gt / "scene0__camA.csv")) if r["obj_id"] == "A"]
    single = tmp_path / "gt_single.csv"
    single.write_text("t,distance_m\n" + "\n".join(f"{r['t']},{r['range_m']}" for r in rows))
    seqs = collect_single_target(single, pred / "scene0__camA.csv", track_id=1)
    rep = evaluate_sequences(seqs, bands=((0, 500),))
    assert rep["none"]["overall"]["n"] > 30
    assert min(r["overall"]["mape_pct"] for r in rep.values()) < rep["none"]["overall"]["mape_pct"]
    with pytest.raises(ValueError):
        collect_single_target(single, pred / "scene0__camA.csv", track_id=99)
