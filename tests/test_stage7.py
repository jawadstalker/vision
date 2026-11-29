import csv
import json
import time

import cv2
import numpy as np
import pytest

from src.confidence.confidence import DEFAULT_PARAMS, FACTOR_KEYS, geometric_score, score, ConfidenceInputs
from src.config import load_config
from src.detection.tracker import TrackedDetection
from src.distance.estimator import DistanceEstimator
from src.evaluation.benchmark import benchmark_frames
from src.evaluation.perturb import make_perturbation
from src.evaluation.robustness import run_condition, summarize_condition
from src.evaluation.tune_confidence import (VideoRows, rows_from_multi, rows_from_single,
                                            suggest_thresholds, tune, weights_from_cfg)
from src.pipeline import DistancePipeline
from src.stabilization.shake import ShakeEstimator
from tests.test_distance import car_bbox
from tests.test_pipeline import FPS, H, W, FakeBackend, gt_distance_y, small_calib
from tests.test_sequence_eval import run_all


def textured(seed=0, h=H, w=W):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32) * 255, (0, 0), 2.5)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def shifted(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)


# ---------------- shake ----------------
def test_shake_estimate_matches_true_shift():
    base = textured()
    est = ShakeEstimator()
    assert est.update(base) == (0.0, 0.0)
    for dx, dy in [(3.4, -2.2), (-5.0, 4.0), (0.0, 1.3)]:
        sx, sy = est.update(shifted(base, dx, dy))
        assert (sx, sy) == pytest.approx((dx, dy), abs=0.4)


def test_shake_ignores_moving_object_and_unreliable_estimates():
    base = textured()
    est = ShakeEstimator(max_shift_px=10.0)
    box = (200, 120, 300, 200)
    est.update(base, [box])
    cur = shifted(base, 2.0, -3.0).copy()
    cur[150:210, 330:420] = 255                              # a "car" appears elsewhere
    sx, sy = est.update(cur, [(330, 150, 420, 210), box])
    assert (sx, sy) == pytest.approx((2.0, -3.0), abs=0.6)
    held = est.update(shifted(base, 25.0, 0.0))              # beyond max_shift: keep previous
    assert held == (sx, sy)
    est.reset()
    assert est.update(base) == (0.0, 0.0)


def test_process_detections_applies_shift_to_estimator_input():
    calib = small_calib()
    box = car_bbox(calib, 150.0)
    det = [TrackedDetection(1, tuple(box), 0.9, 0)]
    cfg = load_config("configs/config.yaml")
    a = DistancePipeline(FakeBackend(calib), DistanceEstimator(calib, 1.432, cfg))
    b = DistancePipeline(FakeBackend(calib), DistanceEstimator(calib, 1.432, cfg))
    shifted_box = [box[0] + 4, box[1] + 6, box[2] + 4, box[3] + 6]
    r_ref = a.process_detections(det, 0, 0.0)
    r_fix = b.process_detections([TrackedDetection(1, tuple(shifted_box), 0.9, 0)], 0, 0.0,
                                 shift=(4.0, 6.0))
    assert r_fix.tracks[0].bbox == tuple(shifted_box)         # drawn box stays raw
    assert r_fix.tracks[0].output.raw_range_m == pytest.approx(r_ref.tracks[0].output.raw_range_m)


def test_stabilized_pipeline_reduces_ground_range_jitter():
    calib = small_calib()
    cfg = load_config("configs/config.yaml")
    base = textured()
    Y = 150.0
    true_box = np.array(car_bbox(calib, Y))
    rng = np.random.default_rng(3)
    offsets, off = [], np.zeros(2)
    for _ in range(40):
        off = 0.8 * off + rng.normal(0, 1.5, 2)
        offsets.append(off.copy())

    class ShakyBackend:
        def __init__(self): self.i = 0
        def process(self, frame):
            dx, dy = offsets[self.i]; self.i += 1
            b = true_box + np.array([dx, dy, dx, dy])
            return [TrackedDetection(1, tuple(b), 0.9, 0)]

    def run(stab):
        stabilizer = None
        if stab:
            stabilizer = ShakeEstimator()
            stabilizer.set_reference(base)            # the unshaken calibration frame
        pipe = DistancePipeline(ShakyBackend(), DistanceEstimator(calib, 1.432, cfg), stabilizer)
        out = []
        for i, (dx, dy) in enumerate(offsets):
            r = pipe.process_frame(shifted(base, dx, dy), i, i / FPS)
            out.append(r.tracks[0].output.estimates[1].range_m)      # ground-plane method
        return np.array(out)

    plain, fixed = run(False), run(True)
    truth = np.hypot(Y, 6.0)
    assert np.std(fixed) < 0.6 * np.std(plain)
    assert np.mean(np.abs(fixed - truth) / truth) < np.mean(np.abs(plain - truth) / truth)


# ---------------- benchmark ----------------
def test_benchmark_report_and_targets():
    calib = small_calib()
    frames = [np.zeros((H, W, 3), np.uint8)] * 12

    class SlowBackend:
        def __init__(self, s): self.s = s
        def process(self, frame):
            time.sleep(self.s)
            return []

    fast = DistancePipeline(SlowBackend(0.005), DistanceEstimator(calib, 1.432))
    r = benchmark_frames(fast, frames, warmup=2)
    assert r["frames"] == 10 and r["meets_fps_target"] and r["meets_latency_target"]
    assert r["detect_track_ms_mean"] >= 4.0 and r["latency_ms_p95"] >= r["latency_ms_p50"]
    assert isinstance(fast.backend, SlowBackend)              # original backend restored

    slow = DistancePipeline(SlowBackend(0.3), DistanceEstimator(calib, 1.432))
    r2 = benchmark_frames(slow, frames[:4], warmup=1)
    assert not r2["meets_fps_target"]
    with pytest.raises(ValueError):
        benchmark_frames(fast, frames[:2], warmup=5)


# ---------------- perturbations ----------------
def lap_var(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def test_perturbations():
    img = textured()
    assert np.array_equal(make_perturbation("ref")(img), img)
    assert make_perturbation("dark:0.5")(img).mean() < img.mean() < make_perturbation("bright:1.6")(img).mean()
    assert lap_var(make_perturbation("blur:3")(img)) < 0.5 * lap_var(img)
    assert lap_var(make_perturbation("noise:12")(img)) > lap_var(img)
    assert lap_var(make_perturbation("lowres:0.25")(img)) < lap_var(img)
    assert make_perturbation("jpeg:10")(img).shape == img.shape
    assert not np.array_equal(make_perturbation("gamma:0.6")(img), img)
    s1, s2 = make_perturbation("shake:3", seed=1), make_perturbation("shake:3", seed=1)
    assert np.array_equal(s1(img, 0), s2(img, 0))             # reproducible
    assert not np.array_equal(s1(img, 1), img)
    with pytest.raises(ValueError):
        make_perturbation("fog:3")
    with pytest.raises(ValueError):
        make_perturbation("blur")


def test_robustness_plumbing_and_confidence_drops_with_blur(tmp_path):
    video = tmp_path / "v.avi"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    tex = textured()
    for _ in range(45):
        wr.write(tex)
    wr.release()
    gt = tmp_path / "gt.csv"
    gt.write_text("t,distance_m\n" + "\n".join(
        f"{i / FPS:.3f},{np.hypot(gt_distance_y(i), 6.0):.3f}" for i in range(45)))
    cfg = load_config("configs/config.yaml")
    calib = small_calib()
    res = {}
    for spec in ("ref", "blur:4"):
        pipe = DistancePipeline(FakeBackend(calib), DistanceEstimator(calib, 1.432, cfg))
        csv_path = tmp_path / f"{spec.replace(':', '_')}.csv"
        assert run_condition(pipe, video, make_perturbation(spec), csv_path) == 45
        res[spec] = summarize_condition(gt, csv_path)
    assert res["ref"]["n"] > 30 and res["ref"]["track_id"] == 7
    assert res["blur:4"]["mean_confidence"] < res["ref"]["mean_confidence"]


# ---------------- factors in csv + tuner ----------------
def test_prediction_csv_has_factors_consistent_with_score(tmp_path):
    gt, pred = run_all(tmp_path)
    rows = list(csv.DictReader(open(pred / "scene0__camA.csv")))
    r = next(x for x in rows if x["f_det"] != "")
    F = [float(r[f"f_{k}"]) for k in FACTOR_KEYS]
    w = [DEFAULT_PARAMS["weights"][k] for k in FACTOR_KEYS]
    assert float(geometric_score(F, w)) == pytest.approx(float(r["confidence"]), abs=2e-3)
    res = score(ConfidenceInputs(0.9, 50, False, 0.9, 0.05, None, 0.02, 20))
    assert float(geometric_score([res.factors[k] for k in FACTOR_KEYS], w)) == pytest.approx(res.score)


def test_rows_from_csv_sources(tmp_path):
    import csv as _csv
    gt, pred = run_all(tmp_path, noise=1.0)
    multi = rows_from_multi(gt, pred)
    assert len(multi) == 1 and multi[0].F.shape[1] == len(FACTOR_KEYS) and len(multi[0].err) > 50
    rows = [r for r in _csv.DictReader(open(gt / "scene0__camA.csv")) if r["obj_id"] == "A"]
    single_gt = tmp_path / "s.csv"
    single_gt.write_text("t,distance_m\n" + "\n".join(f"{r['t']},{r['range_m']}" for r in rows))
    single = rows_from_single(single_gt, pred / "scene0__camA.csv", 1)
    assert len(single.err) > 30 and np.all(np.isfinite(single.F))
    res = tune(multi, weights_from_cfg(None), maxiter=3, popsize=4)
    assert res["cv_rho"] is None and res["n"] == len(multi[0].err)


def synthetic_rows(n_videos=4, n=150, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for v in range(n_videos):
        F = rng.uniform(0.2, 1.0, (n, len(FACTOR_KEYS)))
        # real error is driven by 'sharpness' and 'agreement' only (baseline gives them low weight)
        drive = 0.5 * F[:, FACTOR_KEYS.index("sharpness")] + 0.5 * F[:, FACTOR_KEYS.index("agreement")]
        err = 0.4 * (1 - drive) + rng.normal(0, 0.02, n).clip(-0.03, 0.03) + 0.01
        out.append(VideoRows(f"v{v}", np.abs(err), F))
    return out


def test_tuner_finds_informative_factors_with_cross_validation():
    rows = synthetic_rows()
    base = weights_from_cfg(None)
    res = tune(rows, base, maxiter=25, popsize=6, seed=0)
    assert res["train_rho"] > res["baseline_rho"] + 0.05
    assert res["cv_rho"] > res["cv_baseline_rho"] + 0.02 and res["adopt"]
    w = res["weights"]
    assert w["sharpness"] > 1.5 and w["agreement"] > 1.5
    assert w["sharpness"] > w["det"] and w["agreement"] > w["visibility"]


def test_tuner_warns_without_cv_for_few_videos():
    res = tune(synthetic_rows(n_videos=2), weights_from_cfg(None), maxiter=5, popsize=4)
    assert res["cv_rho"] is None and res["adopt"] is False


def test_suggest_thresholds():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, 500)
    err = 0.4 * (1 - scores) + 0.01
    th = suggest_thresholds(scores, err, high_target=0.10, medium_target=0.20)
    assert th["level_high"] is not None and th["level_medium"] is not None
    assert th["level_high"] > th["level_medium"]
    assert suggest_thresholds(scores, err + 5.0)["level_high"] is None


def test_stabilizer_reference_image_and_save_frame(tmp_path):
    from src.pipeline import make_stabilizer
    ref = tmp_path / "ref.png"
    base = textured()
    cv2.imencode(".png", base)[1].tofile(str(ref))
    stab = make_stabilizer({}, ref, (W, H))
    sx, sy = stab.update(shifted(base, 2.5, -1.5))
    assert (sx, sy) == pytest.approx((2.5, -1.5), abs=0.4)
    with pytest.raises(SystemExit):
        make_stabilizer({}, ref, (W + 10, H))
    # save_frame CLI helper
    video = tmp_path / "v.avi"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
    for _ in range(5):
        wr.write(base)
    wr.release()
    import subprocess, sys
    out = tmp_path / "f.png"
    subprocess.run([sys.executable, "-m", "src.cli.save_frame", "--video", str(video),
                    "--time", "0.2", "--out", str(out)], check=True, capture_output=True)
    assert cv2.imdecode(np.fromfile(str(out), dtype=np.uint8), cv2.IMREAD_COLOR).shape == (H, W, 3)


def test_every_cli_module_runs_as_main():
    """`python -m <module> --help` must print usage (catches a missing __main__ guard)."""
    import pathlib
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parents[1]
    mods = [p for p in (root / "src").rglob("*.py") if "def main(" in p.read_text(encoding="utf-8")]
    assert len(mods) >= 15
    for p in mods:
        name = ".".join(p.relative_to(root).with_suffix("").parts)
        r = subprocess.run([sys.executable, "-m", name, "--help"], cwd=root,
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and "usage" in r.stdout.lower(), f"{name}: {r.stderr[-200:]}"
