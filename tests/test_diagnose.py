import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import load_config
from src.datasets.export import convert_samples
from src.datasets.truckdrive import build_samples, write_samples
from src.distance.estimator import DistanceEstimator
from src.evaluation.diagnose import (SPEED_BINS, by_attribute, by_bins, fy_by_video, load_records,
                                     looseness, worst)
from src.evaluation.records import PredictionWriter
from src.sequence import OracleBackend, calib_from_sample, load_samples, run_sequence
from tests.test_truckdrive import CAM, make_scene

VIDEO = f"scene_t__{CAM}"
ROOT = Path(__file__).resolve().parents[1]


def prepare(tmp_path, n=60):
    frames = [(2 * i + 1, 1_000_000_000 + i * 100_000_000, 330.0 - 2.0 * i) for i in range(n)]
    scene = make_scene(tmp_path, frames)
    for f in (scene / "annotations" / "bounding_boxes").glob("*.json"):
        idx = int(f.name[:4])
        objs = json.loads(f.read_text())
        for o in objs:
            if CAM in o:
                o[CAM]["truncation"] = 0.0 if idx % 4 == 1 else 0.5
                o[CAM]["occlusion"] = 1
        f.write_text(json.dumps(objs))
    samples, rep = build_samples(scene, [CAM])
    out = tmp_path / "samples.jsonl"
    write_samples(samples, out)
    gt, pred = tmp_path / "gt", tmp_path / "pred"
    convert_samples(out, tmp_path / "labeled", gt, {"car": 0}, copy_images=False)
    cfg = load_config("configs/config.yaml")
    ss = load_samples(out)[VIDEO]
    est = DistanceEstimator(calib_from_sample(ss[0]), 1.432, cfg)       # assumed height != true 1.5
    oracle = OracleBackend(gt / f"{VIDEO}.csv", noise_px=0.8, seed=2)
    with PredictionWriter(pred / f"{VIDEO}.csv") as rec:
        for fr in run_sequence(ss, est, oracle=oracle):
            rec.write(fr)
    return rep, out, gt, pred


def test_attributes_reach_the_gt_csv(tmp_path):
    rep, out, gt, pred = prepare(tmp_path)
    a = rep["attributes"]
    assert a["truncation"]["unique"] == 2 and a["occlusion"]["max"] == 1.0
    assert a["class_id"]["top"][0][0] == "Vehicle-Passenger"
    header = next(csv.reader(open(gt / f"{VIDEO}.csv")))
    assert header[:12] == ["t", "frame", "obj_id", "cls", "x1", "y1", "x2", "y2", "range_m", "depth_m",
                           "visibility", "height_m"]
    assert {"truncation", "occlusion", "class_id", "interpolated"} <= set(header[12:])


def test_diagnosis_tables(tmp_path):
    rep, out, gt, pred = prepare(tmp_path)
    fy = fy_by_video(out)
    recs = load_records(gt, pred, fy=fy, assumed_height=1.432)
    assert len(recs) == 60 and all(r["matched"] for r in recs)

    loose = looseness(recs, ((200, 270), (270, 400)))
    assert all(s["n"] > 0 for _, s in loose)
    for _, s in loose:
        assert s["true_h_ratio"] == pytest.approx(1.0, abs=0.02)         # exact synthetic boxes
        assert s["assumed_h_ratio"] == pytest.approx(1.432 / 1.5, abs=0.02)

    speed_rows = dict(by_bins(recs, "speed", list(SPEED_BINS)))
    assert speed_rows["15-30"]["n"] == 60                                # 2 m per 0.1 s = 20 m/s
    trunc = dict(by_attribute(recs, "attr_truncation"))
    assert set(trunc) == {"0.0", "0.5"} and trunc["0.0"]["n"] + trunc["0.5"]["n"] == 60
    dist = by_bins(recs, "gt", [(200, 270), (270, 400)])
    assert sum(s["n"] for _, s in dist) == 60 and all("filt_mape" in s for _, s in dist if s["n"])

    w = worst(recs, 5)
    errs = [abs(r["pred"] - r["gt"]) / r["gt"] for r in w]
    assert len(w) == 5 and errs == sorted(errs, reverse=True)


def test_diagnose_cli_runs(tmp_path):
    rep, out, gt, pred = prepare(tmp_path)
    r = subprocess.run([sys.executable, "-m", "src.cli.diagnose_errors", "--gt", str(gt), "--pred", str(pred),
                        "--samples", str(out), "--assumed-height", "1.432"],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-400:]
    for text in ("by true distance", "closing speed", "by truncation", "TRUE height", "worst 10"):
        assert text in r.stdout


def test_by_attribute_missing_column_and_quartiles():
    recs = [{"pred": 10.0, "raw": 10.0, "gt": 10.0, "matched": True, "accepted": 1.0,
             "attr_x": float(i)} for i in range(40)]
    assert by_attribute(recs, "attr_missing") == []
    rows = by_attribute(recs, "attr_x")                      # 40 distinct values -> 4 quartile groups
    assert len(rows) == 4 and sum(s["n"] for _, s in rows) >= 40
