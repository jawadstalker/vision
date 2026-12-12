import csv

import numpy as np

from src.evaluation.feature_screen import collect_features, screen

GT_H = ["frame", "t", "x1", "y1", "x2", "y2", "range_m"]
PR_H = ["frame", "t", "track_id", "x1", "y1", "x2", "y2", "det_conf", "range_m", "raw_range_m",
        "confidence", "level", "accepted", "support", "f_det", "f_size", "f_visibility", "f_support",
        "f_agreement", "f_sharpness", "f_temporal"]


def _write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def _make(tmp, scene, n=40, sign=1.0):
    gt, pr = [], []
    rng = np.random.default_rng(0)
    for i in range(n):
        d = 100.0 + 5 * i
        h = 100 + i % 7 * 10 + 3 * (i % 3)             # box height varies; error grows with h_px
        box = [100, 100, 100 + h, 100 + h]
        gt.append([i, i * .2, *box, d])
        err = ((h - 100) if sign > 0 else (200 - h)) / 500.0 + rng.normal(0, 0.005)
        pr.append([i, i * .2, 1, *box, .9, d * (1 + err), d * (1 + err), .5, "high", 1, 3,
                   .5, .5, .5, .5, .5, .5, .5])
    _write(tmp / "gt" / f"{scene}__cam.csv", GT_H, gt)
    _write(tmp / "pr" / f"{scene}__cam.csv", PR_H, pr)


def test_screen_finds_stable_feature(tmp_path):
    (tmp_path / "gt").mkdir(); (tmp_path / "pr").mkdir()
    _make(tmp_path, "s1"); _make(tmp_path, "s2")
    data = collect_features(tmp_path / "gt", tmp_path / "pr")
    assert set(data) == {"s1", "s2"} and len(data["s1"]["err"]) == 40
    rows = {r["feature"]: r for r in screen(data)}
    assert rows["h_px"]["stable"] and rows["h_px"]["pooled"] > 0.5
    assert not rows["f_det"]["stable"]          # constant feature -> no correlation


def test_screen_flags_sign_flip(tmp_path):
    (tmp_path / "gt").mkdir(); (tmp_path / "pr").mkdir()
    _make(tmp_path, "s1", sign=1.0); _make(tmp_path, "s2", sign=-1.0)
    rows = {r["feature"]: r for r in screen(collect_features(tmp_path / "gt", tmp_path / "pr"))}
    assert not rows["h_px"]["stable"]
