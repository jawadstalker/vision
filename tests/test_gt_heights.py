import csv

import cv2
import numpy as np
import pytest

from src.calibration.camera_model import CameraCalib
from src.config import load_config
from src.detection.tracker import TrackedDetection
from src.distance.estimator import DistanceEstimator
from src.pipeline import DistancePipeline
from src.sequence import OracleBackend, run_sequence
from tests.test_distance import CAR_H, car_bbox

W, H = 640, 360


def calib0() -> CameraCalib:                        # ground method off: the size method alone sets the range
    K = np.array([[2000, 0, W / 2], [0, 2000, H / 2], [0, 0, 1]], float)
    return CameraCalib((W, H), K, np.zeros(5))


def write_gt(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "frame", "obj_id", "cls", "x1", "y1", "x2", "y2", "range_m", "height_m"])
        w.writerows(rows)


class Fixed:
    """Detector that returns the same boxes in every frame."""

    def __init__(self, boxes):
        self.boxes = boxes

    def process(self, frame):
        return [TrackedDetection(i + 1, tuple(b), 0.9, 2) for i, b in enumerate(self.boxes)]


def test_match_height_picks_best_overlap_and_ignores_misses(tmp_path):
    write_gt(tmp_path / "gt.csv", [[0, 0, "a", "car", 100, 100, 140, 130, 200, 1.4],
                                   [0, 0, "b", "car", 300, 100, 340, 130, 200, 1.9]])
    gt = OracleBackend(tmp_path / "gt.csv")
    assert gt.match_height(0, (101, 100, 141, 131)) == pytest.approx(1.4)
    assert gt.match_height(0, (302, 101, 341, 131)) == pytest.approx(1.9)
    assert gt.match_height(0, (500, 100, 540, 130)) is None          # overlaps nothing
    assert gt.match_height(5, (100, 100, 140, 130)) is None          # no gt in that frame


def test_gt_heights_scale_the_range_and_false_positives_keep_the_assumed_height(tmp_path):
    c = calib0()
    box = car_bbox(c, 200.0)                                          # about CAR_H tall
    fp = [10, 10, 40, 30]
    write_gt(tmp_path / "gt.csv", [[0, 0, "a", "car", *box, 200, 2 * CAR_H]])
    gt = OracleBackend(tmp_path / "gt.csv")
    cv2.imwrite(str(tmp_path / "f.png"), np.zeros((H, W, 3), np.uint8))
    samples = [{"frame": 0, "t": 0.0, "image": str(tmp_path / "f.png")}]
    cfg = load_config("configs/config.yaml")
    est = lambda: DistanceEstimator(c, CAR_H, cfg)
    plain = list(run_sequence(samples, est(), backend=Fixed([box, fp])))[0]
    known = list(run_sequence(samples, est(), backend=Fixed([box, fp]), gt_heights=gt))[0]
    by = lambda fr: {t.track_id: t.output.raw_range_m for t in fr.tracks}
    assert by(known)[1] == pytest.approx(2 * by(plain)[1], rel=1e-6)   # matched box uses the true (2x) height
    assert by(known)[2] == pytest.approx(by(plain)[2], rel=1e-9)       # the false positive keeps the assumed one


def test_gt_heights_input_checks(tmp_path):
    write_gt(tmp_path / "gt.csv", [[0, 0, "a", "car", 100, 100, 140, 130, 200, 1.5]])
    gt = OracleBackend(tmp_path / "gt.csv")
    est = DistanceEstimator(calib0(), CAR_H, load_config("configs/config.yaml"))
    with pytest.raises(ValueError):                                    # oracle mode has its own object_heights
        list(run_sequence([], est, oracle=gt, gt_heights=gt))
    with open(tmp_path / "noh.csv", "w", newline="") as f:             # gt file without a height_m column
        w = csv.writer(f)
        w.writerow(["t", "frame", "obj_id", "cls", "x1", "y1", "x2", "y2", "range_m"])
        w.writerow([0, 0, "a", "car", 100, 100, 140, 130, 200])
    with pytest.raises(ValueError):
        list(run_sequence([], est, backend=Fixed([]), gt_heights=OracleBackend(tmp_path / "noh.csv")))
