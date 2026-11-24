from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.calibration.camera_model import CameraCalib
from src.config import load_config
from src.detection.tracker import TrackedDetection, parse_ultralytics_result
from src.distance.estimator import DistanceEstimator
from src.evaluation.evaluate import evaluate
from src.evaluation.records import PredictionWriter
from src.pipeline import DistancePipeline
from src.visualization.draw import draw_frame
from tests.test_distance import CAM_H, CAR_H, car_bbox

FPS = 10
W, H = 640, 360


def small_calib() -> CameraCalib:
    K = np.array([[2000, 0, W / 2], [0, 2000, H / 2], [0, 0, 1]], float)
    return CameraCalib((W, H), K, np.zeros(5), height_m=CAM_H, pitch_deg=3.0)


def gt_distance_y(i: int) -> float:
    return 250.0 - 15.0 * i / FPS


class FakeBackend:
    """Pretends to be YOLO+ByteTrack: returns the projected car with pixel noise."""

    def __init__(self, calib):
        self.calib, self.i = calib, 0
        self.rng = np.random.default_rng(0)

    def process(self, frame):
        bbox = np.array(car_bbox(self.calib, gt_distance_y(self.i))) + self.rng.normal(0, 0.7, 4)
        self.i += 1
        return [TrackedDetection(7, tuple(bbox), 0.85, 2)]


def make_video(path, n=45):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for _ in range(n):
        wr.write(np.full((H, W, 3), 90, np.uint8))
    wr.release()


def test_parse_ultralytics_result():
    boxes = SimpleNamespace(
        xyxy=np.array([[10, 20, 110, 90], [5, 5, 50, 40]], float),
        conf=np.array([0.9, 0.4]), cls=np.array([2.0, 2.0]), id=np.array([3.0, 8.0]))
    dets = parse_ultralytics_result(SimpleNamespace(boxes=boxes))
    assert [d.track_id for d in dets] == [3, 8]
    assert dets[0].bbox == (10.0, 20.0, 110.0, 90.0) and dets[0].cls == 2
    no_id = SimpleNamespace(boxes=SimpleNamespace(id=None))
    assert parse_ultralytics_result(no_id) == []
    assert parse_ultralytics_result(SimpleNamespace(boxes=None)) == []


def test_resolution_mismatch_raises():
    calib = small_calib()
    pipe = DistancePipeline(FakeBackend(calib), DistanceEstimator(calib, CAR_H))
    with pytest.raises(ValueError, match="calibrated"):
        pipe.process_frame(np.zeros((100, 100, 3), np.uint8), 0, 0.0)


def test_draw_changes_frame():
    calib = small_calib()
    pipe = DistancePipeline(FakeBackend(calib), DistanceEstimator(calib, CAR_H))
    frame = np.full((H, W, 3), 90, np.uint8)
    res = pipe.process_frame(frame, 0, 0.0)
    assert res.tracks and not np.array_equal(draw_frame(frame, res), frame)


def test_end_to_end_video_csv_evaluation(tmp_path):
    cfg = load_config("configs/config.yaml")
    calib = small_calib()
    pipe = DistancePipeline(FakeBackend(calib), DistanceEstimator(calib, CAR_H, cfg))
    video, pred_csv, gt_csv = tmp_path / "v.avi", tmp_path / "pred.csv", tmp_path / "gt.csv"
    make_video(video)

    with PredictionWriter(pred_csv) as rec:
        n = sum(1 for _, r in pipe.run_video(video) if rec.write(r) is None)
    assert n == 45

    gt_rows = ["t,distance_m"] + [
        f"{i / FPS:.3f},{np.hypot(gt_distance_y(i), CAM_H):.3f}" for i in range(45)]
    gt_csv.write_text("\n".join(gt_rows))

    rep = evaluate(gt_csv, pred_csv, track_id=7)
    print(rep["filtered"], rep["raw_fused"])
    assert rep["valid_rate"] > 0.95
    assert rep["filtered"]["mape_pct"] < 5.0
    assert rep["filtered"]["mape_pct"] <= rep["raw_fused"]["mape_pct"]
    assert "confidence" in rep
