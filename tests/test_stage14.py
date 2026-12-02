import pytest

from src.config import load_config
from src.datasets.export import convert_samples
from src.datasets.truckdrive import build_samples, write_samples
from src.distance import geometry_size, ground_plane
from src.distance.estimator import DistanceEstimator
from src.evaluation.match_eval import evaluate_dataset
from src.evaluation.records import PredictionWriter
from src.sequence import OracleBackend, calib_from_sample, load_samples, run_sequence
from tests.test_distance import CAR_H, car_bbox, make_calib
from tests.test_truckdrive import CAM, make_scene

VIDEO = f"scene_t__{CAM}"


# ---------------- clipped boxes ----------------
def test_size_method_rejects_vertical_clipping_but_keeps_horizontal():
    c = make_calib()
    W, H = c.image_size
    inside = [900, 400, 960, 470]
    ok = geometry_size.estimate(c, inside, 0.9, CAR_H, img_size=(W, H))
    assert ok.valid and not ok.info["truncated"]

    bottom = geometry_size.estimate(c, [900, 400, 960, H], 0.9, CAR_H, img_size=(W, H))
    top = geometry_size.estimate(c, [900, 0, 960, 70], 0.9, CAR_H, img_size=(W, H))
    assert not bottom.valid and bottom.info["reason"] == "clipped_vertically"
    assert not top.valid and top.info["reason"] == "clipped_vertically"

    left = geometry_size.estimate(c, [0, 400, 60, 470], 0.9, CAR_H, img_size=(W, H))
    assert left.valid and left.info["truncated"]
    assert left.weight == pytest.approx(0.7 * ok.weight, rel=0.05)      # same height, lower weight


def test_ground_method_rejects_bottom_clipping():
    c = make_calib()
    W, H = c.image_size
    box = car_bbox(c, 100.0)
    assert ground_plane.estimate(c, box, 0.9, img_size=(W, H)).valid
    cut = [box[0], box[1], box[2], H]
    est = ground_plane.estimate(c, cut, 0.9, img_size=(W, H))
    assert not est.valid and est.info["reason"] == "bottom_clipped"


# ---------------- min range / known object heights ----------------
def prepare(tmp_path, with_height=True):
    frames = [(2 * i + 1, 1_000_000_000 + i * 100_000_000, 330.0 - 2.0 * i) for i in range(60)]
    scene = make_scene(tmp_path, frames)
    samples, _ = build_samples(scene, [CAM])
    out = tmp_path / "samples.jsonl"
    if not with_height:
        for s in samples:
            for o in s["objects"]:
                o.pop("height_m")
    write_samples(samples, out)
    return out


def test_min_range_filter(tmp_path):
    out = prepare(tmp_path)
    st = convert_samples(out, tmp_path / "lab", tmp_path / "gt", {"car": 0}, copy_images=False,
                         min_range_m=270.0)
    assert st["objects"] == 29 and st["dropped_too_close"] == 31


def run_eval(tmp_path, object_heights, assumed=1.2):
    out = prepare(tmp_path)
    gt, pred = tmp_path / "gt", tmp_path / "pred"
    convert_samples(out, tmp_path / "lab", gt, {"car": 0}, copy_images=False)
    cfg = load_config("configs/config.yaml")
    ss = load_samples(out)[VIDEO]
    est = DistanceEstimator(calib_from_sample(ss[0]), assumed, cfg)
    oracle = OracleBackend(gt / f"{VIDEO}.csv", noise_px=0.5, seed=3)
    with PredictionWriter(pred / f"{VIDEO}.csv") as rec:
        for fr in run_sequence(ss, est, oracle=oracle, object_heights=object_heights):
            rec.write(fr)
    return evaluate_dataset(gt, pred, bands=((200, 400),))


def test_known_object_heights_remove_the_height_assumption_error(tmp_path):
    assumed = run_eval(tmp_path / "a", object_heights=False)        # 1.2 m assumed, objects are 1.5 m
    known = run_eval(tmp_path / "b", object_heights=True)
    print(assumed["filtered"], known["filtered"])
    assert assumed["filtered"]["bias_pct"] < -15.0 and assumed["filtered"]["mape_pct"] > 15.0
    assert known["filtered"]["mape_pct"] < 4.0 and abs(known["filtered"]["bias_pct"]) < 4.0


def test_oracle_heights_and_validation(tmp_path):
    out = prepare(tmp_path / "with")
    gt = tmp_path / "with" / "gt"
    convert_samples(out, tmp_path / "with" / "lab", gt, {"car": 0}, copy_images=False)
    oracle = OracleBackend(gt / f"{VIDEO}.csv")
    assert list(oracle.heights.values()) == [pytest.approx(1.5)]

    # a gt file without the height_m values cannot be used with object_heights
    out2 = prepare(tmp_path / "without", with_height=False)
    gt2 = tmp_path / "without" / "gt"
    convert_samples(out2, tmp_path / "without" / "lab", gt2, {"car": 0}, copy_images=False)
    oracle2 = OracleBackend(gt2 / f"{VIDEO}.csv")
    assert oracle2.heights == {}
    cfg = load_config("configs/config.yaml")
    ss = load_samples(out2)[VIDEO]
    est = DistanceEstimator(calib_from_sample(ss[0]), 1.5, cfg)
    with pytest.raises(ValueError, match="object_heights"):
        next(run_sequence(ss, est, oracle=oracle2, object_heights=True))
