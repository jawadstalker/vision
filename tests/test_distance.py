import numpy as np
import pytest

from src.calibration.camera_model import CameraCalib
from src.calibration.extrinsic import fit_extrinsic
from src.distance import geometry_size, ground_plane

CAR_H, CAR_W = 1.432, 1.652
CAM_H, PITCH = 6.0, 3.0


def make_calib(pitch=PITCH, height=CAM_H) -> CameraCalib:
    K = np.array([[3000, 0, 960], [0, 3000, 540], [0, 0, 1]], float)
    return CameraCalib((1920, 1080), K, np.zeros(5), height_m=height, pitch_deg=pitch)


def project(calib, P):
    """World point -> pixel (independent reference implementation)."""
    R = calib.rotation_cam_to_world()
    pc = R.T @ (np.asarray(P, float) - np.array([0, 0, calib.height_m]))
    return np.array([calib.fx * pc[0] / pc[2] + calib.cx,
                     calib.fy * pc[1] / pc[2] + calib.cy])


def car_bbox(calib, Y, X=0.0):
    corners = [(X + sx * CAR_W / 2, Y, z) for sx in (-1, 1) for z in (0.0, CAR_H)]
    px = np.array([project(calib, c) for c in corners])
    return [px[:, 0].min(), px[:, 1].min(), px[:, 0].max(), px[:, 1].max()]


@pytest.mark.parametrize("Y", [50, 100, 200, 300, 500])
def test_ground_method_exact(Y):
    c = make_calib()
    est = ground_plane.estimate(c, car_bbox(c, Y), 0.9)
    assert est.range_m == pytest.approx(np.hypot(Y, CAM_H), rel=1e-3)
    assert est.info["ground_m"] == pytest.approx(Y, rel=1e-3)


@pytest.mark.parametrize("Y", [50, 100, 200, 300, 500])
def test_size_method_close(Y):
    c = make_calib()
    est = geometry_size.estimate(c, car_bbox(c, Y), 0.9, CAR_H)
    assert est.range_m == pytest.approx(np.hypot(Y, CAM_H), rel=0.03)


def test_weights_drop_with_distance():
    c = make_calib()
    w_a = [geometry_size.estimate(c, car_bbox(c, Y), 0.9, CAR_H).weight for Y in (50, 200, 500)]
    w_b = [ground_plane.estimate(c, car_bbox(c, Y), 0.9).weight for Y in (50, 200, 500)]
    assert w_a[0] > w_a[1] > w_a[2] > 0
    assert w_b[0] > w_b[1] > w_b[2] > 0


def test_too_small_rejected():
    c = make_calib()
    est = geometry_size.estimate(c, [100, 100, 104, 105], 0.9, CAR_H)
    assert not est.valid


def test_extrinsic_fit_recovers_pitch():
    true = make_calib(pitch=3.0)
    rng = np.random.default_rng(0)
    rows = []
    for D in (50, 100, 150, 200, 300, 400, 500):
        u, v = project(true, (0, D, 0)) + rng.normal(0, 0.5, 2)  # 0.5 px click noise
        rows.append((u, v, D))
    fitted, _ = fit_extrinsic(make_calib(pitch=0.0), np.array(rows), fix_height=True)
    assert fitted.pitch_deg == pytest.approx(3.0, abs=0.05)


def test_extrinsic_fit_height_and_pitch():
    true = make_calib(pitch=3.0, height=6.0)
    rows = [(*project(true, (0, D, 0)), D) for D in (50, 100, 150, 200, 300, 400, 500)]
    guess = make_calib(pitch=0.0, height=0.0)
    fitted, _ = fit_extrinsic(guess, np.array(rows), fix_height=False)
    assert fitted.pitch_deg == pytest.approx(3.0, abs=0.05)
    assert fitted.height_m == pytest.approx(6.0, rel=0.02)
