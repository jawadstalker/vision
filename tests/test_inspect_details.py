import json

import numpy as np
import cv2

from src.datasets.inspect_details import inspect_details


def make_scene(tmp_path):
    s = tmp_path / "scene_x"
    for d in ("calibrations", "annotations/bounding_boxes", "poses",
              "camera/leopard/cam_a/images", "camera/leopard/cam_b/images"):
        (s / d).mkdir(parents=True)
    cal = {"header": {"frame_id": "cam"}, "height": 2168, "width": 3848,
           "distortion_model": "plumb_bob", "D": [0, 0, 0, 0, 0],
           "K": [7303.0, 0, 1920.0, 0, 7303.0, 1053.0, 0, 0, 1]}
    (s / "calibrations" / "calib_camera_leopard_cam_a.json").write_text(json.dumps(cal))
    (s / "calibrations" / "calib_tf_tree_full.json").write_text(json.dumps(
        {"transforms": [{"parent": "velodyne", "child": "cam_a", "t": [1, 2, 3], "q": [0, 0, 0, 1]}]}))
    objs = [{"id": "Car:1", "class-id": "Vehicle-Car", "x": 120.0, "y": -3.0, "z": -2.5,
             "l": 4.2, "w": 1.8, "h": 1.5, "yaw": 0.1, "Tracking_ID": 1,
             "camera_forward_2d": [1, 2, 3, 4]}]
    (s / "annotations" / "bounding_boxes" / "0003_555000.json").write_text(json.dumps(objs))
    (s / "annotations" / "bounding_boxes" / "0004_666000.json").write_text(json.dumps(objs))
    img = np.zeros((10, 10, 3), np.uint8)
    for idx, ts in (("0003", 111), ("0004", 222), ("0005", 333)):
        cv2.imwrite(str(s / "camera/leopard/cam_a/images" / f"{idx}_{ts}.jpg"), img)
    cv2.imwrite(str(s / "camera/leopard/cam_b/images" / "0003_999.jpg"), img)
    (s / "poses" / "poses.txt").write_text("1 2 3\n4 5 6\n")
    return s


def test_inspect_details_reports_what_an_adapter_needs(tmp_path):
    rep = inspect_details(make_scene(tmp_path))
    assert "cam_a" in rep and "plumb_bob" in rep and "hfov" in rep and "29.5" in rep       # camera table
    assert "calib_tf_tree_full.json (full structure)" in rep and "'parent'" in rep         # tf tree
    assert "class counts" in rep and "Vehicle-Car" in rep
    assert "camera_forward_2d" in rep                                                      # possible 2D key
    assert "x = 120.0" in rep and "yaw = 0.1" in rep                                       # all keys with values
    assert "min 120 m" in rep
    assert "cam_a" in rep and "same index as an annotation:    2" in rep                  # alignment
    assert "same index as an annotation:    1" in rep                                      # cam_b
    assert "ann 0003:555000 vs image 0003:111" in rep
    assert "1 2 3" in rep                                                                  # poses preview
