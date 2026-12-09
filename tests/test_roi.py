from types import SimpleNamespace

import numpy as np
import pytest

from src.cli.suggest_roi import band_for_video
from src.detection.tracker import (TrackedDetection, UltralyticsByteTrack, drop_roi_cut,
                                   parse_ultralytics_result, roi_pixels)

W, H = 400, 200


def test_roi_pixels_and_validation():
    assert roi_pixels((0, 0.25, 1, 0.75), W, H) == (0, 50, 400, 150)
    for bad in [(0, 0.5, 1, 0.5), (0.6, 0, 0.5, 1), (0, 0, 1.2, 1), (0, 0, 1), (0, 0, 0.01, 0.01)]:
        with pytest.raises(ValueError):
            roi_pixels(bad, W, H)


def test_parse_offset():
    boxes = SimpleNamespace(xyxy=np.array([[10, 20, 30, 40.0]]), conf=np.array([0.9]),
                            cls=np.array([2.0]), id=np.array([1.0]))
    d = parse_ultralytics_result(SimpleNamespace(boxes=boxes), offset=(100.0, 50.0))[0]
    assert d.bbox == (110.0, 70.0, 130.0, 90.0)


def test_drop_roi_cut_keeps_frame_border_edges():
    rect = (0, 50, 400, 150)                                    # band strictly inside the frame
    keep = TrackedDetection(1, (10, 80, 40, 100), 0.9, 2)
    top = TrackedDetection(2, (10, 50, 40, 70), 0.9, 2)         # touches the band's top edge
    bottom = TrackedDetection(3, (10, 120, 40, 150), 0.9, 2)    # touches the band's bottom edge
    assert drop_roi_cut([keep, top, bottom], rect, (H, W)) == [keep]
    full = (0, 0, 400, 200)                                     # band edges ARE the frame border
    assert drop_roi_cut([TrackedDetection(4, (10, 0, 40, 20), 0.9, 2)], full, (H, W)) != []


class FakeModel:
    """Records what the detector was shown and answers in the crop's coordinates."""

    def __init__(self):
        self.shapes = []

    def track(self, img, **kw):
        self.shapes.append(img.shape[:2])
        boxes = SimpleNamespace(
            xyxy=np.array([[10, 20, 30, 40], [5, 0, 25, 12], [50, 30, 70, 50.0]]),
            conf=np.array([0.9, 0.8, 0.7]), cls=np.array([2.0, 2.0, 2.0]), id=np.array([1.0, 2.0, 3.0]))
        return [SimpleNamespace(boxes=boxes)]


def test_backend_with_roi_maps_boxes_back_and_drops_edge_cuts():
    fake = FakeModel()
    be = UltralyticsByteTrack("unused.pt", roi=(0.25, 0.25, 0.75, 0.75), model=fake)
    dets = be.process(np.zeros((H, W, 3), np.uint8))
    assert fake.shapes == [(100, 200)]                          # the detector saw only the band
    # band is x 100..300, y 50..150; the second box starts at the band's top row -> dropped
    assert [d.track_id for d in dets] == [1, 3]
    assert dets[0].bbox == (110.0, 70.0, 130.0, 90.0)
    assert dets[1].bbox == (150.0, 80.0, 170.0, 100.0)


def test_backend_without_roi_is_unchanged():
    fake = FakeModel()
    be = UltralyticsByteTrack("unused.pt", model=fake)
    dets = be.process(np.zeros((H, W, 3), np.uint8))
    assert fake.shapes == [(H, W)] and [d.bbox[:2] for d in dets][0] == (10.0, 20.0) and len(dets) == 3
    with pytest.raises(ValueError):
        UltralyticsByteTrack("unused.pt", roi=(0, 0.9, 1, 0.5), model=fake)


def test_suggest_roi_band(tmp_path):
    p = tmp_path / "v.csv"
    rows = ["t,frame,obj_id,cls,x1,y1,x2,y2,range_m"]
    for i, (y1, y2, r) in enumerate([(900, 940, 300), (950, 1000, 120), (400, 430, 700), (930, 950, 450)]):
        rows.append(f"0,{i},1,car,0,{y1},10,{y2},{r}")
    p.write_text("\n".join(rows), encoding="utf-8")
    top, bottom, n = band_for_video(p, 2000, 50, 500, margin=0.05, q=0.0)
    assert n == 3                                               # the 700 m row is excluded
    assert top == pytest.approx(900 / 2000 - 0.05) and bottom == pytest.approx(1000 / 2000 + 0.05)
    assert band_for_video(p, 2000, 800, 900) is None
