import json
import zipfile

import pytest

from src.datasets.truckdrive_scan import (BANDS, band_names, rank_scenes, scan_annotations_zip,
                                          scan_scenes)


def obj(tid, x, cls="Vehicle-Passenger", h=1.5, cams=()):
    o = {"Tracking_ID": tid, "class-id": cls, "x": x, "y": 0.0, "z": 0.0, "h": h}
    for c in cams:
        o[c] = {"x0": 1, "x1": 2, "y0": 3, "y1": 4}
    return o


def make_zip(path, frames, prefix="bounding_boxes/"):
    with zipfile.ZipFile(path, "w") as z:
        for i, objs in enumerate(frames):
            z.writestr(f"{prefix}{i:04d}_{i}.json", json.dumps(objs))
        z.writestr("lane_lines/0000_0.json", "[]")
    return path


def test_scan_counts_bands_tracks_and_filters(tmp_path):
    frames = [
        [obj(1, 40), obj(2, 120), obj(3, 350, cams=("forward_left_narrow",)), obj(4, 700),
         obj(5, 350, cls="Person"), obj(6, 350, h=3.9), obj(7, 450, cams=("forward_center_medium",))],
        [obj(3, 340, cams=("forward_right_narrow",)), obj(7, 440, cams=("forward_left_narrow",))],
    ]
    r = scan_annotations_zip(make_zip(tmp_path / "a.zip", frames))
    names = band_names()
    assert names == ["0-50", "50-100", "100-200", "200-300", "300-400", "400-500", ">500"]
    assert r["frames"] == 2
    assert r["instances"] == [1, 0, 1, 0, 2, 2, 1]               # person and the 3.9 m truck are ignored
    assert r["tracks"] == [1, 0, 1, 0, 1, 1, 1]
    assert r["narrow_instances"] == [0, 0, 0, 0, 2, 1, 0]        # the medium camera does not count
    # zip with an extra folder level (annotations/bounding_boxes/...) is read as well
    r2 = scan_annotations_zip(make_zip(tmp_path / "b.zip", frames[:1], prefix="annotations/bounding_boxes/"))
    assert r2["frames"] == 1 and r2["instances"][4] == 1


def test_scan_scenes_ranking_and_failures(tmp_path):
    zips = {
        "s_far": make_zip(tmp_path / "far.zip", [[obj(1, 350, cams=("forward_left_narrow",))] * 5]),
        "s_mid": make_zip(tmp_path / "mid.zip", [[obj(1, 150, cams=("forward_left_narrow",))] * 9]),
        "s_far_no_narrow": make_zip(tmp_path / "fn.zip", [[obj(1, 350)] * 8]),
    }

    def fetch(name):
        if name == "s_bad":
            raise RuntimeError("404")
        return zips[name]

    seen = []
    rows, failed = scan_scenes(["s_mid", "s_bad", "s_far", "s_far_no_narrow"], fetch,
                               progress=lambda i, n, name: seen.append(name))
    assert [f.split(":")[0] for f in failed] == ["s_bad"] and len(rows) == 3 and "s_far" in seen
    ranked = [r["scene"] for r in rank_scenes(rows)]
    assert ranked == ["s_far", "s_far_no_narrow", "s_mid"]       # narrow far first, then any far, then none
    assert len(BANDS) == 7
