import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.datasets.truckdrive import build_samples, locate_scene_files
from tests.test_truckdrive import CAM, make_scene

ROOT = Path(__file__).resolve().parents[1]


def test_missing_scene_and_incomplete_download_give_explanations(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        locate_scene_files(tmp_path / "nope")
    half = tmp_path / "scene_half"
    (half / "camera").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="missing .*calib_tf_tree_full.json.*camera"):
        build_samples(half, [CAM])
    # calibrations present, camera images missing
    scene = make_scene(tmp_path / "ok")
    shutil.rmtree(scene / "camera")
    with pytest.raises(FileNotFoundError, match="camera.zip"):
        build_samples(scene, [CAM])


def test_nested_unzip_layout_is_found(tmp_path):
    scene = make_scene(tmp_path / "flat")
    nested = tmp_path / "nested" / "scene_t"
    (nested / "calibrations").mkdir(parents=True)
    shutil.copytree(scene / "calibrations", nested / "calibrations" / "calibrations")   # one level deeper
    shutil.copytree(scene / "annotations", nested / "annotations" / "annotations")
    shutil.copytree(scene / "camera", nested / "camera")
    samples, rep = build_samples(nested, [CAM])
    assert len(samples) == 2 and rep["check"]["ok"]


def test_cli_skips_a_broken_scene_and_warns(tmp_path):
    good = make_scene(tmp_path / "good")
    bad = tmp_path / "scene_missing"
    out = tmp_path / "samples.jsonl"
    r = subprocess.run([sys.executable, "-m", "src.cli.adapt_truckdrive", "--scene", str(bad), "--scene",
                        str(good), "--cameras", CAM, "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-300:]
    assert "[SKIPPED] scene_missing" in r.stdout and "WARNING: 1 of 2" in r.stdout
    assert len(out.read_text().strip().splitlines()) == 2             # only the good scene was written
    r2 = subprocess.run([sys.executable, "-m", "src.cli.adapt_truckdrive", "--scene", str(bad), "--cameras",
                         CAM, "--out", str(tmp_path / "none.jsonl")],
                        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r2.returncode != 0 and "nothing was written" in (r2.stderr + r2.stdout)
