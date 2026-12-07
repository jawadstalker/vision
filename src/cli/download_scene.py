"""Resumable download + extraction of TruckDrive scenes (camera, calibrations, annotations, poses).

    python -m src.cli.download_scene --scene scene_21_23 --scene scene_12_38 --output-dir D:\\TruckDrive

Safe to interrupt (Ctrl+C, power loss): run the same command again and it continues from the partial
file `<archive>.zip.part`. Needs a Hugging Face login (`hf auth login`) with the dataset license accepted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..datasets.downloader import ARCHIVES, ENDPOINT, fetch_scene


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", action="append", required=True, help="e.g. scene_3_66 (repeatable)")
    ap.add_argument("--output-dir", type=Path, default=Path("D:/TruckDrive"))
    ap.add_argument("--repo-id", default="Torc-Robotics/TruckDrive")
    ap.add_argument("--archives", default=",".join(ARCHIVES),
                    help="comma-separated, default: camera,calibrations,annotations,poses")
    ap.add_argument("--keep-zips", action="store_true")
    ap.add_argument("--retries", type=int, default=100)
    ap.add_argument("--endpoint", default=ENDPOINT)
    ap.add_argument("--token", default=None, help="default: your saved Hugging Face login / HF_TOKEN")
    a = ap.parse_args()

    token = a.token
    if token is None:
        try:
            from huggingface_hub import get_token
            token = get_token()
        except Exception:  # noqa: BLE001
            token = None
    if token is None:
        print("[warn] no Hugging Face token found: run `hf auth login` first (the dataset is gated)")

    archives = tuple(x.strip() for x in a.archives.split(",") if x.strip())
    for scene in a.scene:
        done = fetch_scene(scene, a.output_dir, a.repo_id, archives, token, a.endpoint, a.keep_zips, a.retries)
        print(f"{scene}: done {done or '(nothing new)'} -> {a.output_dir / 'TruckDrive' / scene}")


if __name__ == "__main__":
    main()
