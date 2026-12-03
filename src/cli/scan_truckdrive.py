"""Rank TruckDrive scenes by how many cars they have at 300-500 m (downloads only ~4.5 MB per scene).

    python -m src.cli.scan_truckdrive --limit 60 --seed 0
    python -m src.cli.scan_truckdrive --scenes scene_28_1,scene_29_1
Needs a Hugging Face login with access to the dataset (see the guide). Writes outputs/scene_scan.csv.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from ..datasets.truckdrive_scan import BANDS, band_names, rank_scenes, scan_scenes

REPO = "Torc-Robotics/TruckDrive"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--limit", type=int, default=60, help="how many scenes to scan (random sample)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenes", default="", help="comma-separated scene names instead of a random sample")
    ap.add_argument("--cache", type=Path, default=Path("data/scan_cache"))
    ap.add_argument("--csv", type=Path, default=Path("outputs/scene_scan.csv"))
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    if a.scenes:
        names = [s.strip() for s in a.scenes.split(",") if s.strip()]
    else:
        api = HfApi()
        entries = api.list_repo_tree(a.repo, path_in_repo="TruckDrive", recursive=False, repo_type="dataset")
        names = sorted(e.path.split("/")[-1] for e in entries if e.path.split("/")[-1].startswith("scene_"))
        print(f"{len(names)} scenes in the repository")
        random.Random(a.seed).shuffle(names)
        names = names[:a.limit]

    def fetch(name: str) -> Path:
        return Path(hf_hub_download(a.repo, f"TruckDrive/{name}/annotations.zip", repo_type="dataset",
                                    local_dir=a.cache))

    def progress(i: int, n: int, name: str) -> None:
        if i % 10 == 0 or i == n:
            print(f"  scanned {i}/{n} ({name})")

    rows, failed = scan_scenes(names, fetch, progress=progress)
    for f in failed[:10]:
        print("[failed]", f)
    ranked = rank_scenes(rows)

    a.csv.parent.mkdir(parents=True, exist_ok=True)
    bn = band_names()
    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "frames"] + [f"cars_{b}" for b in bn] + [f"narrow_{b}" for b in bn])
        for r in ranked:
            w.writerow([r["scene"], r["frames"]] + r["instances"] + r["narrow_instances"])

    print(f"\ncar instances (object x frame) per distance band; 'narrow' = seen by a forward narrow camera")
    print(f"  {'scene':<18}{'frames':>7}" + "".join(f"{b:>9}" for b in bn[2:]) + "   narrow 300-500")
    for r in ranked[:a.top]:
        far = sum(r["narrow_instances"][i] for i, (lo, hi) in enumerate(BANDS) if lo >= 300 and hi <= 500)
        print(f"  {r['scene']:<18}{r['frames']:>7}" + "".join(f"{v:>9}" for v in r["instances"][2:]) + f"{far:>12}")
    best = [r["scene"] for r in ranked[:5] if sum(r["narrow_instances"][4:6]) > 0]
    print(f"\ncsv -> {a.csv}")
    if best:
        print("download the best ones (about 3.6 GB each, camera + labels only):")
        print(f'  python download_truckdrive.py --repo-id {a.repo} --output-dir D:\\TruckDrive '
              f'--scene-ids "{" ".join(best)}" --camera --calibration --annotations --poses --unzip '
              "--remove-zips-after-unzip")
    else:
        print("none of the scanned scenes has narrow-camera cars at 300-500 m: scan more (--limit)")


if __name__ == "__main__":
    main()
