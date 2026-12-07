"""TruckDrive scene(s) -> samples.jsonl (then export_samples / run_samples / evaluate_dataset).

    python -m src.cli.adapt_truckdrive --scene D:\\TruckDrive\\TruckDrive\\scene_28_1 --out data\\samples.jsonl

Classes: --class-map "Vehicle-Passenger=car,Vehicle=car" (default). Objects whose 3D height is
outside [--min-height, --max-height] are dropped (keeps trucks out of the 'car' class).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..datasets.truckdrive import DEFAULT_CAMERAS, build_samples, write_samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/samples.jsonl"))
    ap.add_argument("--cameras", default=",".join(DEFAULT_CAMERAS))
    ap.add_argument("--class-map", default="Vehicle-Passenger=car,Vehicle=car")
    ap.add_argument("--min-height", type=float, default=1.1)
    ap.add_argument("--max-height", type=float, default=2.2)
    ap.add_argument("--allow-distorted", action="store_true")
    a = ap.parse_args()

    class_map = dict(kv.split("=") for kv in a.class_map.split(",") if kv)
    cameras = [c.strip() for c in a.cameras.split(",") if c.strip()]
    first, failed = True, []
    for scene in a.scene:
        try:
            samples, rep = build_samples(scene, cameras, class_map, a.min_height, a.max_height,
                                         a.allow_distorted)
        except (FileNotFoundError, ValueError, KeyError) as e:
            failed.append(scene)
            print(f"[SKIPPED] {scene.name}: {e}")
            continue
        write_samples(samples, a.out, append=not first)
        first = False
        print(f"{scene.name}: {rep['stats']}")
        print(f"  keys of the per-camera box dict: {sorted(rep['camera_box_keys'])}")
        for k, v in rep["attributes"].items():
            print(f"  attribute {k}: {v}")
        c = rep["check"]
        if c["n"]:
            print(f"  [check] projected 3D centers vs dataset 2D boxes: n={c['n']}, median {c['median_px']:.1f} px, "
                  f"90% {c['p90_px']:.1f} px, median error = {c['median_rel']:.2f} x box diagonal  ->  "
                  f"{'OK' if c['ok'] else 'FAILED: the frame convention is probably wrong, do not trust the ranges'}")
        else:
            print("  [check] no objects to check (class map / height filter removed everything?)")
    if failed:
        print(f"\nWARNING: {len(failed)} of {len(a.scene)} scene(s) were skipped ({', '.join(f.name for f in failed)}). "
              "Everything you run next only contains the scenes that worked. Fix them and run this command again.")
    if first:
        raise SystemExit("No scene could be processed; nothing was written.")
    print(f"samples -> {a.out}")


if __name__ == "__main__":
    main()
