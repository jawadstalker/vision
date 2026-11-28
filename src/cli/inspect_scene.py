"""Show the real layout/schema of a downloaded scene and save it to a text file.

    python -m src.cli.inspect_scene --scene D:\\TruckDrive\\scene_28_1
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..datasets.inspect_scene import inspect_scene


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/scene_schema.txt"))
    a = ap.parse_args()
    report = inspect_scene(a.scene)
    print(report)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(report, encoding="utf-8")
    print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
    main()
