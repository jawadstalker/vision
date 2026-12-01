"""Detailed view of a downloaded scene (for writing a dataset adapter) -> outputs/scene_details.txt

    python -m src.cli.inspect_details --scene D:\\TruckDrive\\TruckDrive\\scene_28_1
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..datasets.inspect_details import inspect_details


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/scene_details.txt"))
    a = ap.parse_args()
    report = inspect_details(a.scene)
    print(report)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(report, encoding="utf-8")
    print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
    main()
