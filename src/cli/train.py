"""Fine-tune YOLO on your own data (defaults below; override with flags or a `training:` section in config.yaml).

    python -m src.cli.train --epochs 100 --batch 8 --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..config import load_config

DEFAULTS = {
    "data": "data/yolo/dataset.yaml",
    "model": "yolov8s.pt",       # pretrained COCO weights to start from
    "imgsz": 1280,
    "epochs": 100,
    "batch": 8,
    "patience": 30,
    "project": "runs",
    "name": "car_far",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--data")
    ap.add_argument("--model")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name")
    a = ap.parse_args()

    t = {**DEFAULTS, **(load_config(a.config).get("training") or {})}   # optional override in config.yaml
    for k in ("data", "model", "imgsz", "epochs", "batch", "name"):
        if getattr(a, k) is not None:
            t[k] = getattr(a, k)

    from ultralytics import YOLO

    model = YOLO(t["model"])
    model.train(data=t["data"], imgsz=t["imgsz"], epochs=t["epochs"], batch=t["batch"],
                patience=t["patience"], project=t["project"], name=t["name"], device=a.device)
    save_dir = Path(model.trainer.save_dir)
    print(f"\nBest weights: {save_dir / 'weights' / 'best.pt'}\n"
          "Then set in config.yaml:  detection.weights: <that path>   and   detection.classes: [0]\n"
          "(a model trained with one class 'car' uses class id 0, not the COCO id 2).")


if __name__ == "__main__":
    main()
