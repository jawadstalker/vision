"""Run the distance pipeline on the sequences of a samples.jsonl.

oracle mode (distance module only, uses ground-truth boxes):
    python -m src.cli.run_samples --samples data/samples.jsonl --mode oracle --bbox-noise-px 1.0
real detector (YOLO + ByteTrack), optionally only on a horizon band at a larger size:
    python -m src.cli.run_samples --samples data/samples.jsonl --mode yolo --weights best.pt
    python -m src.cli.run_samples --samples data/samples.jsonl --mode yolo --roi 0,0.35,1,0.65 --imgsz 2560
sparse samples (0.2 s apart): ByteTrack loses cars, use --tracking iou (or --tracking none for detector recall only)
Predictions: outputs/preds/<video>.csv  (evaluate with src.cli.evaluate_dataset)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..config import load_config
from ..distance.estimator import DistanceEstimator
from ..evaluation.records import PredictionWriter
from ..sequence import OracleBackend, calib_from_sample, load_samples, run_sequence


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--mode", choices=["oracle", "yolo"], default="oracle")
    ap.add_argument("--gt", type=Path, default=Path("data/gt"), help="oracle mode: gt csv folder")
    ap.add_argument("--out", type=Path, default=Path("outputs/preds"))
    ap.add_argument("--video", action="append", default=[], help="only these videos")
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--bbox-noise-px", type=float, default=0.0)
    ap.add_argument("--drop-prob", type=float, default=0.0, help="oracle: miss this share of boxes")
    ap.add_argument("--camera-height", type=float, default=0.0,
                    help="meters; >0 turns the ground-plane method on (needs --pitch)")
    ap.add_argument("--pitch", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--object-heights", action="store_true",
                    help="use each object's TRUE height (gt column height_m) instead of one assumed height "
                         "(models a target of known height, like the Peugeot 206). oracle mode: by object id; "
                         "yolo mode: a detected box takes the height of the gt object it overlaps (IoU >= 0.5)")
    ap.add_argument("--target-height", type=float, default=None,
                    help="real height (m) of the target class; default: target.height_m from the config")
    ap.add_argument("--roi", default=None,
                    help="yolo mode: horizon band x0,y0,x1,y1 as fractions of the frame (see suggest_roi)")
    ap.add_argument("--imgsz", type=int, default=None, help="yolo mode: override detection.imgsz")
    ap.add_argument("--conf", type=float, default=None, help="yolo mode: override detection.conf")
    ap.add_argument("--device", default=None, help="yolo mode: cpu, 0, ... (default: config)")
    ap.add_argument("--classes", default=None, help="yolo mode: COCO class ids, e.g. 2,7 (default: config)")
    ap.add_argument("--tracking", choices=["bytetrack", "iou", "none"], default=None,
                    help="yolo mode: bytetrack = Ultralytics ByteTrack (continuous video); iou = greedy IoU "
                         "association (sparse samples such as TruckDrive's 0.2 s spacing); none = detector only, "
                         "new id every frame (recall test; look at 'raw fused' only). Default: detection.tracking "
                         "from the config, else bytetrack")
    ap.add_argument("--no-track", action="store_true", help="same as --tracking none")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="only the first N samples of each video (quick CPU runs)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    videos = load_samples(a.samples)
    names = a.video or sorted(videos)
    backend = None
    if a.mode == "yolo":
        from ..detection.tracker import UltralyticsByteTrack
        d = cfg["detection"]
        roi = [float(v) for v in a.roi.split(",")] if a.roi else d.get("roi")
        classes = [int(v) for v in a.classes.split(",")] if a.classes else d.get("classes")
        tracking = "none" if a.no_track else (a.tracking or d.get("tracking", "bytetrack"))
        backend = UltralyticsByteTrack(a.weights or d["weights"], a.imgsz or d["imgsz"],
                                       a.conf if a.conf is not None else d["conf"], d["iou"],
                                       classes, a.device or d.get("device"), d["tracker"], roi=roi,
                                       tracking=tracking)

    for name in names:
        samples = videos[name][:a.max_samples] if a.max_samples else videos[name]
        calib = calib_from_sample(samples[0], a.camera_height, a.pitch)
        est = DistanceEstimator(calib, a.target_height or cfg["target"]["height_m"], cfg)
        if backend is not None:
            backend.reset()
        oracle = None
        if a.mode == "oracle":
            oracle = OracleBackend(a.gt / f"{name}.csv", a.bbox_noise_px, a.drop_prob, seed=a.seed)
        gt_heights = OracleBackend(a.gt / f"{name}.csv") if (a.object_heights and a.mode == "yolo") else None
        n = 0
        with PredictionWriter(a.out / f"{name}.csv") as rec:
            for fr in run_sequence(samples, est, oracle=oracle, backend=None if oracle else backend,
                               object_heights=a.object_heights and a.mode == "oracle",
                               gt_heights=gt_heights):
                rec.write(fr)
                n += 1
        print(f"{name}: {n} frames -> {a.out / (name + '.csv')}")


if __name__ == "__main__":
    main()
