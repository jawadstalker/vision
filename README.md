# Distance Estimator (50-500 m, single monocular camera)

Pipeline: YOLO + ByteTrack -> size method + ground-plane method -> weighted fusion
-> Kalman filter per track -> confidence index.

## Install
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q

## Calibrate
    python -m src.calibration.intrinsic --images data/calib_images --board 9x6 --square 0.025
    python -m src.calibration.extrinsic --markers data/markers.csv --height 6.2

## Run on a video
    python -m src.cli.run_demo --video data/test1.mp4 --weights yolov8s.pt

## Evaluate (ground-truth csv: header `t,distance_m`)
    python -m src.cli.evaluate --gt data/gt_test1.csv --pred outputs/predictions.csv --track-id 1

## Data + training (Windows paths work the same: use backslashes or forward slashes)
    python -m src.cli.extract_frames --dir data/raw --every-sec 1      # frames to label
    # label images (class 0 = car), save YOLO .txt files in data/labeled/<video>/labels/
    python -m src.cli.make_dataset                                     # split BY VIDEO (frozen)
    python -m src.cli.train --epochs 100 --batch 8 --device 0

## Public long-range datasets (non-commercial licenses)
    python -m src.cli.inspect_scene --scene D:\TruckDrive\scene_28_1   # real schema of a downloaded scene
    python -m src.cli.export_samples --samples data/samples.jsonl --class car=0
    # -> data/labeled/<video>/{images,labels}  +  data/gt/<video>.csv (range per object)

## Dataset evaluation (multi-object, IoU matching) and full guide
    python -m src.cli.run_samples --samples data/samples.jsonl --mode oracle --bbox-noise-px 1.0
    python -m src.cli.evaluate_dataset --gt data/gt --pred outputs/preds
Persian step-by-step guide: docs/GUIDE_FA.md

## Own recordings: markers, reference distances, filter choice
    python -m src.cli.mark_markers --source data/static.mp4 --time 2.0      # click ground markers
    python -m src.cli.make_gt --marks data/marks_test1.csv --out data/gt_test1.csv
    python -m src.cli.compare_filters --gt data/gt_test1.csv --pred outputs/predictions.csv --track-id 1

## Speed, robustness, shake compensation, confidence tuning
    python -m src.cli.benchmark --video data/test1.mp4 --weights best.pt
    python -m src.cli.robustness --video data/test1.mp4 --gt data/gt_test1.csv
    python -m src.cli.save_frame --video data/static.mp4 --time 2.0 --out data/ref.png
    python -m src.cli.run_demo --video data/test1.mp4 --stabilize-ref data/ref.png
    python -m src.cli.tune_confidence --gt data/gt --pred outputs/preds        # VALIDATION only

## TruckDrive adapter (layout verified on scene_28_1)
    python -m src.cli.adapt_truckdrive --scene D:/TruckDrive/TruckDrive/scene_28_1 --out data/samples.jsonl
    python -m src.cli.export_samples --samples data/samples.jsonl --class car=0 --max-range 500 --no-copy-images
    python -m src.cli.run_samples --samples data/samples.jsonl --mode oracle --bbox-noise-px 1.0 --target-height 1.5
    python -m src.cli.evaluate_dataset --gt data/gt --pred outputs/preds --bands 0-100,100-200,200-300,300-400,400-500

## Error analysis on dataset evaluations
    python -m src.cli.diagnose_errors --gt data/gt --pred outputs/preds --samples data/samples.jsonl --assumed-height 1.5

## Known-height evaluation on a dataset (models a target of known height)
    python -m src.cli.export_samples --samples data/samples.jsonl --class car=0 --min-range 50 --max-range 500 --no-copy-images
    python -m src.cli.run_samples --samples data/samples.jsonl --mode oracle --bbox-noise-px 1.0 --object-heights
