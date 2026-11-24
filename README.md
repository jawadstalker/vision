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
