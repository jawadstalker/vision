# Monocular distance estimation of a vehicle at 50-500 m

Single-camera distance estimation (detect + track + distance + confidence) for a prototype described in a
Persian project proposal. This file is the hand-off document: an AI agent or engineer that receives only this
repository should be able to continue the project from here. Read sections 0-3 first, then 10 (roadmap).

---------------------------------------------------------------------------------------------------

## 0. Start here (agents and new engineers)

1. Set up and verify (the tests need no GPU, no weights and no network):
   ```
   pip install -r requirements.txt
   python -m pytest -q            # expect: about 126 passed (20-60 s; the count can differ by 1-2 between machines)
   python -m src.cli.<name> --help   # every command is a module in src/cli/
   ```
2. Read: section 1 (goal), 2 (what is really verified), 3 (how this user works), 8 (results), 10 (roadmap).
3. Pick the first unblocked task in section 10. Tasks T1 and T2 need input from the user (camera, recordings);
   T5-T8 can be done now with the data already on the user's disk or with a GPU you control.
4. The user runs everything on **their own Windows machine** and pastes outputs back; you usually cannot run
   their data. Ship changes so they can apply them (section 3), always with tests, and ask them for the
   specific outputs you need (e.g. "send the full output of `diagnose_errors`").
5. Non-negotiable rules:
   - Tune nothing on a single scene or on the Test set; Test is used once, at the very end.
   - Never present oracle-box results (ground-truth boxes) as the proposal's acceptance test.
   - State what was and was not run. Every number in this repo comes with its caveats (section 8).
   - Do not commit data, weights, tokens or `configs/calibration.yaml` (git-ignored on purpose).
     The TruckDrive license is non-commercial (section 9).

---------------------------------------------------------------------------------------------------

## 1. Goal and acceptance criteria

The user's proposal (`5967.docx`, Persian; not in the repo) defines **Phase 1**: a 4-month, 720 person-hour
prototype that detects and tracks a **Peugeot 206 hatchback** (about 1.432 m tall, 1.652 m wide) with ONE fixed RGB
camera and estimates its distance at **50-500 m**, with a confidence value, overlaid on the video.

Deliverables: calibration file, labeled dataset, trained detector, tracker, distance module, fusion logic, temporal
filter, confidence index, integrated software, runnable demo, final technical report (results per distance
band and per condition, limitations).

| Acceptance criterion (measured on the user's own recordings of the Peugeot 206) | Target |
|---|---|
| mean relative distance error, 50-200 m | at most about 15 % |
| mean relative distance error, 200-500 m | at most about 25 % |
| speed | 5-15 FPS, response time below 2 s |
| confidence index | must correlate with the real error on the Test set |
| protocol | tune on Validation only, evaluate once on Test; report per distance band and separately under unstable conditions (light, blur, shake, compression) |
| demo | mandatory on real Peugeot 206 videos; live camera and a monocular-depth model are optional |

Work breakdown (weight = step cost in M toman of 70, hours in brackets): 1 requirements/design 4.5 (50);
2 equipment/calibration/data 5 (50); 3 deep learning + OpenCV 10.5 (150); 4 data collection/labeling 10 (100);
5 detection + tracking 15 (100); 6 distance + stabilization 15 (150); 7 integration/demo/optimization 10 (120).
Estimated progress (software included): about 47-50 %; confirmed on real data only: about 30-35 %.

---------------------------------------------------------------------------------------------------

## 2. State of the work (what is really verified)

| Area | Code | Verified how |
|---|---|---|
| Calibration: intrinsic (chessboard), extrinsic (ground markers), approximate (HFOV), marker-click GUI | done | unit tests on synthetic geometry. **No real camera calibrated. GUI never run.** |
| Size method, ground-plane method, fusion, filters (Kalman/median/EMA), confidence index + tuner, shake compensation | done | unit/simulation tests; size method + fusion + filter also run on real TruckDrive annotations (section 8) |
| YOLO + ByteTrack backend, `run_demo`, `train`, `benchmark`, `robustness` | done | **never executed with real weights** (the dev sandbox had no torch). Only result parsing and plumbing are tested with fakes |
| Dataset tooling (frame sampling, split by video AND scene, YOLO export) | done | synthetic tests |
| TruckDrive: downloader, adapter, scanner, evaluation, diagnosis | done | **run by the user on real data** (2 scenes evaluated, 60 scenes scanned, 1 scene downloaded with the resumable downloader) |
| User's own recordings / labeled dataset / trained model | **not started** | the user has recorded nothing yet |
| Camera and lens | **undecided** | the proposal budgets a 4K/12 MP camera with a tele lens; the user never said what they have |

The user's machine: Windows, PowerShell, global Python 3.12 (numpy 1.26, opencv 4.11, torch 2.14, ultralytics 8.4.x),
Intel i5-9400H, 16 GB RAM, **GeForce MX150 with 2 GB VRAM**, 238 GB SSD. A 2 GB GPU cannot run YOLO at `imgsz`
2560-3840 nor fine-tune at high resolution: use CPU, horizon cropping (task T5) or Colab/Kaggle for training.

---------------------------------------------------------------------------------------------------

## 3. How to work with this user

- The user writes **Persian**. Reply in Persian, concisely ("less talk, better code"); code, identifiers and
  this README stay in English.
- **Delivery format** (used for 21 patches so far): a ZIP whose paths are relative to the project root with **no
  wrapping folder**, so extracting it into the project directory applies the change; send only that zip, named
  `update-<n>-<topic>.zip`. Before shipping: run the whole suite, copy the project to a temp dir, remove the
  new files, extract the zip over it and run the tests again. (If you have direct write access to the git
  repository, commit instead; the tests must stay green.)
- Commands for the user are **PowerShell**, written on one line (no `\` continuations, no brace expansion).
  Python code goes into files, never pasted into PowerShell. A command that does not exist yet must be shipped as
  `src/cli/<name>.py` (`python -m src.cli.<name>`).
- The user pastes real outputs; read them carefully, they have repeatedly exposed bugs and wrong assumptions.
  **Ask for one step at a time** and check the first command's output (`[SKIPPED]`, `WARNING`, `[check]`) before
  the user runs the rest; commands pasted together continue after a failure and silently reuse old files.
- Say what a number does not prove. Do not hide negative results (the confidence index currently fails its criterion).

---------------------------------------------------------------------------------------------------

## 4. Architecture

```
video / image sequence
   |
   v
[detector + tracker]  Ultralytics YOLO + ByteTrack  (src/detection/tracker.py)
   |   boxes (x1,y1,x2,y2), conf, track id
   v
[shake compensation]  optional, FIXED camera only: shift relative to a reference frame
   |
   v   per track, per frame
[method A: size]     Z = fy * H / h_px  ->  range = Z * |ray|            (src/distance/geometry_size.py)
[method B: ground]   ray through the box's bottom-center  x  ground plane (src/distance/ground_plane.py)
   |   each returns (range_m, weight in [0,1], info)
   v
[fusion]             weighted mean, support = 1 - prod(1 - w_i), disagreement   (src/fusion/fusion.py)
   |
   v
[temporal filter]    per-track constant-velocity Kalman, or median / EMA        (src/filtering/temporal.py)
   |
   v
[confidence index]   weighted geometric mean of 7 factors in [0,1]              (src/confidence/confidence.py)
   |
   v
output row: track, range_m (filtered), raw_range_m, confidence, level, accepted, support, factors
```

Orchestration: `src/distance/estimator.py` (`DistanceEstimator`), `src/pipeline.py` (`DistancePipeline`,
`build_pipeline`), `src/sequence.py` (image sequences + the oracle detector).

### Conventions (do not change silently)
- Camera frame = OpenCV optical (x right, y down, z forward). World: X right, Y forward on the ground, Z up; the
  camera sits at (0, 0, `height_m`). `pitch_deg` > 0 means looking down.
- **Range** = straight-line distance camera -> target center. The size method converts depth to range with the
  pixel's ray norm; the ground method returns the range to the ground contact point.
- Pixel centre of pixel i is at coordinate i (OpenCV). Calibration works on undistorted pixels.

### Method details
- **Size method**: weight = `1/(1+(rel/rel_ref)^2) * det_conf * border_factor`, `rel = 1/h_px` (effect of a 1 px box
  error). Rejected if `h_px < min_px` (8). A box cut by the **top or bottom** image border gives no estimate (its height is
  wrong); a box cut at left/right keeps a correct height and gets x0.7. Needs the real height of the target.
- **Ground method**: needs `height_m` and `pitch_deg` in the calibration (otherwise off). Weight from the range change
  caused by a 1 px shift of the contact point; a box touching the image bottom gives no estimate. Not valid for a
  moving camera on a non-flat road.
- **Kalman filter**: state [range, rate]; measurement noise `(sigma_rel*z)^2 / support`; innovation gate; a restart
  after `max_rejects` consecutive rejections, **or after 2 consecutive rejected measurements that agree with each other
  (spread < 25 %)** - the lock-in protection added in patch 21 (a wrong first measurement used to be held for 5
  samples). Parameters were chosen by hand and never tuned on real validation data.
- **Confidence factors** (`FACTOR_KEYS` order): det, size, visibility, support, agreement, sharpness, temporal.
  Defaults in `configs/config.yaml`; `src/cli/tune_confidence.py` fits weights with leave-one-video-out CV.
- **Shake compensation**: phase correlation against a reference frame (ideally the extrinsic-calibration frame); detected
  cars are masked with a soft mask applied to both images.

---------------------------------------------------------------------------------------------------

## 5. Repository map

```
configs/config.yaml        target height, detection, distance, filter, confidence parameters
configs/calibration.yaml   (not in the repo) written by the calibration tools
data/, outputs/            (git-ignored) videos, frames, labeled/, gt/, yolo/, scan_cache/, predictions, reports
docs/GUIDE_FA.md           Persian step-by-step guide for the user (commands + troubleshooting)
AGENTS.md                  short rules for coding agents (points back to this file)
src/calibration/           camera_model, intrinsic, extrinsic, approx
src/detection/tracker.py   UltralyticsByteTrack (optional horizon band `roi`), parse_ultralytics_result, TrackerBackend protocol
src/distance/              geometry_size, ground_plane, estimator, types
src/fusion/ src/filtering/ src/confidence/ src/stabilization/
src/pipeline.py            DistancePipeline (video + image sequences), build_pipeline
src/sequence.py            samples.jsonl loader, OracleBackend (ground-truth detections), run_sequence
src/data/                  frames (sampling), dataset (split by video AND scene), groundtruth, marking
src/datasets/              cuboid, export (samples -> YOLO labels + gt csv), truckdrive, truckdrive_scan,
                           downloader (resumable HTTP Range download), inspect_scene, inspect_details
src/evaluation/            metrics, evaluate (single target), match_eval (IoU matching, per band), diagnose,
                           filter_compare, error_structure (error split between/within tracks), tune_confidence, box_scale (box-looseness fit), benchmark, perturb, robustness, records
src/visualization/draw.py  overlay for the demo video
src/cli/                   every command (python -m src.cli.<name>)
tests/                     20 test modules, about 126 tests
```

Commands in `src/cli/`: adapt_truckdrive, benchmark, compare_filters, diagnose_errors, download_scene, evaluate,
error_structure, evaluate_dataset, export_samples, extract_frames, fit_box_scale, screen_features, hf_scene_size, inspect_details, inspect_scene, make_dataset, make_gt,
mark_markers, robustness, run_demo, run_samples, save_frame, scan_truckdrive, suggest_roi, train, tune_confidence
(`approx` lives in `src/calibration/approx.py`). `tests/test_stage7.py::test_every_cli_module_runs_as_main` runs
`--help` for every module with a `main()` (a missing `__main__` guard once shipped silently).

---------------------------------------------------------------------------------------------------

## 6. Data formats

- **calibration.yaml**: `image_size [w,h]`, `K 3x3`, `dist [k1,k2,p1,p2,k3]`, `height_m`, `pitch_deg`, `roll_deg`, `rms`,
  `extra`. Height 0 = ground method off.
- **markers.csv** (extrinsic): header `u,v,distance_m` = pixel of a marker's ground contact + its horizontal ground distance
  from the point under the camera.
- **marks file** (reference distances while recording): `time,distance_m` (`12.5`, `1:05`, ...); `make_gt` interpolates it to
  a single-target gt file with header `t,distance_m`.
- **Labeled dataset**: `data/labeled/<video>/images/*.jpg` + `labels/*.txt` (YOLO, class 0 = car; an empty txt is a valid
  negative image; images without a txt are ignored). `make_dataset` copies to `data/yolo/` + `split_manifest.json`.
  Videos named `<scene>__<camera>` form one group (all cameras of a scene stay in one split). Assignments are frozen:
  new videos never move old ones. At least 3 groups are needed.
- **samples.jsonl** (dataset-agnostic, one line per image): `video, frame, t, image, image_size, K, dist, T_cam_from_ann,
  objects[]`; an object has a 3D cuboid (`center, size_lwh, yaw`) or a ready 2D box (`bbox_xyxy`) + `range_m`, optional
  `depth_m, height_m, visibility, attrs{...}, id, cls`. A new dataset only needs an adapter producing this file.
- **gt csv** (`data/gt/<video>.csv`): `t,frame,obj_id,cls,x1,y1,x2,y2,range_m,depth_m,visibility,height_m` + attribute columns
  (TruckDrive: truncation, occlusion, calculated_truncation, score, mapped_class, class_id, interpolated).
- **predictions csv**: `frame,t,track_id,x1,y1,x2,y2,det_conf,range_m,raw_range_m,confidence,level,accepted,support,
  f_det,f_size,f_visibility,f_support,f_agreement,f_sharpness,f_temporal`; empty `range_m` = no distance. Older files
  lack `support`/`f_*` and must be regenerated before tuning.

---------------------------------------------------------------------------------------------------

## 7. Commands (PowerShell, from the project root)

```powershell
pip install -r requirements.txt
python -m pytest -q
```

**Quick try on any video (no real calibration):**
```powershell
python -m src.calibration.approx --video data\test1.mp4 --hfov 70 [--camera-height 6.2 --pitch 3]
python -m src.cli.run_demo --video data\test1.mp4 --weights yolov8s.pt
```

**Own recordings (the path that decides the project):**
```powershell
python -m src.calibration.intrinsic --images data\calib_images --board 9x6 --square 0.025
python -m src.cli.mark_markers --source data\static.mp4 --time 2.0 --out data\markers.csv
python -m src.calibration.extrinsic --markers data\markers.csv --height 6.2
python -m src.cli.make_gt --marks data\marks_test1.csv --out data\gt_test1.csv --fps 10
python -m src.cli.extract_frames --dir data\raw --every-sec 1      # then label (YOLO, class 0 = car)
python -m src.cli.make_dataset
python -m src.cli.train --epochs 100 --batch 8 --device 0           # Colab/Kaggle for a 2 GB GPU
python -m src.cli.run_demo --video data\test1.mp4 [--stabilize-ref data\ref.png]
python -m src.cli.evaluate --gt data\gt_test1.csv --pred outputs\predictions.csv --track-id 1
python -m src.cli.compare_filters --gt data\gt_test1.csv --pred outputs\predictions.csv --track-id 1
python -m src.cli.benchmark --video data\test1.mp4 --weights best.pt
python -m src.cli.robustness --video data\test1.mp4 --gt data\gt_test1.csv
python -m src.cli.tune_confidence --single GT PRED TRACK [--single ...]   # Validation videos only
```

**TruckDrive (public long-range dataset, non-commercial license):**
```powershell
pip install -U huggingface_hub ; hf auth login
python -m src.cli.hf_scene_size --path TruckDrive --shallow --match scene_28
python -m src.cli.hf_scene_size --path TruckDrive/scene_28_1               # sizes, no download
python -m src.cli.scan_truckdrive --limit 60 --seed 0                       # ~4.5 MB per scene
python -m src.cli.download_scene --scene scene_21_23 --scene scene_3_66 --output-dir D:\TruckDrive   # resumable
python -m src.cli.inspect_details --scene D:\TruckDrive\TruckDrive\scene_28_1
python -m src.cli.adapt_truckdrive --scene D:\TruckDrive\TruckDrive\scene_28_1 --scene D:\TruckDrive\TruckDrive\scene_12_38 --out data\samples.jsonl
python -m src.cli.export_samples --samples data\samples.jsonl --class car=0 --min-range 50 --max-range 500 --no-copy-images
python -m src.cli.run_samples --samples data\samples.jsonl --mode oracle --bbox-noise-px 1.0 --object-heights
python -m src.cli.evaluate_dataset --gt data\gt --pred outputs\preds --bands 50-100,100-200,200-300,300-400,400-500
python -m src.cli.diagnose_errors --gt data\gt --pred outputs\preds --samples data\samples.jsonl
python -m src.cli.run_samples --samples data\samples.jsonl --mode yolo --weights yolov8n.pt --target-height 1.7 --out outputs\preds_yolo
python -m src.cli.screen_features --gt data\gt --pred outputs\preds   # which features rank |error| (same sign in every scene)
python -m src.cli.fit_box_scale --gt data\gt --pred outputs\preds --min-range 50 --max-range 500   # box looseness; Validation scenes only
python -m src.cli.suggest_roi --samples data\samples.jsonl --gt data\gt                              # horizon band for the detector
python -m src.cli.run_samples --samples data\samples.jsonl --mode yolo --roi 0,0.35,1,0.65 --imgsz 2560 --device cpu --max-samples 40 --target-height 1.7 --out outputs\preds_yolo
```
`run_samples --mode oracle` uses the dataset's ground-truth boxes (distance module in isolation); `--object-heights` gives each
object its TRUE height (models a target of known height); `--mode yolo` runs the real detector on the images referenced
by `samples.jsonl`. Delete `data\gt`, `data\labeled` and `outputs\preds` before re-exporting a different set of scenes
(`evaluate_dataset` reads every gt file and counts missing predictions as misses).

---------------------------------------------------------------------------------------------------

## 8. TruckDrive facts and results so far

### Facts verified on real scenes
- Repo `Torc-Robotics/TruckDrive` (gated; accept the license on the web page): folder `TruckDrive/<scene>/` with
  `camera.zip, annotations.zip, calibrations.zip, poses.zip, lidar.zip, radar.zip, accumulated_gt_depth.zip`; 3829
  scenes. Measured sizes (GB): camera.zip scene_28_1 3.63, scene_3_66 3.57, scene_12_38 2.74, scene_21_23 2.03; lidar.zip
  3.1-6.0 (never needed); annotations.zip 3-11 MB. camera.zip size does **not** depend on the number of annotated frames.
  Download speed on the user's connection: about 1-1.2 MB/s.
- The Hugging Face copy of `download_truckdrive.py` sends the repo id with a trailing `/` and fails (pass `--repo-id`, or
  use `src.cli.download_scene`). After extraction a scene lives in `<out>\TruckDrive\<scene>\{camera,annotations,calibrations,poses}`.
- Cameras (3848x2168): forward_left/right_narrow (plumb_bob, fx about 7300, HFOV 29.5 deg - best for far cars),
  forward_center_medium (fx 3334, 60 deg); the wide cameras are `equidistant` and unsupported. Annotation index = image index
  in all cameras; `t = timestamp_ns / 1e9`; in scene_28_1 10 Hz and the ego truck drives at about 100 km/h.
- 3D boxes (`x,y,z,l,w,h,yaw`) are in the `velodyne` frame (x forward, y left, z up). Transform tree `calib_tf_tree_full.json`:
  ROS convention `p_parent = R p_child + t`, camera frames are optical, `cab` is x forward / y right / z down. Each object carries
  per-camera 2D boxes (`x0,y0,x1,y1`, corners may be swapped) with keys `anno_3d_projected, ax_inferred_box, box_oring,
  calculated_truncation, camera_name, mapped_class, occlusion, score, truncation`. `occlusion`/`truncation` are all `N/A`,
  `mapped_class` always `Vehicle`; `score` is 1 in scene_28_1 but 0.31-1 in scene_12_38; `calculated_truncation` reaches 97 with
  unknown scale. Classes: Vehicle, Vehicle-Passenger, SemiTruck-Cab/Trailer, SingleUnitTruck, Person, TrafficSign, ...
- Adapter self-check (projected 3D center vs dataset 2D box) printed OK: scene_28_1 median 21 px (p90 341 px), scene_12_38
  median 16 px (p90 44 px). In scene_12_38 consecutive annotated frame indices are not contiguous (e.g. 881, 927, 973):
  the time spacing between samples there is not yet verified (`diagnose_errors` now prints it).
- The scan of 60 random scenes: 10 had no `annotations.zip` (404); **almost no car instances at 400-500 m** (one instance in one scene).
  Best scenes for 300-400 m: scene_3_66 (378 instances, 133 seen by a narrow camera, 55 frames), scene_12_38 (143/115),
  scene_21_23 (75/75), scene_3_124, scene_3_104, scene_35_41. Consequence: TruckDrive cannot validate 400-500 m.

### Results (oracle boxes + 1 px noise; classes Vehicle-Passenger and Vehicle with 1.1-2.2 m height; `--min-range 50 --object-heights`)
Run A, scene_28_1 only (369 object-frames): filtered MAPE **4.23 %**, median 3.48 %, bias -1.15 %; raw fused 6.60 %.

Run B, scene_28_1 + scene_12_38 (6 videos, **2248 object-frames**, which are not independent: a car appears in many frames):

| band (m) | n | filtered MAPE | bias |
|---|---|---|---|
| 50-100 | 149 | 8.5 % | -5.7 % |
| 100-200 | 994 | 13.7 % | -7.0 % |
| 200-300 | 740 | 12.4 % | -8.7 % |
| 300-400 | 365 | 11.4 % | -9.1 % |
| 400-500 | 0 | - | - |
| all | 2248 | **12.55 %** (median 10.55 %, p90 25 %) | -7.8 % (raw fused 13.6 %, bias -10.2 %) |

Run C = run B re-run after patch 21 (same scenes, same options; raw fused unchanged at 13.59 %): filtered MAPE **12.44 %** (median 10.47 %, p90 24.7 %),
bias -8.59 %; bands 50-100 8.6 % / 100-200 13.2 % / 200-300 12.4 % / 300-400 12.2 %. Spearman(confidence, -error) still +0.05. The earlier worst
cases (a track held at 230 m for 4-5 samples) came from predictions made BEFORE patch 21 was applied on the user's machine; always regenerate
`outputs\preds` after a patch. The remaining error is mostly the systematic low bias (box looseness), not the filter.

Run D (T5, first real detector run; Windows CPU, the 4 narrow-camera videos of scene_12_38 and scene_28_1, 1289 GT objects 50-500 m,
assumed target height 1.7 m for every car, `yolov8s.pt` COCO weights, class car, conf 0.25): `--roi 0,0.45,1,0.95 --imgsz 2560` recall 31.3 %,
356 FP, filtered MAPE 10.07 % (n=404); whole frame `--imgsz 1280` recall 29.2 %, 208 FP, MAPE 9.71 % (n=377); oracle boxes with the same 1.7 m
MAPE 10.75 % (bias +3.5 %). Recall by band, ROI vs whole frame: 100-200 m 45.4/45.9 %, 200-300 m 27.0/22.9 %, 300-400 m 9.3/4.0 %.
Reading: the band helps only for far cars (+4-5 points) and adds FPs; recall is the bottleneck (45 % at 100-200 m in both), the distance error on
found cars is the same as with oracle boxes (about 10 %, mostly the single assumed height). `fit_box_scale` on the YOLO boxes gave 1.047 / 1.035
per scene, but applying it did not help (mean bias moved from about 0 to +4 %); keep box_scale 1.0. Hypothesis, not yet tested: ByteTrack outputs a
new object only after a second matching frame, which loses cars with sparse samples (0.2 s apart); test with `run_samples --no-track`.

Run E (same 4 videos and options as run D, `--no-track` = detector only, ROI 2560): recall **65.9 %** (against 31.3 % with ByteTrack), by band
50-100 m 30.8 %, 100-200 m 75.7 %, 200-300 m 65.6 %, 300-400 m 51.1 %; MAPE 12.06 % on 850 found cars (bias +3.3 %; oracle with 1.7 m: 10.75 % on 1289).
The FP count (1449) is not meaningful: the gt only holds cars at 50-500 m, so real cars closer than 50 m count as FP. Conclusion: ByteTrack with samples 0.2 s
apart loses about half of the cars (a new object needs a second matching frame); that is an artifact of sparse samples, a continuous video does not
have it. For sparse samples use `--tracking iou` (greedy IoU association, patch 25, not yet run with real weights).

Run F (same 4 videos, ROI 2560, `--tracking iou`, assumed height 1.7 m): recall 65.9 % (unchanged, as expected), raw fused MAPE 12.06 % (bias +3.3 %),
**filtered 12.58 %** (bias +4.4 %), Spearman(confidence, -error) **+0.13** (was +0.07; confidence bins 0.44 / 0.58 / 0.74 -> MAPE 15.3 / 12.5 / 10.0 %).
The filter is worse than the raw range here; it was also worse for oracle boxes with the assumed 1.7 m (10.75 % vs 10.45 %) and better only with TRUE
heights (13.59 -> 12.44 %, run B/C). Run G (below) shows that known heights do not change this. For the real project (one known car model) the meaningful test is the known-height one: `run_samples --mode yolo
--object-heights` gives each detected box the true height of the gt object it overlaps (IoU >= 0.5; patch 26). Result: run G.

Run G (known height: `--mode yolo --tracking iou --object-heights`, same 4 videos): raw fused MAPE **12.57 %** (bias -6.7 %), filtered 13.00 %
(bias -6.0 %), Spearman +0.04. Known heights did NOT lower the error (assumed 1.7 m: 12.06 %); the bias flips from +3.3 % to -6.7 % because 1.7 m is above the real
mean height and happened to offset the too-tall boxes. So the height scatter of the cars is not the main error; the box height error is.
`compare_filters` (both runs, 850 matched samples): **no filter beats `none`**; the stronger the smoothing the worse (ema0.15 13.7 / 14.3 %); kalman with
accel_sigma 1 / 3 / 6 is identical within 0.02 points. `fit_box_scale`: k = 1.102 (scene_12_38, 723 samples) vs 1.033 (scene_28_1, 127); the fit worsens the
held-out scene_28_1 (bias -0.9 -> +9.2 %), keep box_scale 1.0. Reading (to be confirmed with `src.cli.error_structure`, patch 27): the error is mostly a
constant offset per object, not jitter, so a temporal filter cannot reduce it.

Run H (`src.cli.error_structure`, patch 27): total RMS 14.6 % (known height) / 12.5 % (1.7 m) = between-track 13.5 / 10.8 % + within-track 5.5 / 6.2 %;
between share 0.86 / 0.75, lag-1 autocorrelation +0.24. The error is a per-object offset; a temporal filter can only touch the 5-6 % within part.
Run I/J (held-out scene_21_23, narrow cameras, 1388 GT, frozen settings: ROI 0.45-0.95, imgsz 2560, `--tracking iou`, `--object-heights`): oracle true
heights raw 9.10 %, filtered 9.40 %. YOLO known heights: recall 73.9 % (50-100 m 87.1, 100-200 89.8, 200-300 64.7, 300-400 66.4), raw 11.21 % (bias -3.9 %),
filtered 11.44 %, Spearman +0.06. `compare_filters`: none 11.21 best, kalman 11.43, median5 11.43, ema0.15 13.70. `error_structure`: total 12.0 % = between 10.6 +
within 5.6, between share 0.78. `fit_box_scale`: k = 1.072 (three scenes: 1.033 / 1.072 / 1.102). Conclusion: filter has no value on this sparse 0.2 s data
(recheck on real 30 fps video); box_scale stays 1.0 until a pooled value is validated leave-one-scene-out; confidence Spearman still +0.04..+0.14 (criterion not met).
`src.cli.screen_features` (patch 28) ranks candidate confidence features per scene (same sign in every scene required) before the weights are re-tuned.

Observations from `diagnose_errors` on run B:
- Every band is biased low by 6-9 %. With the TRUE heights the size-method depth is still only 0.89-0.91 of the true depth, i.e. the
  dataset's 2D boxes are about 10 % taller than the 3D box height (4 % in scene_28_1 alone). This is mostly an annotation-style effect;
  a YOLO box has its own looseness, so a **box-scale factor must be calibrated on the user's own Validation data** (task T6).
- By closing speed: 0-5 m/s 16.9 %, 5-15 m/s 18.0 %, 15-30 m/s 12.3 %, 30-60 m/s 8.9 %, >60 m/s 4.3 %. Slow relative speed
  (traffic ahead) is the worst case and, for a fixed camera watching approaching cars, the least representative of TruckDrive.
  The per-scene breakdown was not available yet (added in patch 21).
- Worst cases are **dataset box inconsistencies plus filter lock-in**: track T5 (forward_right_narrow) had a box height growing
  from 49 to 115 px while its true range stayed at about 120 m (raw estimates 230 -> 98 m); the Kalman filter held its first
  value (230.0) for 5 samples. T44 (filtered about 208 m, raw about 115 m) and T2 (filtered 385.8 m, true 243.5 m, box 12 px) show
  the same lock-in. Patch 21 adds the consistency-based restart; **the effect has not been measured yet** (rerun `run_samples` +
  `evaluate_dataset` and compare with 12.55 %).
- Confidence index: Spearman(confidence, -error) = **+0.05** and tertile MAPE 13.3 / 12.2 / 12.1 % - practically no
  predictive power (the proposal's criterion is not met). Run A gave -0.05.
- Nothing is conclusive with 2 scenes. These are sanity checks of the geometry, not an acceptance test: oracle boxes (no detector
  error), a moving truck with narrow lenses (not the user's camera), 0 samples beyond 400 m.

---------------------------------------------------------------------------------------------------

## 9. Known issues, decisions, and things deliberately not done

- Ground-plane method is off for TruckDrive (moving camera, non-flat road); meaningful only for the user's fixed camera after
  extrinsic calibration.
- `UltralyticsByteTrack` never ran with real weights in the sandbox. If it fails on the user's ultralytics 8.4.x, check
  `model.track(..., persist=True, tracker="bytetrack.yaml")` and `parse_ultralytics_result`; `reset()` re-creates the model.
- Detection at range: `imgsz: 1280` shrinks a 3848 px frame 3x; a 21 px car (500 m, narrow lens) becomes about 7 px. Horizon
  cropping is implemented as `detection.roi` / `--roi` (patch 23, tested with a fake model only; tiling is not implemented).
- The size method needs the real height. For the Peugeot 206 use 1.432 m (measure the actual car). Public data have mixed cars
  (median about 1.7 m).
- All cameras of one TruckDrive scene are one group for the split, but separate "videos" for tuning/CV: beware of leakage; do CV
  by scene.
- Not implemented: mono-depth model (optional), live camera input, formal requirements document, final technical report,
  fisheye model for the wide cameras.
- **Licensing**: TruckDrive is non-commercial; models trained on it are "Adapted Material". The proposal mentions a client
  ("karfarma") and a field pilot: before using TruckDrive-derived weights commercially, get written approval
  (licensing@torc.ai). Not legal advice.
- Downloads: recent `huggingface_hub` restarts interrupted large downloads from zero (observed after a power-off).
  `src.cli.download_scene` resumes with HTTP Range from `<archive>.zip.part`; it downloaded and extracted scene_12_38 on the real
  server and survived a transient SSLError, but a resume after real interrupted bytes has not been observed yet. If its log says
  "server ignored the Range header", resume is unsupported there (fallback: `HF_HUB_DISABLE_XET=1` with the official script).

### Bugs found by running on real data (fixed; useful failure modes)
- `src.calibration.approx` had no `__main__` guard (silent no-op) -> regression test over all CLI modules.
- The HF copy of the downloader used a repo id with a trailing slash.
- Cameras of one scene leaked across Train/Val/Test -> split groups by the `<scene>__` prefix.
- Boxes cut at the image bottom gave huge range errors -> vertical clipping now yields no estimate.
- `adapt_truckdrive` crashed on an unfinished download and the following pasted commands reused the old `samples.jsonl` -> it
  now skips broken scenes with `[SKIPPED]` + a final `WARNING` and explains what is missing.
- Kalman filter held a wrong first measurement (patch 21: restart on consistent rejected measurements).
- `diagnose_errors` printed duplicate bins for columns dominated by one value (patch 21: `== value` / `other`, no overlap).

---------------------------------------------------------------------------------------------------

## 10. Roadmap (next tasks, in priority order)

Each task lists what is needed, how, and when it is done. Status: BLOCKED = needs the user; READY = can start now.

**T1 - Camera, lens and recording protocol. BLOCKED (user input).**
Why: everything that decides the project (acceptance criteria, the 400-500 m range) needs the user's own recordings. One pixel
of box-height error at 500 m is about 13 % with a 4K camera at 70 deg HFOV (about 8 px tall car) and about 5 % at 30 deg (about
20 px); without a tele lens the 25 % target at 500 m is unlikely.
Needs: camera model, resolution, lens/HFOV, mounting height, the real car (height measured). Protocol: fixed camera, at least 3
separate videos (better 10+), different light/days, the car driven from 500 m to 50 m with cones at 50/100/150/200/300/400/500 m,
video time noted at each cone, a static video without cars for calibration, a chessboard series.
Done when: `docs/GUIDE_FA.md` section 4-1 is followed and the files exist in `data/raw`.

**T2 - Real calibration. BLOCKED by T1.** Tools exist: `calibration.intrinsic` (RMS < 0.5 px), `mark_markers` + `extrinsic`
(mean marker residual of a few %), `make_gt`. Done when `configs/calibration.yaml` exists and `target.height_m` is the measured height.

**T3 - Label and train YOLO. BLOCKED by T1 (own data) - or start now with TruckDrive images.** Single class `car`; `make_dataset`
splits by video/scene; train on Colab/Kaggle (the user's 2 GB GPU is too small for high `imgsz`). Set `detection.weights` and
`detection.classes: [0]`. Done when a `best.pt` with a documented validation mAP exists and `run_demo` runs with it.

**T4 - Evaluation on the user's recordings and the final report. BLOCKED by T1-T3.** `run_demo`, `evaluate` per band,
`robustness`, `benchmark`, `compare_filters` and `tune_confidence` on Validation videos only; then ONE Test run.
Done when: per-band errors for the Peugeot 206, FPS/latency, robustness table and the proposal's confidence-correlation
check are written up (technical report).

**T5 - Real detector on TruckDrive, with horizon cropping. IN PROGRESS (code in patch 23, never run with real weights).**
`detection.roi` (fractions of the frame) makes the detector see only the horizon band; `suggest_roi` proposes it from the gt boxes (Validation
scenes); `run_samples --mode yolo` takes `--roi --imgsz --conf --device --classes --max-samples --tracking {bytetrack,iou,none}`
(sparse samples: use `iou`; runs D and E in section 8 show ByteTrack loses half of the cars there). `--object-heights` also works with
`--mode yolo` (known-height simulation: a box takes the true height of the gt object it overlaps). A band at imgsz 2560 gives far cars 2x the pixels for
about the cost of the whole frame at 1280. Boxes cut by the band's top/bottom edge are dropped (watch recall; widen the margin if it drops). Next:
run it on scene_28_1 / scene_12_38 (and the newly downloaded scenes), then `evaluate_dataset` (recall per band) and `diagnose_errors`
with `--target-height 1.7`, then `fit_box_scale` on the YOLO predictions (YOLO boxes need their own factor). The user's GPU has 2 GB: use CPU
(`--device cpu`, `--max-samples`) or a cloud GPU. Done when a per-band table with real detections exists.

**T6 - Box-looseness calibration. IN PROGRESS (code in patch 22, effect not measured yet).** `size_method.box_scale` (effective height =
h_px / box_scale, default 1.0) and `src.cli.fit_box_scale` (median of gt/raw per scene + leave-one-scene-out check) exist. Next: run it on
the TruckDrive predictions (the oracle boxes should need about 1.10), put the value in the config, re-run `run_samples` +
`evaluate_dataset`, and compare with run C (section 8). With only 2 scenes the held-out check is weak: add scenes (T9). YOLO boxes will
need their own factor (fit it on Validation data of the real detector, T5/T4). Done when the bias per band is within a few % on held-out scenes.

**T7 - Temporal filter robustness. READY.** (a) DONE: patch 21 measured on the two scenes, 12.55 % -> 12.44 % (run C, section 8);
the lock-in cases are fixed but the average barely moved. (b) Check the time
spacing between samples per scene (printed by `diagnose_errors`); make restart/age rules depend on time, not only on counts;
(c) look at the slow-relative-speed case (traffic ahead), the worst group; (d) choose the filter with `compare_filters` across
several scenes. Done when the worst-case list no longer shows locked-in tracks and the choice is documented.

**T8 - Confidence index. READY (with more scenes).** It currently has no predictive power (Spearman +0.05). Candidate factors:
closing speed, track age/consistency of recent measurements, box aspect ratio, box-height jitter, score. Tune with
`tune_confidence` using cross-validation by SCENE (needs at least 3 scenes). Done when confidence correlates positively with the
error on held-out scenes (the proposal's criterion).

**T9 - More TruckDrive data. READY.** `scan_truckdrive --limit N` (about 1 MB per scene) to find scenes with far cars, then
`download_scene` (2-4 GB camera archive per scene). 400-500 m cannot be validated with TruckDrive (see section 8).

**T10 - Optional and documentation.** Mono-depth fusion, live camera input, formal requirements document, report template; the
commercial-license question (section 9).

---------------------------------------------------------------------------------------------------

## 11. Open questions for the user

1. Which camera and lens do they have or plan to buy (T1)? 2. Does the project serve a commercial client (TruckDrive license)?
3. When did the 4-month schedule start? 4. Are classes other than a passenger car needed? 5. Can they run training on a cloud GPU?
