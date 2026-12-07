# Monocular distance estimation of a vehicle at 50-500 m

Hand-off document for the next engineer or agent. It describes the goal, what exists, what was verified
on real data and what was not, the results so far, the conventions used with the user, and the next steps.
Read sections 1-3 first, then 9-10.

- Persian operational guide for the end user (commands, troubleshooting): `docs/GUIDE_FA.md`
- Tests: `python -m pytest -q` (98 tests, about 15-50 s). All of them run without a GPU, without
  Ultralytics weights and without network access.

---------------------------------------------------------------------------------------------------

## 1. What the project is

The user owns a Persian-language project proposal (`5967.docx`). **Phase 1** of that proposal is a
4-month, 720 person-hour, 70 M toman prototype:

> Detect and track a Peugeot 206 hatchback (about 1.432 m tall, 1.652 m wide) with ONE fixed RGB camera and
> estimate its distance in the 50-500 m range, with a confidence value, shown on the video.

Deliverables listed in the proposal: calibration file, labeled dataset, trained detector, tracker,
distance module, fusion logic, temporal filter, confidence index, integrated software, runnable demo,
final technical report (results per distance band and per condition, limitations).

Acceptance criteria in the proposal (to be measured on the user's own recordings of the Peugeot 206):

| Criterion | Target |
|---|---|
| mean relative distance error, 50-200 m | at most about 15 % |
| mean relative distance error, 200-500 m | at most about 25 % |
| speed | 5-15 FPS, response time below 2 s |
| confidence index | must correlate with the real error on the Test set |
| protocol | tune on Validation only, then evaluate once on Test; report per distance band and separately under unstable conditions (light, blur, shake, compression) |
| demo | mandatory on real videos of the Peugeot 206; live camera and a monocular-depth model are optional |

Work breakdown of the proposal (weights = step cost in M toman, hours in brackets):
1 requirements/design 4.5 (50), 2 equipment/calibration/data 5 (50), 3 deep learning + OpenCV 10.5 (150),
4 data collection/labeling 10 (100), 5 detection + tracking 15 (100), 6 distance + stabilization 15 (150),
7 integration/demo/optimization 10 (120).

---------------------------------------------------------------------------------------------------

## 2. State of the work (honest summary)

Software coverage is high, **real-world validation is thin**. Rough progress against the proposal's weighted
breakdown (an estimate, not a measurement): about 47-50 %; counting only what was confirmed on real data,
about 30-35 %.

| Area | Code | Verified how |
|---|---|---|
| Calibration (intrinsic chessboard, extrinsic from ground markers, approximate from HFOV, marker-click GUI) | done | unit tests on synthetic geometry only. **No real camera calibrated yet. GUI never run.** |
| Size method, ground-plane method, fusion, Kalman/median/EMA filters, confidence index + tuner, shake compensation | done | unit/simulation tests; size method + fusion + filter also run on real TruckDrive annotations (section 8) |
| YOLO + ByteTrack backend, `run_demo`, `train`, `benchmark`, `robustness` | done | **never executed with real weights** (the sandbox had no torch). Only parsing of Ultralytics results and the plumbing are tested with fakes |
| Dataset tooling (frames, split by video/scene, YOLO export) | done | tested on synthetic data |
| TruckDrive adapter + evaluation + diagnosis + scene scanner | done | **run by the user on real data** (scene_28_1, and a scan of 60 scenes) |
| Dataset of the user's own recordings | not started | the user has not recorded anything yet |
| Camera and lens | **undecided** | the proposal budgets a 4K/12 MP camera with a tele lens; the user never said what they have |

The user's machine: Windows, PowerShell, global Python 3.12 (numpy 1.26, opencv 4.11, torch 2.14,
ultralytics 8.4.218 installed system-wide), Intel i5-9400H, 16 GB RAM, **GeForce MX150 with 2 GB VRAM**,
238 GB SSD. The 2 GB GPU cannot run YOLO at `imgsz` 2560-3840 and cannot fine-tune at high resolution:
use CPU, horizon cropping (not implemented yet), or Colab/Kaggle.

---------------------------------------------------------------------------------------------------

## 3. How to work with this user (conventions)

- The user writes **Persian**. Reply in Persian, concisely ("less talk, better code"); code, identifiers and
  this README stay in English.
- **Deliver changes as a ZIP patch** whose paths are relative to the project root and that has **no wrapping
  folder**, so that extracting it into the project directory applies the change. Send only that zip (no
  individual file previews). Name them `update-<n>-<topic>.zip` (14 patches so far, up to
  `update-15-scene-scan`). Before shipping: run the full test suite, then copy the project to a temp dir,
  remove the new files, extract the zip over it and run the tests again.
- Commands for the user are **PowerShell**, written on one line (no `\` continuations, no brace expansion).
  Python code must go into files, never pasted into PowerShell (this went wrong once). If a command
  does not exist yet in the project, ship it as a `src/cli/*.py` module (`python -m src.cli.<name>`).
- Be honest about what was and was not run. The user pastes real outputs back; read them carefully, they
  have repeatedly revealed bugs and wrong assumptions. State limitations of every number.
- Do not tune anything on a single scene; never touch the Test set before the end; never present oracle-box
  results as the proposal's acceptance test.

---------------------------------------------------------------------------------------------------

## 4. Architecture

```
video / image sequence
   |
   v
[detector + tracker]  Ultralytics YOLO + ByteTrack  (src/detection/tracker.py)
   |   boxes (x1,y1,x2,y2), conf, track id
   v
[shake compensation]  optional, FIXED camera only: shift of the frame relative to a reference frame
   |
   v   per track, per frame
[method A: size]     Z = fy * H / h_px  ->  range = Z * |ray|            (src/distance/geometry_size.py)
[method B: ground]   ray through the box's bottom-center  x  ground plane (src/distance/ground_plane.py)
   |   each returns (range_m, weight in [0,1], info)
   v
[fusion]             weighted mean, support = 1 - prod(1 - w_i), disagreement   (src/fusion/fusion.py)
   |
   v
[temporal filter]    per-track constant-velocity Kalman (gate + re-init), or median / EMA (src/filtering/temporal.py)
   |
   v
[confidence index]   weighted geometric mean of 7 factors in [0,1]               (src/confidence/confidence.py)
   |
   v
output row: track, range_m (filtered), raw_range_m, confidence, level, accepted, support, factors
```

Orchestration: `src/distance/estimator.py` (`DistanceEstimator`), `src/pipeline.py` (`DistancePipeline`,
`build_pipeline`), `src/sequence.py` (image sequences + the oracle detector).

### Conventions (do not change silently)
- Camera frame = OpenCV optical (x right, y down, z forward). World frame: X right, Y forward on the ground,
  Z up; the camera sits at (0, 0, `height_m`). `pitch_deg` > 0 means looking down.
- **Range** = straight-line distance camera -> target center. The size method converts depth to range with the
  pixel's ray norm; the ground method returns the range to the ground contact point.
- Pixel coordinates: the centre of pixel i is at coordinate i (OpenCV).
- Calibration works on undistorted pixels (`CameraCalib.undistort_points`).

### Method details
- **Size method**: weight = `1/(1+(rel/rel_ref)^2) * det_conf * border_factor` with `rel = 1/h_px`
  (effect of a 1 px box error). Rejected if `h_px < min_px` (8). A box cut by the **top or bottom** image
  border gives no estimate (its height is wrong); a box cut at the left/right border keeps a correct height
  and gets x0.7. Needs the real height of the target.
- **Ground method**: needs `height_m` and `pitch_deg` in the calibration (otherwise it is off). Weight from the
  range change caused by a 1 px shift of the contact point. A box whose bottom touches the image bottom gives
  no estimate. Not valid for a moving camera on a non-flat road.
- **Kalman filter**: state [range, rate]; measurement noise `(sigma_rel*z)^2 / support`; innovation gate;
  `max_rejects` consecutive rejections re-initialize it. Defaults were chosen by hand and were never
  tuned on real validation data.
- **Confidence factors** (`FACTOR_KEYS` order): det, size, visibility, support, agreement, sharpness, temporal.
  Defaults in `configs/config.yaml`; `src/cli/tune_confidence.py` fits weights with leave-one-video-out
  cross-validation (Validation data only).
- **Shake compensation**: phase correlation against a reference frame (ideally the frame the extrinsic
  calibration was made on); detected cars are masked with a soft mask applied to both images.

---------------------------------------------------------------------------------------------------

## 5. Repository map

```
configs/config.yaml        target height, detection, distance, filter and confidence parameters
configs/calibration.yaml   (not in the repo) written by the calibration tools
data/                      (git-ignored) calib_images, raw videos, labeled/, gt/, yolo/, scan_cache/
outputs/                   (git-ignored) predictions, reports, demo videos
docs/GUIDE_FA.md           Persian step-by-step guide for the user
src/calibration/           camera_model, intrinsic, extrinsic, approx
src/detection/tracker.py   UltralyticsByteTrack, parse_ultralytics_result, TrackerBackend protocol
src/distance/              geometry_size, ground_plane, estimator, types
src/fusion/ src/filtering/ src/confidence/ src/stabilization/
src/pipeline.py            DistancePipeline (video + image-sequence processing), build_pipeline
src/sequence.py            samples.jsonl loader, OracleBackend (ground-truth detections), run_sequence
src/data/                  frames (sampling), dataset (split by video AND scene), groundtruth, marking
src/datasets/              cuboid, export (samples -> YOLO labels + gt csv), truckdrive, truckdrive_scan,
                           downloader (resumable HTTP Range download), inspect_scene, inspect_details
src/evaluation/            metrics, evaluate (single target), match_eval (IoU matching, per band),
                           diagnose, filter_compare, tune_confidence, benchmark, perturb, robustness, records
src/visualization/draw.py  overlay for the demo video
src/cli/                   every command (python -m src.cli.<name>), see section 7
tests/                     16 test modules, 98 tests
```

`src/cli/` commands: `approx` lives in `src/calibration/approx.py`; the rest are in `src/cli/`:
adapt_truckdrive, benchmark, compare_filters, diagnose_errors, download_scene, evaluate, evaluate_dataset, export_samples,
extract_frames, hf_scene_size, inspect_details, inspect_scene, make_dataset, make_gt, mark_markers,
robustness, run_demo, run_samples, save_frame, scan_truckdrive, train, tune_confidence.
A test (`tests/test_stage7.py::test_every_cli_module_runs_as_main`) runs `python -m <module> --help` for every
module with a `main()`; it exists because `approx.py` once shipped without its `__main__` guard.

---------------------------------------------------------------------------------------------------

## 6. Data formats

- **calibration.yaml**: `image_size [w,h]`, `K 3x3`, `dist [k1,k2,p1,p2,k3]`, `height_m`, `pitch_deg`, `roll_deg`,
  `rms`, `extra`. Height 0 = ground method off.
- **markers.csv** (extrinsic calibration): header `u,v,distance_m`; pixel of the marker's ground contact and
  its horizontal ground distance from the point under the camera.
- **marks file** (reference distances while recording): `time,distance_m` (time as `12.5`, `1:05` ...);
  `make_gt` interpolates it to a single-target ground-truth file with header `t,distance_m`.
- **Labeled dataset**: `data/labeled/<video>/images/*.jpg` + `labels/*.txt` (YOLO, class 0 = car; an empty txt is a
  valid negative image; images without a txt are ignored). `make_dataset` copies them to `data/yolo/`
  and writes `split_manifest.json`. Videos named `<scene>__<camera>` form one group: all cameras of a scene
  stay in the same split. The assignment is frozen: new videos never move old ones. At least 3 groups needed.
- **samples.jsonl** (dataset-agnostic, one line per image): `video, frame, t, image, image_size, K, dist,
  T_cam_from_ann, objects[]`; an object has either a 3D cuboid (`center, size_lwh, yaw`) or a ready 2D box
  (`bbox_xyxy`) plus `range_m`, optional `depth_m, height_m, visibility, attrs{...}, id, cls`.
  A new dataset needs only an adapter producing this file.
- **gt csv** (`data/gt/<video>.csv`): `t,frame,obj_id,cls,x1,y1,x2,y2,range_m,depth_m,visibility,height_m`
  + extra attribute columns (for TruckDrive: truncation, occlusion, calculated_truncation, score, mapped_class,
  class_id, interpolated).
- **predictions csv**: `frame,t,track_id,x1,y1,x2,y2,det_conf,range_m,raw_range_m,confidence,level,accepted,
  support,f_det,f_size,f_visibility,f_support,f_agreement,f_sharpness,f_temporal`. `range_m` empty = no distance.
  Files written by older versions lack `support`/`f_*` and must be regenerated before tuning.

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
python -m src.cli.download_scene --scene scene_a --scene scene_b --output-dir D:\TruckDrive   # resumable; or the official script:
python download_truckdrive.py --repo-id Torc-Robotics/TruckDrive --output-dir D:\TruckDrive --scene-ids "scene_a scene_b" --camera --calibration --annotations --poses --unzip --remove-zips-after-unzip
python -m src.cli.inspect_details --scene D:\TruckDrive\TruckDrive\scene_28_1
python -m src.cli.adapt_truckdrive --scene D:\TruckDrive\TruckDrive\scene_28_1 --out data\samples.jsonl
python -m src.cli.export_samples --samples data\samples.jsonl --class car=0 --min-range 50 --max-range 500 --no-copy-images
python -m src.cli.run_samples --samples data\samples.jsonl --mode oracle --bbox-noise-px 1.0 --object-heights
python -m src.cli.evaluate_dataset --gt data\gt --pred outputs\preds --bands 50-100,100-200,200-300,300-400,400-500
python -m src.cli.diagnose_errors --gt data\gt --pred outputs\preds --samples data\samples.jsonl
python -m src.cli.run_samples --samples data\samples.jsonl --mode yolo --weights yolov8n.pt --target-height 1.7
```
`run_samples --mode oracle` uses the dataset's ground-truth boxes (distance module in isolation);
`--object-heights` gives every object its TRUE height (models a target of known height);
`--mode yolo` runs the real detector on the images referenced by `samples.jsonl` (original paths).

---------------------------------------------------------------------------------------------------

## 8. TruckDrive facts and results so far

### Facts verified on a real scene (scene_28_1)
- Repo `Torc-Robotics/TruckDrive` (gated, license accepted on the web page), folder `TruckDrive/<scene>/` with
  `camera.zip, annotations.zip, calibrations.zip, poses.zip, lidar.zip, radar.zip, accumulated_gt_depth.zip`.
  scene_28_1 = 10.2 GB total, camera 3.63 GB, lidar 4.23 GB, depth 2.19 GB, annotations 4.45 MB. The repo has
  3829 scenes. Measured sizes (GB): camera.zip scene_28_1 3.63, scene_3_66 3.57, scene_12_38 2.74, scene_21_23 2.03;
  lidar.zip 3.1-6.0 (never needed); annotations.zip 3-11 MB. camera.zip size does **not** depend on the number of
  annotated frames (scene_3_66 has only 55 annotation files but a 3.57 GB camera archive). Download speed seen
  on the user's connection: about 1 MB/s (3.63 GB took 1 h 22 min).
- The copy of `download_truckdrive.py` hosted on Hugging Face sends the repo id with a trailing `/` and fails;
  pass `--repo-id Torc-Robotics/TruckDrive` (or use the GitHub version). `--scene-ids` is ONE string with
  space-separated names. After `--unzip` a scene lives in `<out>\TruckDrive\<scene>\{camera,annotations,calibrations,poses}`.
- Cameras (3848x2168): forward_left/right_narrow (plumb_bob, fx about 7300, HFOV 29.5 deg - best for far
  cars), forward_center_medium (fx 3334, 60 deg), wide cameras use an `equidistant` model and are not
  supported by the adapter. Annotation frame index = image frame index in all cameras; `t = timestamp_ns / 1e9`;
  10 Hz; the ego truck drives at about 100 km/h.
- 3D boxes (`x,y,z,l,w,h,yaw`) are in the `velodyne` frame (x forward, y left, z up). Transform tree
  `calib_tf_tree_full.json`: ROS convention `p_parent = R p_child + t`; camera frames are optical frames;
  `cab` is x forward, y right, z down. Each object also carries a per-camera 2D box dict
  (`x0,y0,x1,y1`, corners can be swapped) with keys `anno_3d_projected, ax_inferred_box, box_oring,
  calculated_truncation, camera_name, mapped_class, occlusion, score, truncation`. In scene_28_1
  `occlusion` and `truncation` are all `N/A`, `score` is always 1, `mapped_class` is always `Vehicle`.
  Classes include Vehicle, Vehicle-Passenger, SemiTruck-Cab/Trailer, SingleUnitTruck, Person, TrafficSign ...
- The adapter's self-check (projected 3D center vs dataset 2D box) printed OK on scene_28_1 (median 21 px,
  0.08 x box diagonal, but the 90th percentile is 341 px: some objects are badly matched).

### Results (scene_28_1, oracle boxes + 1 px noise, classes Vehicle-Passenger and Vehicle with 1.1-2.2 m height)
1. First run, one assumed height 1.5 m, all ranges: overall MAPE 105 %. Cause analysis (diagnose_errors):
   45 % of the objects were closer than 50 m (out of the project's range) and their boxes were cut by the image
   bottom (huge errors); for 50-400 m the error was a systematic under-estimate because the real car heights
   in that scene have a median of about 1.65-1.73 m, not 1.5 m.
2. After `--min-range 50 --object-heights` and the clipping rule: 369 objects, filtered MAPE **4.23 %**
   (median 3.48 %, bias -1.15 %), raw fused 6.60 % (bias -5.4 %), 90 % of errors below 8.8 %.

   | band (m) | n | filtered MAPE | bias |
   |---|---|---|---|
   | 50-100 | 111 | 5.8 % | -4.1 % |
   | 100-200 | 153 | 4.0 % | +0.7 % |
   | 200-300 | 96 | 2.6 % | -0.2 % |
   | 300-400 | 9 | 5.9 % | -5.9 % |
   | 400-500 | 0 | - | - |

   With true heights the dataset's 2D box is about 4 % taller than the object at 100-300 m (depth ratio 0.96),
   0.915 at 50-100 m, 0.933 at 300-400 m.
3. Confidence index: Spearman(confidence, -error) = -0.05, tertile MAPE 4.47 / 3.42 / 4.79 %: **it does not
   predict the error on this data** (the proposal's criterion is not met). With all errors small there is
   little signal; do not tune on this single scene.
4. Weak points seen in the worst cases: filter lag at high closing speed (an object closing at 63 m/s: raw 159 m,
   filtered 172 m, true 152 m); a bad first measurement can be held for about `max_rejects` frames (not fixed);
   a few cars at 54-85 m are 18-20 % low (likely loose boxes at an angle).

### Scene scan (60 random scenes, 50 had `annotations.zip`; 10 returned 404)
Almost **no car instances at 400-500 m** (one instance in one scene). Best scenes by narrow-camera cars at
300-500 m: scene_3_66 (378 instances at 300-400 m, 133 seen by a narrow camera, only 55 frames),
scene_12_38 (143 / 115), scene_21_23 (75 / 75), scene_3_124, scene_3_104, scene_35_41 (200 frames).
Consequence: **TruckDrive (at least this 1.6 % sample) cannot validate 400-500 m**; that range needs the
user's own recordings, or a larger scan (`--limit`), which costs about 1 MB per scene.

### Caveats that apply to every number above
Oracle boxes (no detector error), one 20 s scene (other scans have 5-20 s), a moving truck with narrow lenses
(not the user's camera), few samples beyond 300 m, no sample beyond 400 m, per-object true heights. These are
sanity checks of the geometry, **not** an acceptance test against the proposal.

---------------------------------------------------------------------------------------------------

## 9. Known issues, decisions, and things deliberately not done

- The ground-plane method is off for TruckDrive (moving camera, non-flat road). It is only meaningful for the
  user's fixed camera after extrinsic calibration.
- `UltralyticsByteTrack` has never run with real weights in the sandbox. Check the `ultralytics` API on the
  user's version (8.4.x) if it fails; `reset()` re-creates the model.
- Detection at range: with the default `imgsz: 1280` a 21 px car (500 m, narrow lens, 3848 px wide frame)
  becomes about 7 px. Horizon-band cropping at full resolution (or tiling) is **not implemented**.
- Kalman filter: lag at high closing speed; no recovery from a bad first measurement; parameters untuned.
- Confidence index: no demonstrated correlation with the error; `tune_confidence` needs at least 3 videos
  (cross-validation) and Validation-only data. All cameras of one TruckDrive scene count as one group for
  the dataset split but as separate "videos" for tuning/CV: be careful about leakage.
- Single object height assumption: the size method needs the real height. For the Peugeot 206 use 1.432 m
  (measure the actual car). Public data contain mixed cars (median about 1.7 m).
- `mapped_class`, `occlusion`, `truncation`, `score` in TruckDrive annotations carry no information in the
  scanned scene; `calculated_truncation` has an unknown scale.
- Not implemented: mono-depth model (optional in the proposal), live camera input, formal requirements
  document, final technical report, a fisheye model for the wide cameras.
- Licensing: TruckDrive is **non-commercial**, and models trained on it count as "Adapted Material". The
  proposal mentions a client ("karfarma") and a field pilot: before using TruckDrive-derived weights in a
  commercial setting, get written approval (licensing@torc.ai). This is not legal advice.

- **Interrupted large downloads restart from zero** with recent `huggingface_hub` (Xet transfer path; a 2026 change
  also makes every download write into a process-unique temp file). The user's laptop powered off during a
  1+ hour download and the official script started over. `src.cli.download_scene` resumes with HTTP Range requests from
  `<archive>.zip.part` and extracts exactly like the official script. It is unit-tested against a local Range-capable
  server; it has **not** been run against the real (gated) Hugging Face endpoint: if its log says "server ignored the
  Range header", resuming is not supported there and the fallback is `HF_HUB_DISABLE_XET=1` with the official script
  (reports about it conflict).

### Bugs found by running on real data (all fixed; useful to know the failure modes)
- `src.calibration.approx` had no `__main__` guard (silent no-op) -> regression test over all CLI modules.
- The Hugging Face copy of the downloader used a repo id with a trailing slash.
- Cameras of one scene leaked across Train/Val/Test -> split now groups by the `<scene>__` prefix.
- Boxes cut at the image bottom produced huge range errors -> vertical clipping now yields no estimate.
- The Kalman filter held a wrong first measurement for several frames (still open, see above).
- `adapt_truckdrive` crashed on a scene whose download was not finished; the following commands (pasted together) then
  silently re-used the old `samples.jsonl`, so the printed numbers were the previous run's. Now the adapter skips
  such scenes with a `[SKIPPED]` line and a final `WARNING`, finds the files wherever the unzip put them, and
  explains what is missing. Always check the adapter output before reading the evaluation.

---------------------------------------------------------------------------------------------------

## 10. Next steps (priority order)

1. **Decide the camera and lens** (open question to the user). Rule of thumb: one pixel of box-height error
   at 500 m is about 13 % with a 4K camera at 70 deg HFOV (about 8 px tall car) and about 5 % at 30 deg
   (about 20 px). Without a tele lens the 25 % target at 500 m is unlikely.
2. **Record the user's own videos** (at least 3 separate videos, better 10+) with the Peugeot 206 at 50-500 m,
   reference distances from cones/laser, then the real calibration, labeling, training, evaluation and the
   Validation/Test protocol. This is the only way to claim the proposal's KPIs and the 400-500 m range.
3. **Real detector on TruckDrive**: download 3-4 of the scanned scenes (`scene_3_66, scene_12_38, scene_21_23`;
   check `hf_scene_size` first), implement horizon cropping/tiling in `UltralyticsByteTrack`, run
   `run_samples --mode yolo`, report recall and distance error per band with a real detector.
4. Fix the filter weaknesses (lag at high closing speed, recovery from a bad first measurement) and choose the
   filter with `compare_filters` on Validation scenes (not on one scene).
5. Revisit the confidence index with several scenes (more factors such as closing speed or track age) and keep
   the proposal's correlation criterion as the acceptance test.
6. Optional: mono-depth fusion, live camera input; mandatory: demo on the Peugeot 206 and the technical report.

Open questions for the user: camera/lens; whether the project serves a commercial client (license);
project start date (to compare against the 4-month schedule); whether classes other than a passenger car
are needed.
