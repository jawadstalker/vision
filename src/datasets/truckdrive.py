"""TruckDrive adapter (layout verified on a downloaded scene, scene_28_1).

Scene folder (after `download_truckdrive.py --unzip`):
  calibrations/calib_camera_leopard_<cam>.json   K, D, width, height, distortion_model
  calibrations/calib_tf_tree_full.json           parent->child poses (ROS style: p_parent = R p_child + t)
  annotations/bounding_boxes/<idx>_<ts_ns>.json  list of objects: x,y,z,l,w,h,yaw (lidar 'velodyne' frame,
                                                 x forward, y left, z up), Tracking_ID, class-id, and for every
                                                 camera that sees the object a dict <cam>: {x0,y0,x1,y1,...}
  camera/leopard/<cam>/images/<idx>_<ts_ns>.jpg  same <idx> as the annotation file (all cameras)

What is used
  * the dataset's own 2D box for the chosen camera (corners may be swapped -> min/max),
  * ground-truth range = straight-line distance camera -> 3D box center, from the transform
    tree (velodyne -> cab -> camera optical frame),
  * time t = timestamp in the file name / 1e9 (seconds since the scene start).
A self-check projects every 3D center into the image and compares it with the dataset's
2D box: a wrong frame convention shows up as a large error.

Only 'plumb_bob' cameras are used by default (the 'equidistant' wide cameras need a fisheye
model). The moving truck means the ground-plane method is NOT valid on this data.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_CAMERAS = ("forward_left_narrow", "forward_right_narrow", "forward_center_medium")
DEFAULT_CLASS_MAP = {"Vehicle-Passenger": "car", "Vehicle": "car"}
# scalar attributes of the per-camera box dict that are copied to the gt csv (for error analysis)
BOX_ATTRS = ("occlusion", "truncation", "calculated_truncation", "score", "mapped_class")
IMG_EXT = {".jpg", ".jpeg", ".png"}


def quat_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_tf(calib_dir: Path) -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    """child frame -> (parent frame, R, t) with p_parent = R p_child + t."""
    data = json.loads((Path(calib_dir) / "calib_tf_tree_full.json").read_text(encoding="utf-8"))
    edges = {}
    for v in data.values():
        tr, ro = v["transform"]["translation"], v["transform"]["rotation"]
        edges[v["child_frame_id"]] = (
            v["header"]["frame_id"],
            quat_to_rot(ro["x"], ro["y"], ro["z"], ro["w"]),
            np.array([tr["x"], tr["y"], tr["z"]], dtype=float))
    return edges


def pose_in_root(edges: dict, frame: str) -> tuple[str, np.ndarray, np.ndarray]:
    """Pose of `frame` expressed in the root of its chain: p_root = R p_frame + t."""
    R, t = np.eye(3), np.zeros(3)
    seen = set()
    while frame in edges:
        if frame in seen:
            raise ValueError("cycle in transform tree")
        seen.add(frame)
        parent, Rp, tp = edges[frame]
        R, t = Rp @ R, Rp @ t + tp
        frame = parent
    return frame, R, t


def t_cam_from_velodyne(edges: dict, camera: str, lidar_frame: str = "velodyne") -> np.ndarray:
    """4x4 matrix: lidar-frame point -> camera OPTICAL frame (x right, y down, z forward)."""
    root_c, Rc, tc = pose_in_root(edges, f"camera_leopard_{camera}")
    root_v, Rv, tv = pose_in_root(edges, lidar_frame)
    if root_c != root_v:
        raise ValueError(f"camera and lidar frames have different roots: {root_c} vs {root_v}")
    R = Rc.T @ Rv
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = Rc.T @ (tv - tc)
    return T


def load_camera_calib(calib_dir: Path, camera: str) -> dict:
    d = json.loads((Path(calib_dir) / f"calib_camera_leopard_{camera}.json").read_text(encoding="utf-8"))
    D = list(d.get("D", [])) + [0.0] * 5
    return {"K": np.array(d["K"], dtype=float).reshape(3, 3), "D": D[:5],
            "size": [int(d["width"]), int(d["height"])], "model": d.get("distortion_model", "")}


def _index_ts(path: Path) -> tuple[str, int]:
    idx, _, ts = path.stem.partition("_")
    return idx, int(ts) if ts.isdigit() else 0


def locate_scene_files(scene: Path) -> dict:
    """Find the calibration folder and the annotation folder wherever the unzip put them, and fail
    with an explanation (not a bare FileNotFoundError) when the download is incomplete."""
    scene = Path(scene)
    if not scene.is_dir():
        raise FileNotFoundError(f"Scene folder not found: {scene}. Check the path and that the download "
                                "finished (see `dir` of the --output-dir).")
    tf = next(scene.rglob("calib_tf_tree_full.json"), None)
    ann = next((d for d in sorted(scene.rglob("bounding_boxes")) if d.is_dir()), None)
    missing = []
    if tf is None:
        missing.append("calibrations/calib_tf_tree_full.json")
    if ann is None:
        missing.append("annotations/bounding_boxes")
    if missing:
        present = sorted(p.name for p in scene.iterdir())
        raise FileNotFoundError(
            f"{scene}: missing {missing}. The scene folder contains {present}. Was the download "
            "finished and unzipped (camera, calibrations and annotations are needed)?")
    return {"calib_dir": tf.parent, "ann_dir": ann}


def _camera_images_dir(scene: Path, cam: str) -> Path:
    for d in sorted(scene.rglob("images")):
        if d.is_dir() and d.parent.name == cam:
            return d
    raise FileNotFoundError(f"{scene}: no images folder for camera '{cam}' (camera.zip not extracted?)")


def build_samples(scene: Path, cameras=DEFAULT_CAMERAS, class_map: dict | None = None,
                  min_height: float = 1.1, max_height: float = 2.2,
                  allow_distorted: bool = False) -> tuple[list[dict], dict]:
    """Returns (samples for samples.jsonl, report with counters and the transform self-check)."""
    scene = Path(scene)
    class_map = DEFAULT_CLASS_MAP if class_map is None else class_map
    where = locate_scene_files(scene)
    edges = load_tf(where["calib_dir"])
    ann_files = sorted(where["ann_dir"].glob("*.json"))
    if not ann_files:
        raise FileNotFoundError(f"No annotation files in {where['ann_dir']}")

    stats: Counter = Counter()
    box_keys: Counter = Counter()
    attr_values: dict[str, list] = {}
    checks: list[tuple[float, float]] = []        # (pixel error, box diagonal)
    samples: list[dict] = []

    for cam in cameras:
        cal = load_camera_calib(where["calib_dir"], cam)
        if cal["model"] != "plumb_bob" and not allow_distorted:
            raise ValueError(f"Camera {cam} uses the '{cal['model']}' model; only plumb_bob is "
                             "supported (use --allow-distorted to ignore the distortion)")
        T = t_cam_from_velodyne(edges, cam)
        W, H = cal["size"]
        images = {_index_ts(p)[0]: p for p in _camera_images_dir(scene, cam).iterdir()
                  if p.suffix.lower() in IMG_EXT}
        for ann in ann_files:
            idx, ts = _index_ts(ann)
            if idx not in images:
                stats["annotation_without_image"] += 1
                continue
            objects = []
            for o in json.loads(ann.read_text(encoding="utf-8")):
                cls = class_map.get(o.get("class-id"))
                box = o.get(cam)
                if cls is None or not isinstance(box, dict) or "x0" not in box:
                    continue
                box_keys.update(box.keys())
                if not (min_height <= float(o["h"]) <= max_height):
                    stats["dropped_height_out_of_range"] += 1
                    continue
                p = T[:3, :3] @ np.array([o["x"], o["y"], o["z"]], dtype=float) + T[:3, 3]
                if p[2] <= 1.0:
                    stats["dropped_behind_camera"] += 1
                    continue
                x1, x2 = sorted((float(box["x0"]), float(box["x1"])))
                y1, y2 = sorted((float(box["y0"]), float(box["y1"])))
                u = cal["K"][0, 0] * p[0] / p[2] + cal["K"][0, 2]
                v = cal["K"][1, 1] * p[1] / p[2] + cal["K"][1, 2]
                checks.append((math.hypot(u - (x1 + x2) / 2, v - (y1 + y2) / 2),
                               math.hypot(x2 - x1, y2 - y1)))
                attrs = {k: box[k] for k in BOX_ATTRS if k in box and isinstance(box[k], (int, float, str))}
                attrs["class_id"] = o.get("class-id")
                attrs["interpolated"] = o.get("interpolated")
                for k, v in attrs.items():
                    attr_values.setdefault(k, []).append(v)
                objects.append({"id": f"T{o.get('Tracking_ID', '')}", "cls": cls, "attrs": attrs,
                                "bbox_xyxy": [x1, y1, x2, y2], "range_m": float(np.linalg.norm(p)),
                                "depth_m": float(p[2]), "height_m": float(o["h"]),
                                "visibility": 1.0})
                stats["objects"] += 1
            samples.append({"video": f"{scene.name}__{cam}", "frame": int(idx), "t": ts / 1e9,
                            "image": str(images[idx]), "image_size": [W, H],
                            "K": cal["K"].tolist(), "dist": cal["D"],
                            "T_cam_from_ann": T.tolist(), "objects": objects})
            stats["frames"] += 1

    report = {"stats": dict(stats), "camera_box_keys": dict(box_keys),
              "check": transform_check(checks), "attributes": summarize_attributes(attr_values)}
    return samples, report


def summarize_attributes(values: dict[str, list]) -> dict:
    """What the exported attributes look like: numeric -> min/median/max, text -> top values."""
    out = {}
    for k, vals in values.items():
        nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if nums and len(nums) == len(vals):
            out[k] = {"min": float(min(nums)), "median": float(np.median(nums)), "max": float(max(nums)),
                      "unique": len(set(nums))}
        else:
            out[k] = {"top": Counter(map(str, vals)).most_common(6)}
    return out


def transform_check(checks: list[tuple[float, float]]) -> dict:
    """Projected 3D center vs dataset 2D box center, relative to the box diagonal."""
    if not checks:
        return {"n": 0, "ok": False}
    err = np.array([c[0] for c in checks])
    rel = err / np.maximum(np.array([c[1] for c in checks]), 1.0)
    return {"n": int(len(err)), "median_px": float(np.median(err)), "p90_px": float(np.percentile(err, 90)),
            "median_rel": float(np.median(rel)), "ok": bool(np.median(rel) < 0.75)}


def write_samples(samples: list[dict], path: Path, append: bool = False) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
