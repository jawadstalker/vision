"""Convert dataset-agnostic samples (JSONL) into this project's formats.

One JSON object per line = one image (one camera, one timestamp):
{
  "video":  "scene_28_1__cam_front",      # sequence id; becomes the split unit
  "frame":  63, "t": 6.3,                  # frame index and time in seconds
  "image":  "D:/TruckDrive/.../0063_x.jpg",
  "image_size": [3840, 2160],
  "K": [[fx,0,cx],[0,fy,cy],[0,0,1]], "dist": [k1,k2,p1,p2,k3],
  "T_cam_from_ann": [[...4x4...]],
  "objects": [{"id": "obj7", "cls": "car", "center": [x,y,z],
               "size_lwh": [l,w,h], "yaw": 0.1}]
}
A dataset adapter (TruckDrive, AevaScenes, ...) only has to produce this file.

Outputs
  <labeled_root>/<video>/images/<video>_<frame>.jpg    (copied)
  <labeled_root>/<video>/labels/<video>_<frame>.txt    YOLO labels (class x y w h, normalized)
  <gt_dir>/<video>.csv    t,frame,obj_id,cls,x1,y1,x2,y2,range_m,depth_m,visibility
The labeled folder feeds `make_dataset` (split BY VIDEO), the gt csv feeds evaluation.
"""
from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from types import SimpleNamespace

from .cuboid import project_cuboid

GT_FIELDS = ["t", "frame", "obj_id", "cls", "x1", "y1", "x2", "y2",
             "range_m", "depth_m", "visibility", "height_m"]


def convert_samples(samples_jsonl: Path, labeled_root: Path, gt_dir: Path,
                    class_ids: dict[str, int], min_h_px: float = 6.0,
                    min_visibility: float = 0.5, max_range_m: float | None = None,
                    copy_images: bool = True, min_range_m: float | None = None) -> dict:
    labeled_root, gt_dir = Path(labeled_root), Path(gt_dir)
    gt_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    gt_rows: dict[str, list[list]] = {}
    gt_extra: dict[str, list[dict]] = {}

    with open(samples_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            s = json.loads(line)
            video, frame = s["video"], int(s["frame"])
            W, H = s["image_size"]
            stem = f"{video}_{frame:06d}"
            img_dir = labeled_root / video / "images"
            lbl_dir = labeled_root / video / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            src = Path(s["image"])
            dst = img_dir / f"{stem}{src.suffix.lower() or '.jpg'}"
            if copy_images:
                shutil.copy2(src, dst)

            lines = []
            for ob in s.get("objects", []):
                cls = ob["cls"]
                if cls not in class_ids:
                    stats["dropped_class"] += 1
                    continue
                if "bbox_xyxy" in ob:                      # dataset-provided 2D box + range
                    bx1, by1, bx2, by2 = (float(v) for v in ob["bbox_xyxy"])
                    bx1, bx2 = max(min(bx1, bx2), 0.0), min(max(bx1, bx2), float(W))
                    by1, by2 = max(min(by1, by2), 0.0), min(max(by1, by2), float(H))
                    vis = float(ob.get("visibility", 1.0))
                    if bx2 - bx1 < 1.0 or by2 - by1 < 1.0 or vis < min_visibility:
                        stats["dropped_not_visible"] += 1
                        continue
                    proj = SimpleNamespace(bbox_xyxy=(bx1, by1, bx2, by2), range_m=float(ob["range_m"]),
                                           depth_m=float(ob.get("depth_m", ob["range_m"])),
                                           visibility=vis, h_px=by2 - by1)
                else:
                    proj = project_cuboid(ob["center"], ob["size_lwh"], ob.get("yaw", 0.0),
                                          s["T_cam_from_ann"], s["K"], s.get("dist"),
                                          (W, H), min_visibility=min_visibility)
                    if proj is None:
                        stats["dropped_not_visible"] += 1
                        continue
                if proj.h_px < min_h_px:
                    stats["dropped_too_small"] += 1
                    continue
                if min_range_m is not None and proj.range_m < min_range_m:
                    stats["dropped_too_close"] += 1
                    continue
                if max_range_m is not None and proj.range_m > max_range_m:
                    stats["dropped_too_far"] += 1
                    continue
                x1, y1, x2, y2 = proj.bbox_xyxy
                lines.append(f"{class_ids[cls]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                gt_rows.setdefault(video, []).append(
                    [f"{float(s['t']):.4f}", frame, ob.get("id", ""), cls,
                     f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                     f"{proj.range_m:.3f}", f"{proj.depth_m:.3f}", f"{proj.visibility:.3f}",
                     f"{float(ob['height_m']):.2f}" if "height_m" in ob else ""])
                gt_extra.setdefault(video, []).append(ob.get("attrs") or {})
                stats["objects"] += 1
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                 encoding="utf-8")
            stats["frames"] += 1

    for video, rows in gt_rows.items():
        extra_cols = sorted({k for a in gt_extra[video] for k in a})
        with open(gt_dir / f"{video}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(GT_FIELDS + extra_cols)
            for row, attrs in zip(rows, gt_extra[video]):
                w.writerow(row + ["" if attrs.get(c) is None else attrs[c] for c in extra_cols])
    return dict(stats)
