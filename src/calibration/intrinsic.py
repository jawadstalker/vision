"""Intrinsic calibration from chessboard images.

Usage:
    python -m src.calibration.intrinsic --images data/calib_images \
        --board 9x6 --square 0.025 --out configs/calibration.yaml

--board is the number of INNER corners (cols x rows).
--square is the square size in meters.
Existing extrinsics (height/pitch/roll) in --out are preserved.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .camera_model import CameraCalib

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def calibrate(image_dir: Path, board: tuple[int, int], square_m: float,
              min_images: int = 10) -> tuple[CameraCalib, list[tuple[str, float]]]:
    cols, rows = board
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m

    obj_pts, img_pts, names = [], [], []
    size = None
    for p in sorted(image_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif size != (gray.shape[1], gray.shape[0]):
            print(f"[skip] {p.name}: different resolution")
            continue
        found, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
        if not found:
            print(f"[skip] {p.name}: board not found")
            continue
        obj_pts.append(objp)
        img_pts.append(corners.astype(np.float32))
        names.append(p.name)

    if len(obj_pts) < min_images:
        raise RuntimeError(f"Only {len(obj_pts)} usable images, need >= {min_images}")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)

    per_image = []
    for name, op, ip, rv, tv in zip(names, obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj - ip) ** 2, axis=2))))
        per_image.append((name, err))

    calib = CameraCalib(image_size=size, K=K, dist=dist.ravel(), rms=float(rms),
                        extra={"n_images": len(names), "board": list(board),
                               "square_m": square_m})
    return calib, per_image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--board", default="9x6")
    ap.add_argument("--square", type=float, required=True)
    ap.add_argument("--out", type=Path, default=Path("configs/calibration.yaml"))
    args = ap.parse_args()

    cols, rows = map(int, args.board.lower().split("x"))
    calib, per_image = calibrate(args.images, (cols, rows), args.square)

    if args.out.exists():
        old = CameraCalib.load(args.out)
        calib.height_m, calib.pitch_deg, calib.roll_deg = old.height_m, old.pitch_deg, old.roll_deg

    calib.save(args.out)
    print(f"\nRMS reprojection error: {calib.rms:.3f} px (good: < 0.5)")
    print(f"fx={calib.fx:.1f} fy={calib.fy:.1f} cx={calib.cx:.1f} cy={calib.cy:.1f}")
    for n, e in per_image:
        if e > 1.0:
            print(f"[warn] {n}: {e:.2f} px -> consider removing")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
