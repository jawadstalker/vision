"""Click ground markers on a frame to create markers.csv for extrinsic calibration.

    python -m src.cli.mark_markers --source data\\test1.mp4 --time 2.0 --out data\\markers.csv

1. Left-click roughly on the point where a marker TOUCHES THE GROUND (cone base).
2. A zoomed window opens: click the exact point (ESC cancels).
3. Type the marker's horizontal distance from the point under the camera (meters) in the
   console and press Enter (empty = cancel).
Keys in the main window: u = undo last marker, q or ESC = save and quit.
(Needs a desktop session: it opens OpenCV windows.)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ..data.marking import load_frame, save_markers, zoom_to_image_coords

WIN, ZWIN = "markers (click ground contact, u=undo, q=save)", "zoom: click the exact point"


def _zoom_pick(img, x: float, y: float, half: int = 40, zoom: int = 10):
    h, w = img.shape[:2]
    x0, y0 = max(int(x) - half, 0), max(int(y) - half, 0)
    x1, y1 = min(int(x) + half, w), min(int(y) + half, h)
    big = cv2.resize(img[y0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    picked: dict = {}

    def cb(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            picked["p"] = zoom_to_image_coords(mx, my, x0, y0, zoom)

    cv2.namedWindow(ZWIN)
    cv2.setMouseCallback(ZWIN, cb)
    while "p" not in picked:
        cv2.imshow(ZWIN, big)
        if cv2.waitKey(30) & 0xFF == 27:
            break
    cv2.destroyWindow(ZWIN)
    return picked.get("p")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="image or video")
    ap.add_argument("--time", type=float, default=0.0, help="video time in seconds")
    ap.add_argument("--out", type=Path, default=Path("data/markers.csv"))
    a = ap.parse_args()

    img = load_frame(a.source, a.time)
    H, W = img.shape[:2]
    scale = min(1.0, 1600 / W, 900 / H)
    disp = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    markers: list[tuple[float, float, float]] = []
    state: dict = {}

    def cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x / scale, y / scale)

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, cb)
    print(f"Image {W}x{H}. Click markers; q or ESC to save and quit.")
    while True:
        view = disp.copy()
        for u, v, d in markers:
            p = (int(u * scale), int(v * scale))
            cv2.circle(view, p, 5, (0, 255, 0), -1)
            cv2.putText(view, f"{d:g} m", (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(30) & 0xFF
        if "click" in state:
            x, y = state.pop("click")
            pt = _zoom_pick(img, x, y)
            if pt is not None:
                text = input("Distance in meters for this marker (empty = cancel): ").strip()
                try:
                    markers.append((pt[0], pt[1], float(text)))
                    print(f"  marker {len(markers)}: u={pt[0]:.2f} v={pt[1]:.2f} d={float(text):g} m")
                except ValueError:
                    print("  cancelled")
        if key == ord("u") and markers:
            markers.pop()
            print("  undo")
        if key in (27, ord("q")):
            break
    cv2.destroyAllWindows()
    if markers:
        save_markers(a.out, markers)
        print(f"Saved {len(markers)} markers -> {a.out}")
    else:
        print("No markers, nothing saved.")


if __name__ == "__main__":
    main()
