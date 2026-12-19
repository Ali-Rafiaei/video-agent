"""Draw named zone polygons on a camera frame and save them to configs/zones/<camera>.yaml.

Usage:
    uv run python scripts/draw_zones.py <video_id> [--t SECONDS]
    uv run python scripts/draw_zones.py VIRAT_S_000200_00_000100_000171 --t 5

Controls (click on the image window first so it has keyboard focus):
    left click  add a corner to the polygon in progress
    n           finish the polygon, then type its name in the terminal
    u           undo: remove the last corner, or the last zone if no polygon is in progress
    s           save all zones to the YAML file
    q           quit (asks again if there are unsaved changes)

Zones already in the YAML file are loaded and drawn on start. Running this on a
clip from another recording therefore shows whether the saved zones still fit.
Coordinates are full-resolution pixels, the same space as the detections table.
"""

import argparse

import cv2 as cv
import numpy as np
import yaml

from vagent.ingest.events import ZONES_DIR, camera_name
from vagent.ingest.video import extract_clip, video_meta
from vagent.ingest.virat import video_path

WINDOW = "draw_zones"
ZONE_COLOUR = (0, 255, 0)       # BGR green: finished zones
CURRENT_COLOUR = (0, 165, 255)  # BGR orange: polygon in progress


def load_zones(path) -> dict[str, list[list[int]]]:
    """Zones saved earlier, or an empty dict if there is no file yet."""
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f).get("zones") or {}


def save_zones(path, camera: str, width: int, height: int, zones: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"camera": camera, "frame_size": [width, height], "zones": zones}
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)


def render(frame: np.ndarray, zones: dict, current: list) -> np.ndarray:
    """The frame with finished zones (named) and the polygon in progress drawn on.

    Draws on a copy, so undo never leaves old lines behind.
    """
    img = frame.copy()
    for name, points in zones.items():
        poly = np.array(points, np.int32)
        cv.polylines(img, [poly], isClosed=True, color=ZONE_COLOUR, thickness=2)
        cx, cy = poly.mean(axis=0).astype(int)  # label at the polygon's centre
        cv.putText(img, name, (int(cx), int(cy)), cv.FONT_HERSHEY_SIMPLEX, 0.6, ZONE_COLOUR, 2)

    if current:
        poly = np.array(current, np.int32)
        cv.polylines(img, [poly], isClosed=False, color=CURRENT_COLOUR, thickness=2)
        for x, y in current:
            cv.circle(img, (x, y), 4, CURRENT_COLOUR, -1)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video_id", help="clip id, e.g. VIRAT_S_000200_00_000100_000171")
    parser.add_argument("--t", type=float, default=0.0, help="time of the frame to draw on, seconds")
    args = parser.parse_args()

    path = video_path(args.video_id)
    if not path.exists():
        raise SystemExit(f"Video not found: {path}")
    meta = video_meta(path)
    (frame_rgb,) = extract_clip(path, t0=args.t, t1=args.t, n_frames=1, max_side=10_000)  # full size
    frame = cv.cvtColor(frame_rgb, cv.COLOR_RGB2BGR)  # cv.imshow expects BGR

    camera = camera_name(args.video_id)
    out_path = ZONES_DIR / f"{camera}.yaml"
    zones = load_zones(out_path)
    print(f"Camera {camera}, {len(zones)} saved zone(s) loaded from {out_path}")
    print(__doc__.split("Controls")[1].split("Zones already")[0])

    current: list[tuple[int, int]] = []  # corners of the polygon in progress

    def on_mouse(event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN:
            current.append((x, y))
            print(f"  corner {len(current)}: ({x}, {y})")

    # AUTOSIZE shows the frame at its real size, so click positions are frame pixels.
    cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(WINDOW, on_mouse)

    unsaved = False
    quit_pressed_once = False
    while True:
        cv.imshow(WINDOW, render(frame, zones, current))
        key = cv.waitKey(20) & 0xFF
        if cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
            break  # window closed with the mouse
        if key == 255:  # no key pressed
            continue

        if key == ord("q"):
            if unsaved and not quit_pressed_once:
                print("Unsaved changes. Press s to save, or q again to quit without saving.")
                quit_pressed_once = True
                continue
            break
        quit_pressed_once = False

        if key == ord("n"):
            if len(current) < 3:
                print("A zone needs at least 3 corners.")
                continue
            name = input("Zone name (e.g. parking_row_a): ").strip()
            if not name:
                print("No name given; the polygon is kept, press n to try again.")
                continue
            if name in zones:
                print(f"Replacing the existing zone {name!r}.")
            zones[name] = [[x, y] for x, y in current]  # lists, which YAML can store
            current.clear()
            unsaved = True
            print(f"Added {name!r}. Press s to save.")
        elif key == ord("u"):
            if current:
                current.pop()
            elif zones:
                name = list(zones)[-1]
                del zones[name]
                unsaved = True
                print(f"Removed zone {name!r}.")
        elif key == ord("s"):
            save_zones(out_path, camera, meta.width, meta.height, zones)
            unsaved = False
            print(f"Saved {len(zones)} zone(s) to {out_path}")

    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
