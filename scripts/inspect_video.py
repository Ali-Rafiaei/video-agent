"""Print a clip's ground-truth events and save the middle frame of each one.

Usage:
    uv run python scripts/inspect_video.py <video_id>
    uv run python scripts/inspect_video.py VIRAT_S_000201_00_000018_000380

For every event, two images go to data/debug/:
    *_full.jpg  the full frame with the annotated event box and label drawn on
    *_crop.jpg  a padded crop around the box, enlarged, to actually see the action
Open them and check each one shows its event. This is a debugging tool for
ground truth; it never touches the index.
"""

import argparse

import cv2 as cv
import numpy as np
import pandas as pd

from vagent.ingest.video import extract_clip, time_to_frame, video_meta
from vagent.ingest.virat import (
    ANNOTATIONS_DIR,
    EVENT_COLUMNS,
    EVENT_TYPES,
    REPO_ROOT,
    load_events,
    video_path,
)

DEBUG_DIR = REPO_ROOT / "data" / "debug"
CROP_SIDE = 448      # long side of the saved crop, in pixels
CROP_PAD = 0.5       # padding around the box, as a fraction of the box size
GREEN = (0, 255, 0)  # BGR


def read_event_boxes(video_id: str) -> pd.DataFrame:
    """All per-frame event boxes for a clip (columns from EVENT_COLUMNS).

    load_events() drops the boxes on purpose (GtEvent has times only), so this
    debug script reads them itself.
    """
    path = ANNOTATIONS_DIR / f"{video_id}.viratdata.events.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df.columns = EVENT_COLUMNS
    return df


def box_at(boxes: pd.DataFrame, event_id: int, frame_idx: int) -> tuple[int, int, int, int]:
    """(x, y, w, h) of an event's box on the annotated frame closest to frame_idx.

    "Closest" rather than "equal" because a few events have frames without a box (D7).
    """
    rows = boxes[boxes["event_id"] == event_id]
    row = rows.iloc[(rows["current_frame"] - frame_idx).abs().argmin()]
    return int(row.x), int(row.y), int(row.w), int(row.h)


def padded_crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop around the box with CROP_PAD padding, resized so the long side is CROP_SIDE."""
    x, y, w, h = box
    pad = max(20, int(CROP_PAD * max(w, h)))
    frame_h, frame_w = frame.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(frame_w, x + w + pad), min(frame_h, y + h + pad)
    crop = frame[y0:y1, x0:x1]

    scale = CROP_SIDE / max(crop.shape[:2])
    new_size = (round(crop.shape[1] * scale), round(crop.shape[0] * scale))  # (w, h)
    # Enlarging is the point here, so use cubic interpolation (INTER_AREA is for shrinking).
    return cv.resize(crop, new_size, interpolation=cv.INTER_CUBIC)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video_id", help="clip id, e.g. VIRAT_S_000201_00_000018_000380")
    args = parser.parse_args()

    path = video_path(args.video_id)
    if not path.exists():
        raise SystemExit(f"Video not found: {path}")

    events = load_events(args.video_id)
    print(f"{args.video_id}: {len(events)} events")
    if not events:
        return

    fps = video_meta(path).fps
    boxes = read_event_boxes(args.video_id)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'id':>4}  {'type':<36} {'start':>8} {'end':>8} {'dur':>6}")
    for event in events:
        name = EVENT_TYPES.get(event.event_type, f"unknown type {event.event_type}")
        print(f"{event.event_id:>4}  {name:<36} {event.start_s:8.2f} {event.end_s:8.2f} "
              f"{event.end_s - event.start_s:6.2f}")

        # Middle of the event, at full resolution (max_side larger than the frame).
        mid = (event.start_s + event.end_s) / 2
        (frame_rgb,) = extract_clip(path, t0=mid, t1=mid, n_frames=1, max_side=10_000)
        frame = cv.cvtColor(frame_rgb, cv.COLOR_RGB2BGR)  # cv.imwrite expects BGR

        # Box in full-resolution pixels, which is what we saved: no scaling needed.
        x, y, w, h = box_at(boxes, event.event_id, time_to_frame(mid, fps))
        crop = padded_crop(frame, (x, y, w, h))  # crop before drawing, so it stays clean

        cv.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)
        cv.putText(frame, f"{event.event_id}: {name}", (x, max(15, y - 8)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)

        stem = DEBUG_DIR / f"{args.video_id}_e{event.event_id}_{name.replace(' ', '_')}_t{mid:.1f}s"
        cv.imwrite(f"{stem}_full.jpg", frame)
        cv.imwrite(f"{stem}_crop.jpg", crop)

    print(f"\nSaved {len(events)} full frames and {len(events)} crops to {DEBUG_DIR}")


if __name__ == "__main__":
    main()
