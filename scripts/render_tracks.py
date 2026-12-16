"""Render stored tracks onto a video segment, to check tracking by eye.

Usage:
    uv run python scripts/render_tracks.py <video_id> <t0> <t1>
    uv run python scripts/render_tracks.py VIRAT_S_000200_00_000100_000171 0 30

Reads boxes from the SQLite index (not from the model, not from ground truth),
draws them on the same frames the tracker saw (TARGET_FPS), and writes
data/debug/<video_id>_tracks_<t0>-<t1>s.mp4. Each track keeps one colour, so an
ID switch shows up as a box that suddenly changes colour and number.
"""

import argparse
import sqlite3
from collections import defaultdict

import cv2 as cv
import numpy as np

from vagent.ingest.detect_track import DB_PATH, TARGET_FPS
from vagent.ingest.video import iter_frames
from vagent.ingest.virat import REPO_ROOT

DEBUG_DIR = REPO_ROOT / "data" / "debug"


def load_boxes(conn: sqlite3.Connection, video_id: str, t0: float, t1: float) -> dict:
    """Boxes in [t0, t1], grouped by time: {t_s: [(local_id, cls, x1, y1, x2, y2), ...]}."""
    rows = conn.execute(
        """
        SELECT d.t_s, d.track_id, t.cls, d.x1, d.y1, d.x2, d.y2
        FROM detections d JOIN tracks t ON d.track_id = t.track_id
        WHERE t.video_id = ? AND d.t_s BETWEEN ? AND ?
        """,
        (video_id, t0, t1),
    ).fetchall()

    by_time = defaultdict(list)
    for t_s, track_id, cls, x1, y1, x2, y2 in rows:
        local_id = int(track_id.rsplit(":", 1)[1])  # "VIRAT_...:12" -> 12
        # Round the key: iter_frames and the tracker compute the same times,
        # rounding just guards against float noise in the comparison.
        by_time[round(t_s, 3)].append((local_id, cls, x1, y1, x2, y2))
    return by_time


def track_colour(local_id: int) -> tuple[int, int, int]:
    """A fixed, bright BGR colour per track id.

    Steps the hue by the golden ratio, so consecutive ids land far apart on
    the colour wheel and neighbouring tracks are easy to tell apart.
    """
    hue = int((local_id * 0.618034) % 1 * 180)  # OpenCV hue range is 0..179
    hsv = np.uint8([[[hue, 255, 255]]])
    b, g, r = cv.cvtColor(hsv, cv.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video_id")
    parser.add_argument("t0", type=float, help="start, seconds")
    parser.add_argument("t1", type=float, help="end, seconds")
    args = parser.parse_args()

    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT path, width, height FROM videos WHERE video_id = ?", (args.video_id,)
    ).fetchone()
    if row is None:
        raise SystemExit(f"{args.video_id} is not in the index. Run detect_track first.")
    path, width, height = row
    boxes = load_boxes(conn, args.video_id, args.t0, args.t1)
    conn.close()

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEBUG_DIR / f"{args.video_id}_tracks_{args.t0:g}-{args.t1:g}s.mp4"
    # Written at TARGET_FPS, so it plays at real speed with one frame per tracker step.
    writer = cv.VideoWriter(str(out_path), cv.VideoWriter_fourcc(*"mp4v"), TARGET_FPS, (width, height))

    n_frames = 0
    seen_ids = set()
    for t, frame_rgb in iter_frames(path, fps=TARGET_FPS):
        if t < args.t0:
            continue
        if t > args.t1:
            break
        frame = cv.cvtColor(frame_rgb, cv.COLOR_RGB2BGR)  # VideoWriter expects BGR

        for local_id, cls, x1, y1, x2, y2 in boxes.get(round(t, 3), []):
            colour = track_colour(local_id)
            cv.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)
            cv.putText(frame, f"{cls} {local_id}", (int(x1), max(15, int(y1) - 6)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
            seen_ids.add(local_id)

        cv.putText(frame, f"t = {t:6.1f} s", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        writer.write(frame)
        n_frames += 1

    writer.release()
    print(f"Wrote {n_frames} frames ({n_frames / TARGET_FPS:.0f} s) with {len(seen_ids)} tracks to {out_path}")


if __name__ == "__main__":
    main()
