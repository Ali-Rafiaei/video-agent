"""Derived events: turn our own tracks into zone enter/exit and stationary events,
plus zone visits (which zones each track was in, and when).

Usage (stage 2 of indexing; needs stage 1 from detect_track first):
    uv run python -m vagent.ingest.events [<video_id> ...] [--redo]
    uv run python -m vagent.ingest.events            # every video at stage 1+

Input is the detections table (our detector + tracker), never VIRAT ground
truth. Zones are named polygons in configs/zones/<camera>.yaml, drawn with
scripts/draw_zones.py, in full-resolution pixels (same space as the boxes).

The event functions are pure (no database), so they can be unit-tested with
made-up boxes; only index_events at the bottom reads and writes SQLite.
A track's boxes are passed as [(t_s, x1, y1, x2, y2), ...], sorted by t_s.
"""

import argparse
import math
from collections import Counter

import cv2 as cv
import numpy as np
import yaml

from vagent.ingest.virat import REPO_ROOT
from vagent.store.sqlite import (
    EventRow,
    TrackZoneRow,
    delete_events,
    delete_track_zones,
    get_frame_width,
    get_stage,
    get_track_boxes,
    init_db,
    insert_events,
    insert_track_zones,
    set_stage,
)

ZONES_DIR = REPO_ROOT / "configs" / "zones"
DB_PATH = REPO_ROOT / "data" / "index" / "index.db"
MIN_STABLE_S = 1.0     # a zone change must hold this long, or it is edge jitter
MIN_STILL_S = 10.0     # stationary: no real movement for at least this long
MAX_MOVE_FRAC = 0.02   # "no real movement": box centre within 2% of frame width
EPS = 1e-6             # t_s values are floats: 1.4 - 0.4 == 0.9999999999999999

Box = tuple[float, float, float, float, float]  # (t_s, x1, y1, x2, y2)


def camera_name(video_id: str) -> str:
    """VIRAT_S_000200_00_... -> virat_0002.

    After "VIRAT_S_" come the scene (XXYY = 0002) and the recording (ZZ = 00).
    All recordings of one scene share a camera view, so zones are per scene.
    """
    return f"virat_{video_id[8:12]}"


def load_zones(video_id: str) -> dict[str, np.ndarray]:
    """Zone polygons for this video's camera: {name: (N, 2) float32 array}."""
    path = ZONES_DIR / f"{camera_name(video_id)}.yaml"
    with open(path) as f:
        zones = yaml.safe_load(f)["zones"]
    return {name: np.array(pts, dtype=np.float32) for name, pts in zones.items()}


def ground_point(box: Box) -> tuple[float, float]:
    """Bottom-centre of a box: where the object touches the ground.

    Zones are drawn on the ground, so this is the point to test. The box centre
    sits half the object's height above the ground and would misplace tall
    vehicles near a zone edge.
    """
    _, x1, _, x2, y2 = box
    return ((x1 + x2) / 2, y2)


def box_centre(box: Box) -> tuple[float, float]:
    """Centre of a box. Used for stationary: a standing person's feet move,
    their box centre much less."""
    _, x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def in_zone(point: tuple[float, float], poly: np.ndarray) -> bool:
    """True if the point is inside the polygon or exactly on its edge."""
    return cv.pointPolygonTest(poly, point, False) >= 0


def smallest_zone(point: tuple[float, float], zones: dict[str, np.ndarray]) -> str | None:
    """The smallest zone containing the point, or None.

    Zones overlap (every parking row is inside parking_lot); the smallest one
    is the most specific answer ("parking_row_d", not "parking_lot").
    """
    containing = [name for name, poly in zones.items() if in_zone(point, poly)]
    if not containing:
        return None
    return min(containing, key=lambda name: cv.contourArea(zones[name]))


# ---------------------------------------------------------------- zone enter/exit


def stable_changes(
    times: list[float], inside: list[bool], min_stable_s: float = MIN_STABLE_S
) -> list[tuple[float, bool]]:
    """Hysteresis over one zone: [(time the change started, new value), ...].

    The state starts as the first sample, so a track first seen inside a zone
    gives no enter (we never saw it enter). A different value only counts once
    it has held for min_stable_s; if it flips back sooner, it was jitter.
    Time-based, not a sample count, because tracks have gaps where the
    detector missed the object.
    """
    state = inside[0]
    change_start = None  # time the current candidate change began
    changes = []
    for t, now in zip(times, inside):
        if now == state:
            change_start = None  # went back before it held: jitter
            continue
        if change_start is None:
            change_start = t
        if t - change_start >= min_stable_s - EPS:
            state = now
            changes.append((change_start, now))
            change_start = None
    return changes


def zone_events(
    video_id: str,
    track_id: str,
    boxes: list[Box],
    zones: dict[str, np.ndarray],
    min_stable_s: float = MIN_STABLE_S,
) -> list[EventRow]:
    """Enter/exit events for one track.

    Each zone gets its own state machine, so overlapping zones (a parking row
    inside the lot) each produce their own events.
    """
    if not boxes:
        return []
    times = [b[0] for b in boxes]
    points = [ground_point(b) for b in boxes]
    events = []
    for name, poly in zones.items():
        inside = [in_zone(p, poly) for p in points]
        for t, entered in stable_changes(times, inside, min_stable_s):
            events.append(
                EventRow(
                    video_id=video_id,
                    track_id=track_id,
                    kind="zone_enter" if entered else "zone_exit",
                    zone=name,
                    start_s=t,
                    end_s=t,
                    duration_s=0.0,
                )
            )
    events.sort(key=lambda e: e.start_s)
    return events


def zone_visits(
    times: list[float], inside: list[bool], min_stable_s: float = MIN_STABLE_S
) -> list[tuple[float, float]]:
    """Time spans the track was in one zone: [(start, end), ...].

    Follows the same hysteresis as the enter/exit events: a visit starts at the
    first sample (if the track starts inside) or at an enter, and ends at the
    matching exit or at the track's last sample. Edge jitter makes no visit.
    """
    start = times[0] if inside[0] else None
    visits = []
    for t, entered in stable_changes(times, inside, min_stable_s):
        if entered:
            start = t
        else:
            visits.append((start, t))
            start = None
    if start is not None:
        visits.append((start, times[-1]))
    return visits


def track_zone_visits(
    video_id: str,
    track_id: str,
    boxes: list[Box],
    zones: dict[str, np.ndarray],
) -> list[TrackZoneRow]:
    """Zone visits for one track, for every zone (overlapping zones each count)."""
    if not boxes:
        return []
    times = [b[0] for b in boxes]
    points = [ground_point(b) for b in boxes]
    rows = []
    for name, poly in zones.items():
        inside = [in_zone(p, poly) for p in points]
        for start, end in zone_visits(times, inside):
            rows.append(
                TrackZoneRow(
                    video_id=video_id, track_id=track_id, zone=name, start_s=start, end_s=end
                )
            )
    return rows


# ---------------------------------------------------------------- stationary


def still_intervals(
    times: list[float],
    centres: list[tuple[float, float]],
    max_move: float,
    min_still_s: float = MIN_STILL_S,
) -> list[tuple[int, int]]:
    """Runs of samples where the object stood still: [(first index, last index), ...].

    For each sample i, take the window from i to the first sample at least
    min_still_s later. If every centre in that window is within max_move of
    centre i, the whole window is still. Overlapping still windows join into
    one run, so a car parked for 60 s gives one interval, not fifty.
    """
    n = len(times)
    still = [False] * n
    j = 0
    for i in range(n):
        while j < n and times[j] - times[i] < min_still_s - EPS:
            j += 1
        if j == n:
            break  # less than min_still_s of track left after i
        cx, cy = centres[i]
        if all(math.hypot(x - cx, y - cy) < max_move for x, y in centres[i : j + 1]):
            for k in range(i, j + 1):
                still[k] = True

    runs = []
    start = None
    for k, s in enumerate(still):
        if s and start is None:
            start = k
        elif not s and start is not None:
            runs.append((start, k - 1))
            start = None
    if start is not None:
        runs.append((start, n - 1))
    return runs


def stationary_events(
    video_id: str,
    track_id: str,
    boxes: list[Box],
    zones: dict[str, np.ndarray],
    frame_width: int,
    min_still_s: float = MIN_STILL_S,
) -> list[EventRow]:
    """Stationary events for one track, each with the smallest zone it stood in.

    The zone is taken at the middle sample of the interval, using the ground
    point (zones are on the ground), so "parked in row d for over a minute"
    is one SQL query with no geometry at question time.
    """
    if not boxes:
        return []
    times = [b[0] for b in boxes]
    centres = [box_centre(b) for b in boxes]
    max_move = MAX_MOVE_FRAC * frame_width
    events = []
    for first, last in still_intervals(times, centres, max_move, min_still_s):
        mid = (first + last) // 2
        events.append(
            EventRow(
                video_id=video_id,
                track_id=track_id,
                kind="stationary",
                zone=smallest_zone(ground_point(boxes[mid]), zones),
                start_s=times[first],
                end_s=times[last],
                duration_s=times[last] - times[first],
            )
        )
    return events


# ---------------------------------------------------------------- stage 2: into SQLite


def index_events(conn, video_id: str, redo: bool = False) -> None:
    """Compute and store all events and zone visits for one video, then mark it stage 2.

    Skipped if the video has no tracks yet (stage < 1), or already has events
    (stage >= 2) unless redo, e.g. after editing the zones. Old events are
    deleted in the same transaction, so a rerun never duplicates them.
    """
    stage = get_stage(conn, video_id)
    if stage is None or stage < 1:
        print(f"{video_id}: no tracks yet (run detect_track first), skipping")
        return
    if stage >= 2 and not redo:
        print(f"{video_id}: already at stage {stage}, skipping (use --redo to recompute)")
        return

    zones = load_zones(video_id)
    width = get_frame_width(conn, video_id)
    events: list[EventRow] = []
    visits: list[TrackZoneRow] = []
    for track_id, boxes in get_track_boxes(conn, video_id).items():
        events += zone_events(video_id, track_id, boxes, zones)
        events += stationary_events(video_id, track_id, boxes, zones, width)
        visits += track_zone_visits(video_id, track_id, boxes, zones)

    with conn:
        delete_events(conn, video_id)
        insert_events(conn, events)
        delete_track_zones(conn, video_id)
        insert_track_zones(conn, visits)
        set_stage(conn, video_id, max(stage, 2))  # never lower a later stage (3)

    per_kind = Counter(e.kind for e in events)
    print(f"{video_id}: {len(events)} events ("
          + ", ".join(f"{k} {n}" for k, n in sorted(per_kind.items()))
          + f"), {len(visits)} zone visits")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "video_ids", nargs="*", help="clip ids; none means every video in the index"
    )
    parser.add_argument(
        "--redo", action="store_true", help="recompute videos that already have events"
    )
    args = parser.parse_args()

    conn = init_db(DB_PATH)  # also creates the events table in an older index.db
    try:
        video_ids = args.video_ids or [
            v for (v,) in conn.execute("SELECT video_id FROM videos ORDER BY video_id")
        ]
        for video_id in video_ids:
            index_events(conn, video_id, redo=args.redo)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
