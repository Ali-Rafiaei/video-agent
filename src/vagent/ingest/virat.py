"""Load VIRAT Release 2.0 ground-truth events.

Ground truth is for checking answers only (debug scripts, tests, evals).
Nothing from this module may be written into the index or shown to the agent.
Format notes are in docs/decisions.md (D5, D7).
"""

from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from vagent.ingest.video import video_meta

# src/vagent/ingest/virat.py -> repo root is three levels above this file's folder.
REPO_ROOT = Path(__file__).resolve().parents[3]
RELEASE_DIR = REPO_ROOT / "data" / "raw" / "release2"
ANNOTATIONS_DIR = RELEASE_DIR / "annotations"
VIDEOS_DIR = RELEASE_DIR / "videos_original"

# From docs/README_format_release2.txt.
EVENT_TYPES = {
    1: "loading an object into a vehicle",
    2: "unloading an object from a vehicle",
    3: "opening a trunk",
    4: "closing a trunk",
    5: "getting into a vehicle",
    6: "getting out of a vehicle",
    7: "gesturing",
    8: "digging",
    9: "carrying an object",
    10: "running",
    11: "entering a facility",
    12: "exiting a facility",
}

EVENT_COLUMNS = ["event_id", "event_type", "duration", "start_frame", "end_frame",
                 "current_frame", "x", "y", "w", "h"]


class GtEvent(BaseModel):
    """One ground-truth event, with times in seconds from the start of the clip."""

    event_id: int
    event_type: int
    start_s: float
    end_s: float  # exclusive: the end of the last annotated frame


def video_path(video_id: str, videos_dir: Path = VIDEOS_DIR) -> Path:
    """Path of the mp4 for a clip, e.g. 'VIRAT_S_000200_00_000100_000171'."""
    return videos_dir / f"{video_id}.mp4"


def load_events(
    video_id: str,
    annotations_dir: Path = ANNOTATIONS_DIR,
    videos_dir: Path = VIDEOS_DIR,
) -> list[GtEvent]:
    """Return one GtEvent per annotated event in a clip, sorted by start time.

    The events file has one line per event per frame; start/end frames are
    repeated on every line, so we keep the first line of each event_id.
    Frames are 0-based and end_frame is inclusive (D7), so an event covers
    [start_frame / fps, (end_frame + 1) / fps).
    """
    path = annotations_dir / f"{video_id}.viratdata.events.txt"

    # The release zip stores empty files as empty directories (D5): no events.
    if not path.is_file() or path.stat().st_size == 0:
        return []

    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(EVENT_COLUMNS):
        raise ValueError(f"{path.name}: expected {len(EVENT_COLUMNS)} columns, got {df.shape[1]}")
    df.columns = EVENT_COLUMNS
    df = df.drop_duplicates("event_id")

    # fps comes from the video file, never assumed (Day 12 rule).
    fps = video_meta(video_path(video_id, videos_dir)).fps

    events = [
        GtEvent(
            event_id=row.event_id,
            event_type=row.event_type,
            start_s=row.start_frame / fps,
            end_s=(row.end_frame + 1) / fps,
        )
        for row in df.itertuples()
    ]
    return sorted(events, key=lambda e: e.start_s)
