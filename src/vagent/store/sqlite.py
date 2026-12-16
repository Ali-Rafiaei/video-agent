"""SQLite store for the structured index: videos, object tracks and their boxes.

One file (data/index/index.db). Written by the offline indexer, read by the
agent's tools. Contains only what our own detector and tracker produce,
never VIRAT ground truth.
"""

import sqlite3
from pathlib import Path

from pydantic import BaseModel

from vagent.ingest.video import VideoMeta


class TrackRow(BaseModel):
    """One row of the tracks table (same column order as the SQL schema)."""

    track_id: str
    video_id: str
    cls: str
    first_s: float
    last_s: float
    n_obs: int


class DetectionRow(BaseModel):
    """One row of the detections table (same column order as the SQL schema)."""

    track_id: str
    t_s: float
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float


SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    fps REAL NOT NULL,
    duration_s REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    indexed_stage INTEGER NOT NULL DEFAULT 0  -- 0: meta, 1: tracks, 2: events, 3: embeddings
);

CREATE TABLE IF NOT EXISTS tracks (
    track_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id),
    cls TEXT NOT NULL,
    first_s REAL NOT NULL,
    last_s REAL NOT NULL,
    n_obs INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    track_id TEXT NOT NULL REFERENCES tracks(track_id),
    t_s REAL NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    conf REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tracks_video_id_cls ON tracks(video_id, cls);
CREATE INDEX IF NOT EXISTS idx_detections_track_id_t_s ON detections(track_id, t_s);
"""


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Open (or create) the database and make sure all tables and indexes exist.

    Safe to call repeatedly: every statement uses IF NOT EXISTS.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


# The write helpers below don't commit. The caller wraps one video's writes in
# a single transaction (`with conn:`), so a crash halfway leaves nothing behind
# instead of a video with tracks but only some of its detections.


def insert_video(
    conn: sqlite3.Connection, video_id: str, path: str, meta: VideoMeta
) -> None:
    """Insert (or replace) a video's row, at stage 0."""
    conn.execute(
        "INSERT OR REPLACE INTO videos (video_id, path, fps, duration_s, width, height, indexed_stage) VALUES (?, ?, ?, ?, ?, ?, 0)",
        (video_id, path, meta.fps, meta.duration_s, meta.width, meta.height),
    )


def insert_tracks(conn: sqlite3.Connection, tracks: list[TrackRow]) -> None:
    """Insert all track rows for a video. A repeated track_id is an error, not an update."""
    conn.executemany(
        "INSERT INTO tracks (track_id, video_id, cls, first_s, last_s, n_obs) VALUES (?, ?, ?, ?, ?, ?)",
        [(t.track_id, t.video_id, t.cls, t.first_s, t.last_s, t.n_obs) for t in tracks],
    )


def insert_detections(
    conn: sqlite3.Connection, detections: list[DetectionRow], batch_size: int = 500
) -> None:
    """Insert detections in batches (one executemany per batch)."""
    for i in range(0, len(detections), batch_size):
        batch = detections[i : i + batch_size]
        conn.executemany(
            "INSERT INTO detections (track_id, t_s, x1, y1, x2, y2, conf) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(d.track_id, d.t_s, d.x1, d.y1, d.x2, d.y2, d.conf) for d in batch],
        )


def set_stage(conn: sqlite3.Connection, video_id: str, stage: int) -> None:
    """Record how far indexing got for a video (0: meta, 1: tracks, 2: events, 3: embeddings)."""
    conn.execute(
        "UPDATE videos SET indexed_stage = ? WHERE video_id = ?", (stage, video_id)
    )


def get_stage(conn: sqlite3.Connection, video_id: str) -> int | None:
    """Current indexing stage for a video, or None if the video is not in the database."""
    cur = conn.execute(
        "SELECT indexed_stage FROM videos WHERE video_id = ?", (video_id,)
    )
    row = cur.fetchone()
    return row[0] if row else None
