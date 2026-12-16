"""Offline detection and tracking: YOLO11 + ByteTrack over a video, into SQLite.

Usage:
    uv run python -m vagent.ingest.detect_track <video_id> [<video_id> ...]
    uv run python -m vagent.ingest.detect_track VIRAT_S_000200_00_000100_000171

For each video: sample frames at TARGET_FPS, detect and track the classes in
CLASSES, drop tracks shorter than MIN_TRACK_S, then write the video, track
and detection rows in one transaction and mark the video as stage 1.
Videos already at stage 1 or later are skipped, so reruns are cheap.

Only our own detector's output goes into the index, never VIRAT ground truth.
"""

import argparse
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from ultralytics import YOLO

from vagent.ingest.video import video_meta
from vagent.ingest.virat import REPO_ROOT, video_path
from vagent.store.sqlite import (
    DetectionRow,
    TrackRow,
    get_stage,
    init_db,
    insert_detections,
    insert_tracks,
    insert_video,
    set_stage,
)

MODEL_PATH = (
    REPO_ROOT / "data" / "models" / "yolo11m.pt"
)  # downloaded here on first use
DB_PATH = REPO_ROOT / "data" / "index" / "index.db"
TARGET_FPS = 5  # frames per second we actually run the detector on
IMGSZ = 1280  # inference size; VIRAT people are small, 640 would halve them again
MIN_TRACK_S = 1.0  # shorter tracks are mostly flicker and false positives
# COCO class ids we keep -> the name stored in tracks.cls.
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def track_video(
    model: YOLO, video_id: str, path: Path, fps: float, frame_count: int
) -> tuple[list[DetectionRow], dict[str, str]]:
    """Run YOLO + ByteTrack on one video.

    Returns every tracked box as a DetectionRow, plus each track's class
    chosen by majority vote (the detector can flip between e.g. car and
    truck on the same object from frame to frame).
    """
    stride = max(1, round(fps / TARGET_FPS))  # same rule as iter_frames
    results = model.track(
        source=str(path),
        stream=True,  # yield one frame's result at a time, don't keep them all
        tracker="bytetrack.yaml",
        classes=list(CLASSES),
        vid_stride=stride,  # ultralytics reads frames 0, stride, 2*stride, ...
        imgsz=IMGSZ,
        # NMS across classes: a van scored as both car and truck keeps one box,
        # not two (which ByteTrack would track as two vehicles). Only boxes with
        # IoU > 0.7 are merged, so a person next to a car is never removed (D16).
        agnostic_nms=True,
        verbose=False,
        # persist=False (the default): a fresh tracker per call, so IDs restart per video.
    )

    detections: list[DetectionRow] = []
    votes: dict[str, Counter] = defaultdict(Counter)
    for i, result in enumerate(
        tqdm(results, total=math.ceil(frame_count / stride), unit="frame")
    ):
        boxes = result.boxes
        if boxes.id is None:  # no confirmed tracks on this frame
            continue
        t_s = i * stride / fps
        # .tolist() turns GPU tensors into plain Python numbers, which
        # Pydantic and sqlite3 both accept.
        for (x1, y1, x2, y2), conf, cls_id, local_id in zip(
            boxes.xyxy.tolist(),
            boxes.conf.tolist(),
            boxes.cls.tolist(),
            boxes.id.tolist(),
        ):
            # Tracker IDs restart at 1 for every video; prefixing makes them unique in the DB.
            track_id = f"{video_id}:{int(local_id)}"
            detections.append(
                DetectionRow(
                    track_id=track_id, t_s=t_s, x1=x1, y1=y1, x2=x2, y2=y2, conf=conf
                )
            )
            votes[track_id][CLASSES[int(cls_id)]] += 1

    track_cls = {
        track_id: counts.most_common(1)[0][0] for track_id, counts in votes.items()
    }
    return detections, track_cls


def summarize_tracks(
    video_id: str, detections: list[DetectionRow], track_cls: dict[str, str]
) -> list[TrackRow]:
    """One TrackRow per track: class, first and last time seen, number of boxes."""
    times: dict[str, list[float]] = defaultdict(list)
    for d in detections:
        times[d.track_id].append(d.t_s)
    return [
        TrackRow(
            track_id=track_id,
            video_id=video_id,
            cls=track_cls[track_id],
            first_s=min(ts),
            last_s=max(ts),
            n_obs=len(ts),
        )
        for track_id, ts in times.items()
    ]


def drop_short_tracks(
    tracks: list[TrackRow], detections: list[DetectionRow]
) -> tuple[list[TrackRow], list[DetectionRow]]:
    """Remove tracks that span less than MIN_TRACK_S, and their detections."""
    kept = [t for t in tracks if t.last_s - t.first_s >= MIN_TRACK_S]
    kept_ids = {t.track_id for t in kept}
    return kept, [d for d in detections if d.track_id in kept_ids]


def index_video(conn, model: YOLO, video_id: str, path: Path) -> None:
    """Detect, track and store one video, unless it is already at stage 1 or later."""
    stage = get_stage(conn, video_id)
    if stage is not None and stage >= 1:
        print(f"{video_id}: already at stage {stage}, skipping")
        return

    meta = video_meta(path)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    detections, track_cls = track_video(
        model, video_id, path, meta.fps, meta.frame_count
    )
    elapsed = time.perf_counter() - start

    all_tracks = summarize_tracks(video_id, detections, track_cls)
    tracks, detections = drop_short_tracks(all_tracks, detections)

    # One transaction: `with conn` commits if the block finishes, rolls back on
    # any exception. Parents before children, because of the foreign keys.
    with conn:
        insert_video(conn, video_id, str(path), meta)
        insert_tracks(conn, tracks)
        insert_detections(conn, detections)
        set_stage(conn, video_id, 1)

    # Numbers for docs/benchmarks.md.
    per_class = Counter(t.cls for t in tracks)
    print(
        f"\n{video_id}: {meta.duration_s:.0f} s of video in {elapsed:.0f} s "
        f"({meta.duration_s / elapsed:.1f} video s per wall s)"
    )
    if torch.cuda.is_available():
        print(
            f"  peak VRAM (PyTorch allocated): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        )
    print(
        f"  tracks kept: {len(tracks)} of {len(all_tracks)} "
        f"(dropped {len(all_tracks) - len(tracks)} under {MIN_TRACK_S} s), "
        f"detections: {len(detections)}"
    )
    print(
        "  tracks per class: "
        + ", ".join(f"{c} {n}" for c, n in per_class.most_common())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "video_ids", nargs="+", help="clip ids, e.g. VIRAT_S_000200_00_000100_000171"
    )
    args = parser.parse_args()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(MODEL_PATH)
    conn = init_db(DB_PATH)
    try:
        for video_id in args.video_ids:
            path = video_path(video_id)
            if not path.exists():
                raise SystemExit(f"Video not found: {path}")
            index_video(conn, model, video_id, path)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
