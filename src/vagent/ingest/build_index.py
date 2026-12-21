"""Build the whole index with one command: tracks, events and frame embeddings.

Usage:
    uv run python -m vagent.ingest.build_index                 # all 31 scene 0002 clips
    uv run python -m vagent.ingest.build_index --limit 3       # first 3 clips only
    uv run python -m vagent.ingest.build_index <video_id> ...  # specific clips

Runs stage by stage over all videos (D19):
    stage 1  detection + tracking -> SQLite   (YOLO11 + ByteTrack)
    stage 2  zone and stationary events -> SQLite
    stage 3  SigLIP 2 frame embeddings -> Chroma
A stage only runs for videos whose videos.indexed_stage is below it, and a
model is only loaded if some video needs its stage, so a second run of an
up-to-date index does nothing and loads nothing.
"""

import argparse
import time
from pathlib import Path

import torch

from vagent.ingest.virat import REPO_ROOT, VIDEOS_DIR, video_path
from vagent.store.sqlite import get_stage, init_db, set_stage
from vagent.store.vectors import CHROMA_DIR, add_frames, get_collection

DB_PATH = REPO_ROOT / "data" / "index" / "index.db"
SCENE = "0002"  # D1: one camera


def all_video_ids() -> list[str]:
    """Every scene 0002 clip on disk, sorted (31 clips, D1)."""
    return sorted(p.stem for p in VIDEOS_DIR.glob(f"VIRAT_S_{SCENE}*.mp4"))


def pending(conn, video_ids: list[str], stage: int) -> list[str]:
    """The videos that haven't reached this stage yet."""
    return [v for v in video_ids if (get_stage(conn, v) or 0) < stage]


def free_gpu() -> None:
    """Release cached GPU memory once a stage's model is no longer needed."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def report(name: str, n: int, start: float, gpu: bool = True) -> None:
    """One line per stage, for docs/benchmarks.md."""
    line = f"== stage {name}: {n} videos in {time.perf_counter() - start:.0f} s"
    if gpu and torch.cuda.is_available():
        line += f", peak VRAM (PyTorch) {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
    print(line)


def run_tracking(conn, video_ids: list[str]) -> None:
    todo = pending(conn, video_ids, 1)
    if not todo:
        return
    # Imported here, not at the top: slow imports, only needed if work is left.
    from ultralytics import YOLO

    from vagent.ingest.detect_track import MODEL_PATH, index_video

    print(f"\n== stage 1 (tracking): {len(todo)} videos")
    start = time.perf_counter()
    model = YOLO(MODEL_PATH)
    for video_id in todo:
        index_video(conn, model, video_id, video_path(video_id))
    del model
    report("1 (tracking)", len(todo), start)
    free_gpu()


def run_events(conn, video_ids: list[str]) -> None:
    todo = pending(conn, video_ids, 2)
    if not todo:
        return
    from vagent.ingest.events import index_events

    print(f"\n== stage 2 (events): {len(todo)} videos")
    start = time.perf_counter()
    for video_id in todo:
        index_events(conn, video_id)
    report("2 (events)", len(todo), start, gpu=False)  # CPU only


def run_embeddings(conn, video_ids: list[str]) -> None:
    todo = pending(conn, video_ids, 3)
    if not todo:
        return
    from vagent.ingest.embed import embed_video, load_model

    print(f"\n== stage 3 (embeddings): {len(todo)} videos")
    start = time.perf_counter()
    model, processor = load_model()
    collection = get_collection()
    for video_id in todo:
        times, vectors = embed_video(model, processor, video_path(video_id))
        # Chroma and SQLite can't share a transaction. If we crash between
        # these two lines, the stage stays 2 and the rerun's upsert simply
        # overwrites the same frames, so nothing is duplicated.
        add_frames(collection, video_id, times, vectors)
        with conn:
            set_stage(conn, video_id, 3)
        print(f"{video_id}: {len(times)} frames embedded")
    del model
    report("3 (embeddings)", len(todo), start)
    free_gpu()


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video_ids", nargs="*", help="clip ids; none means all scene 0002 clips")
    parser.add_argument("--limit", type=int, help="only the first N clips")
    args = parser.parse_args()

    video_ids = args.video_ids or all_video_ids()
    if args.limit:
        video_ids = video_ids[: args.limit]
    missing = [v for v in video_ids if not video_path(v).exists()]
    if missing:
        raise SystemExit(f"Videos not found: {missing}")

    conn = init_db(DB_PATH)
    start = time.perf_counter()
    try:
        # Stage by stage, not video by video (D19).
        run_tracking(conn, video_ids)
        run_events(conn, video_ids)
        run_embeddings(conn, video_ids)
        done = sum((get_stage(conn, v) or 0) >= 3 for v in video_ids)
    finally:
        conn.close()

    print(
        f"\n{done} of {len(video_ids)} videos at stage 3, "
        f"total {time.perf_counter() - start:.0f} s. "
        f"Index on disk: index.db {DB_PATH.stat().st_size / 2**20:.1f} MB, "
        f"chroma {dir_size_mb(CHROMA_DIR) if CHROMA_DIR.exists() else 0:.1f} MB"
    )


if __name__ == "__main__":
    main()
