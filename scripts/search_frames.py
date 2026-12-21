"""Search the frame index by text and save the hits as images to check by eye.

Usage:
    uv run python scripts/search_frames.py "a white van" ["another query" ...] [--top-k 3] [--video VIDEO_ID]

For each query: prints the top hits (video, time, score) and saves each hit's
full-resolution frame, plus one side-by-side sheet, to data/debug/search/.
That folder is gitignored: VIRAT frames must not be committed (D6).
Scores are SigLIP similarities, not probabilities: only the order means something.
"""

import argparse
import re

import cv2 as cv
import numpy as np

from vagent.ingest.embed import embed_text, load_model
from vagent.ingest.video import extract_clip
from vagent.ingest.virat import REPO_ROOT, video_path
from vagent.store.vectors import get_collection, search_frames

OUT_DIR = REPO_ROOT / "data" / "debug" / "search"
SHEET_W, SHEET_H = 640, 360  # size of each frame on the side-by-side sheet


def slug(text: str) -> str:
    """'a white van' -> 'a_white_van' (safe as a file name)."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def frame_at(video_id: str, t_s: float) -> np.ndarray:
    """Full-resolution BGR frame at t_s."""
    rgb = extract_clip(video_path(video_id), t_s, t_s, 1, max_side=10_000)[0]
    return cv.cvtColor(rgb, cv.COLOR_RGB2BGR)


def label(img: np.ndarray, text: str) -> np.ndarray:
    """Copy of img with text in the top-left corner, readable on any background."""
    out = img.copy()
    for colour, thickness in (((0, 0, 0), 4), ((0, 255, 255), 2)):  # outline, then fill
        cv.putText(out, text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, colour, thickness)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queries", nargs="+", help="text queries, each in quotes")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--video", help="only search this video_id")
    args = parser.parse_args()

    model, processor = load_model()
    collection = get_collection()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for query in args.queries:
        hits = search_frames(
            collection, embed_text(model, processor, query), video_id=args.video, top_k=args.top_k
        )
        print(f"\n{query!r}")
        tiles = []
        for rank, hit in enumerate(hits, start=1):
            video_id, t_s, score = hit["video_id"], hit["t_s"], hit["score"]
            print(f"  {rank}. {video_id}  t={t_s:6.1f} s  score={score:.4f}")
            text = f"#{rank} {video_id[8:17]} t={t_s:.0f}s score={score:.4f}"
            frame = label(frame_at(video_id, t_s), text)
            cv.imwrite(str(OUT_DIR / f"{slug(query)}_{rank}_{video_id}_{t_s:.0f}s.jpg"), frame)
            tiles.append(cv.resize(frame, (SHEET_W, SHEET_H)))
        if tiles:
            sheet = OUT_DIR / f"{slug(query)}_sheet.jpg"
            cv.imwrite(str(sheet), np.hstack(tiles))
            print(f"  sheet: {sheet.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
