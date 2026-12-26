"""Ask the local VLM about a clip, by hand. A debugging tool; the agent uses vlm/local.py.

Usage (needs the vLLM server running, see vlm/local.py):
    uv run python scripts/ask_vlm.py <video_id> <t_start> <t_end> "question" [--frames 8] [--verdict]

Free-form by default: the model answers in plain text, so you can ask it to
describe what it sees. With --verdict, it goes through ask_frames and must
answer yes/no/unclear as JSON, exactly like inspect_clip.
The frames sent are saved as one sheet in data/debug/vlm/ (gitignored, D20).
"""

import argparse
import re
import time

import cv2 as cv
import numpy as np
from openai import OpenAI

from vagent.ingest.video import extract_clip
from vagent.ingest.virat import REPO_ROOT, video_path
from vagent.vlm.local import VLM_MODEL, VLM_URL, ask_frames, encode_jpeg

OUT_DIR = REPO_ROOT / "data" / "debug" / "vlm"


def ask_free(frames: list[np.ndarray], times: list[float], question: str) -> str:
    """Plain-text answer: same frames and labels as ask_frames, no JSON constraint."""
    content = [
        {
            "type": "text",
            "text": "These are frames from one short clip of a fixed surveillance camera, "
            "in time order, each labelled with its time.",
        }
    ]
    for i, (frame, t) in enumerate(zip(frames, times)):
        content.append({"type": "text", "text": f"Frame {i + 1}, t = {t:.1f} s:"})
        content.append({"type": "image_url", "image_url": {"url": encode_jpeg(frame)}})
    content.append({"type": "text", "text": question})
    client = OpenAI(base_url=VLM_URL, api_key="EMPTY")
    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_tokens=500,
    )
    return response.choices[0].message.content


def save_sheet(frames: list[np.ndarray], name: str) -> None:
    """All frames in rows of 4, so you can compare the answer with what the model saw."""
    rows = []
    for i in range(0, len(frames), 4):
        row = frames[i : i + 4]
        row += [np.zeros_like(frames[0])] * (4 - len(row))  # pad the last row
        rows.append(np.hstack(row))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.jpg"
    cv.imwrite(str(path), cv.cvtColor(np.vstack(rows), cv.COLOR_RGB2BGR))
    print(f"frames sent: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video_id")
    parser.add_argument("t_start", type=float)
    parser.add_argument("t_end", type=float)
    parser.add_argument("question")
    parser.add_argument(
        "--frames", type=int, default=8, help="frames to send (at most 16)"
    )
    parser.add_argument(
        "--verdict", action="store_true", help="strict yes/no/unclear JSON"
    )
    args = parser.parse_args()

    frames = extract_clip(
        video_path(args.video_id), args.t_start, args.t_end, args.frames
    )
    times = np.linspace(args.t_start, args.t_end, len(frames)).round(1).tolist()
    slug = re.sub(r"[^a-z0-9]+", "_", args.question.lower()).strip("_")[:40]
    save_sheet(frames, f"{args.video_id[8:17]}_{args.t_start:g}-{args.t_end:g}s_{slug}")

    start = time.perf_counter()
    if args.verdict:
        answer = ask_frames(frames, args.question, times).model_dump_json(indent=2)
    else:
        answer = ask_free(frames, times, args.question)
    print(f"{len(frames)} frames, {time.perf_counter() - start:.1f} s, {VLM_MODEL}\n")
    print(answer)


if __name__ == "__main__":
    main()
