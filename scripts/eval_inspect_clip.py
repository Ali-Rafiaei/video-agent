"""10-clip accuracy test of inspect_clip: 5 ground-truth events and 5 paired clips without one.

Usage (needs the vLLM server running, see vlm/local.py):
    uv run python scripts/eval_inspect_clip.py [--seed 0] [--frames 8] [--max-side 448] [--pad-in-out 3]

VIRAT ground truth is read here only to choose the clips and score the
answers. Nothing from it reaches the index, the prompt or the agent: the VLM
gets the frames and a question built from the event name, nothing else.

Each positive is a real annotated event; its negative asks the same question
about a window of the same length where no annotated event overlaps. So a
model that says "yes" to every question scores 50%, not 100%.
"""

import argparse
import json
import random
import statistics
import subprocess
import time

from ask_vlm import save_sheet  # same scripts/ folder

from vagent.ingest.build_index import all_video_ids
from vagent.ingest.video import extract_clip
from vagent.ingest.virat import EVENT_TYPES, REPO_ROOT, GtEvent, load_events, video_path
from vagent.tools import tools
from vagent.tools.tools import call_tool

# (event type, how many positives): the common, visible event types of scene 0002.
POSITIVES = [
    (6, 2),
    (5, 1),
    (3, 1),
    (9, 1),
]  # getting out x2, getting in, opening trunk, carrying
PAD_S = 1.0  # context before and after the annotated event
PAD_IN_OUT_S = (
    3.0  # getting into/out of a vehicle: also show the walk to or from the car
)
IN_OUT = {5, 6}  # event types for getting into / out of a vehicle
NEG_MARGIN_S = (
    1.0  # a negative window stays at least this far from every annotated event
)
MIN_WINDOW_S = 4.0  # 2 s trunk events get some context around them
MAX_WINDOW_S = 30.0  # inspect_clip's limit
DEBUG_DIR = REPO_ROOT / "data" / "debug" / "vlm"


def question_for(event_type: int) -> str:
    return f"Is a person {EVENT_TYPES[event_type]}?"


def event_window(
    event: GtEvent, duration: float, pad_in_out: float = PAD_IN_OUT_S
) -> tuple[float, float]:
    """The annotated event plus padding each side, at least MIN_WINDOW_S, at most MAX_WINDOW_S.

    Getting into or out of a vehicle gets more padding: VIRAT annotates the
    moment at the door, where the person is often hidden by the car, so the
    walk to or from it is the visible part.
    """
    pad = pad_in_out if event.event_type in IN_OUT else PAD_S
    t0, t1 = event.start_s - pad, event.end_s + pad
    if t1 - t0 < MIN_WINDOW_S:
        middle = (t0 + t1) / 2
        t0, t1 = middle - MIN_WINDOW_S / 2, middle + MIN_WINDOW_S / 2
    t1 = min(t1, t0 + MAX_WINDOW_S)  # long "carrying" events: keep the start
    t0, t1 = max(0.0, t0), min(duration, t1)
    return round(t0, 1), round(t1, 1)


def overlaps_any(t0: float, t1: float, events: list[GtEvent]) -> bool:
    return any(
        e.start_s - NEG_MARGIN_S < t1 and e.end_s + NEG_MARGIN_S > t0 for e in events
    )


def choose_clips(
    seed: int, durations: dict[str, float], pad_in_out: float = PAD_IN_OUT_S
) -> list[dict]:
    """5 positives from the ground truth, each followed by its paired negative.

    Positives and negatives use separate random streams. Finding a negative
    retries until a window is event-free, and the number of retries depends on
    the window length; with one shared stream, changing the padding would
    change which positive events come after it.
    """
    pos_rng = random.Random(seed)
    neg_rng = random.Random(f"{seed}-negatives")
    events = {v: load_events(v) for v in durations}

    positives = []  # (event type, video_id, event): all drawn before any negative
    for event_type, count in POSITIVES:
        candidates = [
            (v, e) for v in durations for e in events[v] if e.event_type == event_type
        ]
        positives += [(event_type, v, e) for v, e in pos_rng.sample(candidates, count)]

    clips = []
    for event_type, video_id, event in positives:
        t0, t1 = event_window(event, durations[video_id], pad_in_out)
        question = question_for(event_type)
        clips.append(
            {
                "kind": "positive",
                "video_id": video_id,
                "t0": t0,
                "t1": t1,
                "question": question,
            }
        )

        # Same question, same length, a random window with no annotated event at all.
        length = t1 - t0
        for _ in range(10_000):
            neg_video = neg_rng.choice(list(durations))
            n0 = round(neg_rng.uniform(0, durations[neg_video] - length), 1)
            if not overlaps_any(n0, n0 + length, events[neg_video]):
                break
        else:
            raise RuntimeError("no event-free window found")
        clips.append(
            {
                "kind": "negative",
                "video_id": neg_video,
                "t0": n0,
                "t1": round(n0 + length, 1),
                "question": question,
            }
        )
    return clips


def gpu_memory() -> str:
    """Total GPU memory in use, and the vLLM engine's share, from nvidia-smi."""
    total = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        check=False,
        text=True,
    ).stdout.strip()
    apps = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=process_name,used_memory",
            "--format=csv,noheader",
        ],
        capture_output=True,
        check=False,
        text=True,
    ).stdout
    vllm = [line for line in apps.splitlines() if "VLLM" in line or "vllm" in line]
    return f"GPU {total}; vLLM: {', '.join(vllm) or 'not found'}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument(
        "--max-side",
        type=int,
        default=tools.CLIP_MAX_SIDE,
        help="long side of the frames sent to the VLM (1280 = full resolution)",
    )
    parser.add_argument(
        "--pad-in-out",
        type=float,
        default=PAD_IN_OUT_S,
        help="padding for getting into/out of a vehicle (1 = the first run)",
    )
    args = parser.parse_args()
    tools.CLIP_MAX_SIDE = args.max_side  # inspect_clip reads it on every call
    run = f"s{args.seed}_side{args.max_side}_pad{args.pad_in_out:g}"

    durations = {
        v["video_id"]: v["duration_s"]
        for v in call_tool("list_videos")["videos"]
        if v["video_id"] in set(all_video_ids())
    }
    clips = choose_clips(args.seed, durations, args.pad_in_out)

    results = []
    for i, clip in enumerate(clips, 1):
        start = time.perf_counter()
        result = call_tool(
            "inspect_clip",
            {
                "video_id": clip["video_id"],
                "t_start": clip["t0"],
                "t_end": clip["t1"],
                "question": clip["question"],
                "n_frames": args.frames,
            },
        )
        latency = time.perf_counter() - start
        if "error" in result:
            raise SystemExit(f"clip {i}: {result['error']}")
        expected = "yes" if clip["kind"] == "positive" else "no"
        correct = result["answer"] == expected
        results.append(
            {**clip, **result, "latency_s": round(latency, 2), "correct": correct}
        )

        frames = extract_clip(
            video_path(clip["video_id"]),
            clip["t0"],
            clip["t1"],
            args.frames,
            max_side=args.max_side,
        )
        save_sheet(
            frames,
            f"eval_{run}_{i:02d}_{clip['kind']}_{clip['video_id'][8:17]}_{clip['t0']:g}s",
        )
        print(
            f"{i:2}. {clip['kind']:8} {clip['video_id'][8:17]} {clip['t0']:6.1f}-{clip['t1']:6.1f} s "
            f"{clip['question']!r}: {result['answer']} ({result['confidence']:.2f}) "
            f"{'OK' if correct else 'WRONG'}  {latency:.1f} s\n"
            f"    {result['explanation']}"
        )

    n_correct = sum(r["correct"] for r in results)
    n_unclear = sum(r["answer"] == "unclear" for r in results)
    for kind in ("positive", "negative"):
        group = [r for r in results if r["kind"] == kind]
        print(f"{kind}s: {sum(r['correct'] for r in group)}/{len(group)} correct")
    print(
        f"accuracy {n_correct}/{len(results)}, unclear {n_unclear}, "
        f"median latency {statistics.median(r['latency_s'] for r in results):.1f} s, "
        f"{args.frames} frames per clip at {args.max_side} px, in/out padding {args.pad_in_out:g} s"
    )
    print(gpu_memory())
    path = DEBUG_DIR / f"eval_results_{run}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"details: {path}")


if __name__ == "__main__":
    main()
