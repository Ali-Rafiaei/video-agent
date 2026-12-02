"""Count VIRAT Release 2.0 ground-truth events per scene, to pick a camera.

Usage:
    uv run python scripts/count_events.py [annotations_dir]

Reads only the *.viratdata.events.txt files. This is ground truth, used here
only to choose which videos to download. Nothing from it goes into the index.
"""

import re
import sys
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path("data/raw/release2/annotations")

# Event type IDs, from docs/README_format_release2.txt.
EVENT_TYPES = {
    1: "loading",
    2: "unloading",
    3: "open_trunk",
    4: "close_trunk",
    5: "into_vehicle",
    6: "out_of_vehicle",
    7: "gesturing",
    8: "digging",
    9: "carrying",
    10: "running",
    11: "enter_facility",
    12: "exit_facility",
}
VEHICLE_TYPES = [1, 2, 3, 4, 5, 6]

# Columns of events.txt, from the same README. One line = one event at one frame.
COLUMNS = ["event_id", "event_type", "duration", "start_frame", "end_frame",
           "current_frame", "x", "y", "w", "h"]

# VIRAT_S_000201_05_001081_001215 -> clip "VIRAT_S_000201_05_001081_001215", scene "0002"
NAME_RE = re.compile(r"^(VIRAT_S_(\d{4})\d{2}\S*?)\.viratdata\.events\.txt$")


def load_unique_events(path: Path) -> pd.DataFrame:
    """Return one row per event in this clip: (event_id, event_type).

    The zip stores empty annotation files as empty directories, so anything
    that isn't a non-empty regular file means "no events in this clip".
    """
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["event_id", "event_type"])

    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS

    # Many lines per event (one per frame); event IDs are unique within a clip.
    return df[["event_id", "event_type"]].drop_duplicates("event_id")


def main() -> None:
    ann_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR

    rows = []      # one row per event: clip, scene, event_type
    clips = []     # one row per clip, so clips with zero events still count
    for path in sorted(ann_dir.glob("*.viratdata.events.txt")):
        match = NAME_RE.match(path.name)
        if match is None:
            print(f"skipping unexpected name: {path.name}")
            continue
        clip, scene = match.groups()
        events = load_unique_events(path)
        clips.append({"clip": clip, "scene": scene, "n_events": len(events)})
        for event_type in events["event_type"]:
            rows.append({"clip": clip, "scene": scene, "event_type": int(event_type)})

    clips_df = pd.DataFrame(clips)
    events_df = pd.DataFrame(rows)

    # Per-scene summary.
    summary = clips_df.groupby("scene").agg(
        clips=("clip", "count"),
        clips_with_events=("n_events", lambda n: (n > 0).sum()),
        events_all=("n_events", "sum"),
    )
    vehicle = events_df[events_df["event_type"].isin(VEHICLE_TYPES)]
    summary["events_vehicle"] = vehicle.groupby("scene").size()
    summary = summary.fillna(0).astype(int)
    summary["vehicle_per_clip"] = (summary["events_vehicle"] / summary["clips"]).round(2)
    summary = summary.sort_values("events_vehicle", ascending=False)

    # Per-scene breakdown by event type.
    by_type = pd.crosstab(events_df["scene"], events_df["event_type"])
    by_type = by_type.rename(columns=EVENT_TYPES).reindex(summary.index)

    pd.set_option("display.width", 200)
    print(f"{len(clips_df)} clips, {len(events_df)} events in {ann_dir}\n")
    print("Per scene (vehicle = event types 1-6):")
    print(summary.to_string())
    print("\nEvents per scene by type:")
    print(by_type.to_string())


if __name__ == "__main__":
    main()
