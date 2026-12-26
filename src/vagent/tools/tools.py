"""The agent's six tools, as plain Python over the index.

    call_tool("query_events", {"kind": "stationary", "zone": "parking_row_d"})

call_tool is the only entry point the agent uses. It validates the arguments
with the tool's input model, runs the tool and returns a plain dict. It never
raises: every problem comes back as {"error": "..."} with a message the model
can act on, so a bad call costs one loop iteration instead of ending the run.

The tools only read the index (SQLite opened read-only, Chroma, zone files).
VIRAT ground truth is never touched here.
"""

import sqlite3
from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel, ValidationError

from vagent.ingest.events import (
    DB_PATH,
    EPS,
    camera_name,
    ground_point,
    load_zones,
    smallest_zone,
)
from vagent.ingest.video import extract_clip
from vagent.ingest.virat import video_path
from vagent.store.vectors import get_collection
from vagent.store.vectors import search_frames as chroma_search
from vagent.tools.schemas import (
    EventInfo,
    FrameHit,
    GetTrackTimelineInput,
    GetTrackTimelineOutput,
    InspectClipInput,
    InspectClipOutput,
    ListVideosInput,
    ListVideosOutput,
    QueryEventsInput,
    QueryEventsOutput,
    QueryTracksInput,
    QueryTracksOutput,
    SearchFramesInput,
    SearchFramesOutput,
    TimelinePoint,
    TrackInfo,
    VideoInfo,
)
from vagent.vlm import local as vlm

NMS_WINDOW_S = (
    5.0  # search hits closer than this to a better hit (same video) are duplicates
)
NMS_OVERFETCH = (
    5  # fetch top_k * this from Chroma, so top_k survive the duplicate removal
)
MAX_TIMELINE = 50  # get_track_timeline returns at most this many points
CLIP_MAX_SIDE = (
    448  # long side of frames sent to the VLM: 448x252 is ~112 tokens, 1280x720 ~920
)
MAX_CLIP_S = 30.0  # inspect_clip refuses longer clips: VLM cost grows with length


class ToolError(Exception):
    """An expected problem with the arguments. call_tool turns it into {"error": message}."""


# ---------------------------------------------------------------- shared state, loaded lazily


@cache
def _db() -> sqlite3.Connection:
    """Read-only connection: the agent can't change the index, even by mistake.

    check_same_thread=False because the agent framework may call tools from a
    worker thread; nothing writes, so sharing the connection is safe.
    """
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, check_same_thread=False)


@cache
def _frames():
    return get_collection()


@cache
def _siglip():
    """SigLIP 2 model and processor, loaded on the first search (a few seconds).

    Imported here, not at the top, so the other tools never load torch.
    """
    from vagent.ingest.embed import load_model

    return load_model()


@cache
def _zones(video_id: str) -> dict[str, np.ndarray]:
    return load_zones(video_id)


def _video_ids() -> list[str]:
    return [
        v for (v,) in _db().execute("SELECT video_id FROM videos ORDER BY video_id")
    ]


def _all_zone_names() -> list[str]:
    """Zone names over every camera in the index (one camera today)."""
    names: set[str] = set()
    for video_id in _video_ids():
        names.update(_zones(video_id))
    return sorted(names)


# ---------------------------------------------------------------- argument checks


def _duration(video_id: str) -> float:
    """Length of a video in seconds, or a ToolError that says where to find valid ids."""
    row = (
        _db()
        .execute("SELECT duration_s FROM videos WHERE video_id = ?", (video_id,))
        .fetchone()
    )
    if row is None:
        raise ToolError(
            f"unknown video_id '{video_id}'. Call list_videos for valid ids."
        )
    return row[0]


def _check_zone(zone: str | None) -> None:
    if zone is not None and zone not in _all_zone_names():
        raise ToolError(
            f"unknown zone '{zone}'. Valid zones: {', '.join(_all_zone_names())}."
        )


def _check_window(
    video_id: str | None, t_start: float | None, t_end: float | None
) -> tuple[float | None, float | None, str | None]:
    """Validate a time window and clamp t_end to the video's length.

    Returns (t_start, t_end, note); note says if anything was clamped.
    Times count from the start of each video, so a window means nothing
    without a video_id.
    """
    if video_id is None:
        if t_start is not None or t_end is not None:
            raise ToolError(
                "t_start/t_end are seconds from the start of one video; "
                "also give video_id, or drop the time window to search all videos."
            )
        return None, None, None

    duration = _duration(video_id)
    if t_start is not None and t_start >= duration:
        raise ToolError(
            f"t_start {t_start} is past the end of {video_id}, which is {duration:.1f} s long."
        )
    if t_end is not None and t_end > duration:
        return (
            t_start,
            duration,
            f"t_end clamped to the video length ({duration:.1f} s).",
        )
    return t_start, t_end, None


# ---------------------------------------------------------------- the six tools


def list_videos(inp: ListVideosInput) -> ListVideosOutput:
    rows = (
        _db()
        .execute("SELECT video_id, duration_s FROM videos ORDER BY video_id")
        .fetchall()
    )
    videos = [
        VideoInfo(
            video_id=video_id,
            camera=camera_name(video_id),
            duration_s=round(duration, 1),
            zones=list(_zones(video_id)),
        )
        for video_id, duration in rows
    ]
    return ListVideosOutput(videos=videos)


def temporal_nms(hits: list[dict], window_s: float, top_k: int) -> list[dict]:
    """Keep hits best-first, skipping any within window_s of a kept hit in the same video.

    Neighbouring frames of a fixed camera are nearly identical (cosine ~0.998),
    so without this the top results are often the same moment three times.
    """
    kept: list[dict] = []
    for hit in sorted(hits, key=lambda h: h["score"], reverse=True):
        if any(
            k["video_id"] == hit["video_id"] and abs(k["t_s"] - hit["t_s"]) < window_s
            for k in kept
        ):
            continue
        kept.append(hit)
        if len(kept) == top_k:
            break
    return kept


def search_frames(inp: SearchFramesInput) -> SearchFramesOutput:
    from vagent.ingest.embed import embed_text

    t_start, t_end, note = _check_window(inp.video_id, inp.t_start, inp.t_end)
    model, processor = _siglip()
    query_vector = embed_text(model, processor, inp.query)
    candidates = chroma_search(
        _frames(),
        query_vector,
        video_id=inp.video_id,
        t_start=t_start,
        t_end=t_end,
        top_k=inp.top_k * NMS_OVERFETCH,
    )
    kept = temporal_nms(candidates, NMS_WINDOW_S, inp.top_k)
    hits = [
        FrameHit(
            video_id=h["video_id"], t_s=round(h["t_s"], 1), score=round(h["score"], 3)
        )
        for h in kept
    ]
    return SearchFramesOutput(hits=hits, note=note)


def query_tracks(inp: QueryTracksInput) -> QueryTracksOutput:
    _check_zone(inp.zone)
    t_start, t_end, note = _check_window(inp.video_id, inp.t_start, inp.t_end)

    where, params = ["t.cls = ?"], [inp.object_class]
    if inp.video_id is not None:
        where.append("t.video_id = ?")
        params.append(inp.video_id)
    if inp.min_duration_s is not None:
        where.append("t.last_s - t.first_s >= ?")
        params.append(inp.min_duration_s)
    if t_start is not None:  # the track overlaps the window
        where.append("t.last_s >= ?")
        params.append(t_start)
    if t_end is not None:
        where.append("t.first_s <= ?")
        params.append(t_end)
    if (
        inp.zone is not None
    ):  # seen in the zone (D21), during the window if one is given
        visit = "z.track_id = t.track_id AND z.zone = ?"
        params.append(inp.zone)
        if t_start is not None:
            visit += " AND z.end_s >= ?"
            params.append(t_start)
        if t_end is not None:
            visit += " AND z.start_s <= ?"
            params.append(t_end)
        where.append(f"EXISTS (SELECT 1 FROM track_zones z WHERE {visit})")

    sql_where = " AND ".join(where)
    total = (
        _db()
        .execute(f"SELECT COUNT(*) FROM tracks t WHERE {sql_where}", params)
        .fetchone()[0]
    )
    rows = (
        _db()
        .execute(
            f"SELECT t.track_id, t.video_id, t.cls, t.first_s, t.last_s FROM tracks t "
            f"WHERE {sql_where} ORDER BY t.video_id, t.first_s LIMIT ?",
            [*params, inp.limit],
        )
        .fetchall()
    )
    tracks = [
        TrackInfo(
            track_id=r[0],
            video_id=r[1],
            cls=r[2],
            first_s=round(r[3], 1),
            last_s=round(r[4], 1),
        )
        for r in rows
    ]
    if inp.object_class == "person":
        warning = "Person tracks often split into several tracks: this is not a count of people."
        note = f"{note} {warning}" if note else warning
    return QueryTracksOutput(tracks=tracks, total=total, note=note)


def query_events(inp: QueryEventsInput) -> QueryEventsOutput:
    _check_zone(inp.zone)
    if inp.min_duration_s and inp.kind != "stationary":
        raise ToolError(
            f"min_duration_s only applies to stationary events; {inp.kind} events are instants. "
            "Drop min_duration_s, or use kind='stationary'."
        )
    t_start, t_end, note = _check_window(inp.video_id, inp.t_start, inp.t_end)

    where, params = ["e.kind = ?"], [inp.kind]
    if inp.zone is not None:
        if inp.kind == "stationary":
            # e.zone is the smallest zone the object stood in (parking_row_d), so
            # "stationary in parking_lot" also checks the track's zone visits.
            where.append(
                "(e.zone = ? OR EXISTS (SELECT 1 FROM track_zones z WHERE z.track_id = e.track_id "
                "AND z.zone = ? AND z.start_s <= e.end_s AND z.end_s >= e.start_s))"
            )
            params += [inp.zone, inp.zone]
        else:
            where.append("e.zone = ?")
            params.append(inp.zone)
    if inp.video_id is not None:
        where.append("e.video_id = ?")
        params.append(inp.video_id)
    if inp.min_duration_s is not None:
        where.append("e.duration_s >= ?")
        params.append(inp.min_duration_s)
    if t_start is not None:  # the event overlaps the window
        where.append("e.end_s >= ?")
        params.append(t_start)
    if t_end is not None:
        where.append("e.start_s <= ?")
        params.append(t_end)

    sql_where = " AND ".join(where)
    total = (
        _db()
        .execute(f"SELECT COUNT(*) FROM events e WHERE {sql_where}", params)
        .fetchone()[0]
    )
    rows = (
        _db()
        .execute(
            "SELECT e.video_id, e.track_id, e.kind, e.zone, e.start_s, e.end_s, e.duration_s "
            f"FROM events e WHERE {sql_where} ORDER BY e.video_id, e.start_s LIMIT ?",
            [*params, inp.limit],
        )
        .fetchall()
    )
    events = [
        EventInfo(
            video_id=r[0],
            track_id=r[1],
            kind=r[2],
            zone=r[3],
            start_s=round(r[4], 1),
            end_s=round(r[5], 1),
            duration_s=round(r[6], 1),
        )
        for r in rows
    ]
    return QueryEventsOutput(events=events, total=total, note=note)


def get_track_timeline(inp: GetTrackTimelineInput) -> GetTrackTimelineOutput:
    row = (
        _db()
        .execute("SELECT video_id, cls FROM tracks WHERE track_id = ?", (inp.track_id,))
        .fetchone()
    )
    if row is None:
        raise ToolError(
            f"unknown track_id '{inp.track_id}'. Get track ids from query_tracks or query_events."
        )
    video_id, cls = row
    boxes = (
        _db()
        .execute(
            "SELECT t_s, x1, y1, x2, y2 FROM detections WHERE track_id = ? ORDER BY t_s",
            (inp.track_id,),
        )
        .fetchall()
    )

    note = None
    if len(boxes) > MAX_TIMELINE:  # evenly spaced, always keeping the first and last
        picks = np.linspace(0, len(boxes) - 1, MAX_TIMELINE).round().astype(int)
        note = f"Downsampled from {len(boxes)} to {MAX_TIMELINE} evenly spaced points."
        boxes = [boxes[i] for i in picks]

    zones = _zones(video_id)
    points = [
        TimelinePoint(
            t_s=round(b[0], 1),
            zone=smallest_zone(ground_point(b), zones),
            bbox=tuple(round(v, 1) for v in b[1:]),
        )
        for b in boxes
    ]
    return GetTrackTimelineOutput(
        track_id=inp.track_id, cls=cls, points=points, note=note
    )


def inspect_clip(inp: InspectClipInput) -> InspectClipOutput:
    """Sample frames from the clip and ask the local VLM (vlm/local.py) the question."""
    _, t_end, note = _check_window(inp.video_id, inp.t_start, inp.t_end)
    if t_end - inp.t_start > MAX_CLIP_S + EPS:  # 276.1 - 246.1 == 30.00000000000003
        raise ToolError(
            f"the clip is {t_end - inp.t_start:.1f} s; inspect_clip takes at most {MAX_CLIP_S:.0f} s. "
            "Narrow the time with query_events or search_frames first."
        )
    frames = extract_clip(
        video_path(inp.video_id),
        inp.t_start,
        t_end,
        inp.n_frames,
        max_side=CLIP_MAX_SIDE,
    )
    # extract_clip spaces frames evenly over the window (fewer if the window is tiny).
    times = np.linspace(inp.t_start, t_end, len(frames)).round(1).tolist()
    try:
        verdict = vlm.ask_frames(frames, inp.question, times)
    except vlm.VlmError as e:
        raise ToolError(str(e)) from e
    return InspectClipOutput(**verdict.model_dump(), model=vlm.VLM_MODEL, note=note)


# ---------------------------------------------------------------- registry and entry point


class Tool(NamedTuple):
    fn: Callable[[BaseModel], BaseModel]
    input_model: type[BaseModel]
    description: str


# What each description says: what the tool does, when to use it, when not to,
# and its cost. These are the descriptions the LLM reads.
TOOLS: dict[str, Tool] = {
    "list_videos": Tool(
        fn=list_videos,
        input_model=ListVideosInput,
        description=(
            "List every indexed video with its camera, length in seconds and zone names. "
            "Use it first, to get valid video_id and zone values for the other tools. "
            "No need to call it more than once: the list does not change. "
            "Cost: cheap, reads the index."
        ),
    ),
    "search_frames": Tool(
        fn=search_frames,
        input_model=SearchFramesInput,
        description=(
            "Find moments whose appearance matches a text description, e.g. 'a white van' or "
            "'an empty parking lot'. Searches one frame per second across all videos, or one "
            "video and time window, and returns timestamps ranked by similarity. Scores only "
            "rank the results: they are not probabilities and can't be compared between queries. "
            f"Hits within {NMS_WINDOW_S:.0f} s of a better hit in the same video are dropped as duplicates. "
            "Use it for what things look like: objects, colours, scenes. "
            "Don't use it for motion or behaviour over time ('a car driving away', 'someone "
            "waiting'): a single frame can't show motion, so use query_events or query_tracks. "
            "Small details (a person carrying a box, an open trunk) are often missed; check "
            "hits with inspect_clip. "
            "Cost: cheap, tens of milliseconds (the first call loads a model, a few seconds)."
        ),
    ),
    "query_tracks": Tool(
        fn=query_tracks,
        input_model=QueryTracksInput,
        description=(
            "Find tracked objects (person, bicycle, car, motorcycle, bus, truck) by class, video, "
            "zone, time window and how long they were visible. Returns track ids with first and "
            "last seen times, sorted by video and time, and the total number of matches. "
            "Use it for questions like 'which cars were in parking_row_d' or 'trucks seen in the "
            "first minute'. "
            "Warning: the tracker often splits one object into several tracks, especially "
            "people, so a number of tracks is not a number of objects; never report it as a count. "
            "Don't use it for when objects stopped, arrived or left: use query_events. "
            "Cost: cheap, reads the index."
        ),
    ),
    "query_events": Tool(
        fn=query_events,
        input_model=QueryEventsInput,
        description=(
            "Find events computed from the tracks: zone_enter and zone_exit (an object crossed "
            "into or out of a named zone and stayed at least 1 s) and stationary (an object stayed "
            "in one place for at least 10 s; duration_s says how long). Filter by zone, video, time "
            "window and minimum duration. A stationary event matches every zone the object stood "
            "in, so parking_lot includes the parking rows. "
            "Use it for stopping, parking, waiting, arriving and leaving. "
            "Don't use it for appearance (colour, vehicle type): use search_frames. An object "
            "already inside a zone when the video starts has no zone_enter. "
            "Cost: cheap, reads the index."
        ),
    ),
    "get_track_timeline": Tool(
        fn=get_track_timeline,
        input_model=GetTrackTimelineInput,
        description=(
            f"Follow one tracked object over time: up to {MAX_TIMELINE} evenly spaced points with "
            "the time, the zone it was in (the smallest one, or null) and its box in pixels. "
            "Use it to check where an object went or whether it really stopped, after finding its "
            "track_id with query_tracks or query_events. "
            "Don't use it to search: it needs a track_id. "
            "Cost: cheap, reads the index."
        ),
    ),
    "inspect_clip": Tool(
        fn=inspect_clip,
        input_model=InspectClipInput,
        description=(
            "Ask a vision-language model a yes/no question about a short clip. It looks at "
            "n_frames evenly spaced frames and answers yes, no or unclear, with a short "
            "explanation and a confidence. The confidence is the model's own estimate, not a "
            "measured probability: weigh the explanation, not the number. "
            "Use it to verify a moment found with the other tools, e.g. 'Is someone opening a car "
            "trunk?'. "
            "Don't use it to search: it only sees the clip you give it. "
            "Cost: expensive, runs a VLM on the GPU, about 1-2 s for 8 frames; clips are "
            f"limited to {MAX_CLIP_S:.0f} s, so narrow the time with the other tools first."
        ),
    ),
}


def _validation_message(err: ValidationError) -> str:
    """Pydantic's errors as one line: 'top_k: Input should be less than or equal to 20'."""
    parts = []
    for e in err.errors():
        msg = e["msg"].removeprefix("Value error, ")
        field = ".".join(str(x) for x in e["loc"])  # empty for a check across fields
        parts.append(f"{field}: {msg}" if field else msg)
    return "invalid arguments. " + "; ".join(parts)


def call_tool(name: str, args: dict | None = None) -> dict:
    """Run a tool by name. Always returns a dict; problems come back as {"error": ...}."""
    if name not in TOOLS:
        return {"error": f"unknown tool '{name}'. Available tools: {', '.join(TOOLS)}."}
    tool = TOOLS[name]
    try:
        inp = tool.input_model.model_validate(args or {})
        return tool.fn(inp).model_dump()
    except ValidationError as e:
        return {"error": _validation_message(e)}
    except ToolError as e:
        return {"error": str(e)}
    # Anything else is a bug on our side. Catching everything is deliberate:
    # the model still gets a message, and the agent run doesn't crash.
    except Exception as e:  # noqa: BLE001
        return {
            "error": f"{name} failed: {type(e).__name__}: {e}. Try other arguments or another tool."
        }
