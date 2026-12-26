"""Input and output models for the agent's six tools.

Inputs are validated before any query runs, and an invalid input becomes an
{"error": ...} result for the model (see tools.py). Field descriptions are not
just docs: model_json_schema() turns them into the parameter descriptions the
LLM reads in its tool definitions.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ObjectClass = Literal["person", "bicycle", "car", "motorcycle", "bus", "truck"]
EventKind = Literal["zone_enter", "zone_exit", "stationary"]

VIDEO_ID = "Video id from list_videos, e.g. VIRAT_S_000200_00_000100_000171."
ZONE = "Zone name, e.g. parking_row_d. Zone names are listed by list_videos."


# ---------------------------------------------------------------- shared bits


class ToolInput(BaseModel):
    """Base for every input. An unknown argument (say "zon" for "zone") is an
    error, not silently ignored, so a typo can't quietly drop a filter."""

    model_config = ConfigDict(extra="forbid")


class TimeRange(ToolInput):
    """Optional time window in seconds from the start of a video."""

    t_start: float | None = Field(
        None, ge=0, description="Start of the window, in seconds."
    )
    t_end: float | None = Field(
        None, ge=0, description="End of the window, in seconds."
    )

    @model_validator(mode="after")
    def start_before_end(self):
        if (
            self.t_start is not None
            and self.t_end is not None
            and self.t_start > self.t_end
        ):
            raise ValueError(
                f"t_start ({self.t_start}) must not be after t_end ({self.t_end})"
            )
        return self


class ToolOutput(BaseModel):
    """Base for every result. note tells the model about anything left out or changed."""

    note: str | None = None


# ---------------------------------------------------------------- list_videos


class ListVideosInput(ToolInput):
    pass


class VideoInfo(BaseModel):
    video_id: str
    camera: str
    duration_s: float
    zones: list[str]


class ListVideosOutput(ToolOutput):
    videos: list[VideoInfo]


# -------------------------------------------------------------- search_frames


class SearchFramesInput(TimeRange):
    query: str = Field(
        min_length=1,
        description="What the frame should look like, in plain English, e.g. 'a white van'.",
    )
    video_id: str | None = Field(
        None, description=VIDEO_ID + " Omit to search all videos."
    )
    top_k: int = Field(
        8, ge=1, le=20, description="Maximum number of frames to return."
    )


class FrameHit(BaseModel):
    video_id: str
    t_s: float
    score: float  # cosine similarity; only the ranking means something, not the value


class SearchFramesOutput(ToolOutput):
    hits: list[FrameHit]


# --------------------------------------------------------------- query_tracks


class QueryTracksInput(TimeRange):
    object_class: ObjectClass = Field(description="Kind of object to find.")
    video_id: str | None = Field(
        None, description=VIDEO_ID + " Omit to search all videos."
    )
    zone: str | None = Field(
        None, description=ZONE + " Keeps tracks seen in this zone."
    )
    min_duration_s: float | None = Field(
        None, ge=0, description="Keep tracks visible for at least this many seconds."
    )
    limit: int = Field(
        20, ge=1, le=100, description="Maximum number of tracks to return."
    )


class TrackInfo(BaseModel):
    track_id: str
    video_id: str
    cls: str
    first_s: float
    last_s: float


class QueryTracksOutput(ToolOutput):
    tracks: list[TrackInfo]
    total: int  # matches before the limit was applied


# --------------------------------------------------------------- query_events


class QueryEventsInput(TimeRange):
    kind: EventKind = Field(
        description="zone_enter / zone_exit: an object crossed into or out of a zone. "
        "stationary: an object stayed still for at least 10 s."
    )
    zone: str | None = Field(None, description=ZONE)
    video_id: str | None = Field(
        None, description=VIDEO_ID + " Omit to search all videos."
    )
    min_duration_s: float | None = Field(
        None,
        ge=0,
        description="Keep events lasting at least this long (stationary only).",
    )
    limit: int = Field(
        20, ge=1, le=100, description="Maximum number of events to return."
    )


class EventInfo(BaseModel):
    video_id: str
    track_id: str
    kind: EventKind
    zone: str | None
    start_s: float
    end_s: float
    duration_s: float


class QueryEventsOutput(ToolOutput):
    events: list[EventInfo]
    total: int  # matches before the limit was applied


# --------------------------------------------------------- get_track_timeline


class GetTrackTimelineInput(ToolInput):
    track_id: str = Field(
        min_length=1,
        description="Track id from query_tracks or query_events, e.g. VIRAT_S_000200_00_000100_000171:12.",
    )


class TimelinePoint(BaseModel):
    t_s: float
    # Smallest zone containing the box's ground point, None if outside every zone.
    zone: str | None
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in full-resolution pixels


class GetTrackTimelineOutput(ToolOutput):
    track_id: str
    cls: str
    points: list[TimelinePoint] = Field(max_length=50)


# --------------------------------------------------------------- inspect_clip


class InspectClipInput(ToolInput):
    video_id: str = Field(description=VIDEO_ID)
    t_start: float = Field(ge=0, description="Start of the clip, in seconds.")
    t_end: float = Field(ge=0, description="End of the clip, in seconds.")
    question: str = Field(
        min_length=1,
        description="A yes/no question about the clip, e.g. 'Is someone opening a car trunk?'",
    )
    n_frames: int = Field(
        8,
        ge=2,
        le=16,
        description="Frames sampled evenly from the clip. More frames catch short "
        "actions but cost more time; 8 is usually enough.",
    )

    @model_validator(mode="after")
    def start_before_end(self):
        if self.t_start >= self.t_end:
            raise ValueError(
                f"t_start ({self.t_start}) must be before t_end ({self.t_end})"
            )
        return self


class InspectClipOutput(ToolOutput):
    answer: Literal["yes", "no", "unclear"]
    confidence: float = Field(ge=0, le=1)
    explanation: str
    model: str
