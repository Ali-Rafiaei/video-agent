"""Tests for tools/tools.py: one per tool against the real index, plus bad inputs.

The index (data/index/) isn't in git, so these skip on a fresh clone; build it
with `python -m vagent.ingest.build_index`. temporal_nms is pure and always runs.
inspect_clip is tested with a fake VLM, plus one test against the real vLLM
server that skips when the server isn't running.
"""

import sqlite3
import time
import urllib.request

import pytest

from vagent.ingest.events import DB_PATH
from vagent.ingest.virat import video_path
from vagent.tools.tools import TOOLS, _db, call_tool, temporal_nms
from vagent.vlm import local as vlm

VIDEO = "VIRAT_S_000200_03_000657_000899"  # 241.4 s long


def _vlm_server_up() -> bool:
    try:
        urllib.request.urlopen(vlm.VLM_URL + "/models", timeout=1)
        return True
    except OSError:
        return False


needs_index = pytest.mark.skipif(not DB_PATH.exists(), reason="no index built")
needs_video = pytest.mark.skipif(
    not video_path(VIDEO).exists(), reason="video not downloaded"
)
needs_vlm = pytest.mark.skipif(not _vlm_server_up(), reason="vLLM server not running")


def ok(name: str, args: dict | None = None) -> dict:
    """Call a tool and fail the test with its message if it returned an error."""
    result = call_tool(name, args)
    assert "error" not in result, result["error"]
    return result


# --- temporal_nms (pure) --------------------------------------------------------


def test_temporal_nms_drops_near_duplicates_in_the_same_video_only():
    hits = [
        {"video_id": "a", "t_s": 10.0, "score": 0.9},
        {"video_id": "a", "t_s": 12.0, "score": 0.8},  # 2 s from a better hit: dropped
        {"video_id": "b", "t_s": 12.0, "score": 0.7},  # other video: kept
        {"video_id": "a", "t_s": 20.0, "score": 0.6},  # 10 s away: kept
    ]
    kept = temporal_nms(hits, window_s=5.0, top_k=8)
    assert [(h["video_id"], h["t_s"]) for h in kept] == [
        ("a", 10.0),
        ("b", 12.0),
        ("a", 20.0),
    ]
    assert len(temporal_nms(hits, window_s=5.0, top_k=2)) == 2


# --- one test per tool ------------------------------------------------------------


@needs_index
def test_list_videos():
    videos = ok("list_videos")["videos"]
    assert len(videos) == 31
    assert all(v["camera"] == "virat_0002" and v["duration_s"] > 0 for v in videos)
    assert "parking_lot" in videos[0]["zones"]


@needs_index
def test_search_frames_ranks_and_removes_duplicates():
    hits = ok("search_frames", {"query": "a white van", "top_k": 5})["hits"]
    assert len(hits) == 5
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    for i, a in enumerate(hits):
        for b in hits[i + 1 :]:
            assert a["video_id"] != b["video_id"] or abs(a["t_s"] - b["t_s"]) >= 5


@needs_index
def test_search_frames_stays_inside_the_window_and_clamps_t_end():
    result = ok(
        "search_frames",
        {"query": "a car", "video_id": VIDEO, "t_start": 200, "t_end": 900},
    )
    assert "clamped" in result["note"]
    assert result["hits"]
    assert all(
        h["video_id"] == VIDEO and 200 <= h["t_s"] <= 241.4 for h in result["hits"]
    )


@needs_index
def test_query_tracks_in_a_zone():
    result = ok(
        "query_tracks", {"object_class": "car", "zone": "parking_row_d", "limit": 5}
    )
    assert len(result["tracks"]) == 5 and result["total"] > 5
    for t in result["tracks"]:
        assert t["cls"] == "car"
        visit = (
            _db()
            .execute(
                "SELECT 1 FROM track_zones WHERE track_id = ? AND zone = 'parking_row_d'",
                (t["track_id"],),
            )
            .fetchone()
        )
        assert visit is not None


@needs_index
def test_query_tracks_people_come_with_a_counting_warning():
    result = ok(
        "query_tracks",
        {"object_class": "person", "video_id": VIDEO, "t_start": 0, "t_end": 60},
    )
    assert "not a count of people" in result["note"]
    assert all(t["first_s"] <= 60 for t in result["tracks"])


@needs_index
def test_query_events_stationary_in_the_lot_includes_its_rows():
    result = ok(
        "query_events",
        {"kind": "stationary", "zone": "parking_lot", "min_duration_s": 60},
    )
    assert all(
        e["kind"] == "stationary" and e["duration_s"] >= 60 for e in result["events"]
    )
    # Most parked cars are labelled with their row; the lot must still find them.
    labelled_lot = (
        _db()
        .execute(
            "SELECT COUNT(*) FROM events WHERE kind = 'stationary' AND zone = 'parking_lot'"
        )
        .fetchone()[0]
    )
    assert result["total"] > labelled_lot


@needs_index
def test_get_track_timeline_is_downsampled_to_50_points():
    # The longest track in the index, so it surely has more than 50 detections.
    (track_id,) = (
        _db()
        .execute("SELECT track_id FROM tracks ORDER BY n_obs DESC LIMIT 1")
        .fetchone()
    )
    result = ok("get_track_timeline", {"track_id": track_id})
    times = [p["t_s"] for p in result["points"]]
    assert len(times) == 50 and times == sorted(times)
    assert "Downsampled" in result["note"]


@pytest.fixture
def fake_vlm(monkeypatch):
    """Replace the VLM call with a fake that records what it was sent."""
    calls = []

    def fake_ask_frames(frames, question, times):
        calls.append({"frames": frames, "question": question, "times": times})
        return vlm.VlmVerdict(explanation="fake", answer="yes", confidence=0.5)

    monkeypatch.setattr(vlm, "ask_frames", fake_ask_frames)
    return calls


@needs_index
@needs_video
def test_inspect_clip_sends_n_frames_with_their_times(fake_vlm):
    result = ok(
        "inspect_clip",
        {
            "video_id": VIDEO,
            "t_start": 10,
            "t_end": 20,
            "question": "Is a car there?",
            "n_frames": 4,
        },
    )
    (call,) = fake_vlm
    assert len(call["frames"]) == 4 and call["frames"][0].shape == (252, 448, 3)
    assert call["times"] == [10.0, 13.3, 16.7, 20.0]
    assert call["question"] == "Is a car there?"
    assert result["answer"] == "yes" and result["model"] == vlm.VLM_MODEL


@needs_index
@needs_video
def test_inspect_clip_measures_the_clip_after_clamping(fake_vlm):
    # 220-260 s asked, but the video ends at 241.4 s: a 21.4 s clip, under the 30 s limit.
    result = ok(
        "inspect_clip",
        {"video_id": VIDEO, "t_start": 220, "t_end": 260, "question": "q"},
    )
    assert "clamped" in result["note"]
    assert fake_vlm[0]["times"][-1] == 241.4


@needs_index
@needs_video
def test_inspect_clip_accepts_exactly_30_s_despite_float_error(fake_vlm):
    # 32.2 - 2.2 == 30.000000000000004 in floating point.
    ok(
        "inspect_clip",
        {"video_id": VIDEO, "t_start": 2.2, "t_end": 32.2, "question": "q"},
    )


@needs_index
@needs_video
def test_inspect_clip_server_down_is_a_readable_error(monkeypatch):
    monkeypatch.setattr(
        vlm, "VLM_URL", "http://127.0.0.1:9/v1"
    )  # nothing listens on port 9
    result = call_tool(
        "inspect_clip", {"video_id": VIDEO, "t_start": 10, "t_end": 20, "question": "q"}
    )
    assert set(result) == {"error"} and "not reachable" in result["error"]


@needs_index
@needs_video
@needs_vlm
def test_inspect_clip_with_the_real_vlm():
    result = ok(
        "inspect_clip",
        {
            "video_id": VIDEO,
            "t_start": 10,
            "t_end": 20,
            "question": "Is there a car in the parking lot?",
        },
    )
    assert result["answer"] in {"yes", "no", "unclear"}
    assert 0 <= result["confidence"] <= 1 and result["explanation"]
    assert result["model"] == vlm.VLM_MODEL


# --- bad inputs: an error the model can act on, never an exception ------------------


@needs_index
@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("teleport", {}, "Available tools"),
        ("search_frames", {"query": ""}, "query"),
        ("search_frames", {"query": "van", "top_k": 50}, "top_k"),
        ("search_frames", {"query": "van", "video_id": "nope"}, "Call list_videos"),
        (
            "search_frames",
            {"query": "van", "video_id": VIDEO, "t_start": 900},
            "241.4 s long",
        ),
        (
            "search_frames",
            {"query": "van", "t_start": 90, "t_end": 10},
            "must not be after",
        ),
        ("query_tracks", {"object_class": "people"}, "'person'"),
        ("query_tracks", {"object_class": "car", "zon": "road"}, "zon"),
        ("query_tracks", {"object_class": "car", "t_start": 10}, "also give video_id"),
        ("query_events", {"kind": "stationary", "zone": "lot"}, "Valid zones"),
        (
            "query_events",
            {"kind": "zone_enter", "min_duration_s": 5},
            "only applies to stationary",
        ),
        ("get_track_timeline", {"track_id": "x:1"}, "query_tracks or query_events"),
        (
            "inspect_clip",
            {
                "video_id": VIDEO,
                "t_start": 0,
                "t_end": 10,
                "question": "q",
                "n_frames": 20,
            },
            "n_frames",
        ),
        (
            "inspect_clip",
            {"video_id": VIDEO, "t_start": 0, "t_end": 120, "question": "q"},
            "at most 30 s",
        ),
        (
            "inspect_clip",
            {"video_id": VIDEO, "t_start": 5, "t_end": 5, "question": "q"},
            "must be before",
        ),
    ],
)
def test_bad_input_returns_a_readable_error(name, args, message):
    result = call_tool(name, args)
    assert set(result) == {"error"}
    assert message in result["error"]


@needs_index
def test_the_index_is_read_only():
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        _db().execute("DELETE FROM events")


# --- Done when: every tool except inspect_clip answers in under 200 ms -----------------

TIMED_CALLS = {
    "list_videos": {},
    "search_frames": {"query": "a white van"},
    "query_tracks": {"object_class": "car", "zone": "parking_lot"},
    "query_events": {"kind": "stationary", "zone": "parking_lot", "min_duration_s": 60},
    "get_track_timeline": {"track_id": "VIRAT_S_000200_03_000657_000899:12"},
}


def test_every_tool_but_inspect_clip_is_timed():
    assert set(TIMED_CALLS) == set(TOOLS) - {"inspect_clip"}


@needs_index
@pytest.mark.parametrize("name", list(TIMED_CALLS))
def test_tool_answers_in_under_200_ms(name):
    ok(name, TIMED_CALLS[name])  # warm-up: the first search loads the model
    start = time.perf_counter()
    ok(name, TIMED_CALLS[name])
    assert time.perf_counter() - start < 0.2
