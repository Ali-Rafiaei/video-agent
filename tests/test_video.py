"""Tests for ingest/video.py and ingest/virat.py.

Tests marked `needs_video` use one real VIRAT clip and are skipped when it is
missing (e.g. in CI: VIRAT footage can't be redistributed, see D6).
"""

import numpy as np
import pytest

from vagent.ingest.video import extract_clip, iter_frames, time_to_frame, video_meta
from vagent.ingest.virat import load_events, video_path

CLIP_ID = "VIRAT_S_000200_00_000100_000171"  # 70 s, 1280x720, 30 fps, 1 event
CLIP = video_path(CLIP_ID)

needs_video = pytest.mark.skipif(not CLIP.exists(), reason=f"{CLIP.name} not downloaded")


# --- no video needed ---------------------------------------------------------

def test_time_to_frame_survives_float_error():
    # int((123 / 30) * 30) == 122 without the epsilon.
    assert all(time_to_frame(i / 30, 30) == i for i in range(20_000))


def test_load_events_empty_directory_entry(tmp_path):
    # The release zip stores empty events files as empty directories (D5).
    (tmp_path / "VIRAT_S_FAKE.viratdata.events.txt").mkdir()
    assert load_events("VIRAT_S_FAKE", annotations_dir=tmp_path) == []


def test_load_events_missing_file(tmp_path):
    assert load_events("VIRAT_S_FAKE", annotations_dir=tmp_path) == []


# --- real video ---------------------------------------------------------------

@needs_video
def test_video_meta():
    meta = video_meta(CLIP)
    assert meta.fps > 0
    assert (meta.width, meta.height) == (1280, 720)
    # The name says 100 s to 171 s of the original recording, so about 71 s.
    assert 65 < meta.duration_s < 75


@needs_video
def test_iter_frames_timestamps_increase_at_requested_rate():
    timestamps = [t for t, _ in iter_frames(CLIP, fps=5)]
    gaps = np.diff(timestamps)
    assert len(timestamps) > 300
    assert np.all(gaps > 0)
    assert np.allclose(gaps, 0.2, atol=0.01)


@needs_video
def test_iter_frames_returns_rgb_frames():
    _, frame = next(iter_frames(CLIP, fps=1))
    assert frame.shape == (720, 1280, 3)
    assert frame.dtype == np.uint8


@needs_video
def test_extract_clip_count_size_and_range():
    frames = extract_clip(CLIP, t0=10, t1=15, n_frames=8, max_side=448)
    assert len(frames) == 8
    for frame in frames:
        assert frame.shape == (252, 448, 3)  # 1280x720 scaled to a long side of 448
    # All frames are different images (no repeats).
    assert len({frame.tobytes() for frame in frames}) == 8


@needs_video
def test_extract_clip_short_range_returns_unique_frames():
    # 0.1 s at 30 fps covers frames 300..303: 4 frames, fewer than asked for (D8).
    frames = extract_clip(CLIP, t0=10, t1=10.1, n_frames=8)
    assert len(frames) == 4


@needs_video
def test_extract_clip_rejects_empty_range():
    with pytest.raises(ValueError):
        extract_clip(CLIP, t0=20, t1=10, n_frames=8)


@needs_video
def test_extract_clip_seek_matches_sequential_decode():
    # The check-yourself problem as a test: seeking (CAP_PROP_POS_FRAMES) can
    # land on the wrong frame. Compare the frame extract_clip seeks to with
    # the same frame reached by decoding every frame from the start.
    fps = video_meta(CLIP).fps
    target = 1503  # deep into the clip, unlikely to be a keyframe
    t = target / fps

    (seeked,) = extract_clip(CLIP, t0=t, t1=t, n_frames=1, max_side=10_000)  # no resize

    for i, (_, frame) in enumerate(iter_frames(CLIP, fps=fps)):  # stride 1
        if i == target:
            sequential = frame
            break

    assert np.array_equal(seeked, sequential)


@needs_video
def test_events_fall_inside_video():
    duration = video_meta(CLIP).duration_s
    events = load_events(CLIP_ID)
    assert len(events) >= 1
    for event in events:
        assert 0 <= event.start_s < event.end_s <= duration
