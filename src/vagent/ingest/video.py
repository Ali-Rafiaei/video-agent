"""Video reading helpers: metadata, frame sampling and short clip extraction.

All frames returned from this module are RGB numpy arrays (H, W, 3), uint8.
OpenCV decodes to BGR, so every public function converts before returning.
"""

from collections.abc import Iterator
from pathlib import Path

import cv2 as cv
import numpy as np
from pydantic import BaseModel


class VideoMeta(BaseModel):
    """Basic properties of a video file, as reported by its container."""

    fps: float
    frame_count: int
    duration_s: float
    width: int
    height: int


def _open(path: str | Path) -> cv.VideoCapture:
    """Open a video, raising a clear error instead of OpenCV's silent failure."""
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {path}")
    return cap


def video_meta(path: str | Path) -> VideoMeta:
    """Return fps, frame count, duration, width and height of a video.

    frame_count comes from the container header, so it is an estimate,
    not a count of decoded frames.
    """
    cap = _open(path)
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError(f"Video reports invalid fps ({fps}): {path}")
        frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        return VideoMeta(
            fps=fps,
            frame_count=frame_count,
            duration_s=frame_count / fps,
            width=int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def iter_frames(path: str | Path, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t_seconds, rgb_frame) at roughly `fps` frames per second.

    Keeps every Nth frame with N = round(video_fps / fps), the same stride
    rule the tracker uses, so sampled timestamps line up with tracking.
    Decodes sequentially, which is exact (no seeking).
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    cap = _open(path)
    try:
        video_fps = cap.get(cv.CAP_PROP_FPS)
        stride = max(1, round(video_fps / fps))

        frame_idx = 0
        while True:
            # grab() advances one frame; retrieve() only for frames we keep,
            # which skips the colour conversion and copy for the others.
            if not cap.grab():
                break
            if frame_idx % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield frame_idx / video_fps, cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            frame_idx += 1
    finally:
        cap.release()


def time_to_frame(t: float, fps: float) -> int:
    """Index of the frame on screen at time t (0-based).

    The tiny epsilon absorbs float error: int((123 / 30) * 30) is 122, not 123.
    """
    return int(t * fps + 1e-6)


def _resize_max_side(frame: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink a frame so its longer side is at most max_side. Never upscales."""
    height, width = frame.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return frame
    new_size = (round(width * scale), round(height * scale))  # cv.resize takes (w, h)
    return cv.resize(frame, new_size, interpolation=cv.INTER_AREA)


def extract_clip(
    path: str | Path,
    t0: float,
    t1: float,
    n_frames: int,
    max_side: int = 448,
) -> list[np.ndarray]:
    """Return up to n_frames evenly spaced, unique RGB frames from [t0, t1], resized.

    Returns exactly n_frames unless the range holds fewer frames than that,
    in which case every frame in the range is returned once. Seeks once to
    the first frame, then reads forward. Raises if the range is empty or the
    video ends early.
    """
    if n_frames < 1:
        raise ValueError(f"n_frames must be at least 1, got {n_frames}")

    cap = _open(path)
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        last_frame = int(cap.get(cv.CAP_PROP_FRAME_COUNT)) - 1

        start = max(0, time_to_frame(t0, fps))
        end = min(last_frame, time_to_frame(t1, fps))
        if end < start:
            raise ValueError(f"Empty time range [{t0}, {t1}] for video {path}")

        # Evenly spaced frame indices from start to end, both included.
        # The set drops repeats, which happen when the range has fewer than
        # n_frames frames; duplicate frames would cost VLM tokens for no information.
        wanted = set(np.linspace(start, end, n_frames).round().astype(int).tolist())

        # Seek once, then read forward, decoding only the wanted frames.
        cap.set(cv.CAP_PROP_POS_FRAMES, start)
        frames = []
        for frame_idx in range(start, max(wanted) + 1):
            if not cap.grab():
                raise ValueError(f"Video ended at frame {frame_idx} of {path}")
            if frame_idx not in wanted:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {frame_idx} of {path}")
            frames.append(cv.cvtColor(_resize_max_side(frame, max_side), cv.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()
