"""Ask the local VLM a yes/no question about a few video frames.

The model (Qwen3-VL-8B-Instruct-FP8, D24) runs in its own vLLM server,
started outside this repo (see docs/bugs.md for the CUDA_HOME setting):

    vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 --port 8001 --max-model-len 16384 \
        --gpu-memory-utilization 0.70 --limit-mm-per-prompt '{"image":16,"video":0}'

We talk to it over its OpenAI-compatible HTTP API, so this code never imports
vLLM, and another server or model is a change of VLM_URL / VLM_MODEL only.
"""

import base64
import io
import os
from typing import Literal

import numpy as np
from openai import APIConnectionError, APIError, OpenAI
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

VLM_URL = os.environ.get("VLM_URL", "http://localhost:8001/v1")
VLM_MODEL = os.environ.get("VLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct-FP8")
JPEG_QUALITY = 85
MAX_TOKENS = 300  # a verdict is ~50-150 tokens; the cap only stops runaway output
TIMEOUT_S = 120

INSTRUCTIONS = (
    "You are checking footage from a fixed outdoor surveillance camera over a parking lot. "
    "The images are frames from one short clip, in time order, each labelled with its time. "
    "Answer the question using only what is visible in these frames. People and objects can be "
    'small and far away. If the frames don\'t show enough to decide, answer "unclear" rather '
    "than guessing. Reply in JSON with: explanation (one or two sentences naming what you "
    'saw and in which frames), then answer ("yes", "no" or "unclear"), then confidence (0 to 1).'
)


class VlmVerdict(BaseModel):
    """The VLM's reply. Its JSON schema is also sent to vLLM to constrain decoding.

    Field order matters: the model writes the fields in this order, so
    explanation comes first and the model describes what it sees before it
    commits to an answer.
    """

    explanation: str
    answer: Literal["yes", "no", "unclear"]
    # Written by the model about itself: a hint, not a measured probability.
    confidence: float = Field(ge=0, le=1)


class VlmError(Exception):
    """The VLM server can't be reached or gave no usable verdict."""


def encode_jpeg(frame: np.ndarray, quality: int = JPEG_QUALITY) -> str:
    """RGB frame (H, W, 3, uint8) -> base64 JPEG data URL, the OpenAI image format."""
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def build_messages(
    frames: list[np.ndarray], question: str, times: list[float] | None = None
) -> list[dict]:
    """One user message: the instructions, each frame after its time label, then the question."""
    content: list[dict] = [{"type": "text", "text": INSTRUCTIONS}]
    for i, frame in enumerate(frames):
        label = f"Frame {i + 1}" + (f", t = {times[i]:.1f} s" if times else "")
        content.append({"type": "text", "text": label + ":"})
        content.append({"type": "image_url", "image_url": {"url": encode_jpeg(frame)}})
    content.append({"type": "text", "text": f"Question: {question}"})
    return [{"role": "user", "content": content}]


def _client() -> OpenAI:
    # vLLM doesn't check the key, but the client requires one.
    return OpenAI(base_url=VLM_URL, api_key="EMPTY", timeout=TIMEOUT_S, max_retries=0)


def ask_frames(
    frames: list[np.ndarray], question: str, times: list[float] | None = None
) -> VlmVerdict:
    """Ask the VLM a yes/no question about frames (RGB, time order). Raises VlmError.

    The reply is constrained to VlmVerdict's JSON schema by vLLM (structured
    outputs), then validated with Pydantic. If it still doesn't parse, for
    example cut off at MAX_TOKENS, we ask once more before giving up.
    """
    if not frames:
        raise VlmError("no frames to inspect")
    if times is not None and len(times) != len(frames):
        raise VlmError(f"{len(frames)} frames but {len(times)} times")

    messages = build_messages(frames, question, times)
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "verdict", "schema": VlmVerdict.model_json_schema()},
    }
    client = _client()
    problem = ""
    for _ in range(2):  # first try plus one retry
        try:
            response = client.chat.completions.create(
                model=VLM_MODEL,
                messages=messages,
                response_format=response_format,
                temperature=0,  # same clip, same question -> same answer
                max_tokens=MAX_TOKENS,
            )
        except APIConnectionError as e:
            raise VlmError(
                f"VLM server not reachable at {VLM_URL}; start it with vllm serve (see vlm/local.py)."
            ) from e
        except APIError as e:
            raise VlmError(f"VLM server error: {e}") from e

        text = response.choices[0].message.content or ""
        try:
            return VlmVerdict.model_validate_json(text)
        except ValidationError as e:
            problem = (
                f"invalid JSON from the VLM ({e.error_count()} errors): {text[:200]!r}"
            )
    raise VlmError(problem)
