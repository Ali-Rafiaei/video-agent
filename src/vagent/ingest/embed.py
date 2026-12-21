"""Frame embeddings with SigLIP 2: one vector per second of video.

Images and text are embedded into the same space, so a text query can later be
matched against frames by a dot product (Day 15, step 5). This file only
computes the vectors; storing them in Chroma is store/vectors.py's job.
"""

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from vagent.ingest.video import iter_frames

MODEL_ID = "google/siglip2-base-patch16-224"
EMBED_FPS = 1     # one frame per second is enough to find moments, and cheap
BATCH_SIZE = 64   # frames per forward pass; ~4,600 frames for the whole scene
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32  # fp16 isn't fast on CPU


def load_model() -> tuple[AutoModel, AutoProcessor]:
    """SigLIP 2 and its processor. The processor resizes frames to 224x224."""
    model = AutoModel.from_pretrained(MODEL_ID, dtype=DTYPE).to(DEVICE).eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    return model, processor


def _embed_batch(model, processor, frames: list[np.ndarray]) -> np.ndarray:
    """(len(frames), 768) float32 array of L2-normalised image embeddings."""
    inputs = processor(images=frames, return_tensors="pt").to(DEVICE, DTYPE)
    with torch.inference_mode():
        # transformers 5 returns an output object here, not a tensor; the
        # image embedding (same space as the text embeddings) is pooler_output.
        feats = model.get_image_features(**inputs).pooler_output
    # Length 1 for every vector, so cosine similarity is just a dot product.
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.float().cpu().numpy()


def embed_text(model, processor, query: str) -> np.ndarray:
    """(768,) float32 L2-normalised text embedding, in the same space as frames.

    padding="max_length", max_length=64 is how SigLIP was trained: every
    caption padded to exactly 64 tokens. Other padding (e.g. padding=True)
    gives inputs the model never saw, and quietly worse search results.

    Lowercased because SigLIP 2 was trained on lowercase text, and the
    processor AutoProcessor loads for this model (a plain GemmaTokenizer)
    does not lowercase by itself.

    Queries over 64 tokens (about 50 words) are cut to their first 64 tokens:
    the model has only 64 position embeddings and cannot read more.
    """
    inputs = processor(
        text=[query.lower()],
        padding="max_length",
        max_length=64,
        truncation=True,  # without this a >64-token query crashes the model
        return_tensors="pt",
    ).to(DEVICE)  # token ids stay integers; no fp16 cast here
    with torch.inference_mode():
        feats = model.get_text_features(**inputs).pooler_output
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats[0].float().cpu().numpy()


def embed_video(model, processor, path) -> tuple[list[float], np.ndarray]:
    """(times, vectors): one L2-normalised 768-d vector per second of video.

    Frames come from iter_frames (RGB, sequential decoding), in batches of
    BATCH_SIZE, plus one smaller batch at the end.
    """
    times: list[float] = []
    chunks: list[np.ndarray] = []
    batch: list[np.ndarray] = []
    for t_s, frame in iter_frames(path, fps=EMBED_FPS):
        times.append(t_s)
        batch.append(frame)
        if len(batch) == BATCH_SIZE:
            chunks.append(_embed_batch(model, processor, batch))
            batch = []
    if batch:
        chunks.append(_embed_batch(model, processor, batch))
    return times, np.concatenate(chunks)
