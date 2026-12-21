"""Chroma store for frame embeddings: the visual half of the index.

One persistent collection, `frames`, in data/index/chroma/. One entry per
embedded frame: id "<video_id>:<t>", the SigLIP 2 vector, and metadata
{video_id, t_s, camera} so searches can be filtered by video and time.
Contains only our own embeddings, never VIRAT ground truth.
"""

from pathlib import Path

import chromadb
import numpy as np

from vagent.ingest.events import camera_name
from vagent.ingest.virat import REPO_ROOT

CHROMA_DIR = REPO_ROOT / "data" / "index" / "chroma"
COLLECTION = "frames"


def get_collection(path: str | Path = CHROMA_DIR) -> chromadb.Collection:
    """Open (or create) the frames collection.

    Cosine distance, because the vectors are L2-normalised and SigLIP compares
    images and text by angle. embedding_function=None: we always pass our own
    vectors, and Chroma must never quietly embed text with its default model.
    """
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


def frame_id(video_id: str, t_s: float) -> str:
    """Unique id for one frame, e.g. VIRAT_S_000200_00_000100_000171:12.0"""
    return f"{video_id}:{t_s:.1f}"


def add_frames(
    collection: chromadb.Collection,
    video_id: str,
    times: list[float],
    vectors: np.ndarray,
) -> None:
    """Store one video's frame vectors.

    upsert, not add: re-running a video overwrites its entries instead of
    failing on duplicate ids, so indexing can safely be repeated.
    """
    camera = camera_name(video_id)
    collection.upsert(
        ids=[frame_id(video_id, t) for t in times],
        embeddings=vectors,
        metadatas=[{"video_id": video_id, "t_s": t, "camera": camera} for t in times],
    )


def search_frames(
    collection: chromadb.Collection,
    query_vector: np.ndarray,
    video_id: str | None = None,
    t_start: float | None = None,
    t_end: float | None = None,
    top_k: int = 8,
) -> list[dict]:
    """The top_k frames closest to a query vector: [{video_id, t_s, score}, ...].

    Takes a vector, not text, so this module never loads the model; the caller
    embeds the text with ingest.embed.embed_text first. Filters are optional.
    score = 1 - cosine distance, so higher is more similar. SigLIP scores are
    not probabilities: only the order of results means something.
    """
    conditions = []
    if video_id is not None:
        conditions.append({"video_id": video_id})
    if t_start is not None:
        conditions.append({"t_s": {"$gte": t_start}})
    if t_end is not None:
        conditions.append({"t_s": {"$lte": t_end}})
    # Chroma rejects an $and with fewer than two conditions.
    if not conditions:
        where = None
    elif len(conditions) == 1:
        where = conditions[0]
    else:
        where = {"$and": conditions}

    result = collection.query(
        query_embeddings=query_vector.reshape(1, -1),
        n_results=top_k,
        where=where,
        include=["metadatas", "distances"],
    )
    return [
        {"video_id": m["video_id"], "t_s": m["t_s"], "score": 1 - d}
        for m, d in zip(result["metadatas"][0], result["distances"][0])
    ]


def count_frames(collection: chromadb.Collection, video_id: str) -> int:
    """How many frames of this video are stored (0 if none)."""
    return len(collection.get(where={"video_id": video_id}, include=[])["ids"])
