from __future__ import annotations

import io as _io
import sys

import numpy as np
import torch
from scipy.spatial.distance import cosine as cosine_distance
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE

_real_stderr = sys.stderr

_embed_model: SentenceTransformer | None = None


def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        sys.stderr = _io.StringIO()  
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
        sys.stderr = _real_stderr
    return _embed_model


def embed(texts: list[str]) -> torch.Tensor:
    return get_embed_model().encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    va = a.cpu().numpy().astype(np.float64)
    vb = b.cpu().numpy().astype(np.float64)
    try:
        return float(1.0 - cosine_distance(va, vb))
    except Exception:
        return 0.0
