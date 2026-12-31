"""CLI script to build the compact static SQLite + float32 NumPy RAG index."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from knowledge.chunkers import rfc_section_bcp14_chunker
from knowledge.ingest_ietf import load_snapshots
from knowledge.rag_store import INDEX_PATH, NumpyLSAModel, write_sqlite_index


def _maybe_embed_with_gemini(texts: list[str], api_key: str, model: str) -> np.ndarray:
    """Embed texts via Google GenAI embedding API in bounded batches."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    all_vecs: list[list[float]] = []
    batch_size = 64
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        resp = client.models.embed_content(
            model=model,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        for emb in resp.embeddings or []:
            values = list(emb.values or [])
            all_vecs.append(values)
    mat = np.asarray(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (mat / norms).astype(np.float32)


def build_index(out_path: Path = INDEX_PATH) -> dict[str, Any]:
    """Build static SQLite index with winning RFC-section BCP-14 chunker."""
    snapshots = load_snapshots()
    chunks = rfc_section_bcp14_chunker(snapshots, max_chars=1200)
    texts = [c.text for c in chunks]

    lsa_model, lsa_embeddings = NumpyLSAModel.fit_transform(texts, n_dims=256)
    primary_model = "numpy-lsa-v1"
    extra_embeddings: dict[str, np.ndarray] = {}

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_model = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    if gemini_key:
        gemini_mat = _maybe_embed_with_gemini(texts, gemini_key, gemini_model)
        extra_embeddings[gemini_model] = gemini_mat

    write_sqlite_index(
        chunks=chunks,
        embeddings=lsa_embeddings,
        model_name=primary_model,
        lsa_model=lsa_model,
        out_path=out_path,
        extra_embeddings=extra_embeddings or None,
    )
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 3)
    return {
        "index_path": str(out_path),
        "chunker": "rfc_section_bcp14_chunker",
        "primary_model": primary_model,
        "extra_models": list(extra_embeddings.keys()),
        "chunk_count": len(chunks),
        "dims": int(lsa_embeddings.shape[1]),
        "size_mb": size_mb,
    }


def main() -> None:
    stats = build_index()
    print(f"Built RAG index: {stats}")


if __name__ == "__main__":
    main()
