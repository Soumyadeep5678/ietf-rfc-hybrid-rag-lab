"""Pure-NumPy vector index builder and slim SQLite RAG store (zero torch/chromadb)."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import sqlite3
except ImportError:  # pragma: no cover - Cloud Run minimal python313 base image
    import sys

    import pysqlite3 as sqlite3  # type: ignore[no-redef]

    sys.modules["sqlite3"] = sqlite3

import numpy as np
from pydantic import BaseModel, ConfigDict

from knowledge.chunkers import Chunk

INDEX_PATH = Path(__file__).resolve().parent / "snapshots" / "rfc_index.sqlite"

_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:[-./][a-z0-9_]+)*")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "had",
        "will",
        "would",
        "could",
        "into",
        "such",
        "when",
        "where",
        "which",
        "their",
        "there",
        "they",
        "then",
        "than",
        "also",
        "only",
        "other",
        "some",
        "more",
        "most",
        "both",
        "each",
        "over",
        "under",
        "about",
        "after",
        "before",
        "between",
        "through",
        "during",
        "using",
        "used",
        "uses",
        "being",
        "because",
        "while",
        "very",
        "just",
        "even",
        "does",
        "did",
        "its",
        "his",
        "her",
        "our",
        "your",
        "any",
        "all",
        "per",
    }
)


def tokenize_for_embedding(text: str) -> list[str]:
    """Extract lowercase unigrams + domain bigrams preserving RFC numbers and params."""
    raw = text.lower()
    words = [tok for tok in _TOKEN_RE.findall(raw) if len(tok) >= 2 and tok not in _STOPWORDS]
    # Also emit stripped tokens split on _ or / or . so "code_challenge" matches "code challenge"
    extra: list[str] = []
    for tok in words:
        if any(sep in tok for sep in ("_", "-", "/", ".")):
            for part in re.split(r"[_\-/.]+", tok):
                if len(part) >= 2 and part not in _STOPWORDS:
                    extra.append(part)
    # Normalize "rfc 9700" -> "rfc9700"
    rfc_norm = [f"rfc{m.group(1)}" for m in re.finditer(r"\brfc\s+(\d{3,5})\b", raw)]
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + extra + rfc_norm + bigrams


class NumpyLSAModel:
    """Lightweight pure-NumPy TF-IDF + SVD dense embedder stored inside SQLite."""

    def __init__(
        self,
        vocab: dict[str, int],
        idf: np.ndarray,
        projection: np.ndarray,
        n_dims: int,
    ) -> None:
        self.vocab = vocab
        self.idf = idf.astype(np.float32)
        self.projection = projection.astype(np.float32)  # shape (V, D)
        self.n_dims = n_dims

    @classmethod
    def fit_transform(
        cls,
        texts: list[str],
        n_dims: int = 256,
        max_vocab: int = 4096,
    ) -> tuple[NumpyLSAModel, np.ndarray]:
        """Fit TF-IDF + Truncated SVD on corpus texts and return normalized float32 embeddings."""
        tokenized = [tokenize_for_embedding(t) for t in texts]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))

        # Keep terms that appear in at least 1 doc, preferring informative terms up to max_vocab
        most_common = [
            term for term, count in df.most_common(max_vocab * 2) if count <= max(3, int(len(texts) * 0.85))
        ][:max_vocab]
        vocab = {term: idx for idx, term in enumerate(most_common)}
        n_docs = len(texts)
        n_vocab = len(vocab)

        idf = np.zeros(n_vocab, dtype=np.float32)
        for term, idx in vocab.items():
            idf[idx] = float(math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0)

        tfidf = np.zeros((n_docs, n_vocab), dtype=np.float32)
        for row_idx, toks in enumerate(tokenized):
            tf = Counter(t for t in toks if t in vocab)
            for term, count in tf.items():
                col_idx = vocab[term]
                tfidf[row_idx, col_idx] = (1.0 + math.log(count)) * idf[col_idx]

        # Row-normalize TF-IDF before SVD for balanced document lengths
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        tfidf_norm = tfidf / norms

        actual_dims = min(n_dims, min(tfidf_norm.shape) - 1)
        if actual_dims < 8:
            actual_dims = min(tfidf_norm.shape)
        _, _, vt = np.linalg.svd(tfidf_norm, full_matrices=False)
        projection = vt[:actual_dims].T.astype(np.float32)  # (V, D)

        dense = tfidf_norm @ projection
        dense_norms = np.linalg.norm(dense, axis=1, keepdims=True)
        dense_norms[dense_norms == 0.0] = 1.0
        dense_normalized = (dense / dense_norms).astype(np.float32)
        model = cls(vocab=vocab, idf=idf, projection=projection, n_dims=actual_dims)
        return model, dense_normalized

    def encode_query(self, query: str) -> np.ndarray:
        """Project a single query string into normalized float32 LSA space."""
        toks = tokenize_for_embedding(query)
        tf = Counter(t for t in toks if t in self.vocab)
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for term, count in tf.items():
            idx = self.vocab[term]
            vec[idx] = (1.0 + math.log(count)) * self.idf[idx]
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        dense = vec @ self.projection
        d_norm = float(np.linalg.norm(dense))
        if d_norm > 0.0:
            dense /= d_norm
        return dense.astype(np.float32)

    def encode_query_sparse_terms(self, query: str) -> dict[str, float]:
        """Return IDF-weighted query terms for exact lexical boosting."""
        toks = tokenize_for_embedding(query)
        tf = Counter(t for t in toks if t in self.vocab)
        weights: dict[str, float] = {}
        for term, count in tf.items():
            idx = self.vocab[term]
            weights[term] = float((1.0 + math.log(count)) * self.idf[idx])
        return weights


class SearchResult(BaseModel):
    """Retrieved chunk paired with similarity score."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
    cosine_score: float
    lexical_score: float


def write_sqlite_index(
    chunks: list[Chunk],
    embeddings: np.ndarray,
    model_name: str,
    lsa_model: NumpyLSAModel,
    out_path: Path = INDEX_PATH,
    extra_embeddings: dict[str, np.ndarray] | None = None,
) -> Path:
    """Persist chunks, float32 embeddings, and lightweight LSA projection into SQLite."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    conn = sqlite3.connect(str(out_path))
    try:
        conn.execute(
            """
            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chunks (
                seq INTEGER PRIMARY KEY,
                chunk_id TEXT UNIQUE NOT NULL,
                rfc_number INTEGER NOT NULL,
                section_num TEXT NOT NULL,
                section_title TEXT NOT NULL,
                rfc_status TEXT NOT NULL,
                updated_by_json TEXT NOT NULL,
                obsoleted_by_json TEXT NOT NULL,
                bcp14_levels_json TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE lsa_artifacts (
                key TEXT PRIMARY KEY,
                blob BLOB NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE alt_embeddings (
                model_name TEXT NOT NULL,
                seq INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                PRIMARY KEY (model_name, seq)
            )
            """
        )

        meta = {
            "primary_model": model_name,
            "dims": str(embeddings.shape[1]),
            "chunk_count": str(len(chunks)),
            "built_at": str(int(time.time())),
        }
        conn.executemany("INSERT INTO metadata (key, value) VALUES (?, ?)", list(meta.items()))

        rows = []
        for seq, (chunk, emb) in enumerate(zip(chunks, embeddings, strict=True)):
            rows.append(
                (
                    seq,
                    chunk.chunk_id,
                    chunk.rfc_number,
                    chunk.section_num,
                    chunk.section_title,
                    chunk.rfc_status,
                    json.dumps(chunk.updated_by),
                    json.dumps(chunk.obsoleted_by),
                    json.dumps(chunk.bcp14_levels),
                    chunk.text,
                    emb.astype(np.float32).tobytes(),
                )
            )
        conn.executemany(
            """
            INSERT INTO chunks (
                seq, chunk_id, rfc_number, section_num, section_title,
                rfc_status, updated_by_json, obsoleted_by_json,
                bcp14_levels_json, text, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

        conn.executemany(
            "INSERT INTO lsa_artifacts (key, blob) VALUES (?, ?)",
            [
                ("vocab_json", json.dumps(lsa_model.vocab).encode("utf-8")),
                ("idf_f32", lsa_model.idf.astype(np.float32).tobytes()),
                ("projection_f32", lsa_model.projection.astype(np.float32).tobytes()),
                ("n_dims", str(lsa_model.n_dims).encode("utf-8")),
            ],
        )

        if extra_embeddings:
            alt_rows = []
            for alt_name, mat in extra_embeddings.items():
                for seq, vec in enumerate(mat):
                    alt_rows.append((alt_name, seq, vec.astype(np.float32).tobytes()))
            conn.executemany(
                "INSERT INTO alt_embeddings (model_name, seq, embedding) VALUES (?, ?, ?)",
                alt_rows,
            )

        conn.commit()
    finally:
        conn.close()
    return out_path


class RAGStore:
    """In-memory filtered cosine search store backed by static SQLite float32 index."""

    def __init__(self, index_path: Path = INDEX_PATH) -> None:
        self.index_path = index_path
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.model_name: str = ""
        self.dims: int = 0
        self.lsa_model: NumpyLSAModel | None = None
        self._chunk_tokens: list[set[str]] = []
        self._chunk_token_counts: list[Counter[str]] = []
        self.alt_embeddings: dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> None:
        """Load chunks, float32 vectors, and LSA projection into memory."""
        if not self.index_path.exists():
            raise FileNotFoundError(f"RAG index not found at {self.index_path}")

        conn = sqlite3.connect(str(self.index_path))
        try:
            meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
            self.model_name = meta.get("primary_model", "unknown")
            self.dims = int(meta.get("dims", "0"))

            rows = conn.execute(
                """
                SELECT chunk_id, rfc_number, section_num, section_title,
                       rfc_status, updated_by_json, obsoleted_by_json,
                       bcp14_levels_json, text, embedding
                FROM chunks
                ORDER BY seq ASC
                """
            ).fetchall()

            chunks: list[Chunk] = []
            vectors: list[np.ndarray] = []
            token_sets: list[set[str]] = []
            token_counts: list[Counter[str]] = []

            for row in rows:
                chunk = Chunk(
                    chunk_id=row[0],
                    rfc_number=int(row[1]),
                    section_num=row[2],
                    section_title=row[3],
                    rfc_status=row[4],
                    updated_by=json.loads(row[5]),
                    obsoleted_by=json.loads(row[6]),
                    bcp14_levels=json.loads(row[7]),
                    text=row[8],
                )
                chunks.append(chunk)
                vec = np.frombuffer(row[9], dtype=np.float32)
                vectors.append(vec)
                toks = tokenize_for_embedding(f"{chunk.section_title} {chunk.text}")
                token_sets.append(set(toks))
                token_counts.append(Counter(toks))

            self.chunks = chunks
            self._chunk_tokens = token_sets
            self._chunk_token_counts = token_counts
            if vectors:
                mat = np.vstack(vectors).astype(np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms[norms == 0.0] = 1.0
                self.embeddings = mat / norms
            else:
                self.embeddings = np.empty((0, 0), dtype=np.float32)

            lsa_rows = dict(conn.execute("SELECT key, blob FROM lsa_artifacts").fetchall())
            if lsa_rows:
                vocab = json.loads(lsa_rows["vocab_json"].decode("utf-8"))
                idf = np.frombuffer(lsa_rows["idf_f32"], dtype=np.float32)
                n_dims = int(lsa_rows["n_dims"].decode("utf-8"))
                proj_flat = np.frombuffer(lsa_rows["projection_f32"], dtype=np.float32)
                proj = proj_flat.reshape(len(vocab), n_dims)
                self.lsa_model = NumpyLSAModel(vocab=vocab, idf=idf, projection=proj, n_dims=n_dims)

            alt_models = [
                r[0] for r in conn.execute("SELECT DISTINCT model_name FROM alt_embeddings").fetchall()
            ]
            for alt_name in alt_models:
                alt_rows = conn.execute(
                    "SELECT embedding FROM alt_embeddings WHERE model_name = ? ORDER BY seq ASC",
                    (alt_name,),
                ).fetchall()
                if alt_rows:
                    alt_mat = np.vstack(
                        [np.frombuffer(r[0], dtype=np.float32) for r in alt_rows]
                    ).astype(np.float32)
                    a_norms = np.linalg.norm(alt_mat, axis=1, keepdims=True)
                    a_norms[a_norms == 0.0] = 1.0
                    self.alt_embeddings[alt_name] = alt_mat / a_norms
        finally:
            conn.close()

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def _is_active(self, chunk: Chunk) -> bool:
        """Exclude obsoleted/historic RFCs while retaining updated RFCs for drift detection."""
        if chunk.obsoleted_by:
            return False
        return chunk.rfc_status.upper() not in {"OBSOLETE", "HISTORIC"}

    def search_with_vector(
        self,
        query_vector: np.ndarray,
        query_text: str = "",
        active_only: bool = True,
        rfc_number: int | None = None,
        top_k: int = 5,
        matrix_override: np.ndarray | None = None,
    ) -> list[SearchResult]:
        """Exact filtered cosine search with optional lexical reciprocal fusion."""
        mat = matrix_override if matrix_override is not None else self.embeddings
        if mat.shape[0] == 0 or top_k <= 0:
            return []

        q_vec = query_vector.astype(np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            q_vec = q_vec / q_norm

        cosine_scores = mat @ q_vec
        term_weights = (
            self.lsa_model.encode_query_sparse_terms(query_text)
            if query_text and self.lsa_model is not None
            else {}
        )
        max_possible_lex = sum(term_weights.values()) or 1.0

        scored: list[SearchResult] = []
        for idx, chunk in enumerate(self.chunks):
            if active_only and not self._is_active(chunk):
                continue
            if rfc_number is not None and chunk.rfc_number != rfc_number:
                continue

            cos_s = float(cosine_scores[idx])
            lex_s = 0.0
            if term_weights:
                counts = self._chunk_token_counts[idx]
                matched = sum(
                    weight * (1.0 + 0.15 * min(counts[term], 4))
                    for term, weight in term_weights.items()
                    if counts[term] > 0
                )
                lex_s = matched / (max_possible_lex * 1.6)
                combined = 0.55 * cos_s + 0.45 * min(lex_s, 1.0)
            else:
                combined = cos_s

            scored.append(
                SearchResult(
                    chunk=chunk,
                    score=round(combined, 6),
                    cosine_score=round(cos_s, 6),
                    lexical_score=round(min(lex_s, 1.0), 6),
                )
            )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def search(
        self,
        query: str,
        active_only: bool = True,
        rfc_number: int | None = None,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Embed query using pure-NumPy LSA index and perform filtered cosine search."""
        if self.lsa_model is None:
            raise RuntimeError("RAGStore missing embedded LSA projection artifacts")
        q_vec = self.lsa_model.encode_query(query)
        return self.search_with_vector(
            query_vector=q_vec,
            query_text=query,
            active_only=active_only,
            rfc_number=rfc_number,
            top_k=top_k,
        )

    def get_sections(self, rfc_number: int, section_prefix: str) -> list[Chunk]:
        """Fetch chunks matching a specific RFC number and section prefix."""
        return [
            chunk
            for chunk in self.chunks
            if chunk.rfc_number == rfc_number
            and (
                chunk.section_num == section_prefix
                or chunk.section_num.startswith(f"{section_prefix}.")
            )
        ]


def build_default_index() -> dict[str, Any]:
    """Build static SQLite index from pinned RFC snapshots using winning section chunker."""
    from knowledge.chunkers import rfc_section_bcp14_chunker
    from knowledge.ingest_ietf import load_snapshots

    snapshots = load_snapshots()
    chunks = rfc_section_bcp14_chunker(snapshots, max_chars=1200)
    texts = [c.text for c in chunks]
    lsa_model, lsa_embeddings = NumpyLSAModel.fit_transform(texts, n_dims=256)

    out_path = write_sqlite_index(
        chunks=chunks,
        embeddings=lsa_embeddings,
        model_name="numpy-lsa-v1",
        lsa_model=lsa_model,
        out_path=INDEX_PATH,
    )
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 3)
    return {
        "index_path": str(out_path),
        "chunk_count": len(chunks),
        "dims": int(lsa_embeddings.shape[1]),
        "size_mb": size_mb,
        "model": "numpy-lsa-v1",
    }
