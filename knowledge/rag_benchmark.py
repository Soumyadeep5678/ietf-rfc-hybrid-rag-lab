"""Offline retrieval benchmark across 3 chunkers and embedding backends on 25 labeled queries."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from knowledge.chunkers import (
    Chunk,
    fixed_token_chunker,
    recursive_char_chunker,
    rfc_section_bcp14_chunker,
)
from knowledge.ingest_ietf import load_snapshots
from knowledge.rag_store import NumpyLSAModel, RAGStore, write_sqlite_index

REPORT_PATH = Path(__file__).resolve().parent.parent / "docs" / "rag_benchmark_report.md"
METRICS_PATH = Path(__file__).resolve().parent / "snapshots" / "benchmark_metrics.json"

BENCHMARK_QUERIES: list[dict[str, Any]] = [
    {"id": "q01", "query": "OAuth 2.0 implicit grant response type token vulnerability SHOULD NOT", "rfc": 9700, "section": "2.1.2"},
    {"id": "q02", "query": "resource owner password credentials grant MUST NOT be used", "rfc": 9700, "section": "2.4"},
    {"id": "q03", "query": "public clients MUST use PKCE authorization code injection", "rfc": 9700, "section": "2.1.1"},
    {"id": "q04", "query": "exact redirection URI matching Simple String Comparison", "rfc": 9700, "section": "4.1.3"},
    {"id": "q05", "query": "access token URI query parameter browser history MUST NOT", "rfc": 9700, "section": "4.3.2"},
    {"id": "q06", "query": "refresh token rotation sender-constrained risk assessment", "rfc": 9700, "section": "4.14.2"},
    {"id": "q07", "query": "307 redirect HTTP POST credentials leakage", "rfc": 9700, "section": "4.12"},
    {"id": "q08", "query": "PKCE downgrade attack code_verifier without code_challenge", "rfc": 9700, "section": "4.8.2"},
    {"id": "q09", "query": "CSRF state parameter authorization request", "rfc": 9700, "section": "4.7.1"},
    {"id": "q10", "query": "Referer header suppression Referrer Policy authorization response", "rfc": 9700, "section": "4.2.4"},
    {"id": "q11", "query": "native apps MUST NOT use embedded user-agents", "rfc": 8252, "section": "8.12"},
    {"id": "q12", "query": "loopback interface redirection http IP literal native apps", "rfc": 8252, "section": "7.3"},
    {"id": "q13", "query": "implicit grant authorization flow native apps NOT RECOMMENDED", "rfc": 8252, "section": "8.2"},
    {"id": "q14", "query": "PKCE code_challenge S256 BASE64URL SHA256", "rfc": 7636, "section": "4.2"},
    {"id": "q15", "query": "server verifies code_verifier before returning tokens", "rfc": 7636, "section": "4.6"},
    {"id": "q16", "query": "Bearer Authorization request header field scheme", "rfc": 6750, "section": "2.1"},
    {"id": "q17", "query": "bearer access token form-encoded body parameter", "rfc": 6750, "section": "2.2"},
    {"id": "q18", "query": "token revocation request token_type_hint", "rfc": 7009, "section": "2.1"},
    {"id": "q19", "query": "JWT aud audience claim MUST reject", "rfc": 7519, "section": "4.1.3"},
    {"id": "q20", "query": "JWT exp expiration time claim MUST NOT be accepted", "rfc": 7519, "section": "4.1.4"},
    {"id": "q21", "query": "well-known oauth-authorization-server metadata https", "rfc": 8414, "section": "3"},
    {"id": "q22", "query": "device authorization grant authorization_pending slow_down", "rfc": 8628, "section": "3.5"},
    {"id": "q23", "query": "resource parameter absolute URI MUST NOT include fragment", "rfc": 8707, "section": "2"},
    {"id": "q24", "query": "Request Object JAR JWT Claims authorization request parameters", "rfc": 9101, "section": "4"},
    {"id": "q25", "query": "RFC 6749 legacy implicit grant access token scripting JavaScript", "rfc": 6749, "section": "4.2"},
]


def _is_hit(chunk: Chunk, target_rfc: int, target_section: str) -> bool:
    if chunk.rfc_number != target_rfc:
        return False
    return chunk.section_num == target_section or chunk.section_num.startswith(f"{target_section}.")


def _evaluate_store(store: RAGStore, query_vectors: list[np.ndarray] | None = None) -> dict[str, Any]:
    r3_hits = 0
    r5_hits = 0
    mrr_sum = 0.0
    latencies_ms: list[float] = []

    for i, item in enumerate(BENCHMARK_QUERIES):
        t0 = time.perf_counter()
        if query_vectors is not None:
            results = store.search_with_vector(
                query_vector=query_vectors[i],
                query_text="",
                active_only=True,
                top_k=5,
            )
        else:
            results = store.search(item["query"], active_only=True, top_k=5)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        rank: int | None = None
        for r_idx, res in enumerate(results, start=1):
            if _is_hit(res.chunk, int(item["rfc"]), str(item["section"])):
                rank = r_idx
                break

        if rank is not None:
            if rank <= 3:
                r3_hits += 1
            if rank <= 5:
                r5_hits += 1
            mrr_sum += 1.0 / rank

    n = len(BENCHMARK_QUERIES)
    p95 = float(np.percentile(latencies_ms, 95))
    size_mb = store.index_path.stat().st_size / (1024 * 1024)
    return {
        "chunk_count": store.chunk_count,
        "recall_at_3": round(r3_hits / n, 4),
        "recall_at_5": round(r5_hits / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "index_size_mb": round(size_mb, 3),
        "p95_latency_ms": round(p95, 3),
    }


def _try_gemini_backend(chunks: list[Chunk]) -> dict[str, Any] | None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    from google import genai
    from google.genai import types

    model_name = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    client = genai.Client(api_key=api_key)
    texts = [c.text for c in chunks]
    doc_vecs: list[list[float]] = []
    for start in range(0, len(texts), 64):
        resp = client.models.embed_content(
            model=model_name,
            contents=texts[start : start + 64],
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        for e in resp.embeddings or []:
            doc_vecs.append(list(e.values or []))

    q_resp = client.models.embed_content(
        model=model_name,
        contents=[q["query"] for q in BENCHMARK_QUERIES],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    q_vecs = [np.asarray(e.values or [], dtype=np.float32) for e in q_resp.embeddings or []]
    mat = np.asarray(doc_vecs, dtype=np.float32)
    lsa_model, _ = NumpyLSAModel.fit_transform(texts, n_dims=128)
    with tempfile.TemporaryDirectory() as tmp:
        idx_path = Path(tmp) / "gemini_idx.sqlite"
        write_sqlite_index(chunks, mat, model_name, lsa_model, out_path=idx_path)
        store = RAGStore(idx_path)
        metrics = _evaluate_store(store, query_vectors=q_vecs)
        metrics["embedder"] = model_name
        return metrics


def _try_bge_backend(chunks: list[Chunk]) -> dict[str, Any] | None:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None

    try:
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    except Exception:
        return None

    texts = [c.text for c in chunks]
    mat = np.asarray(model.encode(texts, normalize_embeddings=True), dtype=np.float32)
    q_vecs = [
        np.asarray(v, dtype=np.float32)
        for v in model.encode([q["query"] for q in BENCHMARK_QUERIES], normalize_embeddings=True)
    ]
    lsa_model, _ = NumpyLSAModel.fit_transform(texts, n_dims=128)
    with tempfile.TemporaryDirectory() as tmp:
        idx_path = Path(tmp) / "bge_idx.sqlite"
        write_sqlite_index(chunks, mat, "BAAI/bge-small-en-v1.5", lsa_model, out_path=idx_path)
        store = RAGStore(idx_path)
        metrics = _evaluate_store(store, query_vectors=q_vecs)
        metrics["embedder"] = "BAAI/bge-small-en-v1.5"
        return metrics


def run_benchmark() -> dict[str, Any]:
    """Execute the offline retrieval benchmark and write JSON + Markdown report."""
    snapshots = load_snapshots()
    chunker_specs = [
        ("fixed_token_256_50", fixed_token_chunker(snapshots, chunk_size=256, overlap=50)),
        ("recursive_char_1000_150", recursive_char_chunker(snapshots, max_chars=1000, overlap=150)),
        ("rfc_section_bcp14", rfc_section_bcp14_chunker(snapshots, max_chars=1200)),
    ]

    results: list[dict[str, Any]] = []
    skipped_backends: list[dict[str, str]] = []

    gemini_available = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if not gemini_available:
        skipped_backends.append(
            {
                "embedder": "gemini-embedding-001",
                "reason": "GEMINI_API_KEY not set in environment; run again with key to populate live Gemini API column.",
            }
        )

    bge_tested = False
    for chunker_name, chunks in chunker_specs:
        texts = [c.text for c in chunks]
        # 1. Pure-NumPy LSA + lexical fusion (runtime zero-torch backend)
        lsa_model, lsa_mat = NumpyLSAModel.fit_transform(texts, n_dims=256)
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / f"{chunker_name}.sqlite"
            write_sqlite_index(chunks, lsa_mat, "numpy-lsa-v1", lsa_model, out_path=idx_path)
            store = RAGStore(idx_path)
            lsa_metrics = _evaluate_store(store)
            results.append({"chunker": chunker_name, "embedder": "numpy-lsa-v1", **lsa_metrics})

        # 2. Optional offline BAAI/bge-small-en-v1.5 (benchmark dependency group)
        bge_metrics = _try_bge_backend(chunks)
        if bge_metrics is not None:
            bge_tested = True
            results.append({"chunker": chunker_name, **bge_metrics})

        # 3. Optional live Gemini Embedding API
        gemini_metrics = _try_gemini_backend(chunks)
        if gemini_metrics is not None:
            results.append({"chunker": chunker_name, **gemini_metrics})

    if not bge_tested:
        skipped_backends.append(
            {
                "embedder": "BAAI/bge-small-en-v1.5",
                "reason": "Optional benchmark group (sentence-transformers / chromadb) not installed in current venv.",
            }
        )

    best_row = max(results, key=lambda r: (r["mrr"], r["recall_at_5"], r["recall_at_3"]))
    payload: dict[str, Any] = {
        "query_count": len(BENCHMARK_QUERIES),
        "corpus_rfcs": [int(s["rfc_number"]) for s in snapshots],
        "winner": best_row,
        "results": results,
        "skipped_backends": skipped_backends,
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_markdown_report(payload)
    return payload


def _write_markdown_report(payload: dict[str, Any]) -> None:
    lines = [
        "# RAG Retrieval & Spec-Drift Benchmark Report",
        "",
        f"Evaluated across **{payload['query_count']} labeled retrieval queries** spanning all "
        f"**{len(payload['corpus_rfcs'])} pinned IETF OAuth 2.0 / Security BCP RFCs**.",
        "",
        "## 1. Chunker × Embedding Matrix",
        "",
        "| Chunker | Embedder | Chunks | Recall@3 | Recall@5 | MRR | Index (MB) | p95 Latency (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["results"]:
        lines.append(
            f"| `{row['chunker']}` | `{row['embedder']}` | {row['chunk_count']} | "
            f"{row['recall_at_3']:.3f} | {row['recall_at_5']:.3f} | {row['mrr']:.3f} | "
            f"{row['index_size_mb']:.3f} | {row['p95_latency_ms']:.3f} |"
        )

    winner = payload["winner"]
    lines.extend(
        [
            "",
            f"**Selected Winner:** `{winner['chunker']}` + `{winner['embedder']}` "
            f"(MRR `{winner['mrr']:.3f}`, Recall@3 `{winner['recall_at_3']:.3f}`, "
            f"Recall@5 `{winner['recall_at_5']:.3f}`, Index `{winner['index_size_mb']:.3f} MB`, "
            f"p95 `{winner['p95_latency_ms']:.3f} ms`).",
            "",
        ]
    )

    if payload.get("skipped_backends"):
        lines.extend(["### Pending / Uninstalled Offline Backends", ""])
        for sk in payload["skipped_backends"]:
            lines.append(f"- **`{sk['embedder']}`**: {sk['reason']}")
        lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    payload = run_benchmark()
    print(f"Benchmark complete. Winner: {payload['winner']}")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
