"""Tests for RFC chunkers, BCP-14 boundary integrity, and slim SQLite RAGStore."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from knowledge.chunkers import (
    Chunk,
    fixed_token_chunker,
    recursive_char_chunker,
    rfc_section_bcp14_chunker,
)
from knowledge.ingest_ietf import load_snapshots
from knowledge.rag_store import INDEX_PATH, NumpyLSAModel, RAGStore, write_sqlite_index


def test_bcp14_sentence_integrity_and_breadcrumbs() -> None:
    snapshots = load_snapshots()
    chunks = rfc_section_bcp14_chunker(snapshots, max_chars=800)
    assert len(chunks) > 100

    # Verify breadcrumbs attach RFC number and section hierarchy
    implicit_chunks = [c for c in chunks if c.rfc_number == 9700 and c.section_num == "2.1.2"]
    assert implicit_chunks
    assert implicit_chunks[0].text.startswith("[RFC 9700 |")
    assert "§2.1.2" in implicit_chunks[0].text
    assert any("SHOULD NOT" in c.bcp14_levels for c in implicit_chunks)

    # Verify negated BCP-14 keyword "MUST NOT" is not misclassified as bare "MUST"
    ropc = next(c for c in chunks if c.rfc_number == 9700 and c.section_num == "2.4")
    assert "MUST NOT" in ropc.bcp14_levels

    # Verify no chunk ends mid-clause right after a BCP-14 keyword without sentence punctuation
    for chunk in chunks:
        body = chunk.text.split("\n", 1)[-1].strip()
        last_word = body.split()[-1] if body.split() else ""
        assert last_word not in {"MUST", "SHALL", "SHOULD", "NOT", "RECOMMENDED"}, (
            f"Broken BCP-14 sentence boundary in {chunk.chunk_id}: ...{body[-60:]}"
        )


def test_all_three_chunkers_emit_valid_chunks() -> None:
    snapshots = load_snapshots()[:2]
    fixed = fixed_token_chunker(snapshots, chunk_size=256, overlap=50)
    rec = recursive_char_chunker(snapshots, max_chars=1000, overlap=150)
    sec = rfc_section_bcp14_chunker(snapshots, max_chars=1200)
    assert len(fixed) > 0
    assert len(rec) > 0
    assert len(sec) > 0
    assert all(isinstance(c, Chunk) for c in sec)


def test_active_only_and_rfc_filtering(tmp_path: Path) -> None:
    synthetic_chunks = [
        Chunk(
            chunk_id="old-obsolete",
            rfc_number=5849,
            section_num="1",
            section_title="OAuth 1.0 Core",
            rfc_status="OBSOLETE",
            updated_by=[],
            obsoleted_by=[6749],
            bcp14_levels=["MUST"],
            text="OAuth 1.0 signature base string MUST be signed.",
        ),
        Chunk(
            chunk_id="active-updated",
            rfc_number=6749,
            section_num="4.2",
            section_title="Implicit Grant",
            rfc_status="PROPOSED STANDARD",
            updated_by=[8252, 9700],
            obsoleted_by=[],
            bcp14_levels=[],
            text="OAuth 2.0 implicit grant obtains access tokens in browser redirection.",
        ),
        Chunk(
            chunk_id="active-bcp",
            rfc_number=9700,
            section_num="2.1.2",
            section_title="Implicit Grant",
            rfc_status="BEST CURRENT PRACTICE",
            updated_by=[],
            obsoleted_by=[],
            bcp14_levels=["SHOULD NOT"],
            text="Clients SHOULD NOT use the implicit grant response type token.",
        ),
    ]
    lsa, mat = NumpyLSAModel.fit_transform([c.text for c in synthetic_chunks], n_dims=8)
    idx_file = tmp_path / "test_idx.sqlite"
    write_sqlite_index(synthetic_chunks, mat, "numpy-lsa-v1", lsa, out_path=idx_file)
    store = RAGStore(idx_file)

    active = store.search("OAuth implicit grant signature", active_only=True, top_k=5)
    assert all(r.chunk.rfc_number != 5849 for r in active)
    # RFC 6749 is updated (not obsoleted), so metadata is preserved for drift reconciliation.
    assert any(r.chunk.rfc_number == 6749 and 9700 in r.chunk.updated_by for r in active)

    including_obsolete = store.search("OAuth 1.0 signature base string", active_only=False, top_k=5)
    assert any(r.chunk.rfc_number == 5849 for r in including_obsolete)

    only_9700 = store.search("implicit grant", active_only=True, rfc_number=9700, top_k=5)
    assert len(only_9700) == 1
    assert only_9700[0].chunk.rfc_number == 9700


def test_committed_sqlite_index_loads_without_torch() -> None:
    store = RAGStore(INDEX_PATH)
    assert store.chunk_count > 100
    assert isinstance(store.embeddings, np.ndarray)
    hits = store.search("PKCE S256 public clients authorization code", active_only=True, top_k=5)
    assert hits
    assert any(h.chunk.rfc_number in {7636, 9700} for h in hits)
