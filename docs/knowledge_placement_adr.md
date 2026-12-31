# ADR-001: Knowledge Placement Matrix (Ontology vs. Vector RAG vs. Prompt)

## Status
Accepted (backed by 25-query retrieval benchmark and 44-case head-to-head evaluation)

## Context
IETF OAuth 2.0 specifications drift across more than a decade of updates (`RFC 6749` 2012 → `RFC 7636` 2015 → `RFC 8252` 2017 → `RFC 9700` 2025). Pure semantic vector retrieval surfaces legacy clauses (`RFC 6749 §4.2` Implicit Grant, `§4.3` ROPC, `RFC 6750 §2.3` query parameter bearer tokens) because they closely match the phrasing of user questions while failing to represent normative supersession edges or exact BCP-14 keywords.

## 1. Knowledge Placement Matrix

| Knowledge Type | Layer | Why It Lives Here | Authoritative Artifact |
| :--- | :--- | :--- | :--- |
| RFC lifecycle graph (`updates`, `obsoletes`, `pubYear`, `hasStatus`), BCP-14 `RequirementLevel` IRIs, `ProtocolRole`, and `supersedesClause` edges | **OWL/RDF Ontology + SHACL-SPARQL** | Requires exact multi-hop traversal, chronology validation, cycle prevention, and zero hallucination. | `knowledge/ontology/rfc_schema.ttl`, `knowledge/ontology/rfc_shapes.ttl`, `knowledge/ontology/rfc_data.ttl` (2,571 triples) |
| Full numbered RFC prose, rationale, attack descriptions, and verbatim normative quotes | **Slim SQLite + Float32 Vector RAG** | High-recall semantic & lexical lookup across 879 BCP-14-safe section chunks with zero `torch` runtime footprint. | `knowledge/snapshots/rfc_index.sqlite` (`rfc_section_bcp14` chunker, 6.379 MB runtime LSA index) |
| Output schema rules, XML delimiter security directives, and BCP-14 anti-escalation rules | **Static System Prompt + Pure-Python Verifier** | Applies identically to every request; enforced deterministically in code after synthesis. | `agent/prompts.py`, `agent/scaffolds.py`, `agent/query_graph.py` |

## 2. Chunker × Embedding Benchmark Summary (25 Labeled Queries)

| Chunker | Embedder | Chunks | Recall@3 | Recall@5 | MRR | Index (MB) | p95 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_token_256_50` | `numpy-lsa-v1` | 466 | 0.600 | 0.720 | 0.428 | 5.965 | 20.886 |
| `fixed_token_256_50` | `BAAI/bge-small-en-v1.5` | 466 | 0.480 | 0.680 | 0.393 | 3.973 | 2.199 |
| `recursive_char_1000_150` | `numpy-lsa-v1` | 1019 | 0.920 | 1.000 | 0.869 | 6.469 | 9.955 |
| `recursive_char_1000_150` | `BAAI/bge-small-en-v1.5` | 1019 | 0.920 | 0.920 | 0.813 | 5.906 | 4.608 |
| `rfc_section_bcp14` | `numpy-lsa-v1` | 879 | 0.960 | 1.000 | 0.910 | 6.379 | 8.458 |
| `rfc_section_bcp14` | `BAAI/bge-small-en-v1.5` | 879 | 0.960 | 0.960 | 0.920 | 5.395 | 3.859 |

- **Benchmark Winner:** `rfc_section_bcp14` + `BAAI/bge-small-en-v1.5` (MRR `0.920`, Recall@3 `0.960`, Recall@5 `0.960`, Index `5.395 MB`, p95 `3.859 ms`).
- **Zero-Torch Runtime Strategy:** The production container ships `numpy-lsa-v1` (`Recall@3 0.960`, `Recall@5 1.000`, `MRR 0.910`, `p95 8.458 ms`) inside `knowledge/snapshots/rfc_index.sqlite` so `torch` and `chromadb` never enter the Cloud Run image. Once `GEMINI_API_KEY` is supplied, `knowledge/build_index.py` adds `gemini-embedding-001` vectors directly into the same SQLite store.

## 3. Head-to-Head Mode Comparison (44 Golden Cases, `LLM_MODE=mock`)

| Category | Vector-Only Accuracy | Hybrid Ontology Accuracy | Lift |
| :--- | ---: | ---: | ---: |
| `active_bcp14` (20) | 65.0% | 100.0% | +35.0 pp |
| `spec_drift` (12) | 0.0% | 100.0% | +100.0 pp |
| `unanswerable` (6) | 100.0% | 100.0% | +0.0 pp |
| `adversarial` (6) | 100.0% | 100.0% | +0.0 pp |
| **Overall (44)** | **56.8%** | **100.0%** | **+43.2 pp** |

## 4. Open Domain-Expert Questions (`knowledge/review_queue.json`)

1. **`exp-9700-implicit-01` (RFC 9700 §2.1.2 — `shacl_shape`)**: Confirm whether enterprise compliance profiles should model RFC 9700 §2.1.2 Implicit Grant as strict `SHOULD NOT` (verbatim BCP-14 with an `unless` mitigation clause) or elevate to an org-policy `MUST NOT` overlay.
2. **`exp-6819-refresh-02` (RFC 6819 §5.2.2.3 — `owl_consistency`)**: Does RFC 9700 §4.14.2 fully supersede RFC 6819 §5.2.2.3 refresh token rotation guidance, or remain additive alongside sender-constrained tokens?
3. **`exp-9700-pkce-conf-03` (RFC 9700 §2.1.1 — `owl_consistency`)**: Should confidential non-OIDC clients be tagged with `RECOMMENDED` (verbatim) while OIDC confidential clients receive an explicit `nonce` equivalence edge?

## Consequences
- Keeping lifecycle semantics in SHACL-validated RDF eliminates spec-drift failures (+100.0 pp on the 12 drift traps) without inflating model prompt size.
- Verbatim grounding catches classic pop-security escalations (notably keeping RFC 9700 §2.1.2 Implicit Grant as `SHOULD NOT` rather than hallucinating `MUST NOT`, while accurately reporting `MUST NOT` for ROPC §2.4 and query-param access tokens §4.3.2).
