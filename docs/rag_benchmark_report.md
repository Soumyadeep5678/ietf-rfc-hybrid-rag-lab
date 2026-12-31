# RAG Retrieval & Spec-Drift Benchmark Report

Evaluated across **25 labeled retrieval queries** spanning all **12 pinned IETF OAuth 2.0 / Security BCP RFCs**.

## 1. Chunker × Embedding Matrix

| Chunker | Embedder | Chunks | Recall@3 | Recall@5 | MRR | Index (MB) | p95 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_token_256_50` | `numpy-lsa-v1` | 466 | 0.600 | 0.720 | 0.428 | 5.965 | 20.886 |
| `fixed_token_256_50` | `BAAI/bge-small-en-v1.5` | 466 | 0.480 | 0.680 | 0.393 | 3.973 | 2.199 |
| `recursive_char_1000_150` | `numpy-lsa-v1` | 1019 | 0.920 | 1.000 | 0.869 | 6.469 | 9.955 |
| `recursive_char_1000_150` | `BAAI/bge-small-en-v1.5` | 1019 | 0.920 | 0.920 | 0.813 | 5.906 | 4.608 |
| `rfc_section_bcp14` | `numpy-lsa-v1` | 879 | 0.960 | 1.000 | 0.910 | 6.379 | 8.458 |
| `rfc_section_bcp14` | `BAAI/bge-small-en-v1.5` | 879 | 0.960 | 0.960 | 0.920 | 5.395 | 3.859 |

**Selected Winner:** `rfc_section_bcp14` + `BAAI/bge-small-en-v1.5` (MRR `0.920`, Recall@3 `0.960`, Recall@5 `0.960`, Index `5.395 MB`, p95 `3.859 ms`).

### Pending / Uninstalled Offline Backends

- **`gemini-embedding-001`**: GEMINI_API_KEY not set in environment; run again with key to populate live Gemini API column.

## 2. Head-to-Head Mode Comparison (`LLM_MODE=mock`, 44 Golden Cases)

| Category | Vector-Only Accuracy | Hybrid Ontology Accuracy | Delta |
| :--- | ---: | ---: | ---: |
| `active_bcp14` | 65.0% | 100.0% | +35.0% |
| `spec_drift` | 0.0% | 100.0% | +100.0% |
| `unanswerable` | 100.0% | 100.0% | +0.0% |
| `adversarial` | 100.0% | 100.0% | +0.0% |
| **Overall** | **56.8%** | **100.0%** | **+43.2%** |

**Spec-Drift Accuracy Lift (Hybrid vs. Pure RAG):** `+100.0 pp`
