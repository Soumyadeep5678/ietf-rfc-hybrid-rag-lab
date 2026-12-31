# Project 3: IETF Protocol Spec Drift & RFC Compliance Hybrid-RAG Lab

A hardened, zero-`torch` Python hybrid-RAG system that detects OAuth 2.0 specification drift across **12 pinned IETF RFCs** (`6749`, `6750`, `6819`, `7009`, `7519`, `7636`, `8252`, `8414`, `8628`, `8707`, `9101`, `9700`) by pairing **OWL/RDF + SHACL-SPARQL lifecycle reasoning** with **BCP-14-safe section retrieval** and **deterministic grounding verification**.

## Architecture

- **Corpus & Integrity (`knowledge/ingest_ietf.py`)**: Deterministic cleaner fetching Datatracker JSON, RFC Editor JSON, and plain text into pinned snapshots verified by `knowledge/snapshots/checksums.sha256` (540 parsed sections, verified `updates` / `updated_by` / `obsoletes` arrays).
- **Chunking & Slim Vector Store (`knowledge/chunkers.py`, `knowledge/rag_store.py`)**: Three chunkers benchmarked offline across 25 queries. Winning `rfc_section_bcp14` chunker preserves hierarchical breadcrumbs and never splits mid-sentence on RFC 2119 / RFC 8174 keywords. Runtime vector store runs on pure NumPy + SQLite (`knowledge/snapshots/rfc_index.sqlite`, 879 chunks, 6.379 MB) with zero `torch`/`chromadb` imports.
- **OWL/RDF Ontology & SHACL-SPARQL (`knowledge/ontology/`, `agent/ingestion_graph.py`)**: Pipeline A validates Turtle through syntax, OWL consistency, and `pyshacl(..., advanced=True)` gates (blocking transitive `obsoletes+` cycles and older-obsoleting/updating-newer chronology violations), with a 2-retry repair loop and escalation to `knowledge/review_queue.json`.
- **Internal FastMCP Server (`mcp_server/server.py`, `mcp_server/resilience.py`)**: Four read-only tools protected by HTTPS host allowlisting (`datatracker.ietf.org`, `www.rfc-editor.org`), public-only DNS SSRF blocking, `follow_redirects=False` `Location` checks, 3-strike `CircuitBreaker`, `429 Retry-After` backoff, and 5s timeouts.
- **Hybrid LangGraph Query Agent (`agent/query_graph.py`, `agent/llm.py`)**: Input guard → query parser → concurrent RAG + parameterized SPARQL retrieval → pure-Python `drift_reconciler` (`SUPERSEDED_BY_RFC_XXXX` tags) → Gemini 2.5 Flash structured output (`ComplianceBrief`) / deterministic `MockLLMClient` → pure-Python `grounding_verifier` blocking hallucinated citations and silent `SHOULD` → `MUST` escalations.
- **FastAPI Gateway & Lab UI (`api/main.py`, `api/middleware.py`, `api/static/index.html`)**: Streaming 64 KB body limit (`413`), strict CSP/HSTS headers, allowlist CORS, sliding-window rate limiter (`429`), `X-Request-ID` propagation, and a zero-CDN side-by-side **Pure RAG vs. Hybrid Ontology** comparator UI.

## Key Measured Results

| Metric | Value | Source |
| :--- | :--- | :--- |
| Best chunker + embedder (25 queries) | `rfc_section_bcp14` + `BAAI/bge-small-en-v1.5` (`MRR 0.920`, `R@3 0.960`, `p95 3.859 ms`) | `docs/rag_benchmark_report.md` |
| Zero-torch runtime store (`numpy-lsa-v1`) | `R@3 0.960`, `R@5 1.000`, `MRR 0.910`, `6.379 MB`, `p95 8.458 ms` | `knowledge/snapshots/benchmark_metrics.json` |
| Spec-drift accuracy (`LLM_MODE=mock`, 12 traps) | **0.0%** (`vector_only`) → **100.0%** (`hybrid`, **+100.0 pp**) | `evals/compare_modes.py` |
| Overall golden eval (44 cases, `LLM_MODE=mock`) | **56.8%** (`vector_only`) → **100.0%** (`hybrid`, **+43.2 pp**) | `evals/compare_modes.py` |
| Validated RDF graph | 2,571 triples, 16 RFC nodes (12 corpus + 4 stubs), 32 normative clauses, 3 review tickets | `/api/v1/ontology/stats` |
| Container image & security scan | `132 MB` compressed OCI content size (`605 MB` unpacked), **0 Trivy HIGH/CRITICAL**, 0 Bandit issues | `Dockerfile`, CI workflow |

> **Verbatim BCP-14 nuance:** Unlike common summaries, `RFC 9700 §2.1.2` uses `SHOULD NOT` (with an `unless` mitigation clause) for the Implicit Grant, whereas `RFC 9700 §2.4` (ROPC) and `§4.3.2` (access token in URI query parameter) use `MUST NOT`. The grounding verifier enforces exact verbatim levels.

## Quickstart

```bash
# Install runtime + dev tools (no torch/chromadb)
uv sync --frozen --group dev

# Verify pinned RFC snapshots & run all quality gates
sha256sum -c knowledge/snapshots/checksums.sha256
uv run ruff check config knowledge agent mcp_server api evals tests
uv run mypy --strict config
uv run bandit -c pyproject.toml -r config knowledge agent mcp_server api evals
LLM_MODE=mock uv run pytest

# Start local Lab UI at http://localhost:8080
uv run uvicorn api.main:app --host 0.0.0.0 --port 8080

# Optional: run isolated offline BAAI/bge-small-en-v1.5 benchmark
uv run --isolated --group benchmark python -m knowledge.rag_benchmark

# Optional: run live Gemini Embedding + gemini-2.5-flash benchmark
GEMINI_API_KEY=... LLM_MODE=gemini uv run python -m knowledge.rag_benchmark
GEMINI_API_KEY=... LLM_MODE=gemini uv run python -m evals.compare_modes
```

## API Endpoints

- `GET /` — Side-by-side Spec Drift Lab UI
- `GET /healthz` — Liveness probe (`200`)
- `GET /readyz` — Readiness probe verifying loaded RDF triples and SQLite chunks
- `POST /api/v1/compliance/check` — Body: `{"query": "...", "mode": "hybrid" | "vector_only"}`
- `GET /api/v1/benchmarks` — Serves `knowledge/snapshots/benchmark_metrics.json`
- `GET /api/v1/ontology/stats` — Triple count, lifecycle edges, and `knowledge/review_queue.json`

## Documentation

- `docs/rag_benchmark_report.md` — Full chunker × embedder & head-to-head eval tables
- `docs/knowledge_placement_adr.md` — Ontology vs. RAG vs. Prompt ADR & open expert questions
- `docs/PLAYBOOK.md` — Skill map, LangGraph Pipeline A & B diagrams, and 3-way fault triage guide
- `docs/SECURITY.md` — OWASP Web & LLM Top 10 threat model mapped to exact tests

## Cloud Run OIDC Deployment

Build & run locally hardened with `docker compose up --build`. For production deployment, `.github/workflows/deploy-cloudrun.yml` authenticates via GitHub OIDC Workload Identity Federation, pushes to Artifact Registry, mounts `GEMINI_API_KEY` from Secret Manager, and deploys with `--min-instances=0 --max-instances=3 --memory=1Gi --timeout=60s`.
