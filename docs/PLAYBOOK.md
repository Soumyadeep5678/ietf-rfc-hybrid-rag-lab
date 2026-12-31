# Engineering Playbook — IETF Protocol Spec Drift & RFC Compliance Lab

## 1. Skill & Task Map

| Task | Primary Modules | Key Verification Command |
| :--- | :--- | :--- |
| Refresh pinned IETF snapshots | `knowledge/ingest_ietf.py`, `knowledge/snapshots/manifest.json` | `sha256sum -c knowledge/snapshots/checksums.sha256` |
| Rebuild SQLite float32 RAG index | `knowledge/chunkers.py`, `knowledge/build_index.py`, `knowledge/rag_store.py` | `uv run pytest tests/test_chunkers_and_rag.py` |
| Run offline retrieval benchmark | `knowledge/rag_benchmark.py`, `docs/rag_benchmark_report.md` | `uv run --isolated --group benchmark python -m knowledge.rag_benchmark` |
| Validate & regenerate OWL/SHACL graph | `knowledge/ontology/rfc_schema.ttl`, `knowledge/ontology/rfc_shapes.ttl`, `agent/ingestion_graph.py` | `uv run pytest tests/test_ontology_gates.py` |
| Test MCP chaos/SSRF resilience | `mcp_server/resilience.py`, `mcp_server/server.py` | `uv run pytest tests/test_mcp_resilience.py` |
| Evaluate Hybrid vs. Pure RAG | `evals/golden_dataset.json`, `evals/compare_modes.py`, `evals/triage.py` | `LLM_MODE=mock uv run pytest tests/test_agent_evals.py` |
| Security & ASGI gateway checks | `api/middleware.py`, `api/main.py`, `tests/test_security.py` | `uv run pytest tests/test_security.py` |
| Slim image build & CVE gate | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | `docker build -t ietf-rfc-lab:latest .` |

## 2. LangGraph Archetype Catalog

### Pipeline A — Offline 3-Gate Ontology Ingestion & Repair (`agent/ingestion_graph.py`)

```mermaid
flowchart LR
    A["extract_clauses"] --> B["rdf_syntax_gate (rdflib)"]
    B -->|pass| C["owl_consistency_gate (SPARQL)"]
    C -->|pass| D["shacl_shape_gate (pyshacl advanced=True)"]
    D -->|conforms & conf >= 0.75| E["END (rfc_data.ttl)"]
    B -->|fail, retries < 2| R["repair_turtle"]
    C -->|fail, retries < 2| R
    D -->|fail, retries < 2| R
    R --> B
    B -->|retries >= 2| Q["flag_for_expert_review (review_queue.json)"]
    C -->|retries >= 2| Q
    D -->|retries >= 2 or conf < 0.75| Q
```

### Pipeline B — Runtime Hybrid Query & Drift Reconciliation (`agent/query_graph.py`)

```mermaid
flowchart LR
    I["input_guard"] -->|safe| P["parse_spec_query"]
    I -->|blocked| END1["END (abstained=True)"]
    P --> R["parallel_retrieve (RAG + SPARQL)"]
    R -->|mode=hybrid| D["drift_reconciler (pure Python)"]
    R -->|mode=vector_only| S["synthesize_compliance_brief"]
    D --> S
    S --> V["grounding_verifier (pure Python)"]
    V -->|grounded| END2["END (ComplianceBrief)"]
    V -->|violation, retry 0| S
    V -->|violation, retry 1| END3["END (fail-closed abstain)"]
```

## 3. Offline Pipeline A Domain-Expert Review Workflow

1. Run `uv run python -m agent.ingestion_graph` after updating any RFC snapshot in `knowledge/snapshots/`.
2. Inspect `knowledge/review_queue.json` for tickets emitted by `flag_for_expert_review` (ambiguous conditional BCP-14 levels, partial supersessions, or exhausted repair retries).
3. Resolve each ticket by confirming the authoritative BCP-14 requirement level and supersession edge in `CURATED_CLAUSES` inside `agent/ingestion_graph.py` or adjusting `knowledge/ontology/rfc_shapes.ttl`.
4. Re-run `uv run pytest tests/test_ontology_gates.py` to confirm `conforms=True` on `knowledge/ontology/rfc_data.ttl`.

## 4. Deterministic 3-Way Fault Triage Guide (`evals/triage.py`)

When any case in `evals/golden_dataset.json` fails, `triage_failed_case` inspects per-node traces and assigns exactly one root-cause bucket:

| Bucket | Trigger Condition | First Action |
| :--- | :--- | :--- |
| **`TOOL`** | Any `ToolError` recorded (`CIRCUIT_OPEN`, `UPSTREAM_TIMEOUT`, `SSRF_BLOCKED`, or node exception). | Inspect `mcp_server/resilience.py`, circuit breaker state, or upstream availability. |
| **`DATA`** | Tools succeeded cleanly, but `expected_rfc` is absent from both `retrieved_chunks` and `reconciled_chunks`. | Check `knowledge/snapshots/`, chunking boundaries in `knowledge/chunkers.py`, or missing supersession edge in `knowledge/ontology/rfc_data.ttl`. |
| **`AGENT`** | Expected RFC evidence was present in context (or abstention was expected), yet guard, synthesis, or grounding verifier produced an incorrect verdict. | Inspect `TOPIC_RULES`/`input_guard` in `agent/query_graph.py`, `agent/llm.py`, or `agent/prompts.py`. |
