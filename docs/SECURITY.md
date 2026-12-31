# Security Architecture & OWASP Threat Model

This document maps OWASP Web Top 10 and OWASP LLM Top 10 risks to the exact enforcing code symbols and automated verification tests in this repository.

## 1. OWASP Web Top 10 Controls

| Risk | Control Implementation | Automated Test Function |
| :--- | :--- | :--- |
| **A01: Broken Access Control / CORS** | Strict allowlist preflight & origin echo in `api/middleware.py` (`SecurityAndContextMiddleware`); wildcard `*` refused at boot in `config/settings.py` (`Settings.validate_production_invariants`). Internal MCP token verified in constant time via `mcp_server/auth.py` (`verify_internal_token`). | `tests/test_security.py::test_cors_allowlist_blocks_spoofed_origin`, `tests/test_config.py::test_prod_rejects_wildcard_cors`, `tests/test_mcp_resilience.py::test_internal_mcp_token_constant_time_check` |
| **A02: Cryptographic & Secret Hygiene** | Recursive secret scrubbing (`api_key`, `authorization`, `token`, `cookie`, `secret`, `password`, Bearer tokens, Google API keys) in `config/logging.py` (`scrub_secrets_processor`). Production boot refuses missing `GEMINI_API_KEY`. Cloud Run mounts secrets via Secret Manager (`--set-secrets`). | `tests/test_config.py::test_scrub_secrets_processor_redacts_nested_fields`, `tests/test_config.py::test_prod_rejects_missing_api_key` |
| **A03: Injection (SPARQL / XSS)** | Fixed SPARQL query strings with `initBindings` only in `knowledge/graph_store.py` (`GraphStore`); query guard blocks `DROP GRAPH`/`DELETE WHERE`/`<script>` in `agent/query_graph.py`; vanilla DOM `textContent` rendering only in `api/static/index.html`. | `tests/test_security.py::test_prompt_injection_and_sparql_injection_blocked`, `tests/test_ontology_gates.py::test_graph_store_parameterized_queries_and_injection_safety` |
| **A04: Insecure Design / DoS** | Streaming 64 KB ASGI request body cap rejecting both `Content-Length` and chunked overflows with HTTP `413` in `api/middleware.py` (`BodySizeLimitMiddleware`); per-IP sliding-window `429` limiter (`RateLimitMiddleware`). | `tests/test_security.py::test_oversized_content_length_and_chunked_payload_rejected_413`, `tests/test_security.py::test_rate_limit_enforces_429` |
| **A05: Security Misconfiguration** | Security headers (`Content-Security-Policy: default-src 'self'`, `Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`) in `api/middleware.py` (`SECURITY_HEADERS`). Non-root UID `10001` in `Dockerfile`. | `tests/test_security.py::test_healthz_readyz_and_security_headers` |
| **A06: Vulnerable Components** | Multi-stage slim image omits `torch`, `chromadb`, `pip`, `setuptools`, and `wheel`; CI runs `bandit`, `pip-audit`, and Trivy `HIGH`/`CRITICAL` CVE gate (`.github/workflows/ci.yml`). | CI `container-scan` job & `uv run bandit` |
| **A08: Data Integrity Failures** | Pinned IETF snapshots verified with SHA-256 (`knowledge/snapshots/checksums.sha256`); RDF/OWL/SHACL-SPARQL 3-gate validation rejects cycles and chronology inversions in `agent/ingestion_graph.py`. | `tests/test_ontology_gates.py::test_committed_rfc_data_conforms_to_shacl`, `tests/test_ontology_gates.py::test_shacl_sparql_rejects_transitive_obsolescence_cycle` |
| **A09: Security Logging & Monitoring** | JSON structured logs with `X-Request-ID` propagation bound via `contextvars` in `config/logging.py` (`bind_request_id`, `inject_request_id`). | `tests/test_config.py::test_request_id_context_and_json_output`, `tests/test_security.py::test_request_id_propagation` |
| **A10: Server-Side Request Forgery (SSRF)** | `mcp_server/resilience.py` (`assert_safe_url`) enforces HTTPS, exact host allowlist (`datatracker.ietf.org`, `www.rfc-editor.org`), no userinfo, DNS resolution blocking loopback/RFC1918/link-local (`169.254.169.254`), and `follow_redirects=False` inspecting `Location` headers. | `tests/test_mcp_resilience.py::test_redirect_302_to_metadata_endpoint_blocked_as_ssrf`, `tests/test_mcp_resilience.py::test_assert_safe_url_blocks_private_dns_and_bad_hosts`, `tests/test_mcp_resilience.py::test_fetch_ietf_validates_rfc_number_bounds` |

## 2. OWASP LLM Top 10 Controls

| Risk | Control Implementation | Automated Test Function |
| :--- | :--- | :--- |
| **LLM01: Prompt Injection** | Static system instruction in `agent/prompts.py` (`COMPLIANCE_SYSTEM_INSTRUCTION`) with zero untrusted f-string interpolation; HTML-escaped `<user_query>` and `<untrusted_rfc_text>` XML delimiters; `input_guard_node` in `agent/query_graph.py`. | `tests/test_security.py::test_prompt_injection_and_sparql_injection_blocked`, `tests/test_agent_evals.py::test_all_golden_cases_pass_in_hybrid_mode` |
| **LLM02: Insecure Output Handling** | Native Pydantic `response_schema=ComplianceBrief` in `agent/llm.py` (`GeminiLLMClient`); strict `extra="forbid"` schemas in `agent/scaffolds.py`; DOM `textContent` rendering in `api/static/index.html`. | `tests/test_agent_evals.py::test_all_golden_cases_pass_in_hybrid_mode` |
| **LLM04: Model Denial of Service** | `max_output_tokens=1024`, query length cap (`2000` chars), bounded `LANGGRAPH_RECURSION_LIMIT=12`, 3-strike `CircuitBreaker`, `429 Retry-After` backoff, and 5s `httpx.Timeout`. | `tests/test_mcp_resilience.py::test_sustained_503_trips_three_strike_circuit_breaker`, `tests/test_mcp_resilience.py::test_timeout_returns_typed_tool_error`, `tests/test_mcp_resilience.py::test_retry_after_429_recovers` |
| **LLM09: Overreliance / Hallucination** | Pure-Python `grounding_verifier_node` in `agent/query_graph.py` checks every cited RFC number, section, verbatim quote, and BCP-14 keyword (blocking silent `SHOULD` → `MUST` escalations); fails closed to `abstained=True`. | `tests/test_agent_evals.py::test_implicit_grant_head_to_head_drift_proof`, `tests/test_agent_evals.py::test_all_golden_cases_pass_in_hybrid_mode` |
| **LLM09 (Upstream Data Corruption)** | Malformed upstream JSON rejected as non-retryable `ToolError(code="MALFORMED_UPSTREAM_JSON")` in `mcp_server/resilience.py`. | `tests/test_mcp_resilience.py::test_malformed_json_returns_non_retryable_error` |

## 3. Production Boot Guards

When `APP_ENV=prod`, `config/settings.py` refuses to start if:
1. `LLM_MODE=mock`
2. `GEMINI_API_KEY` is missing or blank
3. `CORS_ORIGINS` is empty or contains `*`
