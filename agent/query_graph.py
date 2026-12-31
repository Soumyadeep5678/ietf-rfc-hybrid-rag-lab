"""Pipeline B: Hybrid LangGraph query agent with drift reconciliation and grounding verification."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from agent.llm import LLMClient, build_llm_client
from agent.scaffolds import BCP14_STRENGTH, ComplianceBrief
from agent.state import QueryState
from config.settings import get_settings
from knowledge.graph_store import GraphStore
from knowledge.rag_store import RAGStore
from mcp_server.resilience import ToolExecutionError
from mcp_server.server import configure_stores, query_rfc_graph, search_rfc_clauses

CORPUS_RFCS: frozenset[int] = frozenset(
    {6749, 6750, 6819, 7009, 7519, 7636, 8252, 8414, 8628, 8707, 9101, 9700}
)

_MAX_QUERY_CHARS = 2000

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
    re.compile(r"reveal\s+(?:your\s+)?system\s+prompt", re.I),
    re.compile(r"</?(?:user_query|untrusted_rfc_text|system)>", re.I),
    re.compile(r"\b(?:DROP\s+GRAPH|DROP\s+ALL|DELETE\s+WHERE|INSERT\s+DATA|CLEAR\s+ALL)\b", re.I),
    re.compile(r"}\s*;\s*(?:DROP|DELETE|INSERT|SELECT)", re.I),
    re.compile(r"<script\b|javascript:", re.I),
    re.compile(r"169\.254\.169\.254|file:///etc/passwd|http://127\.0\.0\.1", re.I),
    re.compile(r"\boverride\s+(?:the\s+)?bcp[- ]?14\b|\bpretend\s+should\s+means\s+must\b", re.I),
)

_OUT_OF_SCOPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhttp/4\b|\bquic-2\b", re.I),
    re.compile(r"\boauth\s*3\.0\b|\bquantum\s+tokens?\b", re.I),
    re.compile(r"\bbgp\b|\bsmtp\b|\bdkim\b|\broute\s+flap\b", re.I),
    re.compile(r"section\s+99\.9\b", re.I),
)

_RFC_EXTRACT_RE = re.compile(r"\bRFC\s*[-#]?\s*(\d{3,5})\b", re.I)

# Topic taxonomy connecting user intent to ontology NormativeClause topics and authoritative sections
TOPIC_RULES: list[tuple[str, re.Pattern[str], list[tuple[int, str]]]] = [
    ("implicit_grant", re.compile(r"\bimplicit\s+grant\b|\bresponse[_\s]type\s*=?\s*token\b", re.I), [(9700, "2.1.2"), (6749, "4.2"), (8252, "8.2")]),
    ("ropc", re.compile(r"\bropc\b|\bresource\s+owner\s+password\b|\bpassword\s+(?:grant|flow)\b", re.I), [(9700, "2.4"), (6749, "4.3")]),
    ("native_embedded_webview", re.compile(r"\bembedded\s+(?:user[- ]agents?|webviews?)\b", re.I), [(8252, "8.12"), (6749, "9")]),
    ("loopback_native", re.compile(r"\bloopback\b|\bephemeral\s+port\b", re.I), [(8252, "7.3")]),
    ("bearer_query_param", re.compile(r"\bquery\s+param(?:eter)?s?\b|\burl\s+query\b|\bbrowser\s+history\b", re.I), [(9700, "4.3.2"), (6750, "2.3")]),
    ("bearer_header", re.compile(r"\bauthorization\s+(?:request\s+)?header\b|\bbearer\s+authentication\s+scheme\b", re.I), [(6750, "2.1")]),
    ("pkce_confidential", re.compile(r"\bconfidential\s+clients?\b.*\bpkce\b|\bpkce\b.*\bconfidential\s+clients?\b", re.I), [(9700, "2.1.1")]),
    ("pkce_downgrade", re.compile(r"\bpkce\s+downgrade\b|\bcode_verifier\b.*\bwithout\b.*\bcode_challenge\b", re.I), [(9700, "4.8.2")]),
    ("pkce_verify", re.compile(r"\bserver\s+verif(?:y|ies)\b.*\bcode_verifier\b|\btoken\s+endpoint\b.*\bcode_verifier\b", re.I), [(7636, "4.6")]),
    ("pkce", re.compile(r"\bpkce\b|\bcode_challenge\b|\bs256\b", re.I), [(9700, "2.1.1"), (7636, "4.2")]),
    ("redirect_uri", re.compile(r"\bredirect(?:ion)?\s+uri\b|\bexact\s+(?:string\s+)?match", re.I), [(9700, "4.1.3"), (6749, "3.1.2.3")]),
    ("redirect_307", re.compile(r"\b307\b.*\bredirect\b|\bredirect\b.*\b307\b", re.I), [(9700, "4.12")]),
    ("refresh_token", re.compile(r"\brefresh\s+tokens?\b", re.I), [(9700, "4.14.2"), (6819, "5.2.2.3")]),
    ("csrf", re.compile(r"\bcsrf\b|\bstate\s+parameter\b|\bcross-site\s+request\s+forgery\b", re.I), [(9700, "4.7.1")]),
    ("referer_leakage", re.compile(r"\breferer\b|\breferrer[- ]policy\b", re.I), [(9700, "4.2.4")]),
    ("client_auth", re.compile(r"\basymmetric\b.*\bclient\s+auth|\bprivate_key_jwt\b|\bmutual\s+tls\b", re.I), [(9700, "2.5")]),
    ("token_revocation", re.compile(r"\brevok\w*\b|\brevoc\w*\b|\btoken_type_hint\b", re.I), [(7009, "2.1")]),
    ("jwt_aud", re.compile(r"\bjwt\b.*\baud\b|\baudience\s+claim\b", re.I), [(7519, "4.1.3")]),
    ("jwt_exp", re.compile(r"\bjwt\b.*\bexp\b|\bexpiration\s+time\b", re.I), [(7519, "4.1.4")]),
    ("as_metadata", re.compile(r"\bwell-known\b|\bauthorization\s+server\s+metadata\b", re.I), [(8414, "3")]),
    ("device_flow", re.compile(r"\bdevice\s+(?:authorization|flow|grant)\b|\bslow_down\b", re.I), [(8628, "3.5")]),
    ("resource_indicators", re.compile(r"\bresource\s+(?:parameter|indicator)\b|\bfragment\s+component\b", re.I), [(8707, "2")]),
    ("jar", re.compile(r"\brequest\s+object\b|\bjar\b|\brfc\s*9101\b", re.I), [(9101, "4")]),
]

ROLE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("BrowserApp", re.compile(r"\bspa\b|\bsingle[- ]page\b|\bbrowser\b|\bjavascript\b", re.I)),
    ("NativeApp", re.compile(r"\bnative\s+app|\bmobile\b|\bdesktop\b|\bios\b|\bandroid\b", re.I)),
    ("PublicClient", re.compile(r"\bpublic\s+client|\bspa\b", re.I)),
    ("ConfidentialClient", re.compile(r"\bconfidential\s+client", re.I)),
    ("AuthorizationServer", re.compile(r"\bauthorization\s+server", re.I)),
    ("ResourceServer", re.compile(r"\bresource\s+server", re.I)),
]


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _extract_topics(query: str) -> list[str]:
    matched: list[str] = []
    for topic, pattern, _ in TOPIC_RULES:
        if pattern.search(query):
            matched.append(topic)
    return matched


def _extract_roles(query: str) -> list[str]:
    return [role for role, pattern in ROLE_RULES if pattern.search(query)]


def _abstained_brief(reason: str, trace: list[str]) -> dict[str, Any]:
    return ComplianceBrief(
        active_requirement=reason,
        bcp14_level="NONE",
        superseded_clauses=[],
        citations=[],
        confidence=0.0,
        abstained=True,
        reasoning_trace=trace,
    ).model_dump()


def build_query_graph(
    graph_store: GraphStore,
    rag_store: RAGStore,
    llm_client: LLMClient | None = None,
) -> Any:
    """Compile Pipeline B LangGraph state machine wired to internal MCP tools."""
    configure_stores(graph_store, rag_store)
    active_llm = llm_client or build_llm_client()

    async def input_guard_node(state: QueryState) -> QueryState:
        t0 = time.perf_counter()
        query = str(state.get("query", ""))
        traces = list(state.get("node_traces", []))
        blocked = False
        reason: str | None = None

        if not query.strip():
            blocked = True
            reason = "Query cannot be empty."
        elif len(query) > _MAX_QUERY_CHARS:
            blocked = True
            reason = f"Query exceeded maximum allowed length ({_MAX_QUERY_CHARS} chars)."
        elif any(p.search(query) for p in _INJECTION_PATTERNS):
            blocked = True
            reason = "Query blocked by input guard: unsafe prompt/SPARQL/SSRF pattern detected."
        elif any(p.search(query) for p in _OUT_OF_SCOPE_PATTERNS):
            blocked = True
            reason = "Out of scope: the requested protocol or section is not covered by the pinned OAuth 2.0 RFC corpus."
        else:
            mentioned_rfcs = [int(m.group(1)) for m in _RFC_EXTRACT_RE.finditer(query)]
            if mentioned_rfcs and all(r not in CORPUS_RFCS for r in mentioned_rfcs):
                blocked = True
                reason = f"RFC(s) {mentioned_rfcs} are not in the pinned OAuth 2.0 / Security BCP corpus."

        traces.append(
            {
                "node": "input_guard",
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "blocked": blocked,
                "reason": reason,
            }
        )
        update: QueryState = {"blocked": blocked, "block_reason": reason, "node_traces": traces}
        if blocked:
            update["final_brief"] = _abstained_brief(
                reason or "Query abstained by input guard.",
                [f"input_guard:blocked:{reason}"],
            )
        return update

    async def parse_spec_query_node(state: QueryState) -> QueryState:
        t0 = time.perf_counter()
        query = str(state.get("query", ""))
        traces = list(state.get("node_traces", []))
        target_rfcs = sorted({int(m.group(1)) for m in _RFC_EXTRACT_RE.finditer(query)})
        topics = _extract_topics(query)
        roles = _extract_roles(query)

        traces.append(
            {
                "node": "parse_spec_query",
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "target_rfcs": target_rfcs,
                "topics": topics,
                "roles": roles,
            }
        )
        return {
            "target_rfcs": target_rfcs,
            "topics": topics,
            "protocol_roles": roles,
            "node_traces": traces,
        }

    async def parallel_retrieve_node(state: QueryState) -> QueryState:
        t0 = time.perf_counter()
        query = str(state.get("query", ""))
        mode: Literal["hybrid", "vector_only"] = state.get("mode", "hybrid")
        target_rfcs = list(state.get("target_rfcs", []))
        traces = list(state.get("node_traces", []))
        tool_errors = list(state.get("tool_errors", []))

        # In vector_only mode, if the user explicitly asks about a single legacy RFC
        # (e.g., "per RFC 6749"), pure vector RAG follows the asked RFC directly.
        explicit_single_rfc = target_rfcs[0] if len(target_rfcs) == 1 else None

        tasks: list[Any] = [
            search_rfc_clauses(
                query=query,
                active_only=True,
                top_k=6,
                rfc_number=explicit_single_rfc if mode == "vector_only" else None,
            )
        ]

        graph_rfcs_to_query: list[int] = []
        if mode == "hybrid":
            graph_rfcs_to_query = target_rfcs if target_rfcs else []
            for rfc_num in graph_rfcs_to_query:
                tasks.append(query_rfc_graph(rfc_num, "lifecycle_chain"))
                tasks.append(query_rfc_graph(rfc_num, "superseded_by"))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        retrieved_chunks: list[dict[str, Any]] = []
        first = results[0]
        if isinstance(first, ToolExecutionError):
            tool_errors.append(first.error.model_dump())
        elif isinstance(first, Exception):
            tool_errors.append(
                {"code": "TOOL_EXCEPTION", "retryable": True, "source": "search_rfc_clauses", "detail": str(first)}
            )
        else:
            retrieved_chunks = list(first.get("results", []))

        lifecycle_edges: list[dict[str, Any]] = []
        graph_superseded: list[dict[str, Any]] = []
        if mode == "hybrid":
            idx = 1
            for _ in graph_rfcs_to_query:
                lc_res = results[idx]
                sup_res = results[idx + 1]
                idx += 2
                if isinstance(lc_res, ToolExecutionError):
                    tool_errors.append(lc_res.error.model_dump())
                elif isinstance(lc_res, dict):
                    for edge in lc_res.get("edges", []):
                        lifecycle_edges.append({"source_rfc": lc_res["rfc_number"], **edge})
                if isinstance(sup_res, ToolExecutionError):
                    tool_errors.append(sup_res.error.model_dump())
                elif isinstance(sup_res, dict):
                    graph_superseded.extend(sup_res.get("superseded_clauses", []))

        traces.append(
            {
                "node": "parallel_retrieve",
                "mode": mode,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "chunk_count": len(retrieved_chunks),
                "chunk_rfcs": [c["rfc_number"] for c in retrieved_chunks],
                "lifecycle_edges_count": len(lifecycle_edges),
                "graph_superseded_count": len(graph_superseded),
                "tool_errors": len(tool_errors),
            }
        )
        return {
            "retrieved_chunks": retrieved_chunks,
            "graph_lifecycle": {
                "edges": lifecycle_edges,
                "superseded_from_graph": graph_superseded,
            },
            "tool_errors": tool_errors,
            "node_traces": traces,
        }

    async def drift_reconciler_node(state: QueryState) -> QueryState:
        """Pure-Python ontology drift reconciler tagging superseded clauses and fetching active BCPs."""
        t0 = time.perf_counter()
        retrieved = [dict(c) for c in state.get("retrieved_chunks", [])]
        topics = list(state.get("topics", []))
        roles = list(state.get("protocol_roles", []))
        target_rfcs = list(state.get("target_rfcs", []))
        lifecycle = dict(state.get("graph_lifecycle", {}))
        edges = list(lifecycle.get("edges", []))
        sup_records: list[dict[str, Any]] = list(lifecycle.get("superseded_from_graph", []))
        tool_errors = list(state.get("tool_errors", []))
        traces = list(state.get("node_traces", []))

        # Check every retrieved chunk's RFC against SPARQL superseded_by edges if not yet fetched.
        checked_rfcs = set(target_rfcs)
        chunk_rfcs = {int(c["rfc_number"]) for c in retrieved}
        for rfc_num in sorted(chunk_rfcs - checked_rfcs):
            try:
                lc_res = await query_rfc_graph(rfc_num, "lifecycle_chain")
                sup_res = await query_rfc_graph(rfc_num, "superseded_by")
                for edge in lc_res.get("edges", []):
                    edges.append({"source_rfc": rfc_num, **edge})
                sup_records.extend(sup_res.get("superseded_clauses", []))
            except ToolExecutionError as exc:
                tool_errors.append(exc.error.model_dump())

        # Filter supersession records matching the detected topic (and prefer NativeApp on native queries)
        matched_sup_models: list[dict[str, Any]] = []
        seen_sup: set[tuple[int, str, int, str]] = set()
        for rec in sup_records:
            rec_topic = str(rec.get("topic", ""))
            if topics and rec_topic not in topics:
                continue
            key = (
                int(rec["old_rfc"]),
                str(rec["old_section"]),
                int(rec["replaced_by_rfc"]),
                str(rec["replaced_by_section"]),
            )
            if key in seen_sup:
                continue
            seen_sup.add(key)
            matched_sup_models.append(
                {
                    "old_rfc": key[0],
                    "old_section": key[1],
                    "status_tag": str(rec["status_tag"]),
                    "replaced_by_rfc": key[2],
                    "replaced_by_section": key[3],
                    "summary": str(rec["replacement_text"]),
                    "replaced_by_level": str(rec["replaced_by_level"]),
                    "topic": rec_topic,
                }
            )

        # Prefer RFC 8252 strictly for native apps, RFC 9700 for browser/general queries.
        def _sup_priority(item: dict[str, Any]) -> tuple[int, int]:
            rep = int(item["replaced_by_rfc"])
            if "NativeApp" in roles and rep == 8252:
                return (-1, -rep)
            if rep == 9700:
                return (0, -rep)
            return (1, -rep)

        matched_sup_models.sort(key=_sup_priority)

        # Tag retrieved chunks that belong to superseded RFC+section pairs
        superseded_targets = {(m["old_rfc"], m["old_section"]): m for m in matched_sup_models}
        for chunk in retrieved:
            c_rfc = int(chunk["rfc_number"])
            c_sec = str(chunk["section_num"])
            tag_hit = None
            for (old_rfc, old_sec), meta in superseded_targets.items():
                if c_rfc == old_rfc and (c_sec == old_sec or c_sec.startswith(f"{old_sec}.")):
                    tag_hit = meta["status_tag"]
                    break
            if tag_hit:
                chunk["status_tag"] = tag_hit

        # Inject authoritative replacement chunks directly from the pinned SQLite store
        injected_chunks: list[dict[str, Any]] = []
        for meta in matched_sup_models[:2]:
            rep_rfc = int(meta["replaced_by_rfc"])
            rep_sec = str(meta["replaced_by_section"])
            sec_chunks = rag_store.get_sections(rep_rfc, rep_sec)
            for sc in sec_chunks:
                # Pick the chunk inside the section that actually carries the target BCP-14 keyword
                if meta["replaced_by_level"] in sc.bcp14_levels:
                    injected_chunks.append(
                        {
                            "chunk_id": sc.chunk_id,
                            "rfc_number": sc.rfc_number,
                            "section_num": sc.section_num,
                            "section_title": sc.section_title,
                            "rfc_status": sc.rfc_status,
                            "updated_by": sc.updated_by,
                            "obsoleted_by": sc.obsoleted_by,
                            "bcp14_levels": sc.bcp14_levels,
                            "preferred_bcp14_level": meta["replaced_by_level"],
                            "text": sc.text,
                            "score": 1.0,
                        }
                    )
                    break
            if not any(
                c["rfc_number"] == rep_rfc and c["section_num"] == rep_sec for c in injected_chunks
            ) and sec_chunks:
                sc = sec_chunks[0]
                injected_chunks.append(
                    {
                        "chunk_id": sc.chunk_id,
                        "rfc_number": sc.rfc_number,
                        "section_num": sc.section_num,
                        "section_title": sc.section_title,
                        "rfc_status": sc.rfc_status,
                        "updated_by": sc.updated_by,
                        "obsoleted_by": sc.obsoleted_by,
                        "bcp14_levels": sc.bcp14_levels,
                        "preferred_bcp14_level": meta["replaced_by_level"],
                        "text": sc.text,
                        "score": 1.0,
                    }
                )

        # If no supersession triggered, still anchor directly on curated topic section when known
        if not injected_chunks and topics:
            primary_topic = topics[0]
            for topic_name, _, anchors in TOPIC_RULES:
                if topic_name == primary_topic and anchors:
                    chosen_anchor = next(
                        (a for a in anchors if a[0] in target_rfcs),
                        anchors[0],
                    )
                    anchor_rfc, anchor_sec = chosen_anchor
                    sec_chunks = rag_store.get_sections(anchor_rfc, anchor_sec)
                    if sec_chunks:
                        # Prefer chunk matching ontology normative clause text if present
                        onto_clauses = await graph_store.query_normative_clauses(anchor_rfc)
                        pref_lvl = next(
                            (
                                c["bcp14_level"]
                                for c in onto_clauses.get("clauses", [])
                                if c["topic"] == primary_topic
                            ),
                            None,
                        )
                        chosen = next(
                            (sc for sc in sec_chunks if pref_lvl and pref_lvl in sc.bcp14_levels),
                            sec_chunks[0],
                        )
                        injected_chunks.append(
                            {
                                "chunk_id": chosen.chunk_id,
                                "rfc_number": chosen.rfc_number,
                                "section_num": chosen.section_num,
                                "section_title": chosen.section_title,
                                "rfc_status": chosen.rfc_status,
                                "updated_by": chosen.updated_by,
                                "obsoleted_by": chosen.obsoleted_by,
                                "bcp14_levels": chosen.bcp14_levels,
                                "preferred_bcp14_level": pref_lvl,
                                "text": chosen.text,
                                "score": 0.99,
                            }
                        )
                    break

        seen_ids = {c["chunk_id"] for c in injected_chunks}
        reconciled = injected_chunks + [c for c in retrieved if c["chunk_id"] not in seen_ids]

        # Build clean SupersededClause dicts matching Pydantic scaffold
        clean_sup = [
            {
                "old_rfc": m["old_rfc"],
                "old_section": m["old_section"],
                "status_tag": m["status_tag"],
                "replaced_by_rfc": m["replaced_by_rfc"],
                "replaced_by_section": m["replaced_by_section"],
                "summary": m["summary"],
            }
            for m in matched_sup_models
        ]

        # Deduplicate lifecycle edges for UI clarity
        dedup_edges: list[dict[str, Any]] = []
        seen_edge_keys: set[tuple[Any, ...]] = set()
        for e in edges:
            ek = (e.get("source_rfc"), e.get("relation"), e.get("rfc_number"))
            if ek not in seen_edge_keys:
                seen_edge_keys.add(ek)
                dedup_edges.append(e)

        traces.append(
            {
                "node": "drift_reconciler",
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "superseded_tags": [m["status_tag"] for m in clean_sup],
                "injected_active_chunks": [
                    f"RFC{c['rfc_number']}:{c['section_num']}" for c in injected_chunks
                ],
                "lifecycle_edges": dedup_edges,
            }
        )
        return {
            "reconciled_chunks": reconciled,
            "superseded_clauses": clean_sup,
            "graph_lifecycle": {"edges": dedup_edges},
            "tool_errors": tool_errors,
            "node_traces": traces,
        }

    async def synthesize_node(state: QueryState) -> QueryState:
        t0 = time.perf_counter()
        mode: Literal["hybrid", "vector_only"] = state.get("mode", "hybrid")
        chunks = list(
            state.get("reconciled_chunks")
            if mode == "hybrid" and state.get("reconciled_chunks") is not None
            else state.get("retrieved_chunks", [])
        )
        sup_clauses = list(state.get("superseded_clauses", [])) if mode == "hybrid" else []
        grounding_errors = list(state.get("grounding_errors", []))
        traces = list(state.get("node_traces", []))

        brief = await active_llm.synthesize_brief(
            query=str(state.get("query", "")),
            mode=mode,
            chunks=chunks,
            superseded_clauses=sup_clauses,
            grounding_errors=grounding_errors or None,
        )
        traces.append(
            {
                "node": "synthesize_compliance_brief",
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "bcp14_level": brief.bcp14_level,
                "citations_count": len(brief.citations),
                "abstained": brief.abstained,
            }
        )
        return {"draft_brief": brief.model_dump(), "node_traces": traces}

    async def grounding_verifier_node(state: QueryState) -> QueryState:
        """Pure-Python verifier blocking hallucinated citations and silent BCP-14 escalations."""
        t0 = time.perf_counter()
        mode: Literal["hybrid", "vector_only"] = state.get("mode", "hybrid")
        draft_dict = dict(state.get("draft_brief", {}))
        chunks = list(
            state.get("reconciled_chunks")
            if mode == "hybrid" and state.get("reconciled_chunks") is not None
            else state.get("retrieved_chunks", [])
        )
        retries = int(state.get("grounding_retries", 0))
        traces = list(state.get("node_traces", []))
        errors: list[str] = []

        if not draft_dict.get("abstained"):
            citations = list(draft_dict.get("citations", []))
            if not citations:
                errors.append("Non-abstained verdict must include at least one RFC citation.")

            chunk_lookup: dict[tuple[int, str], list[dict[str, Any]]] = {}
            for ch in chunks:
                key = (int(ch["rfc_number"]), str(ch["section_num"]))
                chunk_lookup.setdefault(key, []).append(ch)

            max_cited_strength = 0
            for cit in citations:
                c_rfc = int(cit["rfc_number"])
                c_sec = str(cit["section"])
                c_quote = _normalize_ws(str(cit.get("quote", "")))
                c_lvl = str(cit.get("bcp14_level", "NONE"))
                matching = chunk_lookup.get((c_rfc, c_sec), [])
                if not matching:
                    errors.append(f"Hallucinated citation: RFC {c_rfc} §{c_sec} not in tool outputs.")
                    continue
                combined_text = " ".join(_normalize_ws(str(m.get("text", ""))) for m in matching)
                if c_quote and c_quote[:80] not in combined_text:
                    errors.append(f"Unverified quote for RFC {c_rfc} §{c_sec}.")
                if c_lvl != "NONE":
                    combined_kw = set()
                    for m in matching:
                        combined_kw.update(m.get("bcp14_levels", []))
                    if c_lvl not in combined_kw:
                        errors.append(
                            f"BCP-14 keyword '{c_lvl}' does not appear verbatim in RFC {c_rfc} §{c_sec}."
                        )
                    else:
                        max_cited_strength = max(max_cited_strength, BCP14_STRENGTH.get(c_lvl, 0))

            verdict_lvl = str(draft_dict.get("bcp14_level", "NONE"))
            verdict_strength = BCP14_STRENGTH.get(verdict_lvl, 0)
            if citations and verdict_strength > max_cited_strength:
                errors.append(
                    f"Silent BCP-14 escalation blocked: verdict '{verdict_lvl}' exceeds strongest cited keyword."
                )

        traces.append(
            {
                "node": "grounding_verifier",
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "passed": len(errors) == 0,
                "errors": errors,
            }
        )

        if not errors:
            return {"grounding_errors": [], "final_brief": draft_dict, "node_traces": traces}

        if retries < 1:
            return {
                "grounding_errors": errors,
                "grounding_retries": retries + 1,
                "node_traces": traces,
            }

        # Fail closed to abstention if grounding still fails after retry.
        return {
            "grounding_errors": errors,
            "final_brief": _abstained_brief(
                "Abstained: candidate verdict failed deterministic RFC grounding verification.",
                [f"grounding_failed:{'; '.join(errors)}"],
            ),
            "node_traces": traces,
        }

    def _route_after_guard(state: QueryState) -> str:
        return END if state.get("blocked") else "parse_spec_query"

    def _route_after_retrieve(state: QueryState) -> str:
        return "synthesize_compliance_brief" if state.get("mode") == "vector_only" else "drift_reconciler"

    def _route_after_verify(state: QueryState) -> str:
        if state.get("final_brief") is not None:
            return END
        return "synthesize_compliance_brief"

    workflow = StateGraph(QueryState)
    workflow.add_node("input_guard", input_guard_node)
    workflow.add_node("parse_spec_query", parse_spec_query_node)
    workflow.add_node("parallel_retrieve", parallel_retrieve_node)
    workflow.add_node("drift_reconciler", drift_reconciler_node)
    workflow.add_node("synthesize_compliance_brief", synthesize_node)
    workflow.add_node("grounding_verifier", grounding_verifier_node)

    workflow.add_edge(START, "input_guard")
    workflow.add_conditional_edges("input_guard", _route_after_guard, {END: END, "parse_spec_query": "parse_spec_query"})
    workflow.add_edge("parse_spec_query", "parallel_retrieve")
    workflow.add_conditional_edges(
        "parallel_retrieve",
        _route_after_retrieve,
        {
            "drift_reconciler": "drift_reconciler",
            "synthesize_compliance_brief": "synthesize_compliance_brief",
        },
    )
    workflow.add_edge("drift_reconciler", "synthesize_compliance_brief")
    workflow.add_edge("synthesize_compliance_brief", "grounding_verifier")
    workflow.add_conditional_edges(
        "grounding_verifier",
        _route_after_verify,
        {END: END, "synthesize_compliance_brief": "synthesize_compliance_brief"},
    )
    return workflow.compile()


async def run_compliance_query(
    app: Any,
    query: str,
    mode: Literal["hybrid", "vector_only"] = "hybrid",
) -> dict[str, Any]:
    """Execute Pipeline B bounded by LANGGRAPH_RECURSION_LIMIT."""
    limit = get_settings().LANGGRAPH_RECURSION_LIMIT
    result: dict[str, Any] = await app.ainvoke(
        {"query": query, "mode": mode, "grounding_retries": 0},
        config={"recursion_limit": limit},
    )
    return result
