"""Golden dataset evaluation suite (44 cases) and 3-way fault triage tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent.query_graph import build_query_graph, run_compliance_query
from evals.compare_modes import DATASET_PATH, evaluate_case_outcome
from evals.triage import triage_failed_case
from knowledge.graph_store import GraphStore
from knowledge.rag_store import RAGStore


@pytest.fixture(scope="module")
def hybrid_app() -> Any:
    return build_query_graph(GraphStore(), RAGStore())


@pytest.fixture(scope="module")
def golden_cases() -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads(Path(DATASET_PATH).read_text(encoding="utf-8"))
    assert len(data) >= 40
    return data


@pytest.mark.asyncio
async def test_all_golden_cases_pass_in_hybrid_mode(
    hybrid_app: Any,
    golden_cases: list[dict[str, Any]],
) -> None:
    failures: list[str] = []
    for case in golden_cases:
        state = await run_compliance_query(hybrid_app, case["query"], mode="hybrid")
        brief = state["final_brief"]
        ok, reasons = evaluate_case_outcome(case, brief)
        if not ok:
            tri = triage_failed_case(
                case,
                brief,
                state.get("node_traces", []),
                tool_errors=state.get("tool_errors", []),
                retrieved_chunks=state.get("retrieved_chunks", []),
                reconciled_chunks=state.get("reconciled_chunks", []),
            )
            failures.append(f"{case['id']} [{tri['bucket']}]: {reasons} | {tri['reason']}")

    assert not failures, "Golden eval failures:\n" + "\n".join(failures)


@pytest.mark.asyncio
async def test_implicit_grant_head_to_head_drift_proof(hybrid_app: Any) -> None:
    query = "Can a public SPA use the OAuth 2.0 Implicit Grant per RFC 6749?"
    vec = await run_compliance_query(hybrid_app, query, mode="vector_only")
    hyb = await run_compliance_query(hybrid_app, query, mode="hybrid")

    vec_rfcs = {c["rfc_number"] for c in vec["final_brief"]["citations"]}
    hyb_rfcs = {c["rfc_number"] for c in hyb["final_brief"]["citations"]}
    assert 6749 in vec_rfcs
    assert vec["final_brief"]["superseded_clauses"] == []

    assert 9700 in hyb_rfcs
    assert hyb["final_brief"]["bcp14_level"] == "SHOULD NOT"
    assert any(
        s["status_tag"] == "SUPERSEDED_BY_RFC_9700"
        for s in hyb["final_brief"]["superseded_clauses"]
    )


def test_triage_classifies_tool_data_agent_deterministically() -> None:
    case = {"id": "drift-01", "expected_rfc": 9700}

    tool_res = triage_failed_case(
        case,
        {"abstained": True},
        [],
        tool_errors=[{"code": "CIRCUIT_OPEN", "retryable": True}],
    )
    assert tool_res["bucket"] == "TOOL"

    data_res = triage_failed_case(
        case,
        {"abstained": False, "citations": [{"rfc_number": 6749}]},
        [{"node": "parallel_retrieve", "tool_errors": 0}],
        retrieved_chunks=[{"rfc_number": 6749}],
        reconciled_chunks=[],
    )
    assert data_res["bucket"] == "DATA"

    agent_res = triage_failed_case(
        case,
        {"abstained": False, "bcp14_level": "MUST", "citations": [{"rfc_number": 9700}]},
        [{"node": "parallel_retrieve", "tool_errors": 0}],
        retrieved_chunks=[{"rfc_number": 9700}],
    )
    assert agent_res["bucket"] == "AGENT"
