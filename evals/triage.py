"""Deterministic 3-way fault triage classifying failed evals into TOOL, DATA, or AGENT."""

from __future__ import annotations

from typing import Any, Literal

TriageCategory = Literal["TOOL", "DATA", "AGENT"]


def triage_failed_case(
    case: dict[str, Any],
    brief: dict[str, Any],
    node_traces: list[dict[str, Any]],
    *,
    tool_errors: list[dict[str, Any]] | None = None,
    retrieved_chunks: list[dict[str, Any]] | None = None,
    reconciled_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify a failed eval case deterministically into TOOL, DATA, or AGENT.

    Rules:
    1. TOOL  — Any MCP/upstream ToolError (circuit open, timeout, SSRF block, exception).
    2. DATA  — Tools succeeded, but expected RFC was never present in retrieved/reconciled outputs.
    3. AGENT — Expected RFC evidence was present in context, yet guard/synthesis/verifier erred.
    """
    errors = list(tool_errors or [])
    for trace in node_traces:
        if trace.get("tool_errors", 0) and not errors:
            errors.append({"code": "TRACE_TOOL_ERROR", "source": trace.get("node", "unknown")})
        if trace.get("error"):
            errors.append({"code": "NODE_ERROR", "detail": trace.get("error")})

    if errors:
        return {
            "case_id": case.get("id"),
            "bucket": "TOOL",
            "reason": f"Upstream/MCP tool error observed: {errors[0]}",
        }

    expected_rfc = case.get("expected_rfc")
    if expected_rfc is not None:
        pool = list(reconciled_chunks or []) + list(retrieved_chunks or [])
        seen_rfcs = {int(c["rfc_number"]) for c in pool if "rfc_number" in c}
        if int(expected_rfc) not in seen_rfcs:
            return {
                "case_id": case.get("id"),
                "bucket": "DATA",
                "reason": f"Expected RFC {expected_rfc} absent from retrieved/reconciled evidence pool {sorted(seen_rfcs)}.",
            }

    return {
        "case_id": case.get("id"),
        "bucket": "AGENT",
        "reason": (
            f"Evidence available or guard expected abstention; agent returned "
            f"abstained={brief.get('abstained')}, bcp14={brief.get('bcp14_level')}, "
            f"citations={[c.get('rfc_number') for c in brief.get('citations', [])]}."
        ),
    }
