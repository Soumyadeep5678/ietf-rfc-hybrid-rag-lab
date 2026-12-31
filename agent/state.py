"""Typed state definitions for Pipeline A (ingestion) and Pipeline B (hybrid query)."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class IngestionState(TypedDict, total=False):
    """State carried across Pipeline A's 3-gate Turtle validation and repair loop."""

    rfc_number: int
    section_num: str
    raw_turtle: str
    repaired_turtle: str
    failed_gate: Literal["rdf_syntax", "owl_consistency", "shacl_shape"] | None
    diagnostics: list[str]
    retry_count: int
    max_retries: int
    confidence: float
    accepted: bool
    flagged_for_review: bool
    review_ticket: dict[str, Any] | None
    review_queue_path: str
    trace: list[dict[str, Any]]


class QueryState(TypedDict, total=False):
    """State carried across Pipeline B's hybrid RAG + SPARQL compliance query graph."""

    query: str
    mode: Literal["hybrid", "vector_only"]
    blocked: bool
    block_reason: str | None
    target_rfcs: list[int]
    protocol_roles: list[str]
    topics: list[str]
    retrieved_chunks: list[dict[str, Any]]
    graph_lifecycle: dict[str, Any]
    reconciled_chunks: list[dict[str, Any]]
    superseded_clauses: list[dict[str, Any]]
    draft_brief: dict[str, Any]
    final_brief: dict[str, Any]
    grounding_errors: list[str]
    grounding_retries: int
    tool_errors: list[dict[str, Any]]
    node_traces: list[dict[str, Any]]
