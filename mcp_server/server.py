"""Internal-only FastMCP server exposing 4 read-only RFC compliance tools."""

from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP

from knowledge.graph_store import GraphStore
from knowledge.rag_store import RAGStore
from mcp_server.resilience import (
    ToolError,
    ToolExecutionError,
    fetch_json_with_resilience,
)

mcp = FastMCP("ietf-compliance-mcp")

_graph_store: GraphStore | None = None
_rag_store: RAGStore | None = None


def configure_stores(graph_store: GraphStore, rag_store: RAGStore) -> None:
    """Attach preloaded read-only GraphStore and RAGStore instances."""
    global _graph_store, _rag_store
    _graph_store = graph_store
    _rag_store = rag_store


def _require_graph() -> GraphStore:
    if _graph_store is None:
        raise ToolExecutionError(
            ToolError(
                code="STORE_NOT_READY",
                retryable=True,
                source="query_rfc_graph",
                detail="GraphStore has not been initialized.",
            )
        )
    return _graph_store


def _require_rag() -> RAGStore:
    if _rag_store is None:
        raise ToolExecutionError(
            ToolError(
                code="STORE_NOT_READY",
                retryable=True,
                source="search_rfc_clauses",
                detail="RAGStore has not been initialized.",
            )
        )
    return _rag_store


def _validate_rfc_number(rfc_number: int, source: str) -> None:
    if not isinstance(rfc_number, int) or isinstance(rfc_number, bool) or not (1 <= rfc_number <= 99999):
        raise ToolExecutionError(
            ToolError(
                code="INVALID_RFC_NUMBER",
                retryable=False,
                source=source,
                detail=f"RFC number must be an integer between 1 and 99999; got {rfc_number!r}.",
            )
        )


@mcp.tool()
async def query_rfc_graph(
    rfc_number: int,
    query_type: Literal["lifecycle_chain", "normative_clauses", "superseded_by"],
) -> dict[str, Any]:
    """Run a parameterized read-only SPARQL query over the validated RFC ontology."""
    _validate_rfc_number(rfc_number, "query_rfc_graph")
    store = _require_graph()
    if query_type == "lifecycle_chain":
        return await store.query_lifecycle(rfc_number)
    if query_type == "normative_clauses":
        return await store.query_normative_clauses(rfc_number)
    if query_type == "superseded_by":
        return await store.query_superseded_by(rfc_number)
    raise ToolExecutionError(
        ToolError(
            code="INVALID_QUERY_TYPE",
            retryable=False,
            source="query_rfc_graph",
            detail=f"Unsupported query_type: {query_type!r}",
        )
    )


@mcp.tool()
async def search_rfc_clauses(
    query: str,
    active_only: bool = True,
    top_k: int = 5,
    rfc_number: int | None = None,
) -> dict[str, Any]:
    """Search RFC section chunks using the in-memory zero-torch cosine index."""
    clean_query = query.strip()
    if not clean_query or len(clean_query) > 2000:
        raise ToolExecutionError(
            ToolError(
                code="INVALID_QUERY",
                retryable=False,
                source="search_rfc_clauses",
                detail="Query must be non-empty and at most 2000 characters.",
            )
        )
    bounded_k = max(1, min(int(top_k), 15))
    if rfc_number is not None:
        _validate_rfc_number(rfc_number, "search_rfc_clauses")
    store = _require_rag()
    hits = store.search(
        query=clean_query,
        active_only=active_only,
        rfc_number=rfc_number,
        top_k=bounded_k,
    )
    return {
        "query": clean_query,
        "active_only": active_only,
        "count": len(hits),
        "results": [
            {
                "chunk_id": h.chunk.chunk_id,
                "rfc_number": h.chunk.rfc_number,
                "section_num": h.chunk.section_num,
                "section_title": h.chunk.section_title,
                "rfc_status": h.chunk.rfc_status,
                "updated_by": h.chunk.updated_by,
                "obsoleted_by": h.chunk.obsoleted_by,
                "bcp14_levels": h.chunk.bcp14_levels,
                "text": h.chunk.text,
                "score": h.score,
            }
            for h in hits
        ],
    }


@mcp.tool()
async def fetch_ietf_datatracker_doc(rfc_number: int) -> dict[str, Any]:
    """Fetch canonical RFC metadata from IETF Datatracker through SSRF/resilience guards."""
    _validate_rfc_number(rfc_number, "fetch_ietf_datatracker_doc")
    url = f"https://datatracker.ietf.org/doc/rfc{rfc_number}/doc.json"
    return await fetch_json_with_resilience(
        url,
        source="fetch_ietf_datatracker_doc",
    )


@mcp.tool()
async def run_spec_diff(old_rfc: int, new_rfc: int, topic: str) -> dict[str, Any]:
    """Compare normative clauses across an older RFC and an updating/superseding RFC."""
    _validate_rfc_number(old_rfc, "run_spec_diff")
    _validate_rfc_number(new_rfc, "run_spec_diff")
    store = _require_graph()
    return await store.query_spec_diff(old_rfc=old_rfc, new_rfc=new_rfc, topic=topic[:120])
