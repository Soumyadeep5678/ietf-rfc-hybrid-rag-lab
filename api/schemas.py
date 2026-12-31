"""Request and response schemas for the FastAPI compliance gateway."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.scaffolds import ComplianceBrief


class ComplianceCheckRequest(BaseModel):
    """Input payload for POST /api/v1/compliance/check."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["hybrid", "vector_only"] = "hybrid"


class ComplianceCheckResponse(BaseModel):
    """Output payload including grounded brief, SPARQL lifecycle edges, and node traces."""

    request_id: str
    mode: Literal["hybrid", "vector_only"]
    brief: ComplianceBrief
    lifecycle_edges: list[dict[str, Any]] = Field(default_factory=list)
    node_traces: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float
