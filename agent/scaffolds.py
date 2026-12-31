"""Pydantic output scaffolds for the IETF RFC compliance hybrid agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

BCP14Level = Literal[
    "MUST",
    "MUST NOT",
    "REQUIRED",
    "SHALL",
    "SHALL NOT",
    "SHOULD",
    "SHOULD NOT",
    "RECOMMENDED",
    "NOT RECOMMENDED",
    "MAY",
    "OPTIONAL",
    "NONE",
]

# Strength ordering for preventing silent BCP-14 escalations (e.g. SHOULD -> MUST).
BCP14_STRENGTH: dict[str, int] = {
    "NONE": 0,
    "OPTIONAL": 1,
    "MAY": 1,
    "RECOMMENDED": 2,
    "NOT RECOMMENDED": 2,
    "SHOULD": 2,
    "SHOULD NOT": 2,
    "REQUIRED": 3,
    "MUST": 3,
    "MUST NOT": 3,
    "SHALL": 3,
    "SHALL NOT": 3,
}


class Citation(BaseModel):
    """Grounded citation pointing verbatim to an ingested RFC section."""

    model_config = ConfigDict(extra="forbid")

    rfc_number: int
    section: str
    bcp14_level: BCP14Level = "NONE"
    quote: str


class SupersededClause(BaseModel):
    """Spec-drift record showing an older RFC clause superseded by a newer standard."""

    model_config = ConfigDict(extra="forbid")

    old_rfc: int
    old_section: str
    status_tag: str
    replaced_by_rfc: int
    replaced_by_section: str
    summary: str


class ComplianceBrief(BaseModel):
    """Structured compliance verdict returned by Pipeline B and FastAPI gateway."""

    model_config = ConfigDict(extra="forbid")

    active_requirement: str
    bcp14_level: BCP14Level
    superseded_clauses: list[SupersededClause] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool
    reasoning_trace: list[str] = Field(default_factory=list)
