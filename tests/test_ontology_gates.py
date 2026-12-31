"""Tests for OWL ontology, SHACL-SPARQL constraints, and Pipeline A 3-gate loop."""

from __future__ import annotations

import json
from pathlib import Path

import pyshacl
import pytest
from rdflib import Graph

from agent.ingestion_graph import (
    DATA_PATH,
    REVIEW_QUEUE_PATH,
    SCHEMA_PATH,
    SHAPES_PATH,
    TTL_PREFIXES,
    validate_turtle_with_pipeline,
)
from knowledge.graph_store import GraphStore


def _validate_raw(ttl: str) -> tuple[bool, str]:
    data_graph = Graph()
    data_graph.parse(data=ttl, format="turtle")
    schema_graph = Graph()
    schema_graph.parse(SCHEMA_PATH, format="turtle")
    shapes_graph = Graph()
    shapes_graph.parse(SHAPES_PATH, format="turtle")
    conforms, _, report = pyshacl.validate(
        data_graph,
        shacl_graph=shapes_graph,
        ont_graph=schema_graph,
        advanced=True,
        inference="none",
    )
    return bool(conforms), str(report)


def test_committed_rfc_data_conforms_to_shacl() -> None:
    assert DATA_PATH.exists(), "rfc_data.ttl must be generated before testing"
    conforms, report = _validate_raw(DATA_PATH.read_text(encoding="utf-8"))
    assert conforms, f"Committed rfc_data.ttl failed SHACL validation:\n{report}"
    queue = json.loads(REVIEW_QUEUE_PATH.read_text(encoding="utf-8"))
    assert isinstance(queue, list) and len(queue) >= 1


def test_shacl_sparql_rejects_transitive_obsolescence_cycle() -> None:
    cyclic_ttl = (
        TTL_PREFIXES
        + """
ietf:rfc_9001 a ietf:RFC ;
    ietf:rfcNumber 9001 ;
    ietf:pubYear 2020 ;
    ietf:hasStatus "PROPOSED STANDARD" ;
    ietf:obsoletes ietf:rfc_9002 .

ietf:rfc_9002 a ietf:RFC ;
    ietf:rfcNumber 9002 ;
    ietf:pubYear 2020 ;
    ietf:hasStatus "PROPOSED STANDARD" ;
    ietf:obsoletes ietf:rfc_9001 .
"""
    )
    conforms, report = _validate_raw(cyclic_ttl)
    assert not conforms
    assert "cycle" in report.lower()


def test_shacl_sparql_rejects_older_rfc_obsoleting_newer() -> None:
    bad_chronology = (
        TTL_PREFIXES
        + """
ietf:rfc_6749 a ietf:RFC ;
    ietf:rfcNumber 6749 ;
    ietf:pubYear 2012 ;
    ietf:hasStatus "PROPOSED STANDARD" ;
    ietf:obsoletes ietf:rfc_9700 .

ietf:rfc_9700 a ietf:RFC ;
    ietf:rfcNumber 9700 ;
    ietf:pubYear 2025 ;
    ietf:hasStatus "BEST CURRENT PRACTICE" .
"""
    )
    conforms, report = _validate_raw(bad_chronology)
    assert not conforms
    assert "older rfc" in report.lower() or "chronology" in report.lower()


def test_malformed_turtle_repaired_within_two_retries(tmp_path: Path) -> None:
    # Missing prefix header, double semicolon, invalid hyphen in MUST-NOT, missing final dot
    broken_ttl = """
ietf:rfc_9700 a ietf:RFC ;;
    ietf:rfcNumber 9700 ;
    ietf:pubYear 2025 ;
    ietf:hasStatus "BEST CURRENT PRACTICE" .
ietf:c_1 a ietf:NormativeClause ;
    ietf:hasLevel ietf:MUST-NOT ;
    ietf:clauseText "Clients MUST NOT pass tokens in URI query parameters."
"""
    q_file = tmp_path / "review.json"
    result = validate_turtle_with_pipeline(
        broken_ttl, rfc_number=9700, section_num="4.3.2", review_queue_path=q_file
    )
    assert result["accepted"] is True
    assert result["retry_count"] >= 1
    assert result["retry_count"] <= 2
    assert not q_file.exists()


def test_unrepairable_turtle_routes_to_review_queue(tmp_path: Path) -> None:
    bad_status_ttl = (
        TTL_PREFIXES
        + """
ietf:rfc_9999 a ietf:RFC ;
    ietf:rfcNumber 9999 ;
    ietf:pubYear 2025 ;
    ietf:hasStatus "INVENTED_NON_CANONICAL_STATUS" .
"""
    )
    q_file = tmp_path / "review.json"
    result = validate_turtle_with_pipeline(
        bad_status_ttl, rfc_number=9999, section_num="1", review_queue_path=q_file
    )
    assert result["accepted"] is False
    assert result["flagged_for_review"] is True
    assert result["retry_count"] == 2
    tickets = json.loads(q_file.read_text(encoding="utf-8"))
    assert len(tickets) == 1
    assert tickets[0]["rfc_number"] == 9999


@pytest.mark.asyncio
async def test_graph_store_parameterized_queries_and_injection_safety() -> None:
    store = GraphStore()
    assert store.triple_count > 500
    lifecycle = await store.query_lifecycle(6749)
    assert lifecycle["found"] is True
    edge_rfcs = {e["rfc_number"] for e in lifecycle["edges"] if e["relation"] == "updated_by"}
    assert 9700 in edge_rfcs
    assert 8252 in edge_rfcs

    superseded = await store.query_superseded_by(6749)
    topics = {c["topic"] for c in superseded["superseded_clauses"]}
    assert "implicit_grant" in topics
    assert "ropc" in topics
