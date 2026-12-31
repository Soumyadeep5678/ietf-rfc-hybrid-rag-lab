"""Read-only RDF/OWL GraphStore running parameterized SPARQL via asyncio.to_thread."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal
from rdflib.namespace import XSD

ONTOLOGY_DIR = Path(__file__).resolve().parent / "ontology"
SCHEMA_PATH = ONTOLOGY_DIR / "rfc_schema.ttl"
DATA_PATH = ONTOLOGY_DIR / "rfc_data.ttl"

# Fixed SPARQL templates — NEVER interpolate user input via f-strings.
_Q_LIFECYCLE = """
PREFIX ietf: <https://ietf-lab.example.org/ontology#>
SELECT ?rfcNum ?title ?year ?status ?relation ?targetNum ?targetTitle ?targetYear ?targetStatus
WHERE {
    ?rfc a ietf:RFC ;
         ietf:rfcNumber ?rfcNum ;
         ietf:title ?title ;
         ietf:pubYear ?year ;
         ietf:hasStatus ?status .
    OPTIONAL {
        {
            ?rfc ietf:updates ?other .
            BIND("updates" AS ?relation)
        } UNION {
            ?rfc ietf:obsoletes ?other .
            BIND("obsoletes" AS ?relation)
        } UNION {
            ?other ietf:updates ?rfc .
            BIND("updated_by" AS ?relation)
        } UNION {
            ?other ietf:obsoletes ?rfc .
            BIND("obsoleted_by" AS ?relation)
        }
        ?other ietf:rfcNumber ?targetNum ;
               ietf:title ?targetTitle ;
               ietf:pubYear ?targetYear ;
               ietf:hasStatus ?targetStatus .
    }
}
"""

_Q_SUPERSEDED_BY = """
PREFIX ietf: <https://ietf-lab.example.org/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?oldRfcNum ?oldSecNum ?oldLevelLabel ?oldTopic ?newRfcNum ?newSecNum ?newLevelLabel ?newText
WHERE {
    ?newClause a ietf:NormativeClause ;
               ietf:supersedesClause ?oldClause ;
               ietf:hasLevel ?newLevel ;
               ietf:clauseText ?newText .
    ?newLevel rdfs:label ?newLevelLabel .
    ?newSec ietf:definesClause ?newClause ;
            ietf:sectionNumber ?newSecNum .
    ?newRfc ietf:hasSection ?newSec ;
            ietf:rfcNumber ?newRfcNum .

    ?oldClause a ietf:NormativeClause ;
               ietf:hasLevel ?oldLevel ;
               ietf:topic ?oldTopic .
    ?oldLevel rdfs:label ?oldLevelLabel .
    ?oldSec ietf:definesClause ?oldClause ;
            ietf:sectionNumber ?oldSecNum .
    ?oldRfc ietf:hasSection ?oldSec ;
            ietf:rfcNumber ?oldRfcNum .
}
"""

_Q_NORMATIVE_CLAUSES = """
PREFIX ietf: <https://ietf-lab.example.org/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?rfcNum ?secNum ?levelLabel ?topic ?roleLabel ?clauseText ?supersededByNum ?supersededBySec
WHERE {
    ?rfc a ietf:RFC ;
         ietf:rfcNumber ?rfcNum ;
         ietf:hasSection ?sec .
    ?sec ietf:sectionNumber ?secNum ;
         ietf:definesClause ?clause .
    ?clause a ietf:NormativeClause ;
            ietf:hasLevel ?level ;
            ietf:topic ?topic ;
            ietf:clauseText ?clauseText .
    ?level rdfs:label ?levelLabel .
    OPTIONAL {
        ?clause ietf:appliesToRole ?role .
        ?role rdfs:label ?roleLabel .
    }
    OPTIONAL {
        ?newerClause ietf:supersedesClause ?clause .
        ?newerSec ietf:definesClause ?newerClause ;
                  ietf:sectionNumber ?supersededBySec .
        ?newerRfc ietf:hasSection ?newerSec ;
                  ietf:rfcNumber ?supersededByNum .
    }
}
"""

_Q_ALL_EDGES = """
PREFIX ietf: <https://ietf-lab.example.org/ontology#>
SELECT ?srcNum ?srcYear ?rel ?dstNum ?dstYear
WHERE {
    {
        ?src ietf:updates ?dst .
        BIND("updates" AS ?rel)
    } UNION {
        ?src ietf:obsoletes ?dst .
        BIND("obsoletes" AS ?rel)
    }
    ?src ietf:rfcNumber ?srcNum ; ietf:pubYear ?srcYear .
    ?dst ietf:rfcNumber ?dstNum ; ietf:pubYear ?dstYear .
}
ORDER BY ?srcNum ?dstNum
"""

_Q_SPEC_DIFF = """
PREFIX ietf: <https://ietf-lab.example.org/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?oldSec ?oldLevel ?oldText ?newSec ?newLevel ?newText ?topic
WHERE {
    ?oldRfc ietf:rfcNumber ?oldNum ; ietf:hasSection ?oSec .
    ?oSec ietf:sectionNumber ?oldSec ; ietf:definesClause ?oClause .
    ?oClause ietf:topic ?topic ; ietf:hasLevel ?oLvl ; ietf:clauseText ?oldText .
    ?oLvl rdfs:label ?oldLevel .

    ?newRfc ietf:rfcNumber ?newNum ; ietf:hasSection ?nSec .
    ?nSec ietf:sectionNumber ?newSec ; ietf:definesClause ?nClause .
    ?nClause ietf:topic ?topic ; ietf:hasLevel ?nLvl ; ietf:clauseText ?newText .
    ?nLvl rdfs:label ?newLevel .
}
"""


class GraphStore:
    """Thread-safe read-only OWL/RDF store loaded once at application startup."""

    def __init__(self, schema_path: Path = SCHEMA_PATH, data_path: Path = DATA_PATH) -> None:
        self.schema_path = schema_path
        self.data_path = data_path
        self._lock = threading.Lock()
        self.graph = Graph()
        self.load()

    def load(self) -> None:
        if not self.schema_path.exists() or not self.data_path.exists():
            raise FileNotFoundError(
                f"Ontology files missing: {self.schema_path} or {self.data_path}"
            )
        g = Graph()
        g.parse(self.schema_path, format="turtle")
        g.parse(self.data_path, format="turtle")
        self.graph = g

    @property
    def triple_count(self) -> int:
        return len(self.graph)

    def _query_lifecycle_sync(self, rfc_number: int) -> dict[str, Any]:
        rows = list(
            self.graph.query(
                _Q_LIFECYCLE,
                initBindings={"rfcNum": Literal(rfc_number, datatype=XSD.integer)},
            )
        )
        if not rows:
            return {"rfc_number": rfc_number, "found": False, "edges": []}

        first = rows[0]
        edges: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        for row in rows:
            rel = str(row.relation) if row.relation is not None else None
            tgt = int(row.targetNum) if row.targetNum is not None else None
            if rel and tgt is not None and (rel, tgt) not in seen:
                seen.add((rel, tgt))
                edges.append(
                    {
                        "relation": rel,
                        "rfc_number": tgt,
                        "title": str(row.targetTitle),
                        "pub_year": int(row.targetYear),
                        "status": str(row.targetStatus),
                    }
                )
        edges.sort(key=lambda e: (e["relation"], e["rfc_number"]))
        return {
            "rfc_number": rfc_number,
            "found": True,
            "title": str(first.title),
            "pub_year": int(first.year),
            "status": str(first.status),
            "edges": edges,
        }

    def _query_superseded_by_sync(self, rfc_number: int) -> dict[str, Any]:
        rows = list(
            self.graph.query(
                _Q_SUPERSEDED_BY,
                initBindings={"oldRfcNum": Literal(rfc_number, datatype=XSD.integer)},
            )
        )
        superseded: list[dict[str, Any]] = []
        for row in rows:
            superseded.append(
                {
                    "old_rfc": int(row.oldRfcNum),
                    "old_section": str(row.oldSecNum),
                    "old_level": str(row.oldLevelLabel),
                    "topic": str(row.oldTopic),
                    "replaced_by_rfc": int(row.newRfcNum),
                    "replaced_by_section": str(row.newSecNum),
                    "replaced_by_level": str(row.newLevelLabel),
                    "replacement_text": str(row.newText),
                    "status_tag": f"SUPERSEDED_BY_RFC_{int(row.newRfcNum)}",
                }
            )
        return {"rfc_number": rfc_number, "superseded_clauses": superseded}

    def _query_normative_clauses_sync(self, rfc_number: int) -> dict[str, Any]:
        rows = list(
            self.graph.query(
                _Q_NORMATIVE_CLAUSES,
                initBindings={"rfcNum": Literal(rfc_number, datatype=XSD.integer)},
            )
        )
        clauses: list[dict[str, Any]] = []
        for row in rows:
            sup_num = int(row.supersededByNum) if row.supersededByNum is not None else None
            clauses.append(
                {
                    "rfc_number": int(row.rfcNum),
                    "section": str(row.secNum),
                    "bcp14_level": str(row.levelLabel),
                    "topic": str(row.topic),
                    "role": str(row.roleLabel) if row.roleLabel is not None else None,
                    "clause_text": str(row.clauseText),
                    "superseded_by_rfc": sup_num,
                    "superseded_by_section": (
                        str(row.supersededBySec) if row.supersededBySec is not None else None
                    ),
                }
            )
        return {"rfc_number": rfc_number, "clauses": clauses}

    def _query_spec_diff_sync(self, old_rfc: int, new_rfc: int, topic: str) -> dict[str, Any]:
        rows = list(
            self.graph.query(
                _Q_SPEC_DIFF,
                initBindings={
                    "oldNum": Literal(old_rfc, datatype=XSD.integer),
                    "newNum": Literal(new_rfc, datatype=XSD.integer),
                },
            )
        )
        norm_topic = topic.lower().strip()
        diffs: list[dict[str, Any]] = []
        for row in rows:
            row_topic = str(row.topic)
            if norm_topic and norm_topic not in row_topic.lower() and row_topic.lower() not in norm_topic:
                continue
            diffs.append(
                {
                    "topic": row_topic,
                    "old_rfc": old_rfc,
                    "old_section": str(row.oldSec),
                    "old_level": str(row.oldLevel),
                    "old_text": str(row.oldText),
                    "new_rfc": new_rfc,
                    "new_section": str(row.newSec),
                    "new_level": str(row.newLevel),
                    "new_text": str(row.newText),
                    "status_tag": f"SUPERSEDED_BY_RFC_{new_rfc}",
                }
            )
        return {"old_rfc": old_rfc, "new_rfc": new_rfc, "topic": topic, "diffs": diffs}

    def _query_stats_sync(self) -> dict[str, Any]:
        edges = [
            {
                "source_rfc": int(r.srcNum),
                "source_year": int(r.srcYear),
                "relation": str(r.rel),
                "target_rfc": int(r.dstNum),
                "target_year": int(r.dstYear),
            }
            for r in self.graph.query(_Q_ALL_EDGES)
        ]
        rfc_count = len(
            list(
                self.graph.query(
                    "PREFIX ietf: <https://ietf-lab.example.org/ontology#> SELECT ?r WHERE { ?r a ietf:RFC }"
                )
            )
        )
        clause_count = len(
            list(
                self.graph.query(
                    "PREFIX ietf: <https://ietf-lab.example.org/ontology#> SELECT ?c WHERE { ?c a ietf:NormativeClause }"
                )
            )
        )
        section_count = len(
            list(
                self.graph.query(
                    "PREFIX ietf: <https://ietf-lab.example.org/ontology#> SELECT ?s WHERE { ?s a ietf:Section }"
                )
            )
        )
        return {
            "triple_count": len(self.graph),
            "rfc_count": rfc_count,
            "section_count": section_count,
            "normative_clause_count": clause_count,
            "lifecycle_edges": edges,
        }

    def _run_locked(self, fn: Any, *args: Any) -> Any:
        with self._lock:
            return fn(*args)

    async def query_lifecycle(self, rfc_number: int) -> dict[str, Any]:
        return await asyncio.to_thread(self._run_locked, self._query_lifecycle_sync, rfc_number)

    async def query_superseded_by(self, rfc_number: int) -> dict[str, Any]:
        return await asyncio.to_thread(self._run_locked, self._query_superseded_by_sync, rfc_number)

    async def query_normative_clauses(self, rfc_number: int) -> dict[str, Any]:
        return await asyncio.to_thread(self._run_locked, self._query_normative_clauses_sync, rfc_number)

    async def query_spec_diff(self, old_rfc: int, new_rfc: int, topic: str = "") -> dict[str, Any]:
        return await asyncio.to_thread(
            self._run_locked, self._query_spec_diff_sync, old_rfc, new_rfc, topic
        )

    async def get_stats(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._run_locked, self._query_stats_sync)
