"""Offline Pipeline A: 3-Gate OWL/RDF/SHACL-SPARQL validation & repair LangGraph pipeline."""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyshacl
from langgraph.graph import END, START, StateGraph
from rdflib import Graph

from agent.state import IngestionState
from knowledge.ingest_ietf import load_snapshots

ONTOLOGY_DIR = Path(__file__).resolve().parent.parent / "knowledge" / "ontology"
SCHEMA_PATH = ONTOLOGY_DIR / "rfc_schema.ttl"
SHAPES_PATH = ONTOLOGY_DIR / "rfc_shapes.ttl"
DATA_PATH = ONTOLOGY_DIR / "rfc_data.ttl"
REVIEW_QUEUE_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "review_queue.json"

TTL_PREFIXES = """@prefix ietf: <https://ietf-lab.example.org/ontology#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""

# Stub metadata for referenced external RFCs outside the 12 full-text snapshots
EXTERNAL_RFC_STUBS: dict[int, dict[str, Any]] = {
    5849: {"title": "The OAuth 1.0 Protocol", "pub_year": 2010, "status": "HISTORIC"},
    7797: {"title": "JSON Web Signature (JWS) Unencoded Payload Option", "pub_year": 2016, "status": "PROPOSED STANDARD"},
    8725: {"title": "JSON Web Token Best Current Practices", "pub_year": 2020, "status": "BEST CURRENT PRACTICE"},
    8996: {"title": "Deprecating TLS 1.0 and TLS 1.1", "pub_year": 2021, "status": "BEST CURRENT PRACTICE"},
}

# Curated high-signal normative clause mappings linking older RFC rules to updating BCP clauses
CURATED_CLAUSES: list[dict[str, Any]] = [
    {
        "id": "clause_6749_4_2_implicit",
        "rfc": 6749,
        "section": "4.2",
        "level": "MAY",
        "topic": "implicit_grant",
        "role": "BrowserApp",
        "text": "The implicit grant type is used to obtain access tokens (it does not support the issuance of refresh tokens) and is optimized for public clients known to operate a particular redirection URI.",
    },
    {
        "id": "clause_9700_2_1_2_implicit",
        "rfc": 9700,
        "section": "2.1.2",
        "level": "SHOULD_NOT",
        "topic": "implicit_grant",
        "role": "BrowserApp",
        "text": "In order to avoid these issues, clients SHOULD NOT use the implicit grant (response type token) or other response types issuing access tokens in the authorization response, unless access token injection in the authorization response is prevented and the aforementioned token leakage vectors are mitigated.",
        "supersedes": "clause_6749_4_2_implicit",
    },
    {
        "id": "clause_8252_8_2_implicit",
        "rfc": 8252,
        "section": "8.2",
        "level": "NOT_RECOMMENDED",
        "topic": "implicit_grant",
        "role": "NativeApp",
        "text": "The OAuth 2.0 implicit grant authorization flow (defined in Section 4.2 of OAuth 2.0 [RFC6749]) is NOT RECOMMENDED for native apps as the implicit flow cannot be protected by PKCE [RFC7636].",
        "supersedes": "clause_6749_4_2_implicit",
    },
    {
        "id": "clause_6749_4_3_ropc",
        "rfc": 6749,
        "section": "4.3",
        "level": "SHOULD",
        "topic": "ropc",
        "role": "Client",
        "text": "The resource owner password credentials grant type is suitable in cases where the resource owner has a trust relationship with the client. The authorization server should take special care when enabling this grant type.",
    },
    {
        "id": "clause_9700_2_4_ropc",
        "rfc": 9700,
        "section": "2.4",
        "level": "MUST_NOT",
        "topic": "ropc",
        "role": "Client",
        "text": "The resource owner password credentials grant [RFC6749] MUST NOT be used. This grant type insecurely exposes the credentials of the resource owner to the client.",
        "supersedes": "clause_6749_4_3_ropc",
    },
    {
        "id": "clause_6749_4_1_authcode",
        "rfc": 6749,
        "section": "4.1",
        "level": "MUST",
        "topic": "pkce",
        "role": "PublicClient",
        "text": "The authorization code grant type is used to obtain both access tokens and refresh tokens and is optimized for confidential clients.",
    },
    {
        "id": "clause_7636_4_2_pkce_s256",
        "rfc": 7636,
        "section": "4.2",
        "level": "MUST",
        "topic": "pkce",
        "role": "PublicClient",
        "text": "If the client is capable of using S256, it MUST use S256, as S256 is Mandatory To Implement (MTI) on servers.",
    },
    {
        "id": "clause_9700_2_1_1_pkce",
        "rfc": 9700,
        "section": "2.1.1",
        "level": "MUST",
        "topic": "pkce",
        "role": "PublicClient",
        "text": "Public clients MUST use PKCE [RFC7636] to this end, as motivated in Section 4.5.3.1. For confidential clients, the use of PKCE [RFC7636] is RECOMMENDED.",
        "supersedes": "clause_6749_4_1_authcode",
    },
    {
        "id": "clause_9700_2_1_1_pkce_conf",
        "rfc": 9700,
        "section": "2.1.1",
        "level": "RECOMMENDED",
        "topic": "pkce_confidential",
        "role": "ConfidentialClient",
        "text": "For confidential clients, the use of PKCE [RFC7636] is RECOMMENDED, as it provides strong protection against misuse and injection of authorization codes as described in Section 4.5.3.1.",
    },
    {
        "id": "clause_6749_3_1_2_redirect",
        "rfc": 6749,
        "section": "3.1.2.3",
        "level": "MUST",
        "topic": "redirect_uri",
        "role": "AuthorizationServer",
        "text": "If multiple redirection URIs have been registered, the client MUST include the redirection URI in the authorization request.",
    },
    {
        "id": "clause_9700_4_1_3_redirect",
        "rfc": 9700,
        "section": "4.1.3",
        "level": "MUST",
        "topic": "redirect_uri",
        "role": "AuthorizationServer",
        "text": "This means the authorization server MUST ensure that the two URIs are equal; see Section 6.2.1 of [RFC3986], Simple String Comparison.",
        "supersedes": "clause_6749_3_1_2_redirect",
    },
    {
        "id": "clause_6750_2_3_query",
        "rfc": 6750,
        "section": "2.3",
        "level": "SHOULD_NOT",
        "topic": "bearer_query_param",
        "role": "Client",
        "text": "Because of the security weaknesses associated with the URI method, including the high likelihood that the URL containing the access token will be logged, it SHOULD NOT be used unless it is impossible to transport the access token in the Authorization request header field or the HTTP request entity-body.",
    },
    {
        "id": "clause_9700_4_3_2_query",
        "rfc": 9700,
        "section": "4.3.2",
        "level": "MUST_NOT",
        "topic": "bearer_query_param",
        "role": "Client",
        "text": "Clients MUST NOT pass access tokens in a URI query parameter in the way described in Section 2.3 of [RFC6750].",
        "supersedes": "clause_6750_2_3_query",
    },
    {
        "id": "clause_6749_9_native",
        "rfc": 6749,
        "section": "9",
        "level": "MAY",
        "topic": "native_embedded_webview",
        "role": "NativeApp",
        "text": "Native applications may interact with the authorization endpoint using either an external user-agent or an embedded user-agent.",
    },
    {
        "id": "clause_8252_8_12_native",
        "rfc": 8252,
        "section": "8.12",
        "level": "MUST_NOT",
        "topic": "native_embedded_webview",
        "role": "NativeApp",
        "text": "This best current practice requires that native apps MUST NOT use embedded user-agents to perform authorization requests and allows that authorization endpoints MAY take steps to detect and block authorization requests in embedded user-agents.",
        "supersedes": "clause_6749_9_native",
    },
    {
        "id": "clause_8252_7_3_loopback",
        "rfc": 8252,
        "section": "7.3",
        "level": "MUST",
        "topic": "loopback_native",
        "role": "NativeApp",
        "text": "The authorization server MUST allow any port to be specified at the time of the request for loopback IP redirect URIs, to accommodate clients that obtain an available ephemeral port from the operating system at the time of the request.",
    },
    {
        "id": "clause_9700_4_12_redirect307",
        "rfc": 9700,
        "section": "4.12",
        "level": "MUST_NOT",
        "topic": "redirect_307",
        "role": "AuthorizationServer",
        "text": "An authorization server MUST NOT use HTTP status code 307 to redirect requests after form POST credential submission.",
    },
    {
        "id": "clause_9700_4_14_2_refresh",
        "rfc": 9700,
        "section": "4.14.2",
        "level": "MUST",
        "topic": "refresh_token",
        "role": "AuthorizationServer",
        "text": "Authorization servers MUST determine, based on a risk assessment, whether to issue refresh tokens to a certain client.",
        "supersedes": "clause_6819_5_2_2_3_refresh",
    },
    {
        "id": "clause_6819_5_2_2_3_refresh",
        "rfc": 6819,
        "section": "5.2.2.3",
        "level": "MAY",
        "topic": "refresh_token",
        "role": "AuthorizationServer",
        "text": "The authorization server may issue a new refresh token with every access token refresh to detect replay.",
    },
    {
        "id": "clause_9700_4_8_2_pkce_downgrade",
        "rfc": 9700,
        "section": "4.8.2",
        "level": "MUST",
        "topic": "pkce_downgrade",
        "role": "AuthorizationServer",
        "text": "Therefore, authorization servers MUST mitigate this attack. A token request containing a code_verifier parameter is accepted only if a code_challenge parameter was present in the authorization request.",
    },
    {
        "id": "clause_7009_2_1_revoke",
        "rfc": 7009,
        "section": "2.1",
        "level": "REQUIRED",
        "topic": "token_revocation",
        "role": "Client",
        "text": "The client constructs the revocation request including the token parameter which is REQUIRED and optional token_type_hint.",
    },
    {
        "id": "clause_7519_4_1_3_aud",
        "rfc": 7519,
        "section": "4.1.3",
        "level": "MUST",
        "topic": "jwt_aud",
        "role": "ResourceServer",
        "text": "Each principal intended to process the JWT MUST identify itself with a value in the audience claim. If not present or mismatched, then the JWT MUST be rejected.",
    },
    {
        "id": "clause_7519_4_1_4_exp",
        "rfc": 7519,
        "section": "4.1.4",
        "level": "MUST_NOT",
        "topic": "jwt_exp",
        "role": "ResourceServer",
        "text": "The exp (expiration time) claim identifies the expiration time on or after which the JWT MUST NOT be accepted for processing.",
    },
    {
        "id": "clause_8414_3_metadata",
        "rfc": 8414,
        "section": "3",
        "level": "MUST",
        "topic": "as_metadata",
        "role": "AuthorizationServer",
        "text": "Authorization servers supporting metadata MUST make a JSON document available at /.well-known/oauth-authorization-server using the https scheme.",
    },
    {
        "id": "clause_8628_3_5_device",
        "rfc": 8628,
        "section": "3.5",
        "level": "MUST",
        "topic": "device_flow",
        "role": "Client",
        "text": "On receiving the slow_down error code in the device authorization grant, the client MUST increase its polling interval by 5 seconds.",
    },
    {
        "id": "clause_8707_2_resource",
        "rfc": 8707,
        "section": "2",
        "level": "MUST_NOT",
        "topic": "resource_indicators",
        "role": "Client",
        "text": "The resource parameter value MUST be an absolute URI, and the URI MUST NOT include a fragment component.",
    },
    {
        "id": "clause_9101_4_jar",
        "rfc": 9101,
        "section": "4",
        "level": "MUST",
        "topic": "jar",
        "role": "Client",
        "text": "A Request Object MUST contain all the parameters used to process the OAuth 2.0 authorization request represented as JWT Claims.",
    },
    {
        "id": "clause_6750_2_1_header",
        "rfc": 6750,
        "section": "2.1",
        "level": "MUST",
        "topic": "bearer_header",
        "role": "Client",
        "text": "When sending the access token in the Authorization request header field, the client uses the Bearer authentication scheme.",
    },
    {
        "id": "clause_9700_4_7_1_csrf",
        "rfc": 9700,
        "section": "4.7.1",
        "level": "MUST",
        "topic": "csrf",
        "role": "Client",
        "text": "Clients MUST protect against CSRF using the state parameter, PKCE, or the OpenID Connect nonce value bound to the user agent session.",
    },
    {
        "id": "clause_9700_4_2_4_referer",
        "rfc": 9700,
        "section": "4.2.4",
        "level": "SHOULD_NOT",
        "topic": "referer_leakage",
        "role": "AuthorizationServer",
        "text": "The page rendered as a result of the OAuth authorization response and the authorization endpoint SHOULD NOT include third-party resources or links to external sites.",
    },
    {
        "id": "clause_9700_2_5_client_auth",
        "rfc": 9700,
        "section": "2.5",
        "level": "RECOMMENDED",
        "topic": "client_auth",
        "role": "AuthorizationServer",
        "text": "It is RECOMMENDED to use asymmetric cryptography for client authentication, such as mutual TLS for OAuth 2.0 [RFC8705] or private_key_jwt.",
    },
    {
        "id": "clause_7636_4_6_verify",
        "rfc": 7636,
        "section": "4.6",
        "level": "MUST",
        "topic": "pkce_verify",
        "role": "AuthorizationServer",
        "text": "Upon receipt of the request at the token endpoint, the server MUST verify code_verifier against the previously associated code_challenge before returning tokens.",
    },
]

# Pre-seeded ambiguous domain-expert tickets surfaced in knowledge/review_queue.json
EXPERT_REVIEW_SEEDS: list[dict[str, Any]] = [
    {
        "ticket_id": "exp-9700-implicit-01",
        "rfc_number": 9700,
        "section_num": "2.1.2",
        "failed_gate": "shacl_shape",
        "diagnostics": [
            "Ambiguous conditional BCP-14 strength: RFC 9700 §2.1.2 states SHOULD NOT with an 'unless' mitigation clause, whereas community summaries frequently report MUST NOT."
        ],
        "candidate_turtle": "ietf:clause_9700_2_1_2_implicit ietf:hasLevel ietf:SHOULD_NOT .",
        "question_for_expert": "Confirm whether enterprise compliance profiles should model RFC 9700 §2.1.2 Implicit Grant as strict SHOULD NOT (verbatim BCP-14) or elevate to an org-policy MUST NOT overlay.",
        "created_at": "2026-12-31T00:00:00Z",
    },
    {
        "ticket_id": "exp-6819-refresh-02",
        "rfc_number": 6819,
        "section_num": "5.2.2.3",
        "failed_gate": "owl_consistency",
        "diagnostics": [
            "RFC 6819 is INFORMATIONAL (lowercase 'may') updated by RFC 9700 §4.14.2 (uppercase 'MUST determine based on risk assessment'). Partial clause supersession requires human review."
        ],
        "candidate_turtle": "ietf:clause_9700_4_14_2_refresh ietf:supersedesClause ietf:clause_6819_5_2_2_3_refresh .",
        "question_for_expert": "Does RFC 9700 §4.14.2 fully supersede RFC 6819 §5.2.2.3 refresh token rotation guidance, or remain additive alongside sender-constrained tokens?",
        "created_at": "2026-12-31T00:00:00Z",
    },
    {
        "ticket_id": "exp-9700-pkce-conf-03",
        "rfc_number": 9700,
        "section_num": "2.1.1",
        "failed_gate": "owl_consistency",
        "diagnostics": [
            "RFC 9700 §2.1.1 allows confidential OIDC clients to use nonce instead of PKCE (MAY), creating a role-scoped alternative requirement."
        ],
        "candidate_turtle": "ietf:clause_9700_2_1_1_pkce_conf ietf:hasLevel ietf:RECOMMENDED .",
        "question_for_expert": "Should confidential non-OIDC clients be tagged with RECOMMENDED (verbatim) while OIDC confidential clients get an explicit nonce equivalence edge?",
        "created_at": "2026-12-31T00:00:00Z",
    },
]


def _ttl_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")


def build_turtle_from_snapshots(snapshots: list[dict[str, Any]]) -> str:
    """Emit deterministic Turtle RDF triples for all 12 RFCs, stubs, sections, and clauses."""
    lines: list[str] = [TTL_PREFIXES, ""]
    known_rfcs: set[int] = {int(s["rfc_number"]) for s in snapshots}

    # Declare stub RFC nodes referenced by updates/obsoletes so SHACL chronology checks work.
    for stub_num, meta in sorted(EXTERNAL_RFC_STUBS.items()):
        if stub_num not in known_rfcs:
            lines.extend(
                [
                    f"ietf:rfc_{stub_num} a ietf:RFC ;",
                    f"    ietf:rfcNumber {stub_num} ;",
                    f'    ietf:title "{_ttl_escape(meta["title"])}" ;',
                    f"    ietf:pubYear {meta['pub_year']} ;",
                    f'    ietf:hasStatus "{meta["status"]}" .',
                    "",
                ]
            )

    for snap in snapshots:
        num = int(snap["rfc_number"])
        title = _ttl_escape(str(snap["title"]))
        status = str(snap["status"]).upper()
        year = int(snap["pub_year"])

        triples: list[str] = [
            f"ietf:rfc_{num} a ietf:RFC ;",
            f"    ietf:rfcNumber {num} ;",
            f'    ietf:title "{title}" ;',
            f"    ietf:pubYear {year} ;",
            f'    ietf:hasStatus "{status}"',
        ]
        for upd in snap.get("updates", []):
            if upd in known_rfcs or upd in EXTERNAL_RFC_STUBS:
                triples.append(f"    ; ietf:updates ietf:rfc_{int(upd)}")
        for obs in snap.get("obsoletes", []):
            if obs in known_rfcs or obs in EXTERNAL_RFC_STUBS:
                triples.append(f"    ; ietf:obsoletes ietf:rfc_{int(obs)}")
        for ref in snap.get("normative_references", []):
            if ref in known_rfcs or ref in EXTERNAL_RFC_STUBS:
                triples.append(f"    ; ietf:normativelyReferences ietf:rfc_{int(ref)}")

        triples[-1] = triples[-1] + " ."
        lines.extend(triples)
        lines.append("")

        for sec in snap.get("sections", []):
            sec_num = str(sec["section_num"])
            sec_id = f"sec_{num}_{sec_num.replace('.', '_')}"
            sec_title = _ttl_escape(str(sec["title"]))
            lines.extend(
                [
                    f"ietf:rfc_{num} ietf:hasSection ietf:{sec_id} .",
                    f"ietf:{sec_id} a ietf:Section ;",
                    f'    ietf:sectionNumber "{sec_num}" ;',
                    f'    ietf:title "{sec_title}" .',
                ]
            )
        lines.append("")

    # Emit curated high-signal NormativeClause nodes linked to their sections and supersession targets
    for clause in CURATED_CLAUSES:
        cid = clause["id"]
        rfc = int(clause["rfc"])
        sec_num = str(clause["section"])
        sec_id = f"sec_{rfc}_{sec_num.replace('.', '_')}"
        level = clause["level"]
        topic = clause["topic"]
        role = clause["role"]
        text = _ttl_escape(str(clause["text"]))

        block = [
            f"ietf:{sec_id} a ietf:Section ;",
            f'    ietf:sectionNumber "{sec_num}" ;',
            f"    ietf:definesClause ietf:{cid} .",
            f"ietf:rfc_{rfc} ietf:hasSection ietf:{sec_id} .",
            f"ietf:{cid} a ietf:NormativeClause ;",
            f"    ietf:hasLevel ietf:{level} ;",
            f"    ietf:appliesToRole ietf:{role} ;",
            f'    ietf:topic "{topic}" ;',
            f'    ietf:clauseText "{text}"',
        ]
        if "supersedes" in clause:
            block.append(f"    ; ietf:supersedesClause ietf:{clause['supersedes']}")
        block[-1] = block[-1] + " ."
        lines.extend(block)
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _load_schema_and_shapes() -> tuple[Graph, Graph]:
    schema_graph = Graph()
    schema_graph.parse(SCHEMA_PATH, format="turtle")
    shapes_graph = Graph()
    shapes_graph.parse(SHAPES_PATH, format="turtle")
    return schema_graph, shapes_graph


def _append_review_ticket(queue_path: Path, ticket: dict[str, Any]) -> None:
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if queue_path.exists():
        try:
            loaded = json.loads(queue_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except json.JSONDecodeError:
            existing = []
    existing.append(ticket)
    queue_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def _extract_clauses_node(state: IngestionState) -> IngestionState:
    ttl = state.get("repaired_turtle") or state.get("raw_turtle", "")
    trace = list(state.get("trace", []))
    trace.append({"node": "extract_clauses", "chars": len(ttl)})
    return {
        "repaired_turtle": ttl,
        "retry_count": int(state.get("retry_count", 0)),
        "max_retries": int(state.get("max_retries", 2)),
        "confidence": float(state.get("confidence", 0.95)),
        "diagnostics": [],
        "failed_gate": None,
        "accepted": False,
        "flagged_for_review": False,
        "trace": trace,
    }


def _rdf_syntax_gate_node(state: IngestionState) -> IngestionState:
    ttl = state.get("repaired_turtle", "")
    trace = list(state.get("trace", []))
    g = Graph()
    try:
        g.parse(data=ttl, format="turtle")
        trace.append({"node": "rdf_syntax_gate", "passed": True, "triples": len(g)})
        return {"failed_gate": None, "diagnostics": [], "trace": trace}
    except Exception as exc:
        msg = f"RDF Turtle syntax error: {exc}"
        trace.append({"node": "rdf_syntax_gate", "passed": False, "error": msg})
        return {"failed_gate": "rdf_syntax", "diagnostics": [msg], "trace": trace}


def _owl_consistency_gate_node(state: IngestionState) -> IngestionState:
    ttl = state.get("repaired_turtle", "")
    trace = list(state.get("trace", []))
    g = Graph()
    g.parse(data=ttl, format="turtle")

    checks = [
        (
            "Self-update or self-obsolescence detected",
            """
            PREFIX ietf: <https://ietf-lab.example.org/ontology#>
            SELECT ?r WHERE { { ?r ietf:updates ?r } UNION { ?r ietf:obsoletes ?r } }
            """,
        ),
        (
            "Direct bidirectional obsolescence contradiction",
            """
            PREFIX ietf: <https://ietf-lab.example.org/ontology#>
            SELECT ?a ?b WHERE { ?a ietf:obsoletes ?b . ?b ietf:obsoletes ?a . }
            """,
        ),
        (
            "Conflicting MUST and MUST_NOT on same NormativeClause",
            """
            PREFIX ietf: <https://ietf-lab.example.org/ontology#>
            SELECT ?c WHERE { ?c ietf:hasLevel ietf:MUST ; ietf:hasLevel ietf:MUST_NOT . }
            """,
        ),
    ]
    errors: list[str] = []
    for label, sparql in checks:
        rows = list(g.query(sparql))
        if rows:
            errors.append(f"OWL consistency violation: {label} ({rows[:3]})")

    if errors:
        trace.append({"node": "owl_consistency_gate", "passed": False, "errors": errors})
        return {"failed_gate": "owl_consistency", "diagnostics": errors, "trace": trace}

    trace.append({"node": "owl_consistency_gate", "passed": True})
    return {"failed_gate": None, "diagnostics": [], "trace": trace}


def _shacl_shape_gate_node(state: IngestionState) -> IngestionState:
    ttl = state.get("repaired_turtle", "")
    trace = list(state.get("trace", []))
    data_graph = Graph()
    data_graph.parse(data=ttl, format="turtle")
    schema_graph, shapes_graph = _load_schema_and_shapes()

    conforms, _, results_text = pyshacl.validate(
        data_graph,
        shacl_graph=shapes_graph,
        ont_graph=schema_graph,
        advanced=True,
        inference="none",
        abort_on_first=False,
    )
    if conforms:
        trace.append({"node": "shacl_shape_gate", "passed": True, "conforms": True})
        return {"failed_gate": None, "diagnostics": [], "accepted": True, "trace": trace}

    diag = [line.strip() for line in results_text.splitlines() if line.strip()][:20]
    trace.append({"node": "shacl_shape_gate", "passed": False, "conforms": False, "violations": diag[:5]})
    return {"failed_gate": "shacl_shape", "diagnostics": diag, "accepted": False, "trace": trace}


def _repair_turtle_node(state: IngestionState) -> IngestionState:
    """Apply targeted deterministic repairs using exact syntax/SHACL diagnostics."""
    ttl = state.get("repaired_turtle", "")
    retries = int(state.get("retry_count", 0)) + 1
    diagnostics = list(state.get("diagnostics", []))
    trace = list(state.get("trace", []))

    repaired = ttl
    if "@prefix ietf:" not in repaired:
        repaired = TTL_PREFIXES + "\n" + repaired

    # Fix common Turtle typos: missing terminating period before EOF or double semicolons
    repaired = re.sub(r";\s*;", ";", repaired)
    repaired = re.sub(r";\s*\.", " .", repaired)
    # Fix missing space/period at end of triple block
    stripped = repaired.rstrip()
    if stripped and not stripped.endswith("."):
        repaired = stripped + " .\n"
    # Fix unclosed quote on simple single-line literal if odd quote count
    fixed_lines: list[str] = []
    for line in repaired.splitlines():
        if line.count('"') % 2 == 1 and not line.strip().startswith("#"):
            if line.rstrip().endswith("."):
                line = line.rstrip()[:-1].rstrip() + '" .'
            elif line.rstrip().endswith(";"):
                line = line.rstrip()[:-1].rstrip() + '" ;'
            else:
                line = line + '"'
        fixed_lines.append(line)
    repaired = "\n".join(fixed_lines) + "\n"

    # Fix invalid BCP-14 spacing typo (e.g., ietf:MUST-NOT -> ietf:MUST_NOT)
    repaired = re.sub(r"ietf:(MUST|SHALL|SHOULD|NOT)-([A-Z]+)", r"ietf:\1_\2", repaired)

    trace.append(
        {
            "node": "repair_turtle",
            "retry_count": retries,
            "diagnostics_seen": diagnostics[:2],
        }
    )
    return {"repaired_turtle": repaired, "retry_count": retries, "trace": trace}


def _flag_for_expert_review_node(state: IngestionState) -> IngestionState:
    trace = list(state.get("trace", []))
    ticket: dict[str, Any] = {
        "ticket_id": f"rev-{uuid.uuid4().hex[:8]}",
        "rfc_number": int(state.get("rfc_number", 0)),
        "section_num": str(state.get("section_num", "")),
        "failed_gate": state.get("failed_gate") or "low_confidence",
        "diagnostics": list(state.get("diagnostics", [])),
        "candidate_turtle": state.get("repaired_turtle", "")[:1000],
        "question_for_expert": (
            f"Automated 3-gate validation could not confirm RFC {state.get('rfc_number', '?')} "
            f"§{state.get('section_num', '?')} within {state.get('retry_count', 0)} repairs; "
            "verify normative semantics and SHACL conformance."
        ),
        "created_at": datetime.now(UTC).isoformat(),
    }
    queue_path = Path(state.get("review_queue_path") or REVIEW_QUEUE_PATH)
    _append_review_ticket(queue_path, ticket)
    trace.append({"node": "flag_for_expert_review", "ticket_id": ticket["ticket_id"]})
    return {
        "accepted": False,
        "flagged_for_review": True,
        "review_ticket": ticket,
        "trace": trace,
    }


def _route_after_gate(
    state: IngestionState, next_gate: str
) -> str:
    if state.get("failed_gate") is None:
        return next_gate
    if int(state.get("retry_count", 0)) < int(state.get("max_retries", 2)):
        return "repair_turtle"
    return "flag_for_expert_review"


def _route_after_shacl(state: IngestionState) -> str:
    if state.get("failed_gate") is None:
        if float(state.get("confidence", 1.0)) < 0.75:
            return "flag_for_expert_review"
        return END
    if int(state.get("retry_count", 0)) < int(state.get("max_retries", 2)):
        return "repair_turtle"
    return "flag_for_expert_review"


def build_ingestion_graph() -> Any:
    """Compile Pipeline A LangGraph state machine."""
    graph = StateGraph(IngestionState)
    graph.add_node("extract_clauses", _extract_clauses_node)
    graph.add_node("rdf_syntax_gate", _rdf_syntax_gate_node)
    graph.add_node("owl_consistency_gate", _owl_consistency_gate_node)
    graph.add_node("shacl_shape_gate", _shacl_shape_gate_node)
    graph.add_node("repair_turtle", _repair_turtle_node)
    graph.add_node("flag_for_expert_review", _flag_for_expert_review_node)

    graph.add_edge(START, "extract_clauses")
    graph.add_edge("extract_clauses", "rdf_syntax_gate")
    graph.add_conditional_edges(
        "rdf_syntax_gate",
        lambda s: _route_after_gate(s, "owl_consistency_gate"),
        {
            "owl_consistency_gate": "owl_consistency_gate",
            "repair_turtle": "repair_turtle",
            "flag_for_expert_review": "flag_for_expert_review",
        },
    )
    graph.add_conditional_edges(
        "owl_consistency_gate",
        lambda s: _route_after_gate(s, "shacl_shape_gate"),
        {
            "shacl_shape_gate": "shacl_shape_gate",
            "repair_turtle": "repair_turtle",
            "flag_for_expert_review": "flag_for_expert_review",
        },
    )
    graph.add_conditional_edges(
        "shacl_shape_gate",
        _route_after_shacl,
        {
            END: END,
            "repair_turtle": "repair_turtle",
            "flag_for_expert_review": "flag_for_expert_review",
        },
    )
    graph.add_edge("repair_turtle", "rdf_syntax_gate")
    graph.add_edge("flag_for_expert_review", END)
    return graph.compile()


def validate_turtle_with_pipeline(
    turtle: str,
    rfc_number: int = 0,
    section_num: str = "all",
    confidence: float = 0.95,
    review_queue_path: Path | None = None,
    max_retries: int = 2,
) -> IngestionState:
    """Run candidate Turtle through the 3-gate validation/repair loop."""
    app = build_ingestion_graph()
    result: IngestionState = app.invoke(
        {
            "rfc_number": rfc_number,
            "section_num": section_num,
            "raw_turtle": turtle,
            "retry_count": 0,
            "max_retries": max_retries,
            "confidence": confidence,
            "review_queue_path": str(review_queue_path or REVIEW_QUEUE_PATH),
        },
        config={"recursion_limit": 20},
    )
    return result


def run_offline_pipeline() -> dict[str, Any]:
    """Generate, validate, and commit knowledge/ontology/rfc_data.ttl and review_queue.json."""
    snapshots = load_snapshots()
    ttl = build_turtle_from_snapshots(snapshots)
    REVIEW_QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    REVIEW_QUEUE_PATH.write_text(json.dumps(EXPERT_REVIEW_SEEDS, indent=2) + "\n", encoding="utf-8")

    result = validate_turtle_with_pipeline(
        turtle=ttl,
        rfc_number=0,
        section_num="corpus",
        confidence=0.98,
        review_queue_path=REVIEW_QUEUE_PATH,
    )
    if not result.get("accepted"):
        raise RuntimeError(f"Offline corpus failed 3-gate validation: {result.get('diagnostics')}")

    DATA_PATH.write_text(str(result["repaired_turtle"]), encoding="utf-8")
    g = Graph()
    g.parse(DATA_PATH, format="turtle")
    return {
        "data_path": str(DATA_PATH),
        "triples": len(g),
        "accepted": bool(result.get("accepted")),
        "review_queue_count": len(json.loads(REVIEW_QUEUE_PATH.read_text(encoding="utf-8"))),
    }


def main() -> None:
    stats = run_offline_pipeline()
    print(f"Pipeline A complete: {stats}")


if __name__ == "__main__":
    main()
