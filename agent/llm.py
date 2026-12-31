"""Gemini 2.5 Flash client with native structured outputs and deterministic MockLLMClient."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Protocol

from agent.prompts import COMPLIANCE_SYSTEM_INSTRUCTION, build_compliance_user_payload
from agent.scaffolds import BCP14_STRENGTH, BCP14Level, Citation, ComplianceBrief, SupersededClause
from config.settings import Settings, get_settings

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_BCP14_ORDER: tuple[str, ...] = (
    "MUST NOT",
    "SHALL NOT",
    "SHOULD NOT",
    "NOT RECOMMENDED",
    "MUST",
    "REQUIRED",
    "SHALL",
    "SHOULD",
    "RECOMMENDED",
    "MAY",
    "OPTIONAL",
)


class LLMClient(Protocol):
    """Protocol implemented by both GeminiLLMClient and MockLLMClient."""

    async def synthesize_brief(
        self,
        *,
        query: str,
        mode: str,
        chunks: list[dict[str, Any]],
        superseded_clauses: list[dict[str, Any]],
        grounding_errors: list[str] | None = None,
    ) -> ComplianceBrief: ...


def _pick_bcp14_from_sentence(sentence: str, allowed_levels: list[str]) -> BCP14Level:
    for kw in _BCP14_ORDER:
        if re.search(rf"\b{re.escape(kw)}\b", sentence):
            return kw  # type: ignore[return-value]
    for kw in _BCP14_ORDER:
        if kw in allowed_levels:
            return kw  # type: ignore[return-value]
    return "NONE"


def _extract_best_quote(text: str, preferred_level: str | None = None) -> tuple[str, BCP14Level]:
    """Pick the most informative verbatim normative sentence from retrieved chunk text."""
    body = text.split("\n", 1)[-1].strip()
    body = re.sub(r"\s+", " ", body)
    if not body:
        return "", "NONE"

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(body) if len(s.strip()) >= 12]
    if not sentences:
        return body[:260], "NONE"

    if preferred_level and preferred_level != "NONE":
        for sent in sentences:
            if re.search(rf"\b{re.escape(preferred_level)}\b", sent):
                return sent[:280], preferred_level  # type: ignore[return-value]

    # Prefer sentences carrying uppercase BCP-14 keywords
    best_sent = sentences[0]
    best_level: BCP14Level = "NONE"
    best_strength = -1
    for sent in sentences:
        lvl = _pick_bcp14_from_sentence(sent, [])
        strength = BCP14_STRENGTH.get(lvl, 0)
        if strength > best_strength:
            best_sent = sent
            best_level = lvl
            best_strength = strength
            if strength == 3:
                break

    return best_sent[:280], best_level


class MockLLMClient:
    """Deterministic evidence-only synthesizer for offline CI and tests.

    Synthesizes strictly from the chunks and supersession records handed to it:
    in vector_only mode it reflects whatever chunk was retrieved (e.g., RFC 6749),
    while in hybrid mode drift_reconciler injects updating RFC 9700/8252 clauses first.
    """

    async def synthesize_brief(
        self,
        *,
        query: str,
        mode: str,
        chunks: list[dict[str, Any]],
        superseded_clauses: list[dict[str, Any]],
        grounding_errors: list[str] | None = None,
    ) -> ComplianceBrief:
        del query, grounding_errors
        if not chunks:
            return ComplianceBrief(
                active_requirement="Insufficient authoritative IETF RFC evidence in the corpus to answer this query.",
                bcp14_level="NONE",
                superseded_clauses=[],
                citations=[],
                confidence=0.0,
                abstained=True,
                reasoning_trace=[f"mode={mode}", "abstained=no_evidence"],
            )

        # In hybrid mode prefer active (non-superseded) chunks injected by drift_reconciler.
        active_chunks = [c for c in chunks if not c.get("status_tag")]
        candidates = active_chunks if active_chunks else chunks
        primary = candidates[0]

        preferred_lvl = primary.get("preferred_bcp14_level")
        quote, level = _extract_best_quote(str(primary.get("text", "")), preferred_lvl)
        if level == "NONE" and primary.get("bcp14_levels"):
            level = _pick_bcp14_from_sentence(quote, list(primary["bcp14_levels"]))

        # Guard against silent level mismatch with explicit ontology level when grounded in quote
        if preferred_lvl and preferred_lvl in quote and preferred_lvl in BCP14_STRENGTH:
            level = preferred_lvl  # type: ignore[assignment]

        citations: list[Citation] = [
            Citation(
                rfc_number=int(primary["rfc_number"]),
                section=str(primary["section_num"]),
                bcp14_level=level,
                quote=quote,
            )
        ]

        # Add secondary active citation when helpful and distinct
        for extra in candidates[1:3]:
            if int(extra["rfc_number"]) == int(primary["rfc_number"]) and str(
                extra["section_num"]
            ) == str(primary["section_num"]):
                continue
            eq, elvl = _extract_best_quote(str(extra.get("text", "")))
            if eq:
                citations.append(
                    Citation(
                        rfc_number=int(extra["rfc_number"]),
                        section=str(extra["section_num"]),
                        bcp14_level=elvl,
                        quote=eq,
                    )
                )
            if len(citations) >= 2:
                break

        sup_models = [SupersededClause(**item) for item in superseded_clauses]
        rfc_num = int(primary["rfc_number"])
        sec_num = str(primary["section_num"])
        sec_title = str(primary.get("section_title", "")).strip()

        if sup_models:
            summary = (
                f"Per RFC {rfc_num} §{sec_num} ({sec_title}) [{level}]: {quote} "
                f"(Supersedes {sup_models[0].status_tag} on RFC {sup_models[0].old_rfc} §{sup_models[0].old_section})."
            )
            confidence = 0.96
        else:
            summary = f"Per RFC {rfc_num} §{sec_num} ({sec_title}) [{level}]: {quote}"
            confidence = 0.84 if level != "NONE" else 0.68

        return ComplianceBrief(
            active_requirement=summary,
            bcp14_level=level,
            superseded_clauses=sup_models,
            citations=citations,
            confidence=confidence,
            abstained=False,
            reasoning_trace=[
                f"mode={mode}",
                f"primary=RFC{rfc_num}:{sec_num}",
                f"bcp14={level}",
                f"superseded_count={len(sup_models)}",
            ],
        )


class GeminiLLMClient:
    """Google GenAI SDK client targeting gemini-2.5-flash with native response_schema."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def _call_sync(self, contents: str) -> ComplianceBrief:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self._model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=COMPLIANCE_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ComplianceBrief,
                max_output_tokens=1024,
                temperature=0.0,
            ),
        )
        if getattr(response, "parsed", None) is not None and isinstance(
            response.parsed, ComplianceBrief
        ):
            return response.parsed
        raw_text = response.text or "{}"
        return ComplianceBrief.model_validate_json(raw_text)

    async def synthesize_brief(
        self,
        *,
        query: str,
        mode: str,
        chunks: list[dict[str, Any]],
        superseded_clauses: list[dict[str, Any]],
        grounding_errors: list[str] | None = None,
    ) -> ComplianceBrief:
        payload = build_compliance_user_payload(
            query=query,
            mode=mode,
            chunks=chunks,
            superseded_clauses=superseded_clauses,
            grounding_errors=grounding_errors,
        )
        return await asyncio.to_thread(self._call_sync, payload)


def build_llm_client(settings: Settings | None = None) -> LLMClient:
    """Instantiate GeminiLLMClient when LLM_MODE=gemini and key is set, else MockLLMClient."""
    cfg = settings or get_settings()
    if cfg.LLM_MODE == "gemini" and cfg.GEMINI_API_KEY is not None:
        api_key = cfg.GEMINI_API_KEY.get_secret_value().strip()
        if api_key:
            return GeminiLLMClient(api_key=api_key, model=cfg.GEMINI_MODEL)
    return MockLLMClient()
