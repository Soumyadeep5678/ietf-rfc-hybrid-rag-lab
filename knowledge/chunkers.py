"""Chunking strategies for IETF RFC documents with BCP-14 sentence-boundary integrity."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from knowledge.ingest_ietf import extract_bcp14_keywords

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_BCP14_CHECK_RE = re.compile(
    r"\b(?:NOT RECOMMENDED|MUST NOT|SHALL NOT|SHOULD NOT|RECOMMENDED|REQUIRED|OPTIONAL|MUST|SHALL|SHOULD|MAY)\b"
)


class Chunk(BaseModel):
    """Strict immutable chunk schema carrying RFC lifecycle and BCP-14 metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    rfc_number: int
    section_num: str
    section_title: str
    rfc_status: str
    updated_by: list[int]
    obsoleted_by: list[int]
    bcp14_levels: list[str]
    text: str


def _split_sentences_preserving_bcp14(paragraph: str) -> list[str]:
    """Split a paragraph into complete sentences without breaking around BCP-14 clauses."""
    parts = _SENTENCE_SPLIT_RE.split(paragraph.strip())
    return [part.strip() for part in parts if part.strip()]


def contains_bcp14_keyword(text: str) -> bool:
    """Return True if text contains any uppercase RFC 2119 / RFC 8174 keyword."""
    return bool(_BCP14_CHECK_RE.search(text))


def fixed_token_chunker(
    snapshots: list[dict[str, Any]],
    chunk_size: int = 256,
    overlap: int = 50,
) -> list[Chunk]:
    """Baseline fixed word-token sliding-window chunker across full RFC text."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")

    chunks: list[Chunk] = []
    step = chunk_size - overlap

    for snap in snapshots:
        rfc_num = int(snap["rfc_number"])
        rfc_status = str(snap["status"])
        updated_by = [int(x) for x in snap.get("updated_by", [])]
        obsoleted_by = [int(x) for x in snap.get("obsoleted_by", [])]

        # Build a flattened token stream tagged with section metadata for attribution.
        tokens: list[tuple[str, str, str]] = []
        for sec in snap.get("sections", []):
            sec_num = str(sec["section_num"])
            sec_title = str(sec["title"])
            header_words = f"Section {sec_num} {sec_title}.".split()
            for w in header_words:
                tokens.append((w, sec_num, sec_title))
            for w in str(sec["text"]).split():
                tokens.append((w, sec_num, sec_title))

        idx = 0
        chunk_idx = 0
        while idx < len(tokens):
            window = tokens[idx : idx + chunk_size]
            if not window:
                break
            text = " ".join(tok[0] for tok in window)
            sec_num = window[0][1]
            sec_title = window[0][2]
            chunks.append(
                Chunk(
                    chunk_id=f"fixed-rfc{rfc_num}-{chunk_idx}",
                    rfc_number=rfc_num,
                    section_num=sec_num,
                    section_title=sec_title,
                    rfc_status=rfc_status,
                    updated_by=updated_by,
                    obsoleted_by=obsoleted_by,
                    bcp14_levels=extract_bcp14_keywords(text),
                    text=text,
                )
            )
            chunk_idx += 1
            if idx + chunk_size >= len(tokens):
                break
            idx += step

    return chunks


def _recursive_split_text(text: str, max_chars: int, separators: tuple[str, ...]) -> list[str]:
    """Recursively split text using a hierarchy of separators."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars or not separators:
        return [cleaned] if cleaned else []

    sep = separators[0]
    rest = separators[1:]
    parts = cleaned.split(sep)
    if len(parts) == 1:
        return _recursive_split_text(cleaned, max_chars, rest)

    merged: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                merged.append(current.strip())
            if len(part) > max_chars:
                merged.extend(_recursive_split_text(part, max_chars, rest))
                current = ""
            else:
                current = part
    if current:
        merged.append(current.strip())
    return merged


def recursive_char_chunker(
    snapshots: list[dict[str, Any]],
    max_chars: int = 1000,
    overlap: int = 150,
) -> list[Chunk]:
    """Recursive character-based chunker with trailing overlap."""
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Require max_chars > 0 and 0 <= overlap < max_chars")

    separators = ("\n\n", "\n", ". ", " ")
    chunks: list[Chunk] = []

    for snap in snapshots:
        rfc_num = int(snap["rfc_number"])
        rfc_status = str(snap["status"])
        updated_by = [int(x) for x in snap.get("updated_by", [])]
        obsoleted_by = [int(x) for x in snap.get("obsoleted_by", [])]

        for sec in snap.get("sections", []):
            sec_num = str(sec["section_num"])
            sec_title = str(sec["title"])
            body = f"RFC {rfc_num} §{sec_num} {sec_title}\n\n{sec['text']}".strip()
            pieces = _recursive_split_text(body, max_chars=max_chars, separators=separators)
            for part_idx, piece in enumerate(pieces):
                if part_idx > 0 and overlap > 0:
                    prev_tail = pieces[part_idx - 1][-overlap:].strip()
                    text = f"{prev_tail} {piece}".strip()
                else:
                    text = piece
                chunks.append(
                    Chunk(
                        chunk_id=f"rec-rfc{rfc_num}-{sec_num}-{part_idx}",
                        rfc_number=rfc_num,
                        section_num=sec_num,
                        section_title=sec_title,
                        rfc_status=rfc_status,
                        updated_by=updated_by,
                        obsoleted_by=obsoleted_by,
                        bcp14_levels=extract_bcp14_keywords(text),
                        text=text,
                    )
                )

    return chunks


def _build_breadcrumb(rfc_num: int, sec_num: str, title_map: dict[str, str]) -> str:
    """Construct hierarchical section breadcrumb header, e.g. '2 > 2.1 > 2.1.2'."""
    parts = sec_num.split(".")
    crumbs: list[str] = []
    for i in range(1, len(parts) + 1):
        ancestor = ".".join(parts[:i])
        ancestor_title = title_map.get(ancestor)
        if ancestor_title:
            crumbs.append(f"§{ancestor} {ancestor_title}")
    chain = " > ".join(crumbs) if crumbs else f"§{sec_num}"
    return f"[RFC {rfc_num} | {chain}]"


def rfc_section_bcp14_chunker(
    snapshots: list[dict[str, Any]],
    max_chars: int = 1200,
) -> list[Chunk]:
    """Structure-aware chunker preserving numbered RFC sections and BCP-14 sentences."""
    chunks: list[Chunk] = []

    for snap in snapshots:
        rfc_num = int(snap["rfc_number"])
        rfc_status = str(snap["status"])
        updated_by = [int(x) for x in snap.get("updated_by", [])]
        obsoleted_by = [int(x) for x in snap.get("obsoleted_by", [])]
        sections = snap.get("sections", [])
        title_map = {str(s["section_num"]): str(s["title"]) for s in sections}

        for sec in sections:
            sec_num = str(sec["section_num"])
            sec_title = str(sec["title"])
            body = str(sec["text"]).strip()
            if not body:
                continue

            breadcrumb = _build_breadcrumb(rfc_num, sec_num, title_map)
            paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
            sentences: list[str] = []
            for para in paragraphs:
                # Keep bulleted/short normative statements intact, split prose on sentence boundaries.
                if para.startswith(("*", "-", "o ")):
                    sentences.append(para)
                else:
                    sentences.extend(_split_sentences_preserving_bcp14(para))

            if not sentences:
                sentences = [body]

            grouped: list[str] = []
            current_group: list[str] = []
            current_len = len(breadcrumb) + 1

            for sent in sentences:
                sent_len = len(sent) + 1
                # Never split a sentence (especially one with BCP-14 keywords) mid-sentence.
                # Only start a new chunk between complete sentences when over max_chars.
                if current_group and current_len + sent_len > max_chars:
                    grouped.append(" ".join(current_group).strip())
                    current_group = [sent]
                    current_len = len(breadcrumb) + 1 + sent_len
                else:
                    current_group.append(sent)
                    current_len += sent_len

            if current_group:
                grouped.append(" ".join(current_group).strip())

            for part_idx, content in enumerate(grouped):
                full_text = f"{breadcrumb}\n{content}"
                chunks.append(
                    Chunk(
                        chunk_id=f"sec-rfc{rfc_num}-{sec_num}-{part_idx}",
                        rfc_number=rfc_num,
                        section_num=sec_num,
                        section_title=sec_title,
                        rfc_status=rfc_status,
                        updated_by=updated_by,
                        obsoleted_by=obsoleted_by,
                        bcp14_levels=extract_bcp14_keywords(content),
                        text=full_text,
                    )
                )

    return chunks
