"""Deterministic IETF OAuth 2.0 / Security BCP corpus ingestion and snapshot pinning."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx

TARGET_RFCS: tuple[int, ...] = (
    6749,
    6750,
    6819,
    7009,
    7519,
    7636,
    8252,
    8414,
    8628,
    8707,
    9101,
    9700,
)

SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
CHECKSUMS_FILE = SNAPSHOT_DIR / "checksums.sha256"
MANIFEST_FILE = SNAPSHOT_DIR / "manifest.json"

# Match multi-word negated BCP-14 keywords before single-word keywords so
# "MUST NOT" is never double-counted as "MUST".
BCP14_KEYWORDS: tuple[str, ...] = (
    "NOT RECOMMENDED",
    "MUST NOT",
    "SHALL NOT",
    "SHOULD NOT",
    "RECOMMENDED",
    "REQUIRED",
    "OPTIONAL",
    "MUST",
    "SHALL",
    "SHOULD",
    "MAY",
)

_BCP14_REGEX = re.compile(
    r"\b(" + "|".join(re.escape(kw) for kw in BCP14_KEYWORDS) + r")\b"
)

_SECTION_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+(.+?)\s*$")
_PAGE_FOOTER_RE = re.compile(r"^.*\s+\[Page\s+\d+\]\s*$")
_PAGE_HEADER_RE = re.compile(
    r"^RFC\s+\d+\s+.*?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\s*$"
)
_APPENDIX_OR_BACKMATTER_RE = re.compile(
    r"^(?:Appendix\s+[A-Z]\.|Authors' Addresses|Author's Address|Acknowledgements|Acknowledgments|Contributors|Index)\b"
)
_RFC_ID_RE = re.compile(r"RFC\s*0*(\d+)", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_NORM_REF_RE = re.compile(r"\[RFC0*(\d+)\]")


def extract_bcp14_keywords(text: str) -> list[str]:
    """Extract unique uppercase RFC 2119 / RFC 8174 keywords preserving order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _BCP14_REGEX.finditer(text):
        kw = match.group(1)
        if kw not in seen:
            seen.add(kw)
            ordered.append(kw)
    return ordered


def _parse_rfc_int_list(raw: Any) -> list[int]:
    if not raw:
        return []
    result: set[int] = set()
    items = raw if isinstance(raw, list) else [raw]
    for item in items:
        if isinstance(item, int):
            result.add(item)
        elif isinstance(item, str):
            for match in _RFC_ID_RE.finditer(item):
                result.add(int(match.group(1)))
    return sorted(result)


def _extract_pub_year(pub_date: str | None, fallback_time: str | None = None) -> int:
    for candidate in (pub_date or "", fallback_time or ""):
        match = _YEAR_RE.search(candidate)
        if match:
            return int(match.group(1))
    return 0


def _strip_rfc_boilerplate(raw_text: str) -> list[str]:
    """Normalize line endings and remove BOM, form-feeds, and running headers/footers."""
    normalized = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\x0c", "\n")
    cleaned_lines: list[str] = []
    for line in normalized.split("\n"):
        if _PAGE_FOOTER_RE.match(line):
            continue
        if _PAGE_HEADER_RE.match(line):
            continue
        cleaned_lines.append(line.rstrip())
    return cleaned_lines


def _is_toc_line(line: str) -> bool:
    """Detect Table of Contents lines with dotted leaders or trailing page numbers."""
    return "...." in line or bool(re.search(r"\.{3,}\s*\d+\s*$", line))


def _collapse_paragraph_lines(lines: list[str]) -> str:
    """Collapse RFC hard-wrapped prose lines into clean paragraphs."""
    paragraphs: list[str] = []
    current: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(stripped)
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs).strip()


def clean_and_parse_rfc_text(
    rfc_number: int,
    raw_text: str,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Parse cleaned RFC plain text into structured numbered sections and normative refs."""
    lines = _strip_rfc_boilerplate(raw_text)

    # Locate the first true column-0 "1.  Introduction" (or "1.  ...") heading
    # so we skip front matter and Table of Contents completely.
    start_idx = 0
    for idx, line in enumerate(lines):
        if _is_toc_line(line):
            continue
        match = _SECTION_HEADING_RE.match(line)
        if match and match.group(1) == "1":
            start_idx = idx
            break

    sections: list[dict[str, Any]] = []
    current_num: str | None = None
    current_title = ""
    current_lines: list[str] = []
    normative_refs: set[int] = set()

    def flush_section() -> None:
        nonlocal current_num, current_title, current_lines
        if current_num is None:
            return
        body = _collapse_paragraph_lines(current_lines)
        if body:
            if "normative references" in current_title.lower():
                for ref_match in _NORM_REF_RE.finditer(body):
                    ref_num = int(ref_match.group(1))
                    if ref_num != rfc_number:
                        normative_refs.add(ref_num)
            sections.append(
                {
                    "rfc_number": rfc_number,
                    "section_num": current_num,
                    "title": current_title,
                    "text": body,
                    "bcp14_keywords": extract_bcp14_keywords(body),
                }
            )
        current_num = None
        current_title = ""
        current_lines = []

    i = start_idx
    total = len(lines)
    while i < total:
        line = lines[i]
        if _APPENDIX_OR_BACKMATTER_RE.match(line) and not line.startswith(" "):
            flush_section()
            break

        if not _is_toc_line(line):
            match = _SECTION_HEADING_RE.match(line)
            if match:
                sec_num, sec_title = match.group(1), match.group(2).strip()
                # Ignore false positives like prose lines ending with long punctuation
                if len(sec_title) <= 100 and not sec_title.endswith((".", ",", ";")):
                    # Handle rare two-line wrapped headings (indented continuation before blank line)
                    j = i + 1
                    while (
                        j < total
                        and lines[j].strip()
                        and lines[j].startswith("   ")
                        and len(sec_title) < 90
                        and not lines[j].strip().startswith(("[", "-", "*", "|", "+"))
                        and not _SECTION_HEADING_RE.match(lines[j])
                        and (j + 1 < total and not lines[j + 1].strip())
                    ):
                        sec_title = f"{sec_title} {lines[j].strip()}"
                        j += 1
                    flush_section()
                    current_num = sec_num
                    current_title = re.sub(r"\s+", " ", sec_title).strip()
                    i = j
                    continue

        if current_num is not None:
            current_lines.append(line)
        i += 1

    flush_section()
    return sections, sorted(normative_refs)


async def _fetch_single_rfc(client: httpx.AsyncClient, rfc_number: int) -> dict[str, Any]:
    dt_url = f"https://datatracker.ietf.org/doc/rfc{rfc_number}/doc.json"
    meta_url = f"https://www.rfc-editor.org/rfc/rfc{rfc_number}.json"
    txt_url = f"https://www.rfc-editor.org/rfc/rfc{rfc_number}.txt"

    dt_resp, meta_resp, txt_resp = await asyncio.gather(
        client.get(dt_url),
        client.get(meta_url),
        client.get(txt_url),
    )
    dt_resp.raise_for_status()
    meta_resp.raise_for_status()
    txt_resp.raise_for_status()

    dt_json = dt_resp.json()
    meta_json = meta_resp.json()
    raw_text = txt_resp.text

    sections, normative_refs = clean_and_parse_rfc_text(rfc_number, raw_text)

    group_raw = dt_json.get("group")
    if isinstance(group_raw, dict):
        group_name = str(group_raw.get("acronym") or group_raw.get("name") or "unknown")
    elif isinstance(group_raw, str):
        group_name = group_raw
    else:
        group_name = str(meta_json.get("source") or "unknown")

    status = str(
        meta_json.get("status")
        or meta_json.get("pub_status")
        or dt_json.get("std_level")
        or "UNKNOWN"
    ).upper()
    pub_date = str(meta_json.get("pub_date") or "").strip()
    pub_year = _extract_pub_year(pub_date, str(dt_json.get("time") or ""))

    updates = _parse_rfc_int_list(meta_json.get("updates"))
    updated_by = _parse_rfc_int_list(meta_json.get("updated_by"))
    obsoletes = _parse_rfc_int_list(meta_json.get("obsoletes"))
    obsoleted_by = _parse_rfc_int_list(meta_json.get("obsoleted_by"))

    all_bcp14: list[str] = []
    seen_kw: set[str] = set()
    for sec in sections:
        for kw in sec["bcp14_keywords"]:
            if kw not in seen_kw:
                seen_kw.add(kw)
                all_bcp14.append(kw)

    return {
        "rfc_number": rfc_number,
        "title": str(meta_json.get("title") or dt_json.get("title") or "").strip(),
        "status": status,
        "pub_date": pub_date,
        "pub_year": pub_year,
        "group": group_name,
        "doi": meta_json.get("doi"),
        "pages": int(meta_json.get("page_count") or dt_json.get("pages") or 0),
        "abstract": str(meta_json.get("abstract") or dt_json.get("abstract") or "").strip(),
        "authors": list(meta_json.get("authors") or []),
        "updates": updates,
        "updated_by": updated_by,
        "obsoletes": obsoletes,
        "obsoleted_by": obsoleted_by,
        "normative_references": normative_refs,
        "bcp14_keywords": all_bcp14,
        "section_count": len(sections),
        "sources": {
            "datatracker_json": dt_url,
            "rfc_editor_json": meta_url,
            "rfc_editor_txt": txt_url,
        },
        "sections": sections,
    }


def write_checksums(snapshot_dir: Path = SNAPSHOT_DIR) -> Path:
    """Generate SHA-256 checksums for all RFC snapshots and manifest.json."""
    repo_root = snapshot_dir.parent.parent
    files = sorted(snapshot_dir.glob("rfc_*.json"))
    manifest = snapshot_dir / "manifest.json"
    if manifest.exists():
        files.append(manifest)

    lines: list[str] = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = path.relative_to(repo_root).as_posix()
        lines.append(f"{digest}  {rel}")

    out_path = snapshot_dir / "checksums.sha256"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


async def ingest_all_rfcs(rfcs: tuple[int, ...] = TARGET_RFCS) -> dict[str, Any]:
    """Download, clean, parse, and pin all target RFC snapshots with SHA-256 checksums."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(20.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        snapshots = await asyncio.gather(*(_fetch_single_rfc(client, num) for num in rfcs))

    manifest_entries: list[dict[str, Any]] = []
    for snap in sorted(snapshots, key=lambda s: int(s["rfc_number"])):
        rfc_num = int(snap["rfc_number"])
        out_file = SNAPSHOT_DIR / f"rfc_{rfc_num}.json"
        out_file.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest_entries.append(
            {
                "rfc_number": rfc_num,
                "title": snap["title"],
                "status": snap["status"],
                "pub_date": snap["pub_date"],
                "pub_year": snap["pub_year"],
                "group": snap["group"],
                "updates": snap["updates"],
                "updated_by": snap["updated_by"],
                "obsoletes": snap["obsoletes"],
                "obsoleted_by": snap["obsoleted_by"],
                "section_count": snap["section_count"],
                "snapshot_file": f"knowledge/snapshots/rfc_{rfc_num}.json",
            }
        )

    manifest = {
        "corpus": "ietf-oauth2-security-bcp",
        "rfc_count": len(manifest_entries),
        "rfcs": manifest_entries,
    }
    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_checksums(SNAPSHOT_DIR)
    return manifest


def load_snapshots(snapshot_dir: Path = SNAPSHOT_DIR) -> list[dict[str, Any]]:
    """Load all pinned RFC snapshots from disk sorted by RFC number."""
    paths = sorted(snapshot_dir.glob("rfc_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def main() -> None:
    manifest = asyncio.run(ingest_all_rfcs())
    print(f"Ingested {manifest['rfc_count']} RFC snapshots into {SNAPSHOT_DIR}")
    for entry in manifest["rfcs"]:
        print(
            f"  RFC {entry['rfc_number']}: {entry['pub_year']} | {entry['status']} | "
            f"{entry['section_count']} sections | updates={entry['updates']} | "
            f"updated_by={entry['updated_by']} | obsoletes={entry['obsoletes']}"
        )


if __name__ == "__main__":
    main()
