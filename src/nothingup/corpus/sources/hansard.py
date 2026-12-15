"""Hansard — the Commonwealth Parliament's debates, research-only (16 November).

The digitisations are the XML harvest of ParlInfo's Hansard (House and Senate, 1901–1980, one file a sitting day;
Tim Sherratt's `hansard-xml`, ~4 GB). The licence is **CC BY-NC-ND** (the Parliament's website terms), so the
source is `research_only` in the catalogue: it may feed only a **non-commercial** model family, with attribution
and no verbatim regurgitation (the ND guard, `thorp/guard.py`).

The harvest itself is a download, not something this adapter does: point it at the XML directory and it reads
each sitting day as a text. The tags are stripped, the speaker turns kept as lines.

    NOTHINGUP_HANSARD_XML=/path/to/hansard-xml uv run thorp gather hansard --limit 5

A file whose text is short (a contents page) is skipped and counted.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "hansard"
PREFIX = "hans-"
NAME = "Hansard (Commonwealth Parliament)"
ENV = "NOTHINGUP_HANSARD_XML"
_TAG = re.compile(r"<[^>]+>")


def _dir() -> Path:
    p = (os.environ.get(ENV) or "").strip()
    if not p:
        # the harvest unzips to data/hansard/hansard-xml-master; accept that without an env var
        for candidate in (
            paths.data_dir() / "hansard-xml",
            paths.data_dir() / "hansard" / "hansard-xml-master",
        ):
            if candidate.is_dir():
                return candidate
        raise RuntimeError(
            f"{ENV} is not set and data/hansard-xml is absent: the Hansard XML harvest (ParlInfo, 1901-2005, "
            "one file a sitting day, ~6.8 GB) is a download; unzip it under data/hansard/ or set the variable "
            "to its directory (github.com/wragge/hansard-xml). The catalogue marks it research-only (CC BY-NC-ND)."
        )
    d = Path(p)
    if not d.is_dir():
        raise RuntimeError(f"{ENV}={p!r} is not a directory")
    return d


def _text(path: Path) -> str:
    """Strip XML markup into clean paragraph lines, dropping structural metadata tags and unescaping entities."""
    import html
    import xml.etree.ElementTree as ET

    raw = path.read_text(encoding="utf-8", errors="replace")
    skip_tags = {
        "session.header", "name.id", "electorate", "party", "in.gov", "first.speech",
        "page.no", "time.stamp", "role", "type", "sub.debate.info", "debateinfo",
    }
    try:
        root = ET.fromstring(raw)
        lines: list[str] = []

        def _walk(el: ET.Element) -> None:
            tag = el.tag.rsplit("}", 1)[-1].lower()
            if tag in skip_tags:
                return
            if tag in ("para", "p", "talk.text", "interjection", "speech", "heading", "title") and not list(el):
                txt = " ".join("".join(el.itertext()).split())
                if txt:
                    lines.append(html.unescape(txt))
                return
            if tag in ("para", "p"):
                parts: list[str] = []
                if el.text:
                    parts.append(el.text)
                for child in el:
                    ctag = child.tag.rsplit("}", 1)[-1].lower()
                    if ctag not in skip_tags:
                        parts.append("".join(child.itertext()))
                    if child.tail:
                        parts.append(child.tail)
                txt = " ".join("".join(parts).split())
                if txt:
                    lines.append(html.unescape(txt))
                return
            for child in el:
                _walk(child)

        _walk(root)
        if lines:
            return "\n".join(lines)
    except ET.ParseError:
        pass
    body = _TAG.sub("\n", raw)
    body = re.sub(r"\n{2,}", "\n", body)
    return "\n".join(" ".join(html.unescape(ln).split()) for ln in body.splitlines() if ln.strip())


class Hansard:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # the speakers are named; the file is a record, not an authored book
    research_only = True

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        if limit is not None and limit <= 0:
            return
        root = _dir()
        files = sorted(root.rglob("*.xml"))[offset : offset + limit if limit is not None else None]
        for f in files:
            text = _text(f)
            if len(text) < 500:
                continue
            year = None
            m = re.search(r"(1[89]\d{2}|20\d{2})", f.stem)
            if m:
                year = int(m.group(1))
            rel = f.relative_to(root)
            # Include relative path (e.g. hofreps/2020/2020-02-04 vs senate/2020/2020-02-04) to prevent collisions.
            ident_raw = str(rel.with_suffix("")).replace("/", "-")
            yield BulkBook(
                ident=safe_id(ident_raw),
                title=f"{rel.parts[0]} {f.stem}" if len(rel.parts) > 1 else f.stem,
                authors="",  # a sitting day has many speakers; the record, not an author
                language="en",
                published=year,
                origin=f"https://parlinfo.aph.gov.au/ (harvest: {rel}; research-only, CC BY-NC-ND)",
                text=text,
                extra={"source": KEY, "research_only": True, "licence": "CC BY-NC-ND"},
            )


register_bulk(Hansard())
