"""Published dates and vocabulary for library books, and the date/vocab selector.

The metadata is Postgres (`library.book_metadata`); the selection is a deterministic filter over the library,
written as a normal list and recorded in `library.book_selections` with its parameters and hash. The list is an
output, not a hand-curated source."""

from __future__ import annotations

import csv
import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import text

from nothingup.corpus import tokeniser
from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

store = _protocols.hook_proxy("store_mod")

PUBLIC = {
    "gutenberg",
    "common-pile-pre-1929",
    "common-pile-loc",
    "archive",
    "blbooks",
    "incunabula",
    "americanstories",
    "perseus-greek",
    "perseus-latin",
    "etcsl",
    "us-pd-news",
    "chronicling-america",
    "gutenberg-australia",
    "faded-page",
}
LICENSE_BY_SOURCE = {
    "wikipedia-simple": "cc-by-sa-4.0",
    "wikipedia-en": "cc-by-sa-4.0",
    "arc-corpus": "cc-by-sa-4.0",
}  # licensed, not public domain
REF_TOKENISER = "276c192f6fe73b4465d13175e60a6956f8767d2a"


def license_for(source: str | None) -> str:
    """The source's recorded licence: public-domain for the period sources, its own for a licensed one."""
    if source in PUBLIC:
        return "public-domain"
    return LICENSE_BY_SOURCE.get(source or "", "unknown")


# A harvested Hansard record is filed under the sitting's real year (hofreps/2002/2084-3.xml), while its text
# may call the issue number 2084 the "published" year. The harvest path is the better witness where it is there.
_HARVEST = re.compile(r"harvest:\s*[^/\s]+/((?:1[4-9]|20)\d{2})/")


def _plausible_year(year: int) -> bool:
    """A year a record may really carry: no year before printing, none in the future."""
    return 1400 <= year <= datetime.now().year


def _date_of(text_value: str | None) -> tuple[int | None, str, str | None]:
    t = (text_value or "").strip()
    h = _HARVEST.search(t)
    if h and _plausible_year(int(h.group(1))):
        return int(h.group(1)), "year", "harvest path"
    m = re.match(r"published\s+(\d{4})", t)
    if m and _plausible_year(int(m.group(1))):
        return int(m.group(1)), "year", "book.text"
    return None, "unknown", None


def backfill_dates() -> int:
    """Fill dates only where none is recorded: a later source (a harvest path, a title date, Archive.org metadata)
    may know a better year than the text, so an existing date is never overwritten."""
    with store.session() as s:
        rows = s.execute(text("select id, source, text from library.documents")).mappings().all()
        for r in rows:
            year, precision, source = _date_of(r["text"])
            if r["source"] == "wikipedia-simple":
                precision, source = "revision", "simplewiki revision timestamp"
            elif r["source"] == "wikipedia-en":
                precision, source = "snapshot", "wikimedia/wikipedia 20231101"
            s.execute(
                text(
                    "insert into library.document_metadata (document_id,published_year,date_precision,date_source) "
                    "values (:id,:y,:p,:src) on conflict (document_id) do update set "
                    "published_year=coalesce(library.document_metadata.published_year, excluded.published_year), "
                    "date_precision=case when library.document_metadata.published_year is null "
                    "then excluded.date_precision else library.document_metadata.date_precision end, "
                    "date_source=coalesce(library.document_metadata.date_source, excluded.date_source), "
                    "updated_at=now()"
                ),
                {"id": r["id"], "y": year, "p": precision, "src": source},
            )
    return len(rows)


def _shard(book_id: str, tokeniser: str = REF_TOKENISER) -> Path:
    return paths.shards_dir() / tokeniser / f"{book_id}.npy"


_TOK = None


def _vocab(book_id: str, tokeniser_id: str = REF_TOKENISER) -> tuple[int, int] | None:
    """(words, distinct word types) from the book text, not token ids: the vocabulary selector is about the
    reading vocabulary, not the 2,048-piece tokeniser."""
    global _TOK
    p = _shard(book_id, tokeniser_id)
    if not p.exists():
        return None
    if _TOK is None:
        _TOK = tokeniser.load(tokeniser_id)
    text = _TOK.text(book_id).lower()
    words = re.findall(r"[a-z]+", text)
    return len(words), len(set(words))


def vocab_for(book_ids: list[str]) -> int:
    n = 0
    with store.session() as s:
        for bid in book_ids:
            v = _vocab(bid)
            if v is None:
                continue
            s.execute(
                text(
                    "update library.document_metadata set word_count=:w, vocab_types=:v, updated_at=now() where document_id=:id"
                ),
                {"w": v[0], "v": v[1], "id": bid},
            )
            n += 1
    return n


def select(
    name: str,
    *,
    date_from: int | None = None,
    date_to: int | None = None,
    vocab_min: int | None = None,
    vocab_max: int | None = None,
    token_budget: int = 5_000_000,
    language: str = "en",
    include_unknown_dates: bool = False,
    public_domain: bool = True,
    licenses: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Filter the library by published date and token vocabulary, then take books until the token budget.
    The result is a normal list; its selection row records the parameters and the list's SHA-1."""
    if not name or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", name):
        raise ValueError("a selection name is lower-case words and hyphens")
    with store.session() as s:
        where = ["lower(b.language)=:lang"]
        params: dict[str, Any] = {"lang": language.lower()}
        if date_from is not None:
            where.append("m.published_year >= :from")
            params["from"] = date_from
        if date_to is not None:
            where.append("m.published_year <= :to")
            params["to"] = date_to
        if not include_unknown_dates:
            where.append("m.published_year is not null")
        if licenses:
            where.append("b.licence_id = any(:licenses)")
            params["licenses"] = list(licenses)
        elif public_domain:
            where.append("b.licence_id in ('public-domain','public-domain-us','public-domain-au','public-domain-ca','public-domain-us-gov','cc0-1.0')")
        rows = (
            s.execute(
                text(
                    "select b.id,b.title,b.author,b.language,b.family,b.chars,m.published_year,m.vocab_types,m.word_count "
                    "from library.documents b join library.document_metadata m on m.document_id=b.id "
                    f"where {' and '.join(where)} order by m.published_year nulls last, b.id"
                ),
                params,
            )
            .mappings()
            .all()
        )
    candidates = [dict(r) for r in rows]
    need_vocab = vocab_min is not None or vocab_max is not None
    missing = [r["id"] for r in candidates if r["vocab_types"] is None]
    if need_vocab and missing:
        vocab_for(missing)
    with store.session() as s:
        got = (
            s.execute(
                text(
                    "select document_id,vocab_types,word_count from library.document_metadata where document_id = any(:ids)"
                ),
                {"ids": [r["id"] for r in candidates]},
            )
            .mappings()
            .all()
        )
    v = {r["document_id"]: r for r in got}
    chosen = []
    used = 0
    for r in candidates:
        x = v.get(r["id"]) or {}
        words = x.get("word_count") or int((r.get("chars") or 0) / 6)
        if not words:
            continue
        if need_vocab:
            types = x.get("vocab_types")
            if types is None:
                continue
            if vocab_min is not None and types < vocab_min:
                continue
            if vocab_max is not None and types > vocab_max:
                continue
        if used + words > token_budget:
            continue
        chosen.append({**r, "vocab_types": x.get("vocab_types"), "word_count": words})
        used += words
    if not chosen:
        raise ValueError(
            f"selection {name!r} matched no books; refusing to write an empty training shelf"
        )
    out = paths.resolve(f"ships/lists/selected-{name}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["title", "author", "language", "family", "text"])
        for r in chosen:
            w.writerow(
                [
                    r["title"] or "",
                    r["author"] or "",
                    r["language"] or "en",
                    r["family"] or "",
                    f"local:{r['id']}",
                ]
            )
    sha = hashlib.sha1(out.read_bytes()).hexdigest()
    params = {
        "date_from": date_from,
        "date_to": date_to,
        "vocab_min": vocab_min,
        "vocab_max": vocab_max,
        "token_budget": token_budget,
        "language": language,
        "include_unknown_dates": include_unknown_dates,
        "public_domain": public_domain,
        "licenses": list(licenses) if licenses else None,
        "books": len(chosen),
        "tokens": used,
    }
    return {"name": name, "path": str(out), "sha1": sha, **params}


# ---------------------------------------------------------------- content types and mixes

CHILD_HINTS = ("child", "fairy", "nursery", "story", "tales", "rhyme", "primer")
DIALOGUE_HINTS = ("play", "dialog", "drama", "comedy", "tragedy", "letters")
REFERENCE_HINTS = ("dictionary", "encyclop", "grammar", "manual", "arithmetic", "geography")
NARRATIVE_HINTS = ("novel", "romance", "adventure", "story", "tales", "fiction")


def _list_ids(path: str) -> set[str]:
    p = paths.resolve(path)
    if not p.exists():
        return set()
    out = set()
    with p.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = (row.get("text") or "").strip()
            if t.startswith("local:"):
                out.add(t.split(":", 1)[1])
    return out


def classify() -> int:
    """Assign a broad content type from the known lists, the source and the title. This is a first pass, not a
    literary judgement; it is recorded so the mix parameters are auditable."""
    children = _list_ids("ships/lists/ogden-v0.1.csv") | _list_ids(
        "ships/lists/ogden-kind-general-5m-v1.csv"
    )
    knowledge = set()
    for p in paths.resolve("ships/lists").glob("knowledge-*.csv"):
        knowledge |= _list_ids(str(p))
    shelf = _list_ids("ships/lists/50m-shelf-v1.csv")
    with store.session() as s:
        rows = s.execute(text("select id,source,title from library.documents")).mappings().all()
        for r in rows:
            title = (r["title"] or "").lower()
            source = r["source"] or ""
            if r["id"] in children:
                kind = "children"
            elif any(h in title for h in CHILD_HINTS):
                kind = "children"
            elif any(h in title for h in DIALOGUE_HINTS):
                kind = "dialogue"
            elif any(h in title for h in REFERENCE_HINTS):
                kind = "reference"
            elif source in ("americanstories", "us-pd-news", "chronicling-america"):
                kind = "newspaper"
            elif r["id"] in knowledge:
                kind = "expository"
            elif r["id"] in shelf:
                kind = "narrative"
            elif source == "gutenberg":
                kind = "narrative"
            elif source in ("wikipedia-simple", "wikipedia-en"):
                kind = "reference"
            elif source == "arc-corpus":
                kind = "textbook"
            elif source in ("common-pile-pre-1929", "common-pile-loc", "archive", "blbooks"):
                kind = "expository"
            elif any(h in title for h in NARRATIVE_HINTS):
                kind = "narrative"
            else:
                kind = "other"
            s.execute(
                text(
                    "update library.document_metadata set content_type=:k, updated_at=now() where document_id=:id"
                ),
                {"k": kind, "id": r["id"]},
            )
    return len(rows)


def select_mix(
    name: str,
    weights: dict[str, float],
    *,
    date_from: int | None = None,
    date_to: int | None = None,
    vocab_min: int | None = None,
    vocab_max: int | None = None,
    token_budget: int = 5_000_000,
    language: str = "en",
    public_domain: bool = True,
    licenses: tuple[str, ...] | None = None,
    include_unknown_for: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Allocate the word budget over content types, take books in each type until its allocation, and write the
    union as one list. The allocation is the mix; the list is the materialised artifact."""
    if not weights:
        raise ValueError("a mix needs content-type weights")
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError("mix weights must sum to 1")
    with store.session() as s:
        where = ["lower(b.language)=:lang"]
        params: dict[str, Any] = {"lang": language.lower()}
        dated = ["m.published_year is not null"]
        if date_from is not None:
            dated.append("m.published_year >= :from")
            params["from"] = date_from
        if date_to is not None:
            dated.append("m.published_year <= :to")
            params["to"] = date_to
        date_clause = "(" + " and ".join(dated) + ")"
        if include_unknown_for:
            date_clause = f"({date_clause} or (m.content_type = any(:unknown_types) and b.licence_id in ('public-domain','public-domain-us','public-domain-au','cc0-1.0')))"
            params["unknown_types"] = list(include_unknown_for)
        where.append(date_clause)
        if licenses:
            where.append("b.licence_id = any(:licenses)")
            params["licenses"] = list(licenses)
        elif public_domain:
            where.append("b.licence_id in ('public-domain','public-domain-us','public-domain-au','public-domain-ca','public-domain-us-gov','cc0-1.0')")
        rows = (
            s.execute(
                text(
                    "select b.id,b.title,b.author,b.language,b.family,b.chars,m.published_year,m.content_type,m.vocab_types,m.word_count "
                    "from library.documents b join library.document_metadata m on m.document_id=b.id "
                    f"where {' and '.join(where)} order by m.published_year, b.id"
                ),
                params,
            )
            .mappings()
            .all()
        )
    candidates = [dict(r) for r in rows]
    need_vocab = vocab_min is not None or vocab_max is not None
    missing = [r["id"] for r in candidates if r["vocab_types"] is None]
    if need_vocab and missing:
        vocab_for(missing)
    with store.session() as s:
        got = (
            s.execute(
                text(
                    "select document_id,vocab_types,word_count from library.document_metadata where document_id=any(:ids)"
                ),
                {"ids": [r["id"] for r in candidates]},
            )
            .mappings()
            .all()
        )
    v = {r["document_id"]: r for r in got}
    by_type: dict[str, list[dict]] = {}
    for r in candidates:
        x = v.get(r["id"]) or {}
        words = x.get("word_count") or int((r.get("chars") or 0) / 6)
        if not words:
            continue
        if need_vocab:
            types = x.get("vocab_types")
            if types is None:
                continue
            if vocab_min is not None and types < vocab_min:
                continue
            if vocab_max is not None and types > vocab_max:
                continue
        by_type.setdefault(r["content_type"] or "other", []).append(
            {**r, "vocab_types": x.get("vocab_types"), "word_count": words}
        )
    chosen, used, got_tokens = [], 0, {}
    for kind, weight in weights.items():
        target = int(token_budget * weight)
        acc = 0
        for r in by_type.get(kind, []):
            if acc + r["word_count"] > target:
                continue
            chosen.append(r)
            acc += r["word_count"]
        got_tokens[kind] = acc
        used += acc
    if not chosen:
        raise ValueError(f"mix {name!r} matched no books")
    out = paths.resolve(f"ships/lists/mixed-{name}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["title", "author", "language", "family", "text"])
        for r in sorted(chosen, key=lambda x: (x["published_year"] or 0, x["id"])):
            w.writerow(
                [
                    r["title"] or "",
                    r["author"] or "",
                    r["language"] or "en",
                    r["family"] or "",
                    f"local:{r['id']}",
                ]
            )
    sha = hashlib.sha1(out.read_bytes()).hexdigest()
    params = {
        "mix": weights,
        "date_from": date_from,
        "date_to": date_to,
        "vocab_min": vocab_min,
        "vocab_max": vocab_max,
        "token_budget": token_budget,
        "language": language,
        "public_domain": public_domain,
        "licenses": list(licenses) if licenses else None,
        "include_unknown_for": list(include_unknown_for),
        "books": len(chosen),
        "tokens": used,
        "by_type": got_tokens,
    }
    return {"name": name, "path": str(out), "sha1": sha, **params}


SIZE_TARGET_TOKENS = {
    "300k": 6_000_000,
    "1m": 20_000_000,
    "9m": 180_000_000,
    "21m": 420_000_000,
    "50m": 1_000_000_000,
}


def content_plan(
    language: str = "en",
    preset: str = "21m",
    date_from: int | None = None,
    date_to: int | None = None,
    min_words: int | None = None,
) -> dict[str, Any]:
    """Library totals for a content planner: words by language and content type, and the size's token target.
    Word counts use the recorded metadata where it exists, else chars/6 as an estimate."""
    with store.session() as s:
        langs = (
            s.execute(
                text(
                    "select b.language as language, count(*) as books, "
                    "sum(coalesce(m.word_count, b.chars / 6.0)) as words "
                    "from library.documents b left join library.document_metadata m on m.document_id=b.id "
                    "group by b.language order by words desc nulls last"
                )
            )
            .mappings()
            .all()
        )
        where = ["lower(b.language)=:lang"]
        params: dict[str, Any] = {"lang": language.lower()}
        if date_from is not None:
            where.append("m.published_year >= :from")
            params["from"] = date_from
        if date_to is not None:
            where.append("m.published_year <= :to")
            params["to"] = date_to
        if min_words is not None:
            where.append("coalesce(m.word_count, b.chars / 6.0) >= :min_words")
            params["min_words"] = min_words
        rows = (
            s.execute(
                text(
                    "select coalesce(m.content_type, 'other') as type, count(*) as books, "
                    "sum(coalesce(m.word_count, b.chars / 6.0)) as words "
                    "from library.documents b left join library.document_metadata m on m.document_id=b.id "
                    f"where {' and '.join(where)} group by 1 order by words desc nulls last"
                ),
                params,
            )
            .mappings()
            .all()
        )
    total_words = sum(float(r["words"] or 0) for r in rows)
    target_tokens = SIZE_TARGET_TOKENS.get(preset, 420_000_000)
    return {
        "language": language,
        "preset": preset,
        "languages": [
            {"language": r["language"], "books": int(r["books"]), "words": float(r["words"] or 0)}
            for r in langs
        ],
        "types": [
            {"type": r["type"], "books": int(r["books"]), "words": float(r["words"] or 0)}
            for r in rows
        ],
        "total_words": total_words,
        "total_books": sum(int(r["books"]) for r in rows),
        "target_tokens": target_tokens,
        "target_words": target_tokens / 1.3,
    }


def selections(limit: int = 200) -> list[dict[str, Any]]:
    """Deprecated (`library.book_selections` dropped in favour of `fleet.run_documents`)."""
    return []
