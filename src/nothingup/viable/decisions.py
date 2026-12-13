"""The decision book, read from S5 Postgres (`metasystem.s5_decision_book`, `metasystem.s5_decisions`).

The record used to be one markdown file at the repository root (`DECISIONS.md`): a title, an intro, and
hundreds of `##` sections. It lives here now — one singleton book row and one row per section, in document
order, with a generated `search` column and a GIN index. No markdown file is a source of truth, and there is
no exporter back to one. The file was deleted on 18 November (Justin: "all decisions.md should be in postgres,
not in a markdown file and they should be the decisions that back policy in the liberty machine"); `git show`
still has it, and `merge` reads a legacy file without letting it delete a decision the store made.

A decision names the policy it backs in `metasystem.s5_decisions.policy_key` (`back`, `for_policy`), so the book and the
Liberty Machine are one record rather than two that drift.

The parser is deliberately markdown-aware in one respect only: a `##` inside a fenced block (``` or ~~~) is
body text, never a heading. Slugs come from headings and duplicates are disambiguated in document order
(`same-title`, `same-title-2`, ...), so importing the same file twice gives the same rows.

    python -m thorp.decisions import [path]   # replace the book and its rows, one transaction
    python -m thorp.decisions list [--limit N] [--offset N]
    python -m thorp.decisions search QUERY
    python -m thorp.decisions show SLUG
    python -m thorp.decisions add --title TITLE --file BODY.md
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

from sqlalchemy import text

from nothingup.viable import store

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "DECISIONS.md"

_H1 = re.compile(r"^#\s+(.*)$")
_H2 = re.compile(r"^##\s+(.*)$")
# a fence opens with three or more backticks or tildes, indented at most three spaces
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_CLOSE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*$")


def _clean_heading(text_: str) -> str:
    """A heading's text, without CommonMark's optional closing #s."""
    return re.sub(r"\s+#+\s*$", "", text_).strip()


def _open_fence(line: str) -> tuple[str, int] | None:
    m = _FENCE.match(line)
    if not m:
        return None
    marker, info = m.group(1), m.group(2)
    # CommonMark: a backtick fence's info string may not contain a backtick
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker)


def _closes_fence(line: str, fence: tuple[str, int]) -> bool:
    m = _CLOSE.match(line)
    if not m or m.group(1)[0] != fence[0]:
        return False
    return len(m.group(1)) >= fence[1]


def _slugify(title: str) -> str:
    """A heading's slug: ASCII, lower case, words joined by hyphens."""
    s = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s or "section"


def _unique_slug(base: str, used: set[str]) -> str:
    """The first free slug for this title in document order: `x`, then `x-2`, `x-3`, ..."""
    slug, n = base, 2
    while slug in used:
        slug = f"{base}-{n}"
        n += 1
    used.add(slug)
    return slug


def parse_markdown(text_: str) -> dict:
    """Parse a decision book: the `#` title, the intro before the first `##`, then each `##` section.

    Returns ``{"title", "intro", "entries"}``; each entry is ``{"ordinal", "slug", "title", "body"}``.
    A heading inside a fenced block is not a heading; headings are not allowed to be indented.
    """
    title: str | None = None
    intro: list[str] = []
    sections: list[dict] = []
    current: dict | None = None
    fence: tuple[str, int] | None = None

    for line in text_.splitlines():
        if fence is not None:
            (current["body"] if current else intro).append(line)
            if _closes_fence(line, fence):
                fence = None
            continue

        opened = _open_fence(line)
        if opened is not None:
            fence = opened
            (current["body"] if current else intro).append(line)
            continue

        h1 = _H1.match(line)
        if h1 and title is None:
            title = _clean_heading(h1.group(1))
            continue

        h2 = _H2.match(line)
        if h2:
            current = {"title": _clean_heading(h2.group(1)), "body": []}
            sections.append(current)
            continue

        (current["body"] if current else intro).append(line)

    used: set[str] = set()
    entries = []
    for ordinal, section in enumerate(sections, 1):
        section_title = section["title"] or "Untitled section"
        entries.append(
            {
                "ordinal": ordinal,
                "slug": _unique_slug(_slugify(section_title), used),
                "title": section_title,
                "body": "\n".join(section["body"]).strip("\n"),
            }
        )

    return {"title": title or "", "intro": "\n".join(intro).strip("\n"), "entries": entries}


def parse_file(path: str | Path) -> dict:
    """Parse a markdown file; a file without a `#` title takes its stem as the title."""
    p = Path(path)
    parsed = parse_markdown(p.read_text(encoding="utf-8"))
    if not parsed["title"]:
        parsed["title"] = p.stem.replace("-", " ").replace("_", " ").title()
    return parsed


# ---------------------------------------------------------------- the store


def _entry(row) -> dict:
    out = {
        "ordinal": row["ordinal"],
        "slug": row["slug"],
        "title": row["title"],
        "body": row["body"],
    }
    if "policy_key" in row:
        out["policy_key"] = row["policy_key"]
    return out


def _iso(value):
    return value.isoformat() if hasattr(value, "isoformat") else value


def import_path(path: str | Path = DEFAULT_PATH) -> int:
    """Replace the book and every decision row from a markdown file, in one transaction.

    Idempotent: the same file imported twice leaves the same rows. Returns the number of sections.
    """
    parsed = parse_file(path)
    with store.session() as s:
        s.execute(text("delete from metasystem.s5_decisions"))
        s.execute(
            text(
                "insert into metasystem.s5_decision_book (id, title, intro, updated_at) "
                "values (1, :title, :intro, now()) "
                "on conflict (id) do update set title = excluded.title, intro = excluded.intro, "
                "updated_at = now()"
            ),
            {"title": parsed["title"], "intro": parsed["intro"]},
        )
        if parsed["entries"]:
            s.execute(
                text(
                    "insert into metasystem.s5_decisions (ordinal, slug, title, body) "
                    "values (:ordinal, :slug, :title, :body)"
                ),
                parsed["entries"],
            )
    return len(parsed["entries"])


def merge_path(path: str | Path = DEFAULT_PATH) -> dict:
    """Add the sections a markdown file has and the book does not. Never delete one.

    `import_path` replaces the book, which is right only while the file is the source of truth. It is not:
    decisions are written in the store now (`add`), and some were never in the file at all (the Hansard and
    Trove corpus decisions, 17 November). A merge takes the file's sections that the book lacks and appends
    them in file order, so a file that has fallen behind the store costs nothing and a file that is ahead of
    it fills the gap. Returns how many were added and their titles.
    """
    parsed = parse_file(path)
    with store.session() as s:
        have = {r[0] for r in s.execute(text("select title from metasystem.s5_decisions"))}
        used = {r[0] for r in s.execute(text("select slug from metasystem.s5_decisions"))}
        ordinal = int(s.execute(text("select coalesce(max(ordinal), 0) from metasystem.s5_decisions")).scalar_one())
        rows, added = [], []
        for e in parsed["entries"]:
            if e["title"] in have:
                continue
            ordinal += 1
            slug = _unique_slug(_slugify(e["title"]), used)
            used.add(slug)
            rows.append({"ordinal": ordinal, "slug": slug, "title": e["title"], "body": e["body"]})
            added.append(e["title"])
        if rows:
            s.execute(
                text(
                    "insert into metasystem.s5_decisions (ordinal, slug, title, body) "
                    "values (:ordinal, :slug, :title, :body)"
                ),
                rows,
            )
        s.execute(
            text(
                "insert into metasystem.s5_decision_book (id, title, intro, updated_at) "
                "values (1, :title, :intro, now()) "
                "on conflict (id) do update set "
                "title = case when metasystem.s5_decision_book.title = '' then excluded.title else metasystem.s5_decision_book.title end, "
                "intro = case when metasystem.s5_decision_book.intro = '' then excluded.intro else metasystem.s5_decision_book.intro end, "
                "updated_at = now()"
            ),
            {"title": parsed["title"], "intro": parsed["intro"]},
        )
    return {"added": len(rows), "titles": added}


def book() -> dict:
    """The book's singleton row: its title, intro and when it was last imported."""
    with store.session() as s:
        row = (
            s.execute(text("select title, intro, updated_at from metasystem.s5_decision_book where id = 1"))
            .mappings()
            .first()
        )
    if row is None:
        return {"title": "", "intro": "", "updated_at": None}
    return {"title": row["title"], "intro": row["intro"], "updated_at": _iso(row["updated_at"])}


def entries(q: str | None = None, limit: int = 20, offset: int = 0) -> list[dict]:
    """The sections in document order, or the best matches for `q` first (Postgres full-text search).

    `limit <= 0` means no limit; `offset` skips that many rows.
    """
    limit = int(limit)
    offset = max(0, int(offset))
    sql = "select ordinal, slug, title, body, policy_key from metasystem.s5_decisions"
    params: dict = {}
    if q and q.strip():
        sql += " where search @@ plainto_tsquery('english', :q)"
        params["q"] = q
        sql += " order by ts_rank(search, plainto_tsquery('english', :q)) desc, ordinal"
    else:
        sql += " order by ordinal"
    if limit > 0:
        sql += " limit :limit"
        params["limit"] = limit
    if offset:
        sql += " offset :offset"
        params["offset"] = offset
    with store.session() as s:
        rows = s.execute(text(sql), params).mappings().all()
    return [_entry(r) for r in rows]


def get(slug: str) -> dict | None:
    """One section by slug, or None."""
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "select ordinal, slug, title, body, policy_key from metasystem.s5_decisions where slug = :slug"
                ),
                {"slug": slug},
            )
            .mappings()
            .first()
        )
    return _entry(row) if row else None


def count(q: str | None = None) -> int:
    """How many sections there are, or how many match `q`."""
    sql = "select count(*) from metasystem.s5_decisions"
    params: dict = {}
    if q and q.strip():
        sql += " where search @@ plainto_tsquery('english', :q)"
        params["q"] = q
    with store.session() as s:
        return int(s.execute(text(sql), params).scalar_one())


def add(title: str, body: str) -> dict:
    """Append one section with a generated, unique slug; the book's updated_at moves with it."""
    title = title.strip()
    if not title:
        raise ValueError("a decision needs a title")
    with store.session() as s:
        row = s.execute(text("select coalesce(max(ordinal), 0) from metasystem.s5_decisions")).scalar_one()
        ordinal = int(row) + 1
        used = {r[0] for r in s.execute(text("select slug from metasystem.s5_decisions"))}
        slug = _unique_slug(_slugify(title), used)
        s.execute(
            text(
                "insert into metasystem.s5_decision_book (id, title, intro) values (1, '', '') "
                "on conflict (id) do nothing"
            )
        )
        s.execute(
            text(
                "insert into metasystem.s5_decisions (ordinal, slug, title, body) "
                "values (:ordinal, :slug, :title, :body)"
            ),
            {"ordinal": ordinal, "slug": slug, "title": title, "body": body.strip("\n")},
        )
        s.execute(text("update metasystem.s5_decision_book set updated_at = now() where id = 1"))
    return {"ordinal": ordinal, "slug": slug, "title": title, "body": body.strip("\n")}


# ---------------------------------------------------------------- the command line


def _print_entries(rows: list[dict]) -> None:
    for r in rows:
        backs = f"  [backs {r['policy_key']}]" if r.get("policy_key") else ""
        print(f"{r['ordinal']:>4}  {r['slug']:<52}  {r['title']}{backs}")


def back(slug: str, policy_key: str | None) -> dict:
    """Record that a decision backs a policy (18 November: "they should be the decisions that back policy in
    the liberty machine"). `policy_key=None` clears the link. The policy must exist in metasystem.s5_policies: a link to a
    key nothing holds is a dead reference, and the liberty machine reads the pair."""
    with store.session() as s:
        row = s.execute(text("select slug from metasystem.s5_decisions where slug = :slug"), {"slug": slug}).first()
        if row is None:
            raise LookupError(f"no decision {slug!r}")
        if policy_key:
            hold = s.execute(
                text("select key from metasystem.s5_policies where key = :k"), {"k": policy_key}
            ).first()
            if hold is None:
                raise LookupError(f"no policy {policy_key!r} in metasystem.s5_policies")
        s.execute(
            text("update metasystem.s5_decisions set policy_key = :p where slug = :slug"),
            {"p": policy_key, "slug": slug},
        )
        s.execute(text("update metasystem.s5_decision_book set updated_at = now() where id = 1"))
    return {"slug": slug, "policy_key": policy_key}


def for_policy(policy_key: str) -> list[dict]:
    """The decisions that back a policy, in document order."""
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    "select ordinal, slug, title, body, policy_key from metasystem.s5_decisions "
                    "where policy_key = :k order by ordinal"
                ),
                {"k": policy_key},
            )
            .mappings()
            .all()
        )
    return [_entry(r) for r in rows]


def links_by_policy() -> dict[str, list[dict]]:
    """Every policy's backing decisions, in one query: ``{policy_key: [{"slug", "title"}, ...]}``.

    The Liberty Machine's S5 band shows these under each statement (18 November), so it needs them all at once
    rather than one session a policy."""
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    "select policy_key, slug, title from metasystem.s5_decisions "
                    "where policy_key is not null order by policy_key, ordinal"
                )
            )
            .mappings()
            .all()
        )
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["policy_key"], []).append({"slug": r["slug"], "title": r["title"]})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="thorp decisions")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("import", help="replace the book and its rows from a legacy markdown file")
    s.add_argument(
        "path", nargs="?", default=str(DEFAULT_PATH), help="default: the retired <repo>/DECISIONS.md"
    )

    s = sub.add_parser("merge", help="add the sections a legacy markdown file has and the book does not")
    s.add_argument(
        "path", nargs="?", default=str(DEFAULT_PATH), help="default: the retired <repo>/DECISIONS.md"
    )

    s = sub.add_parser("back", help="record which policy a decision backs (or clears the link)")
    s.add_argument("slug")
    s.add_argument("--policy", default=None, help="a key in metasystem.s5_policies; omit to clear the link")

    s = sub.add_parser("backs", help="the decisions behind one policy")
    s.add_argument("policy")

    s = sub.add_parser("list", help="the sections in document order")
    s.add_argument("--limit", type=int, default=0, help="show at most this many (default: all)")
    s.add_argument("--offset", type=int, default=0, help="skip this many")

    s = sub.add_parser("search", help="Postgres full-text search over titles and bodies")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--offset", type=int, default=0)

    s = sub.add_parser("show", help="one section by slug")
    s.add_argument("slug")

    s = sub.add_parser("add", help="append a section (slug generated)")
    s.add_argument("--title", required=True)
    s.add_argument("--file", required=True, help="a markdown file with the section's body")
    s.add_argument("--policy", default=None, help="the metasystem.s5_policies key this decision backs")

    a = p.parse_args(argv)
    try:
        if a.cmd == "import":
            path = Path(a.path)
            if not path.exists():
                print(f"no such file: {path}", file=sys.stderr)
                return 2
            n = import_path(path)
            b = book()
            print(f"imported {n} decisions into metasystem.s5_decisions; book: {b['title']!r}")
            return 0
        if a.cmd == "merge":
            path = Path(a.path)
            if not path.exists():
                print(f"no such file: {path}", file=sys.stderr)
                return 2
            out = merge_path(path)
            print(f"added {out['added']} decision(s); {count()} in the book now")
            for t in out["titles"]:
                print(f"  + {t[:100]}")
            return 0
        if a.cmd == "back":
            try:
                out = back(a.slug, a.policy)
            except LookupError as e:
                print(e, file=sys.stderr)
                return 2
            print(f"{out['slug']} backs {out['policy_key'] or 'no policy'}")
            return 0
        if a.cmd == "backs":
            rows = for_policy(a.policy)
            _print_entries(rows)
            print(f"{len(rows)} decision(s) back {a.policy}")
            return 0
        if a.cmd == "list":
            rows = entries(limit=a.limit, offset=a.offset)
            _print_entries(rows)
            print(f"{len(rows)} of {count()} section(s)")
            return 0
        if a.cmd == "search":
            rows = entries(a.query, limit=a.limit, offset=a.offset)
            _print_entries(rows)
            print(f"{len(rows)} of {count(a.query)} match(es)")
            return 0
        if a.cmd == "show":
            entry = get(a.slug)
            if entry is None:
                print(f"no decision {a.slug!r}", file=sys.stderr)
                return 1
            print(entry["title"])
            print()
            print(entry["body"])
            return 0
        if a.cmd == "add":
            body_path = Path(a.file)
            if not body_path.exists():
                print(f"no such file: {body_path}", file=sys.stderr)
                return 2
            entry = add(a.title, body_path.read_text(encoding="utf-8"))
            print(f"added {entry['slug']} as decision {entry['ordinal']}")
            if a.policy:
                try:
                    back(entry["slug"], a.policy)
                except LookupError as e:
                    print(f"  not linked: {e}", file=sys.stderr)
                    return 2
                print(f"  backs {a.policy}")
            return 0
    except store.StoreDown as e:
        print(f"thorp decisions: {e}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
