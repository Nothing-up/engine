"""S4's written reports: readings, audits and proposals, one row each in `metasystem.s4_reports` (migration
q2f3a4b5c6d7, 2 December 2026; until then they were markdown files in ships/reports/).

A report is cited by its key, the old file's stem (`energy-arm-2026-11-19`). Read one from the shell:

    uv run python -m nothingup.viable.s4_intelligence.reports list
    uv run python -m nothingup.viable.s4_intelligence.reports show energy-arm-2026-11-19
    uv run python -m nothingup.viable.s4_intelligence.reports put path/to/new-report-2026-12-02.md   # add or replace
"""

from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

from sqlalchemy import text

from nothingup.viable.s3_control import fitout_store as fs

_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def title_of(body: str) -> str:
    """The markdown's first `# ` heading."""
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    raise ValueError("a report needs a '# ' title line")


def written_of(key: str) -> date:
    """The day in the key (`energy-arm-2026-11-19` -> 2026-11-19)."""
    m = _DATE.search(key)
    if not m:
        raise ValueError(f"a report's key carries the day it was written: {key!r}")
    return date.fromisoformat(m.group(1))


def put(key: str, body: str, *, source: str = "", written: date | None = None) -> None:
    """Add a report, or replace the one with this key (a rerun on the same day rewrites it, as the file did)."""
    with fs.session() as s, s.begin():
        s.execute(
            text(
                "insert into metasystem.s4_reports (key, title, written, body, source) "
                "values (:key, :title, :written, :body, :source) "
                "on conflict (key) do update set title = excluded.title, written = excluded.written, "
                "body = excluded.body, source = excluded.source, updated_at = now()"
            ),
            {"key": key, "title": title_of(body), "written": written or written_of(key), "body": body,
             "source": source},
        )


def get(key: str) -> dict | None:
    with fs.session() as s:
        r = s.execute(
            text("select key, title, written, body, source from metasystem.s4_reports where key = :k"), {"k": key}
        ).mappings().first()
        return dict(r) if r else None


def listing() -> list[dict]:
    """Every report, newest first: key, title, written."""
    with fs.session() as s:
        return [dict(r) for r in s.execute(
            text("select key, title, written from metasystem.s4_reports order by written desc, key")
        ).mappings()]


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in {"list", "show", "put"} or (argv[0] != "list" and len(argv) != 2):
        print(__doc__)
        return 2
    if argv[0] == "list":
        for r in listing():
            print(f"{r['written']}  {r['key']:<42} {r['title']}")
        return 0
    if argv[0] == "show":
        r = get(argv[1])
        if not r:
            print(f"no report {argv[1]!r}", file=sys.stderr)
            return 1
        print(r["body"], end="" if r["body"].endswith("\n") else "\n")
        return 0
    p = Path(argv[1])
    put(p.stem, p.read_text(encoding="utf-8"), source=str(p))
    print(f"put: {p.stem}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
