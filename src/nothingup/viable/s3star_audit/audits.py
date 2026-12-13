"""S3*'s audits of what the site shows: the art plates against the brief, and the Try deck against the ship.

These were files in reports/ until 2 December 2026 (migration p1e2f3a4b5c6): the art audit's JSONL, the regeneration
pass's done list, and the Try audit's JSON. Now they are rows:

- `metasystem.s3_art_verdicts`: one row per verdict a vision judge gave a plate; a re-judged plate's latest row wins
  (`metasystem.s3_art_latest_verdicts`).
- `metasystem.s3_art_regenerations`: one row per plate a regeneration pass wrote (or that was marked done by hand
  after a crashed pass), so the next pass resumes where the last one stopped.
- `metasystem.s3_try_audits` and `metasystem.s3_try_audit_asks`: one row per pass over the Try deck and one row per
  ask in it; `metasystem.s3_try_audit_kinds` tallies a pass per kind.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import text

from nothingup.viable.s3_control import fitout_store as fs

# ---------------------------------------------------------------- the art audit


def judged_plates() -> set[str]:
    """Every plate with at least one verdict, the judge-failed ones included (a rerun skips them all)."""
    with fs.session() as s:
        return set(s.execute(text("select distinct plate from metasystem.s3_art_verdicts")).scalars())


def add_verdict(verdict: dict, judge: str | None = None) -> int:
    """Record one verdict, shaped as the judge returns it: name, verdict, rules_broken, why, raw."""
    with fs.session() as s, s.begin():
        return s.execute(
            text(
                "insert into metasystem.s3_art_verdicts (plate, verdict, rules_broken, why, raw, judge) "
                "values (:plate, :verdict, cast(:rules as text[]), :why, :raw, :judge) returning id"
            ),
            {
                "plate": verdict["name"],
                "verdict": verdict["verdict"],
                "rules": list(verdict.get("rules_broken") or []),
                "why": verdict.get("why") or "",
                "raw": verdict.get("raw"),
                "judge": judge,
            },
        ).scalar_one()


def latest_verdicts() -> list[dict]:
    """Each plate's latest verdict, as dicts with the judge's keys (name, verdict, rules_broken, why), by plate."""
    with fs.session() as s:
        rows = s.execute(
            text("select plate, verdict, rules_broken, why from metasystem.s3_art_latest_verdicts order by plate")
        ).mappings()
        return [
            {"name": r["plate"], "verdict": r["verdict"], "rules_broken": list(r["rules_broken"]), "why": r["why"]}
            for r in rows
        ]


# ---------------------------------------------------------------- the regeneration pass


def regenerated_plates() -> set[str]:
    with fs.session() as s:
        return set(s.execute(text("select distinct plate from metasystem.s3_art_regenerations")).scalars())


def add_regeneration(plate: str, how: str = "written") -> None:
    """`how` is 'written' (this pass made it) or 'seeded' (marked done by hand after a crashed pass)."""
    with fs.session() as s, s.begin():
        s.execute(
            text("insert into metasystem.s3_art_regenerations (plate, how) values (:plate, :how)"),
            {"plate": plate, "how": how},
        )


# ---------------------------------------------------------------- the Try audit


def add_try_audit(
    run: str,
    rows: list[dict],
    *,
    made: datetime | None = None,
    tokens: int | None = None,
    temperature: float | None = None,
) -> int:
    """Record one pass over the Try deck and every ask in it, in one transaction; returns the pass's id.

    Each row is shaped as `scripts/try_audit.py` builds it: kind, tool, ask, then either calls, right_tool, ok,
    answer, finish and seconds, or error."""
    with fs.session() as s, s.begin():
        audit_id = s.execute(
            text(
                "insert into metasystem.s3_try_audits (made, run, tokens, temperature) "
                "values (coalesce(:made, now()), :run, :tokens, :temperature) returning id"
            ),
            {"made": made, "run": run, "tokens": tokens, "temperature": temperature},
        ).scalar_one()
        if rows:
            s.execute(
                text(
                    "insert into metasystem.s3_try_audit_asks "
                    "(audit_id, kind, tool, ask, calls, right_tool, ok, answer, finish, seconds, error) values "
                    "(:audit_id, :kind, :tool, :ask, cast(:calls as text[]), :right_tool, :ok, :answer, :finish, "
                    ":seconds, :error)"
                ),
                [
                    {
                        "audit_id": audit_id,
                        "kind": r["kind"],
                        "tool": r.get("tool"),
                        "ask": r["ask"],
                        "calls": [c for c in (r.get("calls") or []) if c is not None],
                        "right_tool": r.get("right_tool"),
                        "ok": r.get("ok"),
                        "answer": r.get("answer"),
                        "finish": r.get("finish"),
                        "seconds": r.get("seconds"),
                        "error": r.get("error"),
                    }
                    for r in rows
                ],
            )
        return audit_id
