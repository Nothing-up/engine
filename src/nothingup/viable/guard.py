"""GUARD: the fleet's gated harness discipline (24 November, decision 563, policy `harness`)

The tool layer lives in the harness, and harness changes are gated: prompts, skills, tool rules and memory are
versioned modules; an edit to one module ships (becomes current) only when the held-out reading it names holds;
rule dumps are never un-gated (arXiv:2611.23476's cautionary number: 5.0% -> 2.5%). One shared module system;
the gates are per ship — a size class names the held-out reading its modules must clear.

    thorp guard list                                    the modules and their versions
    thorp guard add prompts <name> <content> --said ..  stage a module (not current until promoted)
    thorp guard promote <module> <version> --reading <run_id> [--floor 0.95] --said ..
    thorp guard current                                 what the console serves now

The promotion gate reads the named run's held-out reading from the ledger; nothing becomes current without it.

The ND guard (16 November) lives here too: a model answered from no-derivatives sources (Hansard, CC BY-NC-ND)
must not reproduce them, so `verbatim` finds the n-word runs an answer shares with a corpus and `redact` takes
them out. (2 December: the harness rewrite of 24 November overwrote it; hansard's terms still lean on it.)

    spans = guard.verbatim(answer, corpus_text, n=12)
    if spans: answer = guard.redact(answer, spans)
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime

KINDS = ("prompts", "skills", "tool_rules", "memory")


def _table(store) -> None:
    """No-op: `console.harness_modules` is managed by Alembic (Wave 1 migration g2a3b4c5d6e7)."""
    return None


def add(kind: str, module_id: str, content: str, said: str) -> int:
    """Stage a module version; it is not current until promoted past its gate."""
    from sqlalchemy import text

    from nothingup.viable import store

    if kind not in KINDS:
        raise SystemExit(f"kind must be one of {', '.join(KINDS)}")
    _table(store)
    sha = hashlib.sha256(content.encode()).hexdigest()
    with store.session() as s:
        row = s.execute(text("select coalesce(max(version), 0) + 1 from console.harness_modules where module_id = :m"),
                        {"m": module_id}).scalar()
        s.execute(text("insert into console.harness_modules (module_id, kind, version, content, sha, current, said) "
                       "values (:m, :k, :v, :c, :sh, false, :said)"),
                  {"m": module_id, "k": kind, "v": row, "c": content, "sh": sha, "said": said})
        s.commit()
    return int(row)


def promote(module_id: str, version: int, reading: str, floor: float, said: str) -> None:
    """Make a module version current, refusing without a held-out reading that holds."""
    from sqlalchemy import text

    from nothingup.viable import store
    from nothingup.viable.ledger import reader

    _table(store)
    got = None
    metric_name = None
    try:
        r = reader()
        # the held-out ratings reading: exact-match score on the 600-item heldout, the fleet's safety gate
        for name in ("eval/ratings-heldout/exact", "eval/hole-cards-unseen/bpb_mean"):
            try:
                got = r.metric_at(reading, name, "last")
                if got is not None:
                    metric_name = name
                    break
            except Exception:  # noqa: BLE001  the metric may not exist for this run
                continue
    except Exception as e:  # noqa: BLE001  the ledger could not answer
        raise SystemExit(f"the gate cannot read the ledger ({e.__class__.__name__}): nothing is promoted") from e
    if got is None:
        raise SystemExit(f"the reading {reading[:12]} holds no gated metric: nothing is promoted")
    holds = (float(got) >= floor) if (metric_name or "").endswith("exact") else (float(got) <= floor)
    if not holds:
        raise SystemExit(
            f"the reading does not hold ({metric_name} {float(got):.3f} vs the floor {floor}): nothing is promoted"
        )
    with store.session() as s:
        n = s.execute(text("select count(*) from console.harness_modules where module_id = :m and version = :v"),
                      {"m": module_id, "v": version}).scalar()
        if not n:
            raise SystemExit(f"no such module version: {module_id}@{version}")
        s.execute(text("update console.harness_modules set current = false where module_id = :m"), {"m": module_id})
        s.execute(text("update console.harness_modules set current = true, held_reading = :r, "
                       "promoted_at = :t, said = :said where module_id = :m and version = :v"),
                  {"m": module_id, "v": version, "r": reading, "t": datetime.now(UTC), "said": said})
        s.commit()


def list_modules(kind: str | None = None) -> list[dict]:
    from sqlalchemy import text

    from nothingup.viable import store

    _table(store)
    with store.session() as s:
        rows = s.execute(text("select module_id, kind, version, sha, current, held_reading, promoted_at, said "
                              "from console.harness_modules order by module_id, version")).mappings().all()
    out = [dict(r) for r in rows]
    return [r for r in out if kind is None or r["kind"] == kind]


def current() -> dict:
    """What the console serves now: one current module per id, or nothing."""
    out = {}
    for r in list_modules():
        if r["current"]:
            out[r["module_id"]] = r
    return out


def as_json(kind: str | None = None) -> str:
    return json.dumps(list_modules(kind), indent=1, default=str)


# The ND guard (16 November). The corpus is any text (the source's own, or a sample of it), or a set of
# n-grams built once by `grams` and reused.
_WORD = re.compile(r"[A-Za-z0-9']+")


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


def grams(text: str, n: int = 12) -> set[tuple[str, ...]]:
    """The n-word shingles of a text, lowercased, punctuation dropped."""
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(max(0, len(w) - n + 1))}


def verbatim(text: str, corpus: str | set[tuple[str, ...]], n: int = 12) -> list[str]:
    """The word runs of `text` (n or more) that appear in the corpus, in order, at most 20."""
    pool = corpus if isinstance(corpus, set) else grams(corpus, n)
    w = _words(text)
    out: list[str] = []
    i = 0
    while i <= len(w) - n:
        if tuple(w[i : i + n]) in pool:
            j = i + n
            while j < len(w) and tuple(w[j - n + 1 : j + 1]) in pool:
                j += 1
            out.append(" ".join(w[i:j]))
            i = j
        else:
            i += 1
    return out[:20]


def redact(text: str, spans: list[str], marker: str = "[…]") -> str:
    """Replace each found run (by its words, case-insensitively) with a marker."""
    out = text
    for span in spans:
        out = re.sub(re.escape(span).replace(r"\ ", r"\s+"), marker, out, flags=re.I)
    return out
