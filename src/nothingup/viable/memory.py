"""The chat terminal's memory of the user (24 November, decision: "the console tool set gets the new memory tool").

Justin's memory, held by the harness, organised by the three categories the terminal shows: **identity**
(who the user is), **preference** (how they like it done) and **history** (what happened). Identity and
preference are always in context — the "core" the console injects every reply; history is recalled on
demand, when a question reaches for it.

The model proposes; the harness holds the canonical record — deduplicated, timestamped, ranked on recall —
so a small model's paraphrase is stored once and read back the same. `console.user_memory` is the table
(migration `m3e5m7o9r1y3`); `_table` makes it idempotently too.

The tool's three moves (thorp/console_tools.py):

- `remember(what, about, kind)`  store under identity, preference or history; an exact duplicate is not
                                 added twice (its row is returned with `duplicate: true`). An untagged
                                 memory is read as a preference — the common case.
- `recall(what, about, kind)`    the active memories most relevant to the words, ranked and bounded (k=3),
                                 newest breaking ties; `kind` narrows to one category.
- `forget(what, id)`             retire one memory, by id or by words. Soft: marked inactive, never erased.

`core()` is the always-in-context set (identity + preference, bounded); `inject(question)` is the terminal's
read path: core, then the history (and anything else relevant) the question reaches for, as the block the
console prepends to the system prompt.

The frontier the research points at — embeddings (latent memory), consolidation (history into identity and
preference), memory automation — is deliberately left out of v1: recall is a deterministic content-word
overlap, measured rather than quoted, and an embeddings upgrade is a later, gated change.
"""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import text

from nothingup.viable import rbac, store

KINDS = ("identity", "preference", "history")  # legacy categories (kept for backwards compatibility)

# Standardised transparent, user-inspectable memory + LMS slots (Ontology v2, 29 November).
PROFILE_SLOTS: tuple[str, ...] = ("identity", "preferences", "projects")
LMS_SLOTS: tuple[str, ...] = ("lms.mastery", "lms.lessons", "lms.gaps", "lms.style")
SLOTS: tuple[str, ...] = PROFILE_SLOTS + LMS_SLOTS
SLOT_DESCRIPTIONS: dict[str, str] = {
    "identity": "Who the learner or user is (name, role, background, location).",
    "preferences": "How they like responses, tools, formatting, and explanations delivered.",
    "projects": "Active projects, goals, and ongoing threads the user is working on.",
    "lms.mastery": "Concepts and objectives the learner has demonstrated mastery of.",
    "lms.lessons": "Completed and in-progress lessons, exercises, and checkpoints.",
    "lms.gaps": "Identified misconceptions, weak areas, or topics needing review.",
    "lms.style": "Observed learning style, pacing, and preferred pedagogical approaches.",
}
_VALID_KINDS = set(KINDS) | set(SLOTS)
_SLOT_ALIASES = {"preference": "preferences"}


def normalize_slot(slot: str | None) -> str:
    """Normalise a transparent slot or legacy kind into a canonical slot name."""
    raw = str(slot or "").strip().lower()
    if raw in _SLOT_ALIASES:
        return _SLOT_ALIASES[raw]
    if raw in _VALID_KINDS:
        return raw
    return "preferences"


def enforce_member_scope(
    *,
    caller_role: rbac.Role | str | None,
    caller_id: str | None,
    target_member: str | None,
) -> str | None:
    """Enforce caller-scoped memory isolation for `learner` and deny `visitor`.

    When `caller_role` is None (legacy local operator calls), returns `target_member` unchanged.
    """
    if caller_role is None:
        return target_member
    role = rbac.parse_role(caller_role)
    if role == rbac.Role.VISITOR:
        raise PermissionError("visitor role is not permitted to access memory")
    if role == rbac.Role.LEARNER:
        cid = str(caller_id or "").strip()
        if not cid:
            raise PermissionError("learner role requires an authenticated caller_id to access memory")
        if target_member is not None and str(target_member).strip() != cid:
            raise PermissionError(f"learner {cid!r} cannot access memory belonging to {target_member!r}")
        return cid
    return target_member if target_member is not None else caller_id


RECALL_K = 3  # recall returns this many matches
INJECT_K = 3  # inject() recalls this many beyond the core
CORE_K = 6    # identity + preference, always in context, bounded

_STOP = set("a an the of to in on at for and or but is are was were be been it its this that these those i you he she "
            "we they me my your his her our their do does did can could would should will shall have has had what which "
            "who whom how when where why if then so as by with from about into than there here please".split())


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(s or "").lower())).strip()


def _words(s: Any) -> set[str]:
    return {w for w in _norm(s).split() if w not in _STOP}


def _table() -> None:
    """No-op: `console.user_memory` (including `member`) is managed by Alembic (Wave 3 i4c5d6e7f8a9)."""
    return None


def _scope(member: str | None) -> tuple[str, dict]:
    """The WHERE fragment that separates one member's memory from the local operator's (`member is null`)."""
    return ("member is null", {}) if not member else ("member = :member", {"member": str(member)})


def _row(r) -> dict:
    # a Row (from .first()/.one()) carries `_mapping`; a RowMapping (from .mappings()) is itself one
    mapping = getattr(r, "_mapping", None)
    d = dict(mapping if mapping is not None else r)
    created = d.get("created_at")
    return {"id": d.get("id"), "kind": d.get("kind"), "text": d.get("text"), "about": d.get("about"),
            "active": bool(d.get("active")), "source": d.get("source"), "member": d.get("member"),
            "created_at": created.isoformat(timespec="seconds") if created else None}


def remember(what: str, about: str | None = None, kind: str = "preference", source: str | None = None,
             member: str | None = None, *, slot: str | None = None,
             caller_role: rbac.Role | str | None = None, caller_id: str | None = None) -> dict:
    """Store one memory under a transparent slot (`identity`, `preferences`, `projects`, `lms.*`) or legacy
    kind (`identity`, `preference`, `history`). An exact duplicate (same words, case and punctuation aside) is
    returned, not added twice. `member` scopes it to one user; `caller_role=Role.LEARNER` strictly enforces
    that `member == caller_id`."""
    scoped_member = enforce_member_scope(caller_role=caller_role, caller_id=caller_id, target_member=member)
    text_ = str(what or "").strip()
    if not text_:
        return {"error": "remember needs what: the fact, preference or event to store"}
    chosen = slot if slot is not None else kind
    k = chosen if chosen in _VALID_KINDS else "preference"
    _table()
    frag, p = _scope(scoped_member)
    with store.session() as s:
        dup = s.execute(
            text(f"select * from console.user_memory where active and {frag} and lower(text) = lower(:t) order by id limit 1"),
            {"t": text_, **p}).first()
        if dup:
            return {"stored": _row(dup), "duplicate": True}
        row = s.execute(
            text("insert into console.user_memory (kind, text, about, source, member) "
                 "values (:k, :t, :a, :src, :member) returning *"),
            {"k": k, "t": text_, "a": (about or "").strip() or None, "src": (source or "").strip() or None,
             "member": str(scoped_member) if scoped_member else None},
        ).one()
        s.commit()
        return {"stored": _row(row), "duplicate": False}


def recall(what: str | None = None, about: str | None = None, k: int = RECALL_K, kind: str | None = None,
           member: str | None = None, *, slot: str | None = None,
           caller_role: rbac.Role | str | None = None, caller_id: str | None = None) -> dict:
    """The active memories most relevant to the words, ranked and bounded; `kind`/`slot` narrows to one category.
    Deterministic: content-word overlap with the memory's text and about, newest breaking ties. No words:
    the newest k. `caller_role=Role.LEARNER` strictly scopes reads to `caller_id`."""
    scoped_member = enforce_member_scope(caller_role=caller_role, caller_id=caller_id, target_member=member)
    _table()
    n = max(1, min(int(k or RECALL_K), 20))
    qwords = _words(what) | _words(about)
    frag, p = _scope(scoped_member)
    filter_kind = slot if slot is not None else kind
    where = "active" + (" and kind = :kind" if filter_kind else "") + f" and {frag}"
    params = {"kind": filter_kind, **p} if filter_kind else dict(p)
    with store.session() as s:
        rows = s.execute(text(f"select * from console.user_memory where {where} order by created_at desc"), params).mappings().all()
    if not qwords:
        return {"matches": [_row(r) for r in rows[:n]], "count": min(n, len(rows)), "of": len(rows)}
    about_norm = _norm(about)
    scored = []
    for r in rows:
        mem = _row(r)
        hay = _norm(mem["text"]) + " " + _norm(mem["about"])
        hit = sum(1 for w in qwords if w in hay)
        if about_norm and about_norm in _norm(mem["about"] or ""):
            hit += 1  # an about match counts a little more than a stray word in the text
        scored.append((hit, mem))
    scored.sort(key=lambda x: (-x[0], x[1]["id"]))
    matches = [m for hit, m in scored if hit > 0][:n]
    return {"matches": matches, "count": len(matches), "of": len(rows)}


def core(k: int = CORE_K, member: str | None = None) -> list[dict]:
    """The always-in-context memory: identity and preference, newest first, bounded. History is not here —
    it is recalled on demand (recall/inject). `member` scopes it; None is the local operator."""
    _table()
    n = max(1, min(int(k or CORE_K), 20))
    frag, p = _scope(member)
    with store.session() as s:
        rows = s.execute(text(
            "select * from console.user_memory where active and kind in ('identity', 'preference') "
            f"and {frag} order by created_at desc limit :n"), {"n": n, **p}).mappings().all()
    return [_row(r) for r in rows]


def all_for(member: str) -> list[dict]:
    """Every active memory the harness holds about one member, newest first — the store the member may read in
    full and prune. Internet members only: the local operator's memory has no member."""
    _table()
    frag, p = _scope(member)
    with store.session() as s:
        rows = s.execute(
            text(f"select * from console.user_memory where active and {frag} order by created_at desc"), p,
        ).mappings().all()
    return [_row(r) for r in rows]


def list_all(include_retired: bool = False, member: str | None = None, limit: int = 100) -> list[dict]:
    """Every memory for the local operator (or a member), active first, for the console's Memory Cabinet."""
    _table()
    frag, p = _scope(member)
    n = max(1, min(int(limit or 100), 300))
    where = frag if include_retired else f"active and {frag}"
    with store.session() as s:
        rows = s.execute(
            text(f"select * from console.user_memory where {where} order by active desc, created_at desc limit :n"),
            {"n": n, **p},
        ).mappings().all()
    return [_row(r) for r in rows]


def forget(what: str | None = None, id: int | None = None,  # noqa: A002 - the argument's name is the model's
           member: str | None = None, *,
           caller_role: rbac.Role | str | None = None, caller_id: str | None = None) -> dict:
    """Retire one memory, by id or by words. Soft: the row is marked inactive, not erased. By words, the
    exact text is matched first, else the closest (most content-words shared, newest breaking ties).
    `caller_role=Role.LEARNER` strictly scopes retirement to `caller_id`."""
    scoped_member = enforce_member_scope(caller_role=caller_role, caller_id=caller_id, target_member=member)
    _table()
    frag, p = _scope(scoped_member)
    if id is not None:
        with store.session() as s:
            row = s.execute(text(f"select * from console.user_memory where id = :i and active and {frag}"),
                            {"i": int(id), **p}).first()
            if row is None:
                return {"error": f"no active memory {id}"}
            s.execute(text("update console.user_memory set active = false, updated_at = now() where id = :i"), {"i": int(id)})
            s.commit()
            return {"forgot": _row(row)}
    text_ = str(what or "").strip()
    if not text_:
        return {"error": "forget needs what (the memory's words), or an id"}
    with store.session() as s:
        rows = s.execute(text(f"select * from console.user_memory where active and {frag} order by id"), p).mappings().all()
        if not rows:
            return {"error": "the harness holds no memory to forget"}
        key = _norm(text_)
        exact = next((r for r in rows if _norm(r["text"]) == key), None)
        if exact is None:
            w = _words(text_)
            exact = max(rows, key=lambda r: (sum(1 for x in w if x in _norm(r["text"]) + " " + _norm(r["about"])), r["id"]))
        s.execute(text("update console.user_memory set active = false, updated_at = now() where id = :i"), {"i": exact["id"]})
        s.commit()
        return {"forgot": _row(exact)}


def restore(id: int, member: str | None = None) -> dict:  # noqa: A002
    """Restore a soft-retired memory row (used by the console's 1-click Undo button)."""
    _table()
    frag, p = _scope(member)
    with store.session() as s:
        row = s.execute(text(f"select * from console.user_memory where id = :i and not active and {frag}"),
                        {"i": int(id), **p}).first()
        if row is None:
            return {"error": f"no retired memory {id}"}
        s.execute(text("update console.user_memory set active = true, updated_at = now() where id = :i"), {"i": int(id)})
        s.commit()
        return {"restored": _row(row)}


def inject(question: str | None = None, k: int = INJECT_K, member: str | None = None) -> str:
    """The block the console prepends to the system prompt: the core (identity + preference) always, then the
    memories relevant to the question that are not already core — history, or more identity/preference. Empty
    string when the harness remembers nothing. `member` scopes it; None is the local operator."""
    c = core(member=member)
    parts = []
    if c:
        parts.append("The user, and how they like it done:")
        parts += [f"- ({m['kind']}) {m['text']}" for m in c]
    if question and str(question).strip():
        got = recall(str(question), k=k, member=member)
        core_ids = {m["id"] for m in c}
        extra = [m for m in got["matches"] if m["id"] not in core_ids]
        if extra:
            parts.append("Related to this question:")
            parts += [f"- ({m['kind']}) {m['text']}" for m in extra]
    return "\n".join(parts)
