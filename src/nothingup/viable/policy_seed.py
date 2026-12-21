"""Declarative YAML/JSON seeding for S5 policy statements (`nothingup db seed`).

Keeps policy prose edits out of future Alembic DDL migrations by performing idempotent
upserts into `metasystem.s5_policies`, `metasystem.s5_company_categories`, and
`metasystem.s5_company_policies`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import text

DEFAULT_POLICIES_PATH = Path(__file__).resolve().parent / "policies.yaml"
VALID_COMPANY_STATUSES = frozenset({"decided", "proposed", "owed", "charter"})


def load_policy_document(path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate a YAML or JSON policy seed document."""
    p = Path(path) if path is not None else DEFAULT_POLICIES_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Policy seed file not found: {p}")
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(raw)
    elif p.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        raise ValueError(f"Unsupported policy seed format {p.suffix!r}; expected .yaml, .yml, or .json")
    if not isinstance(data, dict):
        raise ValueError(f"Policy seed document must be a mapping: {p}")

    policies = list(data.get("policies") or [])
    for i, row in enumerate(policies):
        if not isinstance(row, dict) or not row.get("key") or not row.get("category") or not row.get("statement"):
            raise ValueError(f"policies[{i}] requires non-empty 'key', 'category', and 'statement'")

    categories = list(data.get("company_categories") or [])
    for i, row in enumerate(categories):
        if not isinstance(row, dict) or not row.get("key"):
            raise ValueError(f"company_categories[{i}] requires non-empty 'key'")

    company_policies = list(data.get("company_policies") or [])
    for i, row in enumerate(company_policies):
        if not isinstance(row, dict) or not row.get("key") or not row.get("company_category") or not row.get("title"):
            raise ValueError(f"company_policies[{i}] requires non-empty 'key', 'company_category', and 'title'")
        st = str(row.get("status") or "owed")
        if st not in VALID_COMPANY_STATUSES:
            raise ValueError(f"company_policies[{i}] invalid status {st!r}; expected one of {sorted(VALID_COMPANY_STATUSES)}")

    return {
        "policies": policies,
        "company_categories": categories,
        "company_policies": company_policies,
    }


def _upsert_policy_row(session: Any, row: dict[str, Any]) -> None:
    session.execute(
        text(
            "insert into metasystem.s5_policies "
            "(key, category, where_at, statement, adopted, enforced, opt_in, ordinal) "
            "values (:key, :category, :where_at, :statement, :adopted, :enforced, :opt_in, :ordinal) "
            "on conflict (key) do update set "
            "category = excluded.category, "
            "where_at = excluded.where_at, "
            "statement = excluded.statement, "
            "adopted = excluded.adopted, "
            "enforced = excluded.enforced, "
            "opt_in = excluded.opt_in, "
            "ordinal = excluded.ordinal"
        ),
        {
            "key": str(row["key"]),
            "category": str(row["category"]),
            "where_at": str(row.get("where_at") or "gate"),
            "statement": str(row["statement"]),
            "adopted": str(row.get("adopted") or ""),
            "enforced": bool(row.get("enforced", True)),
            "opt_in": bool(row.get("opt_in", False)),
            "ordinal": int(row.get("ordinal", 0)),
        },
    )


def _upsert_company_category(session: Any, row: dict[str, Any]) -> None:
    session.execute(
        text(
            "insert into metasystem.s5_company_categories (key, name, article, question, about, decider, ordinal) "
            "values (:key, :name, :article, :question, :about, :decider, :ordinal) "
            "on conflict (key) do update set "
            "name = excluded.name, "
            "article = excluded.article, "
            "question = excluded.question, "
            "about = excluded.about, "
            "decider = excluded.decider, "
            "ordinal = excluded.ordinal"
        ),
        {
            "key": str(row["key"]),
            "name": str(row.get("name") or row["key"]),
            "article": str(row.get("article") or ""),
            "question": str(row.get("question") or ""),
            "about": str(row.get("about") or ""),
            "decider": str(row.get("decider") or ""),
            "ordinal": int(row.get("ordinal", 0)),
        },
    )


def _upsert_company_policy(session: Any, row: dict[str, Any]) -> None:
    session.execute(
        text(
            "insert into metasystem.s5_company_policies "
            "(key, company_category, title, says, status, basis, proposal_id, ordinal) "
            "values (:key, :company_category, :title, :says, :status, :basis, :proposal_id, :ordinal) "
            "on conflict (key) do update set "
            "company_category = excluded.company_category, "
            "title = excluded.title, "
            "says = excluded.says, "
            "status = excluded.status, "
            "basis = excluded.basis, "
            "proposal_id = excluded.proposal_id, "
            "ordinal = excluded.ordinal"
        ),
        {
            "key": str(row["key"]),
            "company_category": str(row["company_category"]),
            "title": str(row["title"]),
            "says": str(row.get("says") or ""),
            "status": str(row.get("status") or "owed"),
            "basis": str(row.get("basis") or ""),
            "proposal_id": int(row["proposal_id"]) if row.get("proposal_id") is not None else None,
            "ordinal": int(row.get("ordinal", 0)),
        },
    )


def seed_policies(
    path: Path | str | None = None,
    *,
    dry_run: bool = False,
    session_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Idempotently upsert declarative policy rows from YAML/JSON into Postgres."""
    p = Path(path) if path is not None else DEFAULT_POLICIES_PATH
    doc = load_policy_document(p)
    counts = {
        "policies": len(doc["policies"]),
        "company_categories": len(doc["company_categories"]),
        "company_policies": len(doc["company_policies"]),
    }
    if dry_run:
        return {
            "dry_run": True,
            "file": str(p),
            "counts": counts,
            "keys": {
                "policies": [r["key"] for r in doc["policies"]],
                "company_categories": [r["key"] for r in doc["company_categories"]],
                "company_policies": [r["key"] for r in doc["company_policies"]],
            },
        }

    if session_factory is None:
        from nothingup.viable import store

        session_factory = store.session

    with session_factory() as s:
        for row in doc["company_categories"]:
            _upsert_company_category(s, row)
        for row in doc["policies"]:
            _upsert_policy_row(s, row)
        for row in doc["company_policies"]:
            _upsert_company_policy(s, row)

    return {
        "dry_run": False,
        "file": str(p),
        "counts": counts,
    }
