"""Idempotent JSON seeders for static editorial tables (`thorp store seed`).

Keeps static editorial data (commercials, startups, vendors, Reach/media houses) out of future
Alembic DDL revisions: drop `<schema>.<table>.json` files into `thorp/viable/data/seeds/` and
run `thorp store seed` to upsert them idempotently.
"""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import text

from nothingup.viable import store

SEEDS_DIR = Path(__file__).resolve().parent / "data" / "seeds"


def seed_all(seeds_dir: Path | None = None) -> dict[str, int]:
    """Upsert every `<schema>.<table>.json` file in `seeds_dir` idempotently.

    Each JSON file has shape:
        {"table": "metasystem.s4_startups", "conflict_keys": ["id"], "rows": [{...}, ...]}
    """
    root = seeds_dir or SEEDS_DIR
    if not root.exists():
        return {}
    counts: dict[str, int] = {}
    with store.session() as s:
        for path in sorted(root.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            table = payload["table"]
            conflict = list(payload.get("conflict_keys") or [])
            rows = list(payload.get("rows") or [])
            if not rows:
                counts[table] = 0
                continue
            cols = list(rows[0].keys())
            col_list = ", ".join(f'"{c}"' for c in cols)
            val_list = ", ".join(f":{c}" for c in cols)
            if conflict:
                key_list = ", ".join(f'"{k}"' for k in conflict)
                updates = ", ".join(f'"{c}" = excluded."{c}"' for c in cols if c not in conflict)
                conflict_sql = (
                    f" on conflict ({key_list}) do update set {updates}"
                    if updates
                    else f" on conflict ({key_list}) do nothing"
                )
            else:
                conflict_sql = " on conflict do nothing"
            stmt = text(f"insert into {table} ({col_list}) values ({val_list}){conflict_sql}")
            for row in rows:
                s.execute(stmt, row)
            counts[table] = len(rows)
    return counts
