"""Optimize fleet.artifacts: index kind lookups, compact large recipe/eval_sets blobs, prune latest-only eval history.

Revision ID: f7a8b9c0d1e2
Revises: e6f7a8b9c0d1
Create Date: 2026-12-07 08:05:00.000000

Addresses the four live bottlenecks found on `fleet.artifacts` (455 MB, 155,490 rows):
1. Add `artifacts_kind_run_step (kind, run_id, step)` so `kind`-only lookups (`pending_offline` on
   `eval_offline` / `eval_offline_waived`, `arc_audit`, etc.) stop scanning the whole table/index.
2. Prune non-latest intermediate step rows for latest-only / receipt evaluator kinds
   (`logic`, `logic40`, `shapes`, `pips`, `laws`, `maths`, `bpb_split`) while keeping every run's final snapshot.
3. Compact large `recipe` artifacts (> 500 books, up to 39.6 MB each) into `summary_v1` JSON in SQL
   (full per-document bindings live in `fleet.run_documents`).
4. Strip leaked `missing.recipe` arrays (up to 360k IDs / 14.9 MB each) from `eval_sets` artifacts.
5. Refresh planner statistics with `ANALYZE fleet.artifacts`.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "f7a8b9c0d1e2"
down_revision: str | Sequence[str] | None = "e6f7a8b9c0d1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COMPACT_RECIPE_SQL = text(
    """
    WITH big AS (
        SELECT id, text::jsonb AS arr
        FROM fleet.artifacts
        WHERE id = :id AND kind = 'recipe' AND text LIKE '[%' AND jsonb_array_length(text::jsonb) > 500
    ),
    elems AS MATERIALIZED (
        SELECT b.id, e.elem,
               COALESCE((e.elem ->> 'tokens')::bigint, 0) AS toks,
               COALESCE((e.elem ->> 'bytes_per_token')::double precision, 0.0) AS bpt,
               COALESCE((e.elem ->> 'byte_fallback_rate')::double precision, 0.0) AS fbr,
               COALESCE(e.elem ->> 'family', '') AS fam
        FROM big b
        CROSS JOIN LATERAL jsonb_array_elements(b.arr) AS e(elem)
    ),
    fams AS (
        SELECT id,
               jsonb_agg(
                   jsonb_build_object(
                       'family', fam,
                       'books', cnt,
                       'tokens', sum_toks,
                       'bytes', round(sum_bytes)::bigint
                   )
                   ORDER BY sum_toks DESC
               ) AS by_family
        FROM (
            SELECT id, fam, count(*)::int AS cnt, sum(toks)::bigint AS sum_toks, sum(toks * bpt) AS sum_bytes
            FROM elems
            GROUP BY id, fam
        ) x
        GROUP BY id
    ),
    top_fb AS (
        SELECT id, jsonb_agg(elem ORDER BY fbr DESC, toks DESC) AS top_fallback
        FROM (
            SELECT id, elem, fbr, toks
            FROM elems
            ORDER BY fbr DESC, toks DESC
            LIMIT 25
        ) y
        GROUP BY id
    ),
    totals AS (
        SELECT id,
               count(*)::int AS n_books,
               sum(toks)::bigint AS tokens,
               round(sum(toks * bpt))::bigint AS bytes
        FROM elems
        GROUP BY id
    )
    UPDATE fleet.artifacts a
    SET text = jsonb_build_object(
        'format', 'summary_v1',
        'n_books', t.n_books,
        'tokens', t.tokens,
        'bytes', t.bytes,
        'by_family', COALESCE(f.by_family, '[]'::jsonb),
        'top_fallback', COALESCE(fb.top_fallback, '[]'::jsonb)
    )::text
    FROM totals t
    LEFT JOIN fams f USING (id)
    LEFT JOIN top_fb fb USING (id)
    WHERE a.id = t.id
    """
)

_TRIM_EVAL_SETS_SQL = text(
    """
    UPDATE fleet.artifacts
    SET text = jsonb_set(
        text::jsonb,
        '{missing}',
        COALESCE(
            (
                SELECT jsonb_object_agg(
                    k,
                    CASE
                        WHEN jsonb_typeof(v) = 'array' AND jsonb_array_length(v) > 50
                        THEN (
                            SELECT jsonb_agg(el)
                            FROM (
                                SELECT el
                                FROM jsonb_array_elements(v) WITH ORDINALITY AS t(el, ord)
                                WHERE ord <= 50
                                ORDER BY ord
                            ) s
                        )
                        ELSE v
                    END
                )
                FROM jsonb_each(COALESCE(text::jsonb -> 'missing', '{}'::jsonb)) AS kv(k, v)
                WHERE k <> 'recipe'
                  AND (text::jsonb -> 'sets' IS NULL OR (text::jsonb -> 'sets') ? k)
            ),
            '{}'::jsonb
        )
    )::text
    WHERE id = :id
    """
)


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("SET LOCAL statement_timeout = 0"))

    # 1. Index kind-leading lookups (pending_offline, arc_audit, first_artifacts, etc.)
    conn.execute(
        text(
            "CREATE INDEX IF NOT EXISTS artifacts_kind_run_step"
            " ON fleet.artifacts (kind, run_id, step)"
        )
    )

    # 2. Prune intermediate step rows for latest-only evaluator artifact kinds (keep each run's final snapshot)
    conn.execute(
        text(
            """
            DELETE FROM fleet.artifacts a
            USING (
                SELECT id,
                       row_number() OVER (PARTITION BY run_id, kind ORDER BY step DESC, id DESC) AS rn
                FROM fleet.artifacts
                WHERE kind IN ('logic', 'logic40', 'shapes', 'pips', 'laws', 'maths', 'bpb_split')
            ) d
            WHERE a.id = d.id AND d.rn > 1
            """
        )
    )

    # 3. Compact large recipe arrays (> 500 books) one row at a time to stay within B1ms memory
    recipe_ids = conn.execute(
        text(
            "SELECT id FROM fleet.artifacts"
            " WHERE kind = 'recipe' AND text LIKE '[%' AND jsonb_array_length(text::jsonb) > 500"
            " ORDER BY id"
        )
    ).scalars().all()
    for rid in recipe_ids:
        conn.execute(_COMPACT_RECIPE_SQL, {"id": rid})

    # 4. Trim bloated eval_sets missing payloads (e.g. 360k missing.recipe IDs)
    eval_set_ids = conn.execute(
        text(
            "SELECT id FROM fleet.artifacts"
            " WHERE kind = 'eval_sets' AND text LIKE '{%'"
            "   AND ((text::jsonb -> 'missing') ? 'recipe' OR octet_length(text) > 100000)"
            " ORDER BY id"
        )
    ).scalars().all()
    for eid in eval_set_ids:
        conn.execute(_TRIM_EVAL_SETS_SQL, {"id": eid})

    # 5. Refresh planner statistics
    conn.execute(text("ANALYZE fleet.artifacts"))


def downgrade() -> None:
    # Data compaction and pruning of historical intermediate rows are intentionally irreversible;
    # only the new secondary index is dropped on downgrade.
    op.execute("DROP INDEX IF EXISTS fleet.artifacts_kind_run_step")
