"""S3* audit tables for the art audit, the art regeneration log, and the Try audit (2 December 2026).

Revision ID: p1e2f3a4b5c6
Revises: o0c1d2e3f4a5
Create Date: 2026-12-02 18:30:00.000000

Three scripts kept their records as files in reports/ (Justin, 2 December: "shouldn't this entire folder /reports be
merged into the postgres tables?"; the S5 "postgres" policy bars a file standing in for a table):

- `thorp.app.dash.art.audit_art` appended one JSON line a plate to reports/art-audit-2026-11-17.jsonl. Now
  `metasystem.s3_art_verdicts`, one row a verdict; a re-judged plate's latest row (highest id) wins, which the view
  `metasystem.s3_art_latest_verdicts` gives.
- `thorp.app.dash.art.regen_art` kept the plates it had regenerated in reports/art-regen-done.txt, so a crashed pass
  resumes. Now `metasystem.s3_art_regenerations`, one row a plate written or seeded.
- `scripts/try_audit.py` wrote reports/try-audit.json. Now `metasystem.s3_try_audits` (one row a pass) and
  `metasystem.s3_try_audit_asks` (one row an ask); the per-kind tally is the view `metasystem.s3_try_audit_kinds`.

The prose summaries those scripts write (reports/art-audit-2026-11-17.md, reports/art-regeneration-2026-11-17.md) stay
files: they are read whole, not queried. The rows already in the files were loaded once, by hand, after this migration.
"""

from __future__ import annotations

from alembic import op

revision = "p1e2f3a4b5c6"
down_revision = "o0c1d2e3f4a5"
branch_labels = None
depends_on = None

SCHEMA = "metasystem"


def upgrade() -> None:
    op.execute(
        f"""
        CREATE TABLE {SCHEMA}.s3_art_verdicts (
            id bigserial PRIMARY KEY,
            at timestamptz NOT NULL DEFAULT now(),
            plate text NOT NULL CHECK (plate <> ''),
            verdict text NOT NULL CHECK (verdict IN ('keep', 'regenerate', 'judge-failed')),
            rules_broken text[] NOT NULL DEFAULT '{{}}'
                CHECK (rules_broken <@ ARRAY['world', 'age', 'ink', 'clean', 'subject']::text[]),
            why text NOT NULL DEFAULT '',
            raw text,
            judge text
        )
        """
    )
    op.execute(f"CREATE INDEX s3_art_verdicts_plate_id ON {SCHEMA}.s3_art_verdicts (plate, id DESC)")
    op.execute(
        f"""
        CREATE VIEW {SCHEMA}.s3_art_latest_verdicts AS
        SELECT DISTINCT ON (plate) id, at, plate, verdict, rules_broken, why, raw, judge
        FROM {SCHEMA}.s3_art_verdicts
        ORDER BY plate, id DESC
        """
    )

    op.execute(
        f"""
        CREATE TABLE {SCHEMA}.s3_art_regenerations (
            id bigserial PRIMARY KEY,
            at timestamptz NOT NULL DEFAULT now(),
            plate text NOT NULL CHECK (plate <> ''),
            how text NOT NULL CHECK (how IN ('written', 'seeded'))
        )
        """
    )
    op.execute(f"CREATE INDEX s3_art_regenerations_plate ON {SCHEMA}.s3_art_regenerations (plate)")

    op.execute(
        f"""
        CREATE TABLE {SCHEMA}.s3_try_audits (
            id bigserial PRIMARY KEY,
            made timestamptz NOT NULL DEFAULT now(),
            run text NOT NULL CHECK (run <> ''),
            tokens integer CHECK (tokens > 0),
            temperature double precision CHECK (temperature >= 0)
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE {SCHEMA}.s3_try_audit_asks (
            id bigserial PRIMARY KEY,
            audit_id bigint NOT NULL REFERENCES {SCHEMA}.s3_try_audits (id) ON DELETE CASCADE,
            kind text NOT NULL,
            tool text,
            ask text NOT NULL,
            calls text[] NOT NULL DEFAULT '{{}}',
            right_tool boolean,
            ok boolean,
            answer text,
            finish text,
            seconds double precision CHECK (seconds >= 0),
            error text,
            CHECK (error IS NOT NULL OR (right_tool IS NOT NULL AND ok IS NOT NULL)),
            CHECK (NOT ok OR right_tool)
        )
        """
    )
    op.execute(f"CREATE INDEX s3_try_audit_asks_audit ON {SCHEMA}.s3_try_audit_asks (audit_id, kind)")
    op.execute(
        f"""
        CREATE VIEW {SCHEMA}.s3_try_audit_kinds AS
        SELECT audit_id, kind,
               count(*) AS n,
               count(*) FILTER (WHERE right_tool) AS right_tool,
               count(*) FILTER (WHERE coalesce(answer, '') <> '') AS answered,
               count(*) FILTER (WHERE ok) AS ok,
               count(*) FILTER (WHERE error IS NOT NULL) AS errors,
               coalesce(sum(seconds), 0) AS seconds
        FROM {SCHEMA}.s3_try_audit_asks
        GROUP BY audit_id, kind
        """
    )


def downgrade() -> None:
    op.execute(f"DROP VIEW IF EXISTS {SCHEMA}.s3_try_audit_kinds")
    op.execute(f"DROP TABLE IF EXISTS {SCHEMA}.s3_try_audit_asks")
    op.execute(f"DROP TABLE IF EXISTS {SCHEMA}.s3_try_audits")
    op.execute(f"DROP TABLE IF EXISTS {SCHEMA}.s3_art_regenerations")
    op.execute(f"DROP VIEW IF EXISTS {SCHEMA}.s3_art_latest_verdicts")
    op.execute(f"DROP TABLE IF EXISTS {SCHEMA}.s3_art_verdicts")
