"""Add `publisher` column to `fleet.benchmarks` and expose it in `fleet.leaderboard`.

Revision ID: n9b0c1d2e3f4
Revises: m8a9b0c1d2e3
Create Date: 2026-12-02 16:26:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "n9b0c1d2e3f4"
down_revision = "m8a9b0c1d2e3"
branch_labels = None
depends_on = None

SCHEMA = "fleet"


def upgrade() -> None:
    op.add_column(
        "benchmarks",
        sa.Column("publisher", sa.Text(), nullable=False, server_default=""),
        schema=SCHEMA,
    )
    op.execute(f"DROP VIEW IF EXISTS {SCHEMA}.leaderboard")
    op.execute(
        f"""
        CREATE VIEW {SCHEMA}.leaderboard AS
        WITH latest_primary AS (
            SELECT DISTINCT ON (s.benchmark_key, s.model_key)
                s.benchmark_key,
                s.model_key,
                s.step,
                s.metric,
                s.value,
                s.se,
                s.n,
                s.benchmark_version,
                s.clean,
                s.source,
                s.read_at
            FROM {SCHEMA}.scores s
            JOIN {SCHEMA}.benchmarks b
              ON b.key = s.benchmark_key
             AND b.primary_metric = s.metric
            ORDER BY s.benchmark_key, s.model_key, s.step DESC, s.read_at DESC
        )
        SELECT
            b.key AS benchmark_key,
            b.name AS benchmark_name,
            b.publisher,
            b.category,
            b.primary_metric,
            b.better,
            RANK() OVER (
                PARTITION BY b.key
                ORDER BY CASE WHEN b.better = 'lower' THEN lp.value ELSE -lp.value END ASC
            ) AS rank,
            m.model_key,
            m.kind,
            m.name AS model_name,
            m.org,
            m.params_m,
            m.tuning,
            m.run_id,
            CASE WHEN lp.step < 0 THEN NULL ELSE lp.step END AS step,
            lp.value,
            lp.se,
            lp.n,
            lp.clean,
            lp.read_at
        FROM latest_primary lp
        JOIN {SCHEMA}.benchmarks b ON b.key = lp.benchmark_key
        JOIN {SCHEMA}.models m ON m.model_key = lp.model_key
        """
    )


def downgrade() -> None:
    op.execute(f"DROP VIEW IF EXISTS {SCHEMA}.leaderboard")
    op.drop_column("benchmarks", "publisher", schema=SCHEMA)
    op.execute(
        f"""
        CREATE VIEW {SCHEMA}.leaderboard AS
        WITH latest_primary AS (
            SELECT DISTINCT ON (s.benchmark_key, s.model_key)
                s.benchmark_key,
                s.model_key,
                s.step,
                s.metric,
                s.value,
                s.se,
                s.n,
                s.benchmark_version,
                s.clean,
                s.source,
                s.read_at
            FROM {SCHEMA}.scores s
            JOIN {SCHEMA}.benchmarks b
              ON b.key = s.benchmark_key
             AND b.primary_metric = s.metric
            ORDER BY s.benchmark_key, s.model_key, s.step DESC, s.read_at DESC
        )
        SELECT
            b.key AS benchmark_key,
            b.name AS benchmark_name,
            b.category,
            b.primary_metric,
            b.better,
            RANK() OVER (
                PARTITION BY b.key
                ORDER BY CASE WHEN b.better = 'lower' THEN lp.value ELSE -lp.value END ASC
            ) AS rank,
            m.model_key,
            m.kind,
            m.name AS model_name,
            m.org,
            m.params_m,
            m.tuning,
            m.run_id,
            CASE WHEN lp.step < 0 THEN NULL ELSE lp.step END AS step,
            lp.value,
            lp.se,
            lp.n,
            lp.clean,
            lp.read_at
        FROM latest_primary lp
        JOIN {SCHEMA}.benchmarks b ON b.key = lp.benchmark_key
        JOIN {SCHEMA}.models m ON m.model_key = lp.model_key
        """
    )
