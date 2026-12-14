"""Fleet benchmarks, unified models, scores, and leaderboard view.

Revision ID: m8a9b0c1d2e3
Revises: l7f8a9b0c1d2
Create Date: 2026-12-02 13:22:00.000000

Adds a unified, relational leaderboard layer in the `fleet` schema so every Thorp ship
and every outside benchmark model (Falcon, SmolLM2, Pythia, Qwen, etc.) is scored against
the same canonical test registry (`fleet.benchmarks`) and ranked side-by-side in
`fleet.leaderboard`:

- `fleet.benchmarks`: canonical benchmark/test registry (primary metric, higher/lower direction).
- `fleet.models`: unified registry of Thorp ships (`kind='ship'`, FK to `fleet.runs`) and
  outside models (`kind='outside'`, HuggingFace repo / parameter count / tuning).
- `fleet.scores`: relational score rows FK-linked to `fleet.benchmarks` and `fleet.models`
  (supports every sub-metric per test, step, standard error, sample count, and provenance).
- `fleet.leaderboard`: view ranking every model (ships + outside) per benchmark on its
  `primary_metric` using the model's latest step.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "m8a9b0c1d2e3"
down_revision = "l7f8a9b0c1d2"
branch_labels = None
depends_on = None

SCHEMA = "fleet"


def upgrade() -> None:
    op.create_table(
        "benchmarks",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("primary_metric", sa.Text(), nullable=False),
        sa.Column("better", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False, server_default=""),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("better IN ('higher', 'lower')", name="benchmarks_better_check"),
        schema=SCHEMA,
    )

    op.create_table(
        "models",
        sa.Column("model_key", sa.Text(), primary_key=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("org", sa.Text(), nullable=False, server_default=""),
        sa.Column("params_m", sa.Float(), nullable=True),
        sa.Column("tuning", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "run_id",
            sa.Text(),
            sa.ForeignKey(f"{SCHEMA}.runs.run_id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("hf_repo", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("kind IN ('ship', 'outside')", name="models_kind_check"),
        schema=SCHEMA,
    )
    op.create_index("models_kind_idx", "models", ["kind"], schema=SCHEMA)
    op.create_index("models_run_id_idx", "models", ["run_id"], schema=SCHEMA)

    op.create_table(
        "scores",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "benchmark_key",
            sa.Text(),
            sa.ForeignKey(f"{SCHEMA}.benchmarks.key", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "model_key",
            sa.Text(),
            sa.ForeignKey(f"{SCHEMA}.models.model_key", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("step", sa.Integer(), nullable=False, server_default="-1"),
        sa.Column("metric", sa.Text(), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("se", sa.Float(), nullable=True),
        sa.Column("n", sa.Integer(), nullable=True),
        sa.Column("benchmark_version", sa.Text(), nullable=False, server_default=""),
        sa.Column("clean", sa.Text(), nullable=False, server_default=""),
        sa.Column("source", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "read_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "benchmark_key",
            "model_key",
            "step",
            "metric",
            "benchmark_version",
            name="scores_unique_reading",
        ),
        schema=SCHEMA,
    )
    op.create_index(
        "scores_benchmark_metric_idx",
        "scores",
        ["benchmark_key", "metric"],
        schema=SCHEMA,
    )
    op.create_index(
        "scores_model_benchmark_idx",
        "scores",
        ["model_key", "benchmark_key"],
        schema=SCHEMA,
    )

    op.execute(
        f"""
        CREATE OR REPLACE VIEW {SCHEMA}.leaderboard AS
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


def downgrade() -> None:
    op.execute(f"DROP VIEW IF EXISTS {SCHEMA}.leaderboard")
    op.drop_index("scores_model_benchmark_idx", table_name="scores", schema=SCHEMA)
    op.drop_index("scores_benchmark_metric_idx", table_name="scores", schema=SCHEMA)
    op.drop_table("scores", schema=SCHEMA)
    op.drop_index("models_run_id_idx", table_name="models", schema=SCHEMA)
    op.drop_index("models_kind_idx", table_name="models", schema=SCHEMA)
    op.drop_table("models", schema=SCHEMA)
    op.drop_table("benchmarks", schema=SCHEMA)
