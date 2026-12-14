"""Consolidate `fleet.models` to 1 row per model and separate `(base, tuning)` into `fleet.model_variants`.

Revision ID: o0c1d2e3f4a5
Revises: n9b0c1d2e3f4
Create Date: 2026-12-02 18:16:00.000000

Consolidates `fleet.models` from per-run / per-checkpoint rows into strictly 1 row per canonical
model (`UNIQUE (org, name)`), renames internal organisation/publisher branding from `'Thorp'` to
`'Nothing Up'`, purges retired/ablation ship rows from `fleet.models`, and introduces
`fleet.model_variants` to hold `(base, tuning, params_m, run_id, hf_repo)` per variant.
Preserves any standalone `industry_suite` scores across the schema rebuild.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "o0c1d2e3f4a5"
down_revision = "n9b0c1d2e3f4"
branch_labels = None
depends_on = None

SCHEMA = "fleet"

# Mapping for standalone `industry_suite` score rows present at migration time
_PRESERVED_SHIP_MAP: dict[str, tuple[str, str, float, str, str, float]] = {
    # run_id: (model_key, model_name, model_params_m, base, tuning, variant_params_m)
    "e5ff61d937631c26191f03b5c8ffbb1e7e7bad04": (
        "nothing-up/edith-cowan",
        "Edith Cowan",
        70.0,
        "Base A",
        "base",
        70.0,
    ),
    "4f5ecf3105d992e9bc59f2c6af42cf563304ccbb": (
        "nothing-up/edith-cowan",
        "Edith Cowan",
        70.0,
        "Base A",
        "sft",
        71.6,
    ),
    "26518fec3919186031cb77ad2e81cae9ea37dca4": (
        "nothing-up/edith-cowan",
        "Edith Cowan",
        70.0,
        "Base A",
        "simpo",
        71.6,
    ),
    "a3d1efbe96f23169462bbc689614e9e64e2df8b8": (
        "nothing-up/edith-cowan",
        "Edith Cowan",
        70.0,
        "Base A",
        "rlvr",
        71.6,
    ),
}

_PRESERVED_OUTSIDE_MAP: dict[str, tuple[str, str, str, float | None, str, str]] = {
    # hf_repo: (model_key, model_name, org, params_m, base, tuning)
    "EleutherAI/pythia-70m": ("outside:EleutherAI/pythia-70m", "Pythia-70M", "EleutherAI", 70.0, "", "base"),
    "EleutherAI/pythia-160m": ("outside:EleutherAI/pythia-160m", "Pythia-160M", "EleutherAI", 160.0, "", "base"),
    "HuggingFaceTB/SmolLM2-135M-Instruct": (
        "outside:HuggingFaceTB/SmolLM2-135M",
        "SmolLM2-135M",
        "HuggingFaceTB",
        135.0,
        "",
        "instruct",
    ),
    "HuggingFaceTB/SmolLM2-360M-Instruct": (
        "outside:HuggingFaceTB/SmolLM2-360M",
        "SmolLM2-360M",
        "HuggingFaceTB",
        360.0,
        "",
        "instruct",
    ),
    "Qwen/Qwen3-0.6B": ("outside:Qwen/Qwen3-0.6B", "Qwen3-0.6B", "Qwen", 600.0, "", "instruct"),
    "tiiuae/Falcon-H1-Tiny-90M-Instruct": (
        "outside:tiiuae/Falcon-H1-Tiny-90M",
        "Falcon-H1-Tiny-90M",
        "TII",
        90.0,
        "",
        "instruct",
    ),
    "tiiuae/Falcon-H1-Tiny-Tool-Calling-90M": (
        "outside:tiiuae/Falcon-H1-Tiny-90M",
        "Falcon-H1-Tiny-90M",
        "TII",
        90.0,
        "",
        "tool-calling",
    ),
}


def _variant_key(model_key: str, base: str, tuning: str) -> str:
    return f"{model_key}@{base}:{tuning}" if base else f"{model_key}@{tuning}"


def upgrade() -> None:
    conn = op.get_bind()

    # 1. Rebrand benchmark publisher 'Thorp' -> 'Nothing Up'
    conn.execute(
        sa.text(f"UPDATE {SCHEMA}.benchmarks SET publisher = 'Nothing Up' WHERE publisher = 'Thorp'")
    )

    # 2. Stash standalone `industry_suite` scores so zero measurements are lost
    preserved = conn.execute(
        sa.text(
            f"""
            SELECT
                s.benchmark_key,
                m.kind,
                m.name,
                m.org,
                m.params_m,
                m.tuning,
                m.run_id,
                m.hf_repo,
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
            JOIN {SCHEMA}.models m ON m.model_key = s.model_key
            WHERE s.source = 'industry_suite'
            """
        )
    ).mappings().all()

    # 3. Drop old view, scores, and models tables
    op.execute(f"DROP VIEW IF EXISTS {SCHEMA}.leaderboard")
    op.drop_index("scores_model_benchmark_idx", table_name="scores", schema=SCHEMA)
    op.drop_index("scores_benchmark_metric_idx", table_name="scores", schema=SCHEMA)
    op.drop_table("scores", schema=SCHEMA)
    op.drop_index("models_run_id_idx", table_name="models", schema=SCHEMA)
    op.drop_index("models_kind_idx", table_name="models", schema=SCHEMA)
    op.drop_table("models", schema=SCHEMA)

    # 4. Recreate `fleet.models` strictly 1 row per model
    op.create_table(
        "models",
        sa.Column("model_key", sa.Text(), primary_key=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("org", sa.Text(), nullable=False, server_default=""),
        sa.Column("params_m", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("kind IN ('ship', 'outside')", name="models_kind_check"),
        sa.UniqueConstraint("org", "name", name="models_org_name_key"),
        schema=SCHEMA,
    )
    op.create_index("models_kind_idx", "models", ["kind"], schema=SCHEMA)

    # 5. Create `fleet.model_variants` holding `(base, tuning, params_m, run_id, hf_repo)`
    op.create_table(
        "model_variants",
        sa.Column("variant_key", sa.Text(), primary_key=True),
        sa.Column(
            "model_key",
            sa.Text(),
            sa.ForeignKey(f"{SCHEMA}.models.model_key", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("base", sa.Text(), nullable=False, server_default=""),
        sa.Column("tuning", sa.Text(), nullable=False, server_default="base"),
        sa.Column("params_m", sa.Float(), nullable=True),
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
        sa.UniqueConstraint("model_key", "base", "tuning", name="model_variants_unique_slot"),
        schema=SCHEMA,
    )
    op.create_index("model_variants_model_idx", "model_variants", ["model_key"], schema=SCHEMA)
    op.create_index("model_variants_run_id_idx", "model_variants", ["run_id"], schema=SCHEMA)

    # 6. Recreate `fleet.scores` linked to both `models` and `model_variants`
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
        sa.Column(
            "variant_key",
            sa.Text(),
            sa.ForeignKey(f"{SCHEMA}.model_variants.variant_key", ondelete="CASCADE"),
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
            "variant_key",
            "step",
            "metric",
            "benchmark_version",
            name="scores_unique_reading",
        ),
        schema=SCHEMA,
    )
    op.create_index("scores_benchmark_metric_idx", "scores", ["benchmark_key", "metric"], schema=SCHEMA)
    op.create_index("scores_model_benchmark_idx", "scores", ["model_key", "benchmark_key"], schema=SCHEMA)
    op.create_index("scores_variant_benchmark_idx", "scores", ["variant_key", "benchmark_key"], schema=SCHEMA)

    # 7. Create consolidated `fleet.leaderboard` view exposing both `base` and `tuning`
    op.execute(
        f"""
        CREATE VIEW {SCHEMA}.leaderboard AS
        WITH latest_primary AS (
            SELECT DISTINCT ON (s.benchmark_key, s.variant_key)
                s.benchmark_key,
                s.model_key,
                s.variant_key,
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
            ORDER BY s.benchmark_key, s.variant_key, s.step DESC, s.read_at DESC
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
            v.variant_key,
            m.kind,
            m.name AS model_name,
            m.org,
            COALESCE(v.params_m, m.params_m) AS params_m,
            v.base,
            v.tuning,
            v.run_id,
            v.hf_repo,
            CASE WHEN lp.step < 0 THEN NULL ELSE lp.step END AS step,
            lp.value,
            lp.se,
            lp.n,
            lp.clean,
            lp.read_at
        FROM latest_primary lp
        JOIN {SCHEMA}.benchmarks b ON b.key = lp.benchmark_key
        JOIN {SCHEMA}.model_variants v ON v.variant_key = lp.variant_key
        JOIN {SCHEMA}.models m ON m.model_key = v.model_key
        """
    )

    # 8. Restore stashed `industry_suite` scores under their consolidated models & variants
    for r in preserved:
        if r["kind"] == "ship":
            rid = r["run_id"]
            if not rid or rid not in _PRESERVED_SHIP_MAP:
                continue
            mkey, mname, mparams, base, tuning, vparams = _PRESERVED_SHIP_MAP[rid]
            org = "Nothing Up"
            hf_repo = None
        else:
            hf_repo = r["hf_repo"]
            if hf_repo and hf_repo in _PRESERVED_OUTSIDE_MAP:
                mkey, mname, org, mparams, base, tuning = _PRESERVED_OUTSIDE_MAP[hf_repo]
            else:
                repo = hf_repo or r["name"]
                for suf in ("-Base", "-Instruct", "-IT", "-PT", "-base", "-instruct", "-it", "-pt"):
                    if repo.endswith(suf):
                        repo = repo[: -len(suf)]
                        break
                mkey = f"outside:{repo}"
                mname = repo.split("/")[-1]
                org = r["org"] or (repo.split("/")[0] if "/" in repo else "")
                mparams = r["params_m"]
                base = ""
                tuning = r["tuning"] or "base"
            vparams = mparams
            rid = None

        vkey = _variant_key(mkey, base, tuning)
        conn.execute(
            sa.text(
                f"""
                INSERT INTO {SCHEMA}.models (model_key, kind, name, org, params_m)
                VALUES (:model_key, :kind, :name, :org, :params_m)
                ON CONFLICT (model_key) DO NOTHING
                """
            ),
            {"model_key": mkey, "kind": r["kind"], "name": mname, "org": org, "params_m": mparams},
        )
        conn.execute(
            sa.text(
                f"""
                INSERT INTO {SCHEMA}.model_variants (variant_key, model_key, base, tuning, params_m, run_id, hf_repo)
                VALUES (:variant_key, :model_key, :base, :tuning, :params_m, :run_id, :hf_repo)
                ON CONFLICT (variant_key) DO NOTHING
                """
            ),
            {
                "variant_key": vkey,
                "model_key": mkey,
                "base": base,
                "tuning": tuning,
                "params_m": vparams,
                "run_id": rid,
                "hf_repo": hf_repo,
            },
        )
        conn.execute(
            sa.text(
                f"""
                INSERT INTO {SCHEMA}.scores (
                    benchmark_key, model_key, variant_key, step, metric, value, se, n,
                    benchmark_version, clean, source, read_at
                )
                VALUES (
                    :benchmark_key, :model_key, :variant_key, :step, :metric, :value, :se, :n,
                    :benchmark_version, :clean, :source, :read_at
                )
                ON CONFLICT (benchmark_key, variant_key, step, metric, benchmark_version) DO NOTHING
                """
            ),
            {
                "benchmark_key": r["benchmark_key"],
                "model_key": mkey,
                "variant_key": vkey,
                "step": r["step"],
                "metric": r["metric"],
                "value": r["value"],
                "se": r["se"],
                "n": r["n"],
                "benchmark_version": r["benchmark_version"],
                "clean": r["clean"],
                "source": r["source"],
                "read_at": r["read_at"],
            },
        )


def downgrade() -> None:
    op.execute(f"DROP VIEW IF EXISTS {SCHEMA}.leaderboard")
    op.drop_index("scores_variant_benchmark_idx", table_name="scores", schema=SCHEMA)
    op.drop_index("scores_model_benchmark_idx", table_name="scores", schema=SCHEMA)
    op.drop_index("scores_benchmark_metric_idx", table_name="scores", schema=SCHEMA)
    op.drop_table("scores", schema=SCHEMA)
    op.drop_index("model_variants_run_id_idx", table_name="model_variants", schema=SCHEMA)
    op.drop_index("model_variants_model_idx", table_name="model_variants", schema=SCHEMA)
    op.drop_table("model_variants", schema=SCHEMA)
    op.drop_index("models_kind_idx", table_name="models", schema=SCHEMA)
    op.drop_table("models", schema=SCHEMA)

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
    op.create_index("scores_benchmark_metric_idx", "scores", ["benchmark_key", "metric"], schema=SCHEMA)
    op.create_index("scores_model_benchmark_idx", "scores", ["model_key", "benchmark_key"], schema=SCHEMA)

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
