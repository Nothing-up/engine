"""The teachers and graders the Factory may hire to write and check taught text: `fleet.teaching_models`.

Revision ID: v7d8e9f0a1b2
Revises: u6c7d8e9f0a1
Create Date: 2026-12-03 12:00:00.000000

The Factory teaching plan (3 December 2026, Slice 2) wants one table of the open models a founder may pick as a teacher
(it writes lessons) or a grader (it scores what code cannot), so adding one is a row, not a deploy. `thorp.viable.teaching`
reads it for the student's band, the licence gate and the quote.

Two rows to start, the pair Justin chose that day ("let's just do it on vast"; thorp/app/restraint_box.py): Thinking
Machines' Inkling 2 Mini writes, Ai2's Olmo 3.1 32B Instruct grades. Both Apache 2.0, and neither licence makes a model
trained on its outputs carry its name (Justin, 3 December: "I dont' want to have to call my models qwen or llama").
That duty has its own column, `naming_clause`: a row may record a model that has one, and the module refuses to hire it.

Only numbers read from the checkpoints and cards are filled. Throughput (`tok_per_sec`) and the recipe scores are null
until measured, and the quote says so rather than guessing.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "v7d8e9f0a1b2"
down_revision: str | Sequence[str] | None = "u6c7d8e9f0a1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "fleet"

ROWS = [
    {
        "id": "inkling-2-mini",
        "title": "Inkling 2 Mini",
        "family": "thinking-machines",
        "hf_repo": "thinkingmachines/Inkling-2-Mini",
        "roles": ["teacher", "grader"],
        # 26,388,641,280 by the checkpoint's own count (leaderboard_sync.KNOWN_OUTSIDE_META); 3.4B active a token
        "total_params_b": 26.389,
        "active_params_b": 3.4,
        "effective_band_b": 26.389,
        "min_vram_gb": 32,  # its card recommends 32 GB for the ~20 GB NVFP4/MXFP8 checkpoint
        "licence_spdx": "Apache-2.0",
        "licence_posture": "commercial_clean",
        "naming_clause": None,
        "notes": "Reasons before every answer; minimum effort does not fully disable it (its card). Served by vLLM's "
                 "nightly with --reasoning-parser inkling.",
    },
    {
        "id": "olmo-3.1-32b-instruct",
        "title": "Olmo 3.1 32B Instruct",
        "family": "allenai",
        "hf_repo": "allenai/Olmo-3.1-32B-Instruct",
        "roles": ["teacher", "grader"],
        "total_params_b": 32.0,
        "active_params_b": 32.0,
        "effective_band_b": 32.0,
        "min_vram_gb": 80,  # 64.5 GB in BF16 with no official quantised release
        "licence_spdx": "Apache-2.0",
        "licence_posture": "commercial_clean",
        "naming_clause": None,
        "notes": "Open weights and open training data.",
    },
]


def upgrade() -> None:
    op.create_table(
        "teaching_models",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("family", sa.Text(), nullable=False),
        sa.Column("hf_repo", sa.Text(), nullable=False),
        sa.Column("hf_revision", sa.Text(), nullable=True),
        sa.Column("roles", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("total_params_b", sa.Numeric(), nullable=False),
        sa.Column("active_params_b", sa.Numeric(), nullable=False),
        sa.Column("effective_band_b", sa.Numeric(), nullable=False),
        sa.Column("tokeniser_id", sa.Text(), nullable=True),
        sa.Column("min_vram_gb", sa.Integer(), nullable=False),
        sa.Column("tok_per_sec", sa.Numeric(), nullable=True),
        sa.Column("tok_per_sec_gpu", sa.Text(), nullable=True),
        sa.Column("licence_spdx", sa.Text(), nullable=False),
        sa.Column("licence_posture", sa.Text(), nullable=False),
        sa.Column("naming_clause", sa.Text(), nullable=True),
        sa.Column("recipe_scores", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("notes", sa.Text(), nullable=False, server_default=""),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.CheckConstraint("id ~ '^[a-z0-9.-]{2,64}$'", name="teaching_models_id_check"),
        sa.CheckConstraint("family <> ''", name="teaching_models_family_check"),
        sa.CheckConstraint(
            "cardinality(roles) > 0 and roles <@ array['teacher','grader','logit_bridge']::text[]",
            name="teaching_models_roles_check",
        ),
        sa.CheckConstraint(
            "licence_posture in ('commercial_clean','commercial_attributed','non_commercial')",
            name="teaching_models_posture_check",
        ),
        sa.CheckConstraint(
            "total_params_b > 0 and active_params_b > 0 and active_params_b <= total_params_b and effective_band_b > 0",
            name="teaching_models_params_check",
        ),
        sa.CheckConstraint("min_vram_gb > 0", name="teaching_models_vram_check"),
        sa.CheckConstraint(
            "(tok_per_sec is null) = (tok_per_sec_gpu is null) and (tok_per_sec is null or tok_per_sec > 0)",
            name="teaching_models_throughput_check",
        ),
        sa.CheckConstraint("jsonb_typeof(recipe_scores) = 'object'", name="teaching_models_scores_check"),
        schema=SCHEMA,
    )
    table = sa.table(
        "teaching_models",
        *(sa.column(k) for k in ROWS[0]),
        schema=SCHEMA,
    )
    op.bulk_insert(table, ROWS)


def downgrade() -> None:
    op.drop_table("teaching_models", schema=SCHEMA)
