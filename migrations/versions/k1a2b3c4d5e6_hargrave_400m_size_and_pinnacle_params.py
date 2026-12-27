"""Register Hargrave 400M sub-400M hull size and pinnacle execution catalogue params.

Revision ID: k1a2b3c4d5e6
Revises: j0f1a2b3c4d5
Create Date: 2026-12-27 18:15:00.000000

- Adds the `400m` (Hargrave 400M, 25L x 1024w, 8 heads, 393.4M inference / 395.5M w/ MTP-1)
  row to `fleet.sizes` so the sub-400M flagship and its 5-arm bakeoff are first-class in Postgres.
- Adds the 9 Hargrave 400M Pinnacle `execution.*` knobs to `fleet.params` so charter experiment
  deltas and `fleet.create_launch_row` can validate and compose them cleanly.
"""
# ruff: noqa: E501

import json
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "k1a2b3c4d5e6"
down_revision: str | Sequence[str] | None = "j0f1a2b3c4d5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EXECUTION_PARAM_ROWS = (
    (
        "execution.compile_mode",
        "optimiser",
        "torch.compile mode",
        "enum",
        "PyTorch Inductor compilation mode on CUDA.",
        ["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        "execution.compile_mode",
        [],
    ),
    (
        "execution.compile_step",
        "optimiser",
        "compile full step",
        "bool",
        "Compile the fused forward+loss+backward step wrapper on CUDA.",
        [False, True],
        "execution.compile_step",
        [],
    ),
    (
        "execution.cuda_graphs",
        "optimiser",
        "CUDA graphs",
        "enum",
        "Static-shape micro-step CUDA graph capture and replay policy.",
        ["off", "auto", "step"],
        "execution.cuda_graphs",
        [],
    ),
    (
        "execution.fused_optimizer",
        "optimiser",
        "fused optimiser",
        "enum",
        "Fused single-pass AdamW + BF16 compute writeback backend.",
        ["auto", "triton", "foreach", "eager"],
        "execution.fused_optimizer",
        [],
    ),
    (
        "execution.muon_ortho",
        "optimiser",
        "Muon orthogonaliser",
        "enum",
        "Matrix orthogonalisation schedule for Muon (5-step NS5 or 4-step Polar Express).",
        ["ns5", "polar_express"],
        "execution.muon_ortho",
        [],
    ),
    (
        "execution.fused_projections",
        "optimiser",
        "fused projections",
        "bool",
        "Fuse parallel SwiGLU/GQA/DeltaNet input projections into single GEMMs with zero state_dict change.",
        [False, True],
        "execution.fused_projections",
        [],
    ),
    (
        "execution.grad_buffer",
        "optimiser",
        "gradient buffer",
        "enum",
        "Single contiguous FP32 gradient accumulation buffer (flat) vs per-parameter dict.",
        ["auto", "flat", "dict"],
        "execution.grad_buffer",
        [],
    ),
    (
        "execution.selective_ckpt",
        "optimiser",
        "selective checkpointing",
        "enum",
        "Activation checkpointing granularity (off, cheap_ops saving GEMM/attn outputs, or full).",
        ["off", "cheap_ops", "full"],
        "execution.selective_ckpt",
        [],
    ),
    (
        "execution.fp8_backend",
        "optimiser",
        "FP8 / NVFP4 backend",
        "enum",
        "Low-precision linear GEMM backend on Hopper/Blackwell CUDA GPUs.",
        ["auto", "torchao", "transformer_engine"],
        "execution.fp8_backend",
        [],
    ),
)


def upgrade() -> None:
    bind = op.get_bind()
    bind.execute(
        sa.text(
            """
            INSERT INTO fleet.sizes (
                preset, ordinal, name, role, overview, kind, vocab,
                trains_where, status, scored, metrics, layers, width, heads, shown
            )
            VALUES (
                '400m',
                COALESCE((SELECT MAX(ordinal) + 1 FROM fleet.sizes), 1),
                'Hargrave 400M',
                'Sub-400M MCP tool-calling and undercard flagship (<=400M inference params, ~245 MB WebGPU Q4, 16K-32K context)',
                'Hargrave 400M (25L x 1024w, 8 heads, head_dim=128, ffn=3072 -> 393.4M inference / 395.5M w/ MTP-1): built to sweep Queensberry MCP tool calling and the 37-test sub-400M undercard.',
                'hybrid',
                32768,
                'Vast.ai RTX 5090 / H100 SXM',
                'pre-bake-off: sub-400M hull geometry locked (25L x 1024w)',
                '5 Queensberry MCP rounds + 4-check Record Book + 37-test Sub-400M Undercard',
                '[]'::jsonb,
                25,
                1024,
                8,
                '400m'
            )
            ON CONFLICT (preset) DO UPDATE SET
                name = EXCLUDED.name,
                role = EXCLUDED.role,
                overview = EXCLUDED.overview,
                kind = EXCLUDED.kind,
                vocab = EXCLUDED.vocab,
                trains_where = EXCLUDED.trains_where,
                status = EXCLUDED.status,
                scored = EXCLUDED.scored,
                layers = EXCLUDED.layers,
                width = EXCLUDED.width,
                heads = EXCLUDED.heads,
                shown = EXCLUDED.shown
            """
        )
    )

    for key, grp, label, kind, gloss, allowed, spec_path, sizes in EXECUTION_PARAM_ROWS:
        bind.execute(
            sa.text(
                """
                INSERT INTO fleet.params (key, grp, label, gloss, kind, allowed, spec_path, sizes, ordinal)
                VALUES (
                    :key, :grp, :label, :gloss, :kind, cast(:allowed as jsonb), :spec_path, :sizes,
                    COALESCE((SELECT MAX(ordinal) + 1 FROM fleet.params), 1)
                )
                ON CONFLICT (key) DO UPDATE SET
                    grp = EXCLUDED.grp,
                    label = EXCLUDED.label,
                    gloss = EXCLUDED.gloss,
                    kind = EXCLUDED.kind,
                    allowed = EXCLUDED.allowed,
                    spec_path = EXCLUDED.spec_path,
                    sizes = EXCLUDED.sizes
                """
            ),
            {
                "key": key,
                "grp": grp,
                "label": label,
                "gloss": gloss,
                "kind": kind,
                "allowed": json.dumps(allowed),
                "spec_path": spec_path,
                "sizes": sizes,
            },
        )


def downgrade() -> None:
    bind = op.get_bind()
    for key, *_ in EXECUTION_PARAM_ROWS:
        bind.execute(sa.text("DELETE FROM fleet.setting_options WHERE param = :k"), {"k": key})
        bind.execute(sa.text("DELETE FROM fleet.params WHERE key = :k"), {"k": key})
    bind.execute(sa.text("DELETE FROM fleet.sizes WHERE preset = '400m'"))
