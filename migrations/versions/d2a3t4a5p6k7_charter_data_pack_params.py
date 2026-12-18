"""Catalogue rows the code had and a migrated database lacked, the data pack among them (18 December 2026).

A variant's delta can only name a parameter that has a row with a spec path. `phases` was on the live database
and not in the code; the rest were in the code and in no migration. A row that is already there is left alone.

Revision ID: d2a3t4a5p6k7
Revises: c1h4r7e8n9f0
"""
# ruff: noqa: E501

import json

import sqlalchemy as sa
from alembic import op

revision = "d2a3t4a5p6k7"
down_revision = "c1h4r7e8n9f0"
branch_labels = None
depends_on = None

# key, group, label, kind, gloss, allowed, spec path, sizes, has the "any value" component
ROWS = (
    ('model.mla', 'mixer', 'latent attention settings', 'json', "Multi-head latent attention's sizes: kv_rank, the note each piece leaves in the cache (4 x head size); rope_dim, the part of each key that carries position (half the head size); q_rank, a squeeze on the queries (none unless set). CUDA only.", None, 'model.mla', [], True),
    ('model.sparse_attn', 'mixer', 'sparse attention', 'json', "A cheap scorer picks which earlier pieces each piece's attention reads: {top_k, kind: token (DeepSeek: the top_k pieces) or block (MiniMax: the top_k blocks of `block` pieces, a key/value group each), index_heads, index_dim, kl_weight}. A phase's sparse: warm trains the scorer alone first. At a 4k context with a top_k near half the context it saves nothing; it earns its place from about 16k up. CUDA only.", None, 'model.sparse_attn', [], True),
    ('model.attn_sink', 'mixer', 'attention sink', 'bool', 'One learned number a query head: an extra place each head can put its attention when nothing in view matters. On, it starts at 0 (a new ship); a spec may give a negative start instead (-4), which barely changes a docked ship. A layer may name its own. CUDA only.', [False, True], 'model.attn_sink', [], False),
    ('model.attn_res', 'depth', 'block attention residuals', 'json', 'Each layer chooses how much of each earlier block of layers to read, instead of one running sum: {block: layers in a block}, about 8 blocks in all. CUDA only.', None, 'model.attn_res', [], True),
    ('data.megashards', 'reading', 'packed shards', 'text', 'The packed token shards the ship reads, by path or bucket address.', None, 'data.megashards', [], True),
    ('data.megashards_prefix', 'reading', 'shard prefix', 'text', 'Where the pack sits inside its store.', None, 'data.megashards_prefix', [], True),
    ('data.licence', 'reading', 'data licence', 'text', 'The licence class of what is read; the run is bound by it.', None, 'data.licence', [], True),
    ('phases', 'schedule', 'phases', 'json', 'The training phases: how far each runs, its schedule, window and settings.', None, 'phases', [], True),
    ('optim.fp8', 'optimiser', 'FP8 matmuls', 'bool', "The layers' matrix products in 8-bit floats on an Ada or Hopper card (torchao); the weights, the optimiser and every other sum stay as `precision` says. A side not a multiple of 16 stays bf16.", [False, True], 'optim.fp8', [], False),
    ('optim.loss_mask', 'optimiser', 'loss mask', 'enum', 'Mask loss to assistant/model-emitted turns only (`assistant`) or supervise all tokens (`none`).', ['none', 'assistant'], 'optim.loss_mask', [], False),
    ('optim.ema', 'optimiser', 'EMA weights', 'json', 'Exponential moving average of fp32 master weights saved to ema.safetensors: {decay, start_frac, every_steps}.', None, 'optim.ema', [], True),
    ('optim.distill_topk', 'teaching', 'top-K logit distillation', 'json', 'Zero-materialization chunked top-K teacher KL + CE distillation: {path, alpha, temperature}.', None, 'optim.distill_topk', [], True),
    ('model.doc_mask', 'mixer', 'intra-document mask', 'bool', 'Block cross-document attention and reset RoPE positions at <eos> boundaries.', [False, True], 'model.doc_mask', [], False),
    ('model.mup', 'shape', 'muP scaling', 'bool', 'Maximal Update Parameterization width scaling for zero-shot LR transfer to 0.5B.', [False, True], 'model.mup', [], False),
    ('model.mup_base_width', 'shape', 'muP base width', 'int', 'Reference proxy width for muP scaling (e.g. 64 or 256).', {'min': 16, 'max': 2048}, 'model.mup_base_width', [], True),
    ('model.mtp', 'depth', 'multi-token prediction heads', 'int', 'Auxiliary MTP lookahead heads during training (0=off, 1-4; zero inference cost).', {'min': 0, 'max': 4}, 'model.mtp', [], True),
    ('optim.mtp_weight', 'optimiser', 'MTP loss weight', 'float', 'Weight on the Multi-Token Prediction auxiliary cross-entropy loss (default 0.3).', {'min': 0.0, 'max': 2.0}, 'optim.mtp_weight', [], True),
    ('rl', 'teaching', 'RLVR / post-training', 'json', 'Chartered RLSpec (rft, grpo, simpo, rft_then_grpo) for verified post-training.', None, 'rl', [], True),
    ('checkpoint.every_minutes', 'evaluation', 'checkpoint every N minutes', 'int', 'A checkpoint is also due when this many minutes have passed since the last: caps the work a preemption loses. Interruptible hires default to 12.', {'min': 1, 'max': 600}, 'checkpoint.every_minutes', [], True),
    ('checkpoint.keep_last', 'evaluation', 'keep last checkpoints', 'int', 'How many most-recent checkpoints retention keeps.', {'min': 1, 'max': 1000}, 'checkpoint.keep_last', [], True),
    ('checkpoint.cloud_keep_last', 'evaluation', 'keep last in the bucket', 'int', 'How many most-recent committed checkpoints stay in the bucket (plateaus, phase boundaries and keep_every steps always stay). Unset: none is ever deleted from the bucket.', {'min': 1, 'max': 1000}, 'checkpoint.cloud_keep_last', [], True),
    ('checkpoint.keep_every', 'evaluation', 'keep every N steps', 'int', 'Always retain checkpoints at multiples of this step count.', {'min': 1, 'max': 10000000}, 'checkpoint.keep_every', [], True),
    ('checkpoint.save_plateau', 'evaluation', 'save WSD plateau', 'bool', 'Always save and pin the WSD plateau checkpoint before cooldown.', [False, True], 'checkpoint.save_plateau', [], True),
)


def upgrade() -> None:
    bind = op.get_bind()
    # an empty catalogue is left empty: `charter_catalogue.seed` fills it whole
    if not bind.execute(sa.text("select 1 from fleet.params limit 1")).first():
        return
    for key, grp, label, kind, gloss, allowed, spec_path, sizes, any_value in ROWS:
        bind.execute(
            sa.text(
                "insert into fleet.params (key, grp, label, gloss, kind, allowed, spec_path, sizes, ordinal) "
                "values (:key, :grp, :label, :gloss, :kind, cast(:allowed as jsonb), :spec_path, :sizes, "
                "(select max(ordinal) + 1 from fleet.params)) on conflict (key) do nothing"
            ),
            {"key": key, "grp": grp, "label": label, "gloss": gloss, "kind": kind,
             "allowed": None if allowed is None else json.dumps(allowed), "spec_path": spec_path, "sizes": sizes},
        )
        if any_value:
            bind.execute(
                sa.text(
                    "insert into fleet.components (param, value, name, gloss, status, backends) "
                    "values (:key, 'set', :label, :gloss, 'built', '{mlx,torch}') on conflict (param, value) do nothing"
                ),
                {"key": key, "label": label, "gloss": gloss},
            )


def downgrade() -> None:
    # only the data pack's rows are certainly this migration's own; the others may have been there before it
    for key in ("data.megashards", "data.megashards_prefix", "data.licence"):
        op.execute(f"delete from fleet.components where param = '{key}'")
        op.execute(f"delete from fleet.params where key = '{key}'")
