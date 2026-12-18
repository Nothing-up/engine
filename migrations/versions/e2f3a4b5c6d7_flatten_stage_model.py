"""Flatten charter_stages.model JSON into typed columns.

The 18 scalar model fields become columns; the per-layer layout stays JSONB
(as model_layout). The launch function rebuilds the RunSpec model object.

Revision ID: e2f3a4b5c6d7
Revises: d1e2f3a4b5c6
"""

from alembic import op
from sqlalchemy import text

revision = "e2f3a4b5c6d7"
down_revision = "d1e2f3a4b5c6"
branch_labels = None
depends_on = None

_OLD_MODEL = "'model', st.model,"
_NEW_MODEL = """jsonb_strip_nulls(jsonb_build_object(
                    'family', st.model_family,
                    'backend', st.model_backend,
                    'preset', st.model_preset,
                    'layers', st.model_layers,
                    'width', st.model_width,
                    'heads', st.model_heads,
                    'kv_heads', st.model_kv_heads,
                    'head_dim', st.model_head_dim,
                    'ffn_ratio', st.model_ffn_ratio,
                    'context', st.model_context,
                    'feed_forward', st.model_feed_forward,
                    'norm', st.model_norm,
                    'positions', st.model_positions,
                    'qk_norm', st.model_qk_norm,
                    'value_residual', st.model_value_residual,
                    'attn_gate', st.model_attn_gate,
                    'doc_mask', st.model_doc_mask,
                    'mtp', st.model_mtp,
                    'layout', st.model_layout
                ))"""

_MODEL_COLUMNS = (
    ("model_family", "text"),
    ("model_backend", "text"),
    ("model_preset", "text"),
    ("model_layers", "integer"),
    ("model_width", "integer"),
    ("model_heads", "integer"),
    ("model_kv_heads", "integer"),
    ("model_head_dim", "integer"),
    ("model_ffn_ratio", "double precision"),
    ("model_context", "integer"),
    ("model_feed_forward", "text"),
    ("model_norm", "text"),
    ("model_positions", "text"),
    ("model_qk_norm", "boolean"),
    ("model_value_residual", "boolean"),
    ("model_attn_gate", "text"),
    ("model_doc_mask", "boolean"),
    ("model_mtp", "integer"),
    ("model_layout", "jsonb"),
)

_ASSIGN = """
    model_family = model->>'family',
    model_backend = model->>'backend',
    model_preset = model->>'preset',
    model_layers = (model->>'layers')::integer,
    model_width = (model->>'width')::integer,
    model_heads = (model->>'heads')::integer,
    model_kv_heads = (model->>'kv_heads')::integer,
    model_head_dim = (model->>'head_dim')::integer,
    model_ffn_ratio = (model->>'ffn_ratio')::double precision,
    model_context = (model->>'context')::integer,
    model_feed_forward = model->>'feed_forward',
    model_norm = model->>'norm',
    model_positions = model->>'positions',
    model_qk_norm = (model->>'qk_norm')::boolean,
    model_value_residual = (model->>'value_residual')::boolean,
    model_attn_gate = model->>'attn_gate',
    model_doc_mask = (model->>'doc_mask')::boolean,
    model_mtp = (model->>'mtp')::integer,
    model_layout = model->'layout'
"""

_REBUILT = """jsonb_strip_nulls(jsonb_build_object(
    'family', model_family, 'backend', model_backend, 'preset', model_preset,
    'layers', model_layers, 'width', model_width, 'heads', model_heads,
    'kv_heads', model_kv_heads, 'head_dim', model_head_dim, 'ffn_ratio', model_ffn_ratio,
    'context', model_context, 'feed_forward', model_feed_forward, 'norm', model_norm,
    'positions', model_positions, 'qk_norm', model_qk_norm,
    'value_residual', model_value_residual, 'attn_gate', model_attn_gate,
    'doc_mask', model_doc_mask, 'mtp', model_mtp, 'layout', model_layout
))"""


def _swap(conn, old: str, new: str) -> None:
    src = conn.execute(
        text(
            "select pg_get_functiondef('fleet.create_launch_row(text,integer,integer,text,integer)'::regprocedure)"
        )
    ).scalar_one()
    if old not in src:
        raise RuntimeError("create_launch_row is not the function this migration expects")
    conn.exec_driver_sql(src.replace(old, new, 1).replace("%", "%%"))


def upgrade() -> None:
    op.execute(
        "ALTER TABLE fleet.charter_stages " +
        ", ".join(f"ADD COLUMN {name} {typ}" for name, typ in _MODEL_COLUMNS)
    )
    op.execute("ALTER TABLE fleet.charter_stages DISABLE TRIGGER USER")
    op.execute("UPDATE fleet.charter_stages SET " + _ASSIGN)
    op.execute("ALTER TABLE fleet.charter_stages ENABLE TRIGGER USER")
    op.execute(
        "DO $$ DECLARE bad int; BEGIN "
        "SELECT count(*) INTO bad FROM fleet.charter_stages "
        "WHERE model IS DISTINCT FROM " + _REBUILT + "; "
        "IF bad > 0 THEN RAISE EXCEPTION 'model flattening changed % rows', bad; END IF; "
        "END $$;"
    )
    _swap(op.get_bind(), _OLD_MODEL, _NEW_MODEL)
    op.execute("ALTER TABLE fleet.charter_stages DROP COLUMN model")


def downgrade() -> None:
    op.execute("ALTER TABLE fleet.charter_stages ADD COLUMN model jsonb")
    op.execute("ALTER TABLE fleet.charter_stages DISABLE TRIGGER USER")
    op.execute("UPDATE fleet.charter_stages SET model = " + _REBUILT)
    op.execute("ALTER TABLE fleet.charter_stages ENABLE TRIGGER USER")
    op.execute("ALTER TABLE fleet.charter_stages ALTER COLUMN model SET NOT NULL")
    op.execute("ALTER TABLE fleet.charter_stages ALTER COLUMN model SET DEFAULT '{}'::jsonb")
    op.execute(
        "ALTER TABLE fleet.charter_stages ADD CONSTRAINT charter_stages_model_check "
        "CHECK (jsonb_typeof(model) = 'object')"
    )
    _swap(op.get_bind(), _NEW_MODEL, _OLD_MODEL)
    op.execute(
        "ALTER TABLE fleet.charter_stages " +
        ", ".join(f"DROP COLUMN {name}" for name, _ in reversed(_MODEL_COLUMNS))
    )
