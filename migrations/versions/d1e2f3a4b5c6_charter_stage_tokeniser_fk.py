"""Link charter_stages.tokeniser to library.tokenisers instead of copying its JSON.

Revision ID: d1e2f3a4b5c6
Revises: c1d2e3f4a5b6
"""

from alembic import op
from sqlalchemy import text

revision = "d1e2f3a4b5c6"
down_revision = "c1d2e3f4a5b6"
branch_labels = None
depends_on = None

_OLD = "'tokeniser', st.tokeniser,"
_NEW = (
    "'tokeniser', (select jsonb_build_object('id', t.id, 'kind', t.kind, 'vocab', t.vocab_size, "
    "'symbols', t.symbols, 'byte_fallback', t.byte_fallback) from library.tokenisers t "
    "where t.id = st.tokeniser_id),"
)


def _swap(conn, old: str, new: str) -> None:
    src = conn.execute(
        text(
            "select pg_get_functiondef('fleet.create_launch_row(text,integer,integer,text,integer)'::regprocedure)"
        )
    ).scalar_one()
    if old not in src:
        raise RuntimeError("create_launch_row is not the function this migration expects")
    conn.exec_driver_sql(src.replace(old, new).replace("%", "%%"))


def upgrade() -> None:
    op.execute("ALTER TABLE fleet.charter_stages ADD COLUMN tokeniser_id text")
    op.execute("ALTER TABLE fleet.charter_stages DISABLE TRIGGER USER")
    op.execute("UPDATE fleet.charter_stages SET tokeniser_id = tokeniser->>'id'")
    op.execute("ALTER TABLE fleet.charter_stages ENABLE TRIGGER USER")
    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (
                SELECT 1 FROM fleet.charter_stages s
                LEFT JOIN library.tokenisers t ON t.id = s.tokeniser_id
                WHERE s.tokeniser_id IS NULL OR t.id IS NULL
            ) THEN
                RAISE EXCEPTION 'a charter stage names a tokeniser that is not in library.tokenisers';
            END IF;
        END $$;
        """
    )
    op.execute("ALTER TABLE fleet.charter_stages ALTER COLUMN tokeniser_id SET NOT NULL")
    op.execute(
        "ALTER TABLE fleet.charter_stages ADD CONSTRAINT charter_stages_tokeniser_id_fkey "
        "FOREIGN KEY (tokeniser_id) REFERENCES library.tokenisers(id) ON DELETE RESTRICT"
    )
    op.execute("CREATE INDEX charter_stages_tokeniser_idx ON fleet.charter_stages (tokeniser_id)")
    _swap(op.get_bind(), _OLD, _NEW)
    op.execute("ALTER TABLE fleet.charter_stages DROP COLUMN tokeniser")


def downgrade() -> None:
    op.execute("ALTER TABLE fleet.charter_stages ADD COLUMN tokeniser jsonb")
    op.execute("ALTER TABLE fleet.charter_stages DISABLE TRIGGER USER")
    op.execute(
        """
        UPDATE fleet.charter_stages s
        SET tokeniser = jsonb_build_object(
            'id', t.id, 'kind', t.kind, 'vocab', t.vocab_size,
            'symbols', t.symbols, 'byte_fallback', t.byte_fallback
        )
        FROM library.tokenisers t
        WHERE t.id = s.tokeniser_id
        """
    )
    op.execute("ALTER TABLE fleet.charter_stages ENABLE TRIGGER USER")
    op.execute("ALTER TABLE fleet.charter_stages ALTER COLUMN tokeniser SET NOT NULL")
    op.execute("ALTER TABLE fleet.charter_stages ALTER COLUMN tokeniser SET DEFAULT '{}'::jsonb")
    op.execute(
        "ALTER TABLE fleet.charter_stages ADD CONSTRAINT charter_stages_tokeniser_check "
        "CHECK (jsonb_typeof(tokeniser) = 'object')"
    )
    _swap(op.get_bind(), _NEW, _OLD)
    op.execute("DROP INDEX fleet.charter_stages_tokeniser_idx")
    op.execute("ALTER TABLE fleet.charter_stages DROP CONSTRAINT charter_stages_tokeniser_id_fkey")
    op.execute("ALTER TABLE fleet.charter_stages DROP COLUMN tokeniser_id")
