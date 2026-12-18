"""Clean up console indexes.

Drop indexes that no query uses (title full-text search, the unused about and
active-only memory indexes, and two single-column FK helper indexes), replace
the model-variant lookup with the composite the list query needs, and drop the
redundant mcp_servers.member index already covered by its unique key.

Revision ID: a0b1c2d3e4f5
Revises: f9a0b1c2d3e4
"""

from alembic import op

revision = "a0b1c2d3e4f5"
down_revision = "f9a0b1c2d3e4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS console.ix_chat_threads_title_tsv")
    op.execute("DROP INDEX IF EXISTS console.user_memory_about")
    op.execute("DROP INDEX IF EXISTS console.user_memory_active")
    op.execute("DROP INDEX IF EXISTS console.ix_chat_message_tool_calls_mcp_server_id")
    op.execute("DROP INDEX IF EXISTS console.ix_chat_threads_run_id")
    op.execute("DROP INDEX IF EXISTS console.ix_chat_threads_model_variant_key")
    op.execute("DROP INDEX IF EXISTS public.ix_mcp_servers_member")
    op.execute(
        """
        CREATE INDEX ix_chat_threads_model_variant_updated
            ON console.chat_threads (model_variant_key, updated_at DESC)
            WHERE deleted_at IS NULL
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS console.ix_chat_threads_model_variant_updated")
    op.execute(
        """
        CREATE INDEX ix_chat_threads_model_variant_key
            ON console.chat_threads USING btree (model_variant_key)
        """
    )
    op.execute(
        """
        CREATE INDEX ix_chat_threads_run_id
            ON console.chat_threads USING btree (run_id)
        """
    )
    op.execute(
        """
        CREATE INDEX ix_chat_message_tool_calls_mcp_server_id
            ON console.chat_message_tool_calls USING btree (mcp_server_id)
        """
    )
    op.execute(
        """
        CREATE INDEX user_memory_about
            ON console.user_memory USING btree (about)
        """
    )
    op.execute(
        """
        CREATE INDEX user_memory_active
            ON console.user_memory USING btree (active, created_at DESC)
        """
    )
    op.execute(
        """
        CREATE INDEX ix_chat_threads_title_tsv
            ON console.chat_threads USING gin (
                to_tsvector(
                    'english'::regconfig,
                    ((((COALESCE(title, ''::text) || ' '::text) || COALESCE(name, ''::text))
                    || ' '::text) || COALESCE(folder, ''::text))
                )
            )
        """
    )
    op.execute(
        """
        CREATE INDEX ix_mcp_servers_member
            ON public.mcp_servers USING btree (member)
        """
    )
