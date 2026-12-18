"""Replace chat_threads' derived identities with foreign keys and add MCP servers.

* ``chat_threads.key`` / ``model`` / ``ship_key`` were derived strings.  The exact
  model is a ``fleet.model_variants`` row; a Thorp thread's run is a
  ``fleet.runs`` row.  They become ``model_variant_key`` and ``run_id`` FKs.
  The seven browser/Ollama threads have no run, so their provider and endpoint
  stay on the thread as ``connection_provider`` / ``connection_url``.
* MCP server configuration was browser-only (localStorage).  Give it a real,
  user-owned table in ``public`` and let each tool call point at the server it
  called (NULL for built-in tools).

Revision ID: e8f9a0b1c2d3
Revises: d7e8f9a0b1c2
"""

from alembic import op

revision = "e8f9a0b1c2d3"
down_revision = "d7e8f9a0b1c2"
branch_labels = None
depends_on = None


_FOREIGN_MODEL_TO_VARIANT = """
        VALUES
            ('qwen3:0.6b', 'outside:Qwen/Qwen3-0.6B@instruct'),
            ('smollm2:360m-instruct', 'outside:HuggingFaceTB/SmolLM2-360M@instruct'),
            ('falcon-h1-tiny:r-90m', 'outside:tiiuae/Falcon-H1-Tiny-90M@reasoning'),
            ('olmo-3:7b-think', 'outside:allenai/Olmo-3-7B@reasoning')
"""


def upgrade() -> None:
    # 1. MCP servers belong to the user, not to the console: public.
    op.execute(
        """
        CREATE TABLE public.mcp_servers (
            id bigserial PRIMARY KEY,
            member text NOT NULL REFERENCES public.dash_logins(username) ON DELETE CASCADE,
            name text NOT NULL CHECK (length(btrim(name)) > 0),
            url text NOT NULL CHECK (length(btrim(url)) > 0),
            enabled boolean NOT NULL DEFAULT true,
            policy text NOT NULL DEFAULT 'reads' CHECK (policy IN ('reads', 'ask', 'off')),
            perms jsonb NOT NULL DEFAULT '{}'::jsonb,
            added_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_mcp_servers_member_name UNIQUE (member, name),
            CONSTRAINT uq_mcp_servers_member_url UNIQUE (member, url)
        )
        """
    )
    op.execute("CREATE INDEX ix_mcp_servers_member ON public.mcp_servers (member)")
    op.execute(
        """
        ALTER TABLE console.chat_message_tool_calls
            ADD COLUMN mcp_server_id bigint REFERENCES public.mcp_servers(id) ON DELETE SET NULL
        """
    )
    op.execute(
        """
        CREATE INDEX ix_chat_message_tool_calls_mcp_server_id
            ON console.chat_message_tool_calls (mcp_server_id)
        """
    )

    # 2. Thread identity -> FKs.
    op.execute(
        """
        ALTER TABLE console.chat_threads
            ADD COLUMN model_variant_key text,
            ADD COLUMN run_id text,
            ADD COLUMN connection_provider text,
            ADD COLUMN connection_url text
        """
    )
    # Foreign threads: the Ollama tags map to the exact fleet model variant.
    op.execute(
        f"""
        UPDATE console.chat_threads t
        SET model_variant_key = m.variant_key
        FROM ({_FOREIGN_MODEL_TO_VARIANT}) AS m(model_name, variant_key)
        WHERE t.kind = 'foreign' AND t.model = m.model_name
        """
    )
    # Thorp threads: ship_key is `run:<fleet.runs.name>`; the variant follows the run.
    op.execute(
        """
        UPDATE console.chat_threads t
        SET run_id = r.run_id,
            model_variant_key = mv.variant_key
        FROM fleet.runs r
        JOIN LATERAL (
            SELECT v.variant_key
            FROM fleet.model_variants v
            WHERE v.run_id = r.run_id
            ORDER BY v.variant_key
            LIMIT 1
        ) mv ON true
        WHERE t.kind = 'thorp'
          AND r.name = regexp_replace(t.ship_key, '^run:', '')
        """
    )
    op.execute(
        """
        UPDATE console.chat_threads
        SET connection_provider = split_part(ship_key, ':', 2),
            connection_url = regexp_replace(ship_key, '^conn:[^:]+:', '')
        WHERE kind = 'foreign' AND ship_key LIKE 'conn:%'
        """
    )
    op.execute(
        """
        DO $$
        DECLARE
            missing_model bigint;
            missing_run bigint;
        BEGIN
            SELECT count(*) INTO missing_model
            FROM console.chat_threads
            WHERE model_variant_key IS NULL;

            SELECT count(*) INTO missing_run
            FROM console.chat_threads
            WHERE kind = 'thorp' AND run_id IS NULL;

            IF missing_model > 0 OR missing_run > 0 THEN
                RAISE EXCEPTION
                    'chat thread backfill left % threads without a model variant and % thorp threads without a run',
                    missing_model, missing_run;
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        ALTER TABLE console.chat_threads
            ALTER COLUMN model_variant_key SET NOT NULL,
            ADD CONSTRAINT chat_threads_model_variant_key_fkey
                FOREIGN KEY (model_variant_key) REFERENCES fleet.model_variants(variant_key),
            ADD CONSTRAINT chat_threads_run_id_fkey
                FOREIGN KEY (run_id) REFERENCES fleet.runs(run_id),
            ADD CONSTRAINT ck_chat_threads_kind_run CHECK (
                (kind = 'thorp' AND run_id IS NOT NULL)
                OR (kind = 'foreign' AND run_id IS NULL)
            )
        """
    )
    op.execute("CREATE INDEX ix_chat_threads_model_variant_key ON console.chat_threads (model_variant_key)")
    op.execute("CREATE INDEX ix_chat_threads_run_id ON console.chat_threads (run_id)")
    op.execute(
        """
        ALTER TABLE console.chat_threads
            DROP COLUMN key,
            DROP COLUMN model,
            DROP COLUMN ship_key
        """
    )


def downgrade() -> None:
    """Best-effort inverse of the relational cleanup.

    Rebuilds the old key/model/ship_key strings from the variants, runs and
    connection columns.  Drops the MCP server link/table; those rows have no
    server-side source to preserve on a downgrade.
    """

    op.execute(
        """
        ALTER TABLE console.chat_threads
            ADD COLUMN key text,
            ADD COLUMN model text,
            ADD COLUMN ship_key text
        """
    )
    op.execute(
        """
        UPDATE console.chat_threads t
        SET ship_key = 'run:' || r.name,
            model = NULL,
            key = 'ship:' || 'run:' || r.name
        FROM fleet.runs r
        WHERE t.run_id = r.run_id
        """
    )
    op.execute(
        f"""
        UPDATE console.chat_threads t
        SET model = m.model_name,
            ship_key = CASE
                WHEN t.connection_url IS NOT NULL THEN
                    'conn:' || t.connection_provider || ':' || t.connection_url
                ELSE ''
            END,
            key = CASE
                WHEN t.connection_url IS NOT NULL THEN
                    'conn:' || t.connection_provider || ':' || m.model_name
                ELSE 'foreign:' || m.model_name
            END
        FROM ({_FOREIGN_MODEL_TO_VARIANT}) AS m(model_name, variant_key)
        WHERE t.model_variant_key = m.variant_key
        """
    )
    op.execute(
        """
        ALTER TABLE console.chat_threads
            ALTER COLUMN ship_key SET DEFAULT '',
            ALTER COLUMN ship_key SET NOT NULL,
            ALTER COLUMN key SET NOT NULL
        """
    )
    op.execute(
        """
        ALTER TABLE console.chat_threads
            DROP CONSTRAINT ck_chat_threads_kind_run,
            DROP CONSTRAINT chat_threads_model_variant_key_fkey,
            DROP CONSTRAINT chat_threads_run_id_fkey,
            DROP COLUMN model_variant_key,
            DROP COLUMN run_id,
            DROP COLUMN connection_provider,
            DROP COLUMN connection_url
        """
    )
    op.execute(
        """
        ALTER TABLE console.chat_message_tool_calls
            DROP COLUMN mcp_server_id
        """
    )
    op.execute("DROP TABLE public.mcp_servers")
