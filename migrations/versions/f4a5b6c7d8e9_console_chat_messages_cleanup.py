"""Tidy console.chat_messages: speaker roles, tool calls, and plain telemetry columns.

The console chat schema was normalised from ``console.chat_threads.messages`` into
``console.chat_messages``, but carried the legacy message shape with it:

* ``role`` held the product names ``you`` / ``thorp`` beside the generic ones;
* ``model`` duplicated the thread's model, and ``step`` was a leftover;
* ``meta`` was a growing jsonb bag of response telemetry;
* ``search_tsv`` and its GIN index were there for server-side full-text search that
  the console does not use;
* tool calls lived inside ``meta.tool_calls`` rather than as their own relation.

This migration replaces the role text/check with the ``console.chat_speaker_role``
enum, moves tool calls into ``console.chat_message_tool_calls``, promotes the few
telemetry fields the console reads into columns, and drops the rest.  ``audit`` is
deliberately left alone for a later pass.

``reasoning`` is left as text: the writer/backfill fix lives with the message
write path (and the original backfill now falls back to the console's ``thinking``
field).

Revision ID: f4a5b6c7d8e9
Revises: e3b4c5d6e7f8
"""

from alembic import op

revision = "f4a5b6c7d8e9"
down_revision = "e3b4c5d6e7f8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. role: text + check -> console.chat_speaker_role enum.
    # Fail loudly rather than silently relabel an unknown speaker.
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM console.chat_messages
                WHERE role NOT IN ('you', 'thorp', 'user', 'assistant')
            ) THEN
                RAISE EXCEPTION
                    'console.chat_messages.role has a value outside you/thorp/user/assistant';
            END IF;
        END $$;
        """
    )
    op.execute("ALTER TABLE console.chat_messages DROP CONSTRAINT IF EXISTS chat_messages_role_check")
    op.execute(
        """
        UPDATE console.chat_messages
        SET role = CASE role WHEN 'you' THEN 'user' WHEN 'thorp' THEN 'assistant' ELSE role END
        WHERE role IN ('you', 'thorp')
        """
    )
    op.execute("CREATE TYPE console.chat_speaker_role AS ENUM ('user', 'assistant')")
    op.execute(
        """
        ALTER TABLE console.chat_messages
            ALTER COLUMN role TYPE console.chat_speaker_role
            USING role::console.chat_speaker_role
        """
    )

    # 2. Tool calls: meta.tool_calls jsonb array -> console.chat_message_tool_calls.
    op.execute(
        """
        CREATE TABLE console.chat_message_tool_calls (
            id bigserial PRIMARY KEY,
            message_id bigint NOT NULL REFERENCES console.chat_messages(id) ON DELETE CASCADE,
            ordinal integer NOT NULL CHECK (ordinal >= 0),
            round integer NOT NULL CHECK (round >= 0),
            name text NOT NULL CHECK (length(btrim(name)) > 0),
            arguments jsonb NOT NULL DEFAULT '{}'::jsonb,
            result jsonb NOT NULL DEFAULT '{}'::jsonb,
            receipt jsonb,
            tier text,
            CONSTRAINT uq_chat_message_tool_calls_message_ordinal UNIQUE (message_id, ordinal)
        )
        """
    )
    op.execute(
        """
        INSERT INTO console.chat_message_tool_calls (
            message_id, ordinal, round, name, arguments, result, receipt, tier
        )
        SELECT
            m.id,
            t.ord - 1,
            (t.elem->>'round')::integer,
            t.elem->>'name',
            COALESCE(t.elem->'arguments', '{}'::jsonb),
            COALESCE(t.elem->'result', '{}'::jsonb),
            NULLIF(t.elem->'receipt', 'null'::jsonb),
            NULLIF(t.elem->>'tier', '')
        FROM console.chat_messages m
        CROSS JOIN LATERAL jsonb_array_elements(
            CASE
                WHEN jsonb_typeof(m.meta->'tool_calls') = 'array' THEN m.meta->'tool_calls'
                ELSE '[]'::jsonb
            END
        ) WITH ORDINALITY AS t(elem, ord)
        WHERE jsonb_typeof(t.elem) = 'object'
        """
    )
    op.execute(
        """
        DO $$
        DECLARE
            declared bigint;
            inserted bigint;
        BEGIN
            SELECT COALESCE(sum(
                CASE
                    WHEN jsonb_typeof(meta->'tool_calls') = 'array'
                    THEN jsonb_array_length(meta->'tool_calls')
                    ELSE 0
                END
            ), 0)
            INTO declared
            FROM console.chat_messages;

            SELECT count(*) INTO inserted FROM console.chat_message_tool_calls;

            IF declared <> inserted THEN
                RAISE EXCEPTION
                    'tool call backfill: % declared in meta, % inserted',
                    declared, inserted;
            END IF;
        END $$;
        """
    )

    # 3. Promote the telemetry the console actually reads from meta into columns.
    op.execute(
        """
        ALTER TABLE console.chat_messages
            ADD COLUMN prompt_tokens integer,
            ADD COLUMN answer_tokens integer,
            ADD COLUMN reasoning_tokens integer,
            ADD COLUMN finish text,
            ADD COLUMN seconds double precision,
            ADD COLUMN tok_s double precision,
            ADD COLUMN max_tokens integer,
            ADD COLUMN provider text,
            ADD COLUMN rendered text
        """
    )
    op.execute(
        """
        UPDATE console.chat_messages
        SET
            prompt_tokens = NULLIF(meta->>'prompt_tokens', '')::integer,
            answer_tokens = NULLIF(meta->>'answer_tokens', '')::integer,
            reasoning_tokens = NULLIF(meta->>'reasoning_tokens', '')::integer,
            finish = NULLIF(meta->>'finish', ''),
            seconds = NULLIF(meta->>'seconds', '')::double precision,
            tok_s = NULLIF(meta->>'tok_s', '')::double precision,
            max_tokens = NULLIF(meta->'settings'->>'max_tokens', '')::integer,
            provider = NULLIF(meta->'settings'->>'provider', ''),
            rendered = NULLIF(meta->>'rendered', '')
        WHERE meta IS NOT NULL
        """
    )
    op.execute(
        """
        ALTER TABLE console.chat_messages
            ADD CONSTRAINT ck_chat_messages_nonnegative_tokens CHECK (
                prompt_tokens >= 0
                AND answer_tokens >= 0
                AND reasoning_tokens >= 0
                AND max_tokens >= 0
            ),
            ADD CONSTRAINT ck_chat_messages_nonnegative_timing CHECK (
                seconds >= 0
                AND tok_s >= 0
            )
        """
    )
    op.execute("ALTER TABLE console.chat_messages DROP COLUMN meta")

    # 4. Columns the console no longer reads.  audit stays for a later pass.
    op.execute("DROP INDEX IF EXISTS console.ix_chat_messages_search_tsv")
    op.execute(
        """
        ALTER TABLE console.chat_messages
            DROP COLUMN search_tsv,
            DROP COLUMN model,
            DROP COLUMN step
        """
    )


def downgrade() -> None:
    """Best-effort inverse.

    Tool calls go back into meta.tool_calls and the promoted telemetry goes back
    into meta.  The other meta members dropped by upgrade (kept, page, steer,
    arranged, exchanges, cached_tokens, ...) cannot be restored.
    """

    # 1. Put back model / step / meta and the search column.
    op.execute(
        """
        ALTER TABLE console.chat_messages
            ADD COLUMN model text,
            ADD COLUMN step text,
            ADD COLUMN meta jsonb,
            ADD COLUMN search_tsv tsvector GENERATED ALWAYS AS (
                to_tsvector('english'::regconfig, COALESCE(content, ''::text))
            ) STORED
        """
    )
    op.execute(
        """
        UPDATE console.chat_messages m
        SET model = t.name
        FROM console.chat_threads t
        WHERE t.id = m.thread_id
          AND m.role::text = 'assistant'
        """
    )
    op.execute(
        """
        UPDATE console.chat_messages m
        SET meta = jsonb_strip_nulls(
            jsonb_build_object(
                'prompt_tokens', m.prompt_tokens,
                'answer_tokens', m.answer_tokens,
                'reasoning_tokens', m.reasoning_tokens,
                'finish', m.finish,
                'seconds', m.seconds,
                'tok_s', m.tok_s,
                'rendered', m.rendered,
                'settings', NULLIF(
                    jsonb_strip_nulls(
                        jsonb_build_object(
                            'max_tokens', m.max_tokens,
                            'provider', m.provider
                        )
                    ),
                    '{}'::jsonb
                )
            )
        ) || jsonb_build_object(
            'tool_calls', COALESCE((
                SELECT jsonb_agg(
                    jsonb_build_object(
                        'round', tc.round,
                        'name', tc.name,
                        'arguments', tc.arguments,
                        'result', tc.result
                    )
                    || CASE WHEN tc.receipt IS NOT NULL
                        THEN jsonb_build_object('receipt', tc.receipt)
                        ELSE '{}'::jsonb END
                    || CASE WHEN tc.tier IS NOT NULL
                        THEN jsonb_build_object('tier', tc.tier)
                        ELSE '{}'::jsonb END
                    ORDER BY tc.ordinal
                )
                FROM console.chat_message_tool_calls tc
                WHERE tc.message_id = m.id
            ), '[]'::jsonb)
        )
        WHERE m.role::text = 'assistant'
        """
    )

    # 2. Drop the tool-call table and the promoted columns.
    op.execute("DROP TABLE console.chat_message_tool_calls")
    op.execute(
        """
        ALTER TABLE console.chat_messages
            DROP CONSTRAINT ck_chat_messages_nonnegative_tokens,
            DROP CONSTRAINT ck_chat_messages_nonnegative_timing
        """
    )
    op.execute(
        """
        ALTER TABLE console.chat_messages
            DROP COLUMN prompt_tokens,
            DROP COLUMN answer_tokens,
            DROP COLUMN reasoning_tokens,
            DROP COLUMN finish,
            DROP COLUMN seconds,
            DROP COLUMN tok_s,
            DROP COLUMN max_tokens,
            DROP COLUMN provider,
            DROP COLUMN rendered
        """
    )

    # 3. Enum role -> the old text role with the old speaker names.
    op.execute(
        """
        ALTER TABLE console.chat_messages
            ALTER COLUMN role TYPE text
            USING role::text
        """
    )
    op.execute(
        """
        UPDATE console.chat_messages
        SET role = CASE role WHEN 'user' THEN 'you' WHEN 'assistant' THEN 'thorp' ELSE role END
        """
    )
    op.execute("DROP TYPE console.chat_speaker_role")
    op.execute(
        """
        ALTER TABLE console.chat_messages
            ADD CONSTRAINT chat_messages_role_check CHECK (
                role = ANY (ARRAY['you', 'thorp', 'user', 'assistant', 'system']::text[])
            )
        """
    )

    # 4. Recreate the full-text index the upgrade removed.
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_chat_messages_search_tsv
            ON console.chat_messages
            USING gin (search_tsv)
        """
    )
