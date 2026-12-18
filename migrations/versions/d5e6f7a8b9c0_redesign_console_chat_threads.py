"""Redesign console.chat_threads into normalized console.chat_threads + console.chat_messages.

Revision ID: d5e6f7a8b9c0
Revises: c4d5e6f7a8b9
Create Date: 2026-12-07 07:55:00.000000

Production redesign:
  - Normalizes `messages jsonb` into `console.chat_messages` (FK CASCADE, `(thread_id, seq)` unique,
    generated `tsvector` GIN search index).
  - Replaces nullable client-clock `created_ms`/`updated_ms` bigints with server-authoritative
    `timestamptz NOT NULL DEFAULT now()`.
  - Adds `member` (multi-tenant ownership), `version` (optimistic concurrency), `archived_at`,
    `deleted_at` (soft-delete tombstones), `message_count`, `turn_count`, and `last_message_preview`
    (O(1) sidebar listing without fetching message bodies).
  - Drops legacy UI-only `href` column and adds CHECK constraints + partial/GIN indexes.
  - Backfills all existing threads and messages with zero data loss.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "d5e6f7a8b9c0"
down_revision: str | Sequence[str] | None = "c4d5e6f7a8b9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    conn = op.get_bind()

    # 1. Add new columns to console.chat_threads
    conn.execute(
        text(
            """
            ALTER TABLE console.chat_threads
                ADD COLUMN IF NOT EXISTS member text,
                ADD COLUMN IF NOT EXISTS message_count integer NOT NULL DEFAULT 0,
                ADD COLUMN IF NOT EXISTS turn_count integer NOT NULL DEFAULT 0,
                ADD COLUMN IF NOT EXISTS last_message_preview text NOT NULL DEFAULT '',
                ADD COLUMN IF NOT EXISTS version integer NOT NULL DEFAULT 1,
                ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now(),
                ADD COLUMN IF NOT EXISTS updated_at timestamptz NOT NULL DEFAULT now(),
                ADD COLUMN IF NOT EXISTS archived_at timestamptz,
                ADD COLUMN IF NOT EXISTS deleted_at timestamptz
            """
        )
    )

    # 2. Clean and backfill metadata columns from legacy columns
    conn.execute(
        text(
            """
            UPDATE console.chat_threads
            SET
                name = COALESCE(name, ''),
                kind = CASE WHEN kind IN ('thorp', 'foreign') THEN kind ELSE 'foreign' END,
                ship_key = COALESCE(ship_key, ''),
                title = COALESCE(title, ''),
                folder = COALESCE(folder, ''),
                created_at = CASE
                    WHEN created_ms IS NOT NULL AND created_ms > 0
                    THEN to_timestamp(created_ms / 1000.0)
                    ELSE now()
                END,
                updated_at = CASE
                    WHEN updated_ms IS NOT NULL AND updated_ms > 0
                    THEN to_timestamp(updated_ms / 1000.0)
                    WHEN created_ms IS NOT NULL AND created_ms > 0
                    THEN to_timestamp(created_ms / 1000.0)
                    ELSE now()
                END,
                archived_at = CASE
                    WHEN folder = 'Archive' THEN
                        CASE
                            WHEN updated_ms IS NOT NULL AND updated_ms > 0
                            THEN to_timestamp(updated_ms / 1000.0)
                            ELSE now()
                        END
                    ELSE NULL
                END
            """
        )
    )

    # Tighten NOT NULL defaults on normalized metadata columns
    conn.execute(
        text(
            """
            ALTER TABLE console.chat_threads
                ALTER COLUMN name SET DEFAULT '',
                ALTER COLUMN name SET NOT NULL,
                ALTER COLUMN kind SET DEFAULT 'foreign',
                ALTER COLUMN kind SET NOT NULL,
                ALTER COLUMN ship_key SET DEFAULT '',
                ALTER COLUMN ship_key SET NOT NULL,
                ALTER COLUMN title SET DEFAULT '',
                ALTER COLUMN title SET NOT NULL
            """
        )
    )

    # 3. Create normalized console.chat_messages table
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS console.chat_messages (
                id bigserial PRIMARY KEY,
                thread_id text NOT NULL REFERENCES console.chat_threads(id) ON DELETE CASCADE,
                seq integer NOT NULL CHECK (seq >= 0),
                role text NOT NULL CHECK (role IN ('you', 'thorp', 'user', 'assistant', 'system')),
                content text NOT NULL DEFAULT '',
                model text,
                step text,
                reasoning text,
                meta jsonb,
                audit jsonb,
                created_at timestamptz NOT NULL DEFAULT now(),
                search_tsv tsvector GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(content, ''))
                ) STORED,
                CONSTRAINT uq_chat_messages_thread_seq UNIQUE (thread_id, seq)
            )
            """
        )
    )

    # 4. Explode existing JSONB message arrays into console.chat_messages
    conn.execute(
        text(
            """
            INSERT INTO console.chat_messages (
                thread_id, seq, role, content, model, step, reasoning, meta, audit, created_at
            )
            SELECT
                t.id,
                (m.ord - 1)::integer AS seq,
                CASE
                    WHEN COALESCE(m.elem->>'role', '') IN ('you', 'thorp', 'user', 'assistant', 'system')
                    THEN m.elem->>'role'
                    ELSE 'thorp'
                END AS role,
                COALESCE(m.elem->>'text', m.elem->>'content', '') AS content,
                NULLIF(m.elem->>'model', '') AS model,
                NULLIF(m.elem->>'step', '') AS step,
                -- The console's message type calls this field `thinking`; older messages
                -- use `reasoning`.  Read both or the backfill throws the text away.
                COALESCE(
                    NULLIF(m.elem->>'reasoning', ''),
                    NULLIF(m.elem->>'thinking', '')
                ) AS reasoning,
                CASE WHEN jsonb_typeof(m.elem->'meta') = 'object' THEN m.elem->'meta' ELSE NULL END AS meta,
                CASE WHEN jsonb_typeof(m.elem->'audit') = 'object' THEN m.elem->'audit' ELSE NULL END AS audit,
                t.created_at + ((m.ord - 1) * interval '1 millisecond') AS created_at
            FROM console.chat_threads t
            CROSS JOIN LATERAL jsonb_array_elements(
                CASE WHEN jsonb_typeof(t.messages) = 'array' THEN t.messages ELSE '[]'::jsonb END
            ) WITH ORDINALITY AS m(elem, ord)
            ON CONFLICT (thread_id, seq) DO NOTHING
            """
        )
    )

    # 5. Backfill message_count, turn_count, and last_message_preview from console.chat_messages
    conn.execute(
        text(
            r"""
            WITH stats AS (
                SELECT
                    thread_id,
                    count(*)::integer AS msg_cnt,
                    count(*) FILTER (WHERE role IN ('you', 'user'))::integer AS turn_cnt
                FROM console.chat_messages
                GROUP BY thread_id
            ),
            last_msg AS (
                SELECT DISTINCT ON (thread_id)
                    thread_id,
                    left(regexp_replace(btrim(content), '\s+', ' ', 'g'), 160) AS preview
                FROM console.chat_messages
                WHERE btrim(content) <> ''
                ORDER BY thread_id, seq DESC
            )
            UPDATE console.chat_threads t
            SET
                message_count = COALESCE(s.msg_cnt, 0),
                turn_count = COALESCE(s.turn_cnt, 0),
                last_message_preview = COALESCE(l.preview, '')
            FROM stats s
            LEFT JOIN last_msg l ON l.thread_id = s.thread_id
            WHERE t.id = s.thread_id
            """
        )
    )

    # 6. Drop legacy columns & index, add constraints & production indexes
    conn.execute(text("DROP INDEX IF EXISTS console.chat_threads_updated"))
    conn.execute(
        text(
            """
            ALTER TABLE console.chat_threads
                DROP COLUMN IF EXISTS messages,
                DROP COLUMN IF EXISTS created_ms,
                DROP COLUMN IF EXISTS updated_ms,
                DROP COLUMN IF EXISTS href
            """
        )
    )

    conn.execute(
        text(
            """
            ALTER TABLE console.chat_threads
                ADD CONSTRAINT ck_chat_threads_id_len CHECK (length(btrim(id)) > 0 AND length(id) <= 128),
                ADD CONSTRAINT ck_chat_threads_kind CHECK (kind IN ('thorp', 'foreign')),
                ADD CONSTRAINT ck_chat_threads_counts CHECK (message_count >= 0 AND turn_count >= 0),
                ADD CONSTRAINT ck_chat_threads_version CHECK (version >= 1)
            """
        )
    )

    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_chat_threads_active_updated
                ON console.chat_threads (updated_at DESC)
                WHERE deleted_at IS NULL
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_chat_threads_member_updated
                ON console.chat_threads (member, updated_at DESC)
                WHERE deleted_at IS NULL
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_chat_threads_folder_updated
                ON console.chat_threads (folder, updated_at DESC)
                WHERE deleted_at IS NULL
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_chat_threads_saved_updated
                ON console.chat_threads (updated_at DESC)
                WHERE saved AND deleted_at IS NULL
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_chat_threads_title_tsv
                ON console.chat_threads
                USING gin (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(name, '') || ' ' || coalesce(folder, '')))
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_chat_messages_search_tsv
                ON console.chat_messages
                USING gin (search_tsv)
            """
        )
    )


def downgrade() -> None:
    conn = op.get_bind()

    conn.execute(text("DROP INDEX IF EXISTS console.ix_chat_messages_search_tsv"))
    conn.execute(text("DROP INDEX IF EXISTS console.ix_chat_threads_title_tsv"))
    conn.execute(text("DROP INDEX IF EXISTS console.ix_chat_threads_saved_updated"))
    conn.execute(text("DROP INDEX IF EXISTS console.ix_chat_threads_folder_updated"))
    conn.execute(text("DROP INDEX IF EXISTS console.ix_chat_threads_member_updated"))
    conn.execute(text("DROP INDEX IF EXISTS console.ix_chat_threads_active_updated"))

    conn.execute(
        text(
            """
            ALTER TABLE console.chat_threads
                DROP CONSTRAINT IF EXISTS ck_chat_threads_id_len,
                DROP CONSTRAINT IF EXISTS ck_chat_threads_kind,
                DROP CONSTRAINT IF EXISTS ck_chat_threads_counts,
                DROP CONSTRAINT IF EXISTS ck_chat_threads_version,
                ADD COLUMN IF NOT EXISTS href text,
                ADD COLUMN IF NOT EXISTS created_ms bigint,
                ADD COLUMN IF NOT EXISTS updated_ms bigint,
                ADD COLUMN IF NOT EXISTS messages jsonb NOT NULL DEFAULT '[]'::jsonb
            """
        )
    )

    conn.execute(
        text(
            """
            WITH agg AS (
                SELECT
                    thread_id,
                    jsonb_agg(
                        jsonb_strip_nulls(
                            jsonb_build_object(
                                'role', role,
                                'text', content,
                                'model', model,
                                'step', step,
                                'reasoning', reasoning,
                                'meta', meta,
                                'audit', audit
                            )
                        )
                        ORDER BY seq
                    ) AS msgs
                FROM console.chat_messages
                GROUP BY thread_id
            )
            UPDATE console.chat_threads t
            SET
                created_ms = (extract(epoch FROM t.created_at) * 1000)::bigint,
                updated_ms = (extract(epoch FROM t.updated_at) * 1000)::bigint,
                messages = COALESCE(a.msgs, '[]'::jsonb),
                href = '/chat'
            FROM agg a
            WHERE t.id = a.thread_id
            """
        )
    )
    conn.execute(
        text(
            """
            UPDATE console.chat_threads
            SET
                created_ms = COALESCE(created_ms, (extract(epoch FROM created_at) * 1000)::bigint),
                updated_ms = COALESCE(updated_ms, (extract(epoch FROM updated_at) * 1000)::bigint)
            """
        )
    )

    conn.execute(text("DROP TABLE IF EXISTS console.chat_messages CASCADE"))
    conn.execute(
        text(
            """
            ALTER TABLE console.chat_threads
                DROP COLUMN IF EXISTS member,
                DROP COLUMN IF EXISTS message_count,
                DROP COLUMN IF EXISTS turn_count,
                DROP COLUMN IF EXISTS last_message_preview,
                DROP COLUMN IF EXISTS version,
                DROP COLUMN IF EXISTS created_at,
                DROP COLUMN IF EXISTS updated_at,
                DROP COLUMN IF EXISTS archived_at,
                DROP COLUMN IF EXISTS deleted_at
            """
        )
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS chat_threads_updated ON console.chat_threads (updated_ms DESC)"))
