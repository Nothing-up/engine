"""Drop the chat thread's turn_count and version columns.

``turn_count`` only duplicated a count of the user's messages (and was wrong to
derive as message_count / 2 when a thread had consecutive user messages).
``version`` was an optimistic-concurrency counter that nothing ever incremented.

Revision ID: d7e8f9a0b1c2
Revises: a5b6c7d8e9f0
"""

from alembic import op

revision = "d7e8f9a0b1c2"
down_revision = "a5b6c7d8e9f0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE console.chat_threads
            DROP CONSTRAINT ck_chat_threads_counts,
            DROP CONSTRAINT ck_chat_threads_version,
            DROP COLUMN turn_count,
            DROP COLUMN version,
            ADD CONSTRAINT ck_chat_threads_counts CHECK (message_count >= 0)
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE console.chat_threads
            ADD COLUMN turn_count integer NOT NULL DEFAULT 0,
            ADD COLUMN version integer NOT NULL DEFAULT 1
        """
    )
    op.execute(
        """
        UPDATE console.chat_threads t
        SET turn_count = (
            SELECT count(*)
            FROM console.chat_messages m
            WHERE m.thread_id = t.id AND m.role::text = 'user'
        )
        """
    )
    op.execute(
        """
        ALTER TABLE console.chat_threads
            DROP CONSTRAINT ck_chat_threads_counts,
            ADD CONSTRAINT ck_chat_threads_counts CHECK (message_count >= 0 AND turn_count >= 0),
            ADD CONSTRAINT ck_chat_threads_version CHECK (version >= 1)
        """
    )
