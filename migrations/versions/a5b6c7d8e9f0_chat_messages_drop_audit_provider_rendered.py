"""Drop audit, provider, and rendered from console.chat_messages.

These were the last speculative leftovers on the table:

* ``audit`` held the retired head-audit trace (NULL on every row);
* ``provider`` only fed one context-meter special case and is encoded in the
  thread key for browser connections;
* ``rendered`` was the full prompt text shown by the prompt inspector.

Revision ID: a5b6c7d8e9f0
Revises: f4a5b6c7d8e9
"""

from alembic import op

revision = "a5b6c7d8e9f0"
down_revision = "f4a5b6c7d8e9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE console.chat_messages
            DROP COLUMN audit,
            DROP COLUMN provider,
            DROP COLUMN rendered
        """
    )


def downgrade() -> None:
    # The dropped values cannot be recreated; the columns come back empty.
    op.execute(
        """
        ALTER TABLE console.chat_messages
            ADD COLUMN audit jsonb,
            ADD COLUMN provider text,
            ADD COLUMN rendered text
        """
    )
