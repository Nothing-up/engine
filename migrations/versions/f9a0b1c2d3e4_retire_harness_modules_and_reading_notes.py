"""Retire console.harness_modules and console.reading_notes.

Both were unused:

* harness_modules held one uncurrent console-greeting prompt and was written
  only by the retired guard module;
* reading_notes was empty.

console.user_memory stays.

Revision ID: f9a0b1c2d3e4
Revises: e8f9a0b1c2d3
"""

from alembic import op

revision = "f9a0b1c2d3e4"
down_revision = "e8f9a0b1c2d3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP TABLE console.harness_modules")
    op.execute("DROP TABLE console.reading_notes")


def downgrade() -> None:
    op.execute(
        """
        CREATE TABLE console.harness_modules (
            module_id text NOT NULL,
            kind text NOT NULL,
            version integer NOT NULL,
            content text NOT NULL,
            sha text NOT NULL,
            current boolean NOT NULL DEFAULT false,
            held_reading text,
            promoted_at timestamp with time zone,
            said text,
            CONSTRAINT harness_modules_pkey PRIMARY KEY (module_id, version),
            CONSTRAINT harness_modules_kind_check CHECK (
                kind = ANY (ARRAY['prompts', 'skills', 'tool_rules', 'memory']::text[])
            )
        )
        """
    )
    op.execute(
        """
        CREATE TABLE console.reading_notes (
            id text NOT NULL,
            doc text NOT NULL,
            quote text NOT NULL,
            prefix text NOT NULL DEFAULT '',
            suffix text NOT NULL DEFAULT '',
            note text NOT NULL DEFAULT '',
            place text NOT NULL DEFAULT '',
            title text NOT NULL DEFAULT '',
            created_at timestamp with time zone NOT NULL DEFAULT now(),
            updated_at timestamp with time zone NOT NULL DEFAULT now(),
            CONSTRAINT reading_notes_pkey PRIMARY KEY (id),
            CONSTRAINT reading_notes_doc_check CHECK (length(doc) >= 1 AND length(doc) <= 200),
            CONSTRAINT reading_notes_id_check CHECK (id ~ '^[A-Za-z0-9-]{8,64}$'),
            CONSTRAINT reading_notes_quote_check CHECK (length(quote) >= 1 AND length(quote) <= 20000)
        )
        """
    )
    op.execute(
        """
        CREATE INDEX reading_notes_doc
            ON console.reading_notes USING btree (doc, created_at)
        """
    )
