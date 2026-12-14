"""VSM Wave 3: extract R1 viable-system schemas lms, museum, and console from s4.

Revision ID: i4c5d6e7f8a9
Revises: h3b4c5d6e7f8
Create Date: 2026-12-02 13:10:00.000000

Moves operational product tables out of `s4` into their own R1 viable-system schemas,
dropping redundant schema-name prefixes:
  - `lms`:     events, objectives, progress, reviews, shares, submissions
  - `museum`:  exhibits, lenders, wings
  - `console`: chat_notes, chat_questions, chat_threads, kept_pages, reading_notes, user_memory
"""

from __future__ import annotations

from alembic import op

revision = "i4c5d6e7f8a9"
down_revision = "h3b4c5d6e7f8"
branch_labels = None
depends_on = None

# (old_schema, old_table, new_schema, new_table)
MOVES: tuple[tuple[str, str, str, str], ...] = (
    ("s4", "lms_objectives", "lms", "objectives"),
    ("s4", "lms_events", "lms", "events"),
    ("s4", "lms_progress", "lms", "progress"),
    ("s4", "lms_submissions", "lms", "submissions"),
    ("s4", "lms_reviews", "lms", "reviews"),
    ("s4", "lms_shares", "lms", "shares"),
    ("s4", "museum_wings", "museum", "wings"),
    ("s4", "museum_lenders", "museum", "lenders"),
    ("s4", "museum_exhibits", "museum", "exhibits"),
    ("s4", "chat_threads", "console", "chat_threads"),
    ("s4", "chat_notes", "console", "chat_notes"),
    ("s4", "chat_questions", "console", "chat_questions"),
    ("s4", "user_memory", "console", "user_memory"),
    ("s4", "reading_notes", "console", "reading_notes"),
    ("s4", "kept_pages", "console", "kept_pages"),
)


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS lms")
    op.execute("CREATE SCHEMA IF NOT EXISTS museum")
    op.execute("CREATE SCHEMA IF NOT EXISTS console")
    for old_s, old_t, new_s, new_t in MOVES:
        rename_sql = f"ALTER TABLE {new_s}.{old_t} RENAME TO {new_t};" if old_t != new_t else ""
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{old_s}.{old_t}') IS NOT NULL
                   AND to_regclass('{new_s}.{new_t}') IS NULL THEN
                    ALTER TABLE {old_s}.{old_t} SET SCHEMA {new_s};
                    {rename_sql}
                END IF;
            END $$;
            """
        )

    # Formalize console.user_memory.member column & index (previously runtime DDL in memory.py)
    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('console.user_memory') IS NOT NULL THEN
                ALTER TABLE console.user_memory ADD COLUMN IF NOT EXISTS member text;
                CREATE INDEX IF NOT EXISTS user_memory_member
                    ON console.user_memory (member, active, created_at DESC);
            END IF;
        END $$;
        """
    )


def downgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS s4")
    for old_s, old_t, new_s, new_t in reversed(MOVES):
        rename_sql = f"ALTER TABLE {new_s}.{new_t} RENAME TO {old_t};" if old_t != new_t else ""
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{new_s}.{new_t}') IS NOT NULL
                   AND to_regclass('{old_s}.{old_t}') IS NULL THEN
                    {rename_sql}
                    ALTER TABLE {new_s}.{old_t} SET SCHEMA {old_s};
                END IF;
            END $$;
            """
        )
