"""VSM Wave 5: extract R1 library viable-system schema, dropping redundant library_ prefix.

Revision ID: k6e7f8a9b0c1
Revises: j5d6e7f8a9b0
Create Date: 2026-12-02 13:20:00.000000

Unifies the entire Corpus/Acquisition viable system in `library` (including its own S2 lock
`intake_holder`, S3 configs/branches/variations/facts, S3* `intake_verdicts`, and tokenizer
`control_tokens*`), then drops empty `s2`, `s3`, and `s5` schemas.
"""

from __future__ import annotations

from alembic import op

revision = "k6e7f8a9b0c1"
down_revision = "j5d6e7f8a9b0"
branch_labels = None
depends_on = None

# (old_schema, old_table, new_table_in_library)
TABLE_MOVES: tuple[tuple[str, str, str], ...] = (
    ("s1", "book_measures", "book_measures"),
    ("s1", "book_metadata", "book_metadata"),
    ("s1", "book_selections", "book_selections"),
    ("s1", "books", "books"),
    ("s1", "corpora", "corpora"),
    ("s1", "corpus_lists", "corpus_lists"),
    ("s1", "corpus_sizes", "corpus_sizes"),
    ("s1", "corpus_versions", "corpus_versions"),
    ("s1", "intake_verdicts", "intake_verdicts"),
    ("s1", "intakes", "intakes"),
    ("s1", "list_resolutions", "list_resolutions"),
    ("s1", "list_rows", "list_rows"),
    ("s1", "lists", "lists"),
    ("s1", "stores", "stores"),
    ("s1", "tokeniser_books", "tokeniser_books"),
    ("s1", "tokenisers", "tokenisers"),
    ("s1", "web_pages", "web_pages"),
    ("s1", "web_publications", "web_publications"),
    ("s2", "intake_holder", "intake_holder"),
    ("s3", "library_branches", "branches"),
    ("s3", "library_configs", "configs"),
    ("s3", "library_facts", "facts"),
    ("s3", "library_variations", "variations"),
    ("s5", "control_token_classes", "control_token_classes"),
    ("s5", "control_tokens", "control_tokens"),
)


def _drop_schema_if_empty(schema: str) -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM pg_namespace WHERE nspname = '{schema}')
               AND NOT EXISTS (
                   SELECT 1 FROM pg_class c
                   JOIN pg_namespace n ON n.oid = c.relnamespace
                   WHERE n.nspname = '{schema}'
               )
               AND NOT EXISTS (
                   SELECT 1 FROM pg_proc p
                   JOIN pg_namespace n ON n.oid = p.pronamespace
                   WHERE n.nspname = '{schema}'
               )
            THEN
                EXECUTE 'DROP SCHEMA {schema}';
            END IF;
        END $$;
        """
    )


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS library")

    for old_s, old_t, new_t in TABLE_MOVES:
        rename_sql = f"ALTER TABLE library.{old_t} RENAME TO {new_t};" if old_t != new_t else ""
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{old_s}.{old_t}') IS NOT NULL
                   AND to_regclass('library.{new_t}') IS NULL THEN
                    ALTER TABLE {old_s}.{old_t} SET SCHEMA library;
                    {rename_sql}
                END IF;
            END $$;
            """
        )

    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('s1.corpus_books') IS NOT NULL
               AND to_regclass('library.corpus_books') IS NULL THEN
                ALTER VIEW s1.corpus_books SET SCHEMA library;
            END IF;
        END $$;
        """
    )

    for sc in ("s2", "s3", "s5"):
        _drop_schema_if_empty(sc)


def downgrade() -> None:
    for sc in ("s1", "s2", "s3", "s5"):
        op.execute(f"CREATE SCHEMA IF NOT EXISTS {sc}")

    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('library.corpus_books') IS NOT NULL
               AND to_regclass('s1.corpus_books') IS NULL THEN
                ALTER VIEW library.corpus_books SET SCHEMA s1;
            END IF;
        END $$;
        """
    )

    for old_s, old_t, new_t in reversed(TABLE_MOVES):
        rename_sql = f"ALTER TABLE library.{new_t} RENAME TO {old_t};" if old_t != new_t else ""
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('library.{new_t}') IS NOT NULL
                   AND to_regclass('{old_s}.{old_t}') IS NULL THEN
                    {rename_sql}
                    ALTER TABLE library.{old_t} SET SCHEMA {old_s};
                END IF;
            END $$;
            """
        )
