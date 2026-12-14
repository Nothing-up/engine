"""Drop obsolete CSV-list grouping tables library.corpora, library.corpus_lists, library.corpus_sizes and their views.

Revision ID: z1b2c3d4e5f6
Revises: y0a1b2c3d4e5
Create Date: 2026-12-06 11:09:00.000000

Keeps `library.corpus_versions` (active cryptographic provenance chain for `corpus_digest.py` and `passport.py`).
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text

revision: str = "z1b2c3d4e5f6"
down_revision: str | Sequence[str] | None = "y0a1b2c3d4e5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP VIEW IF EXISTS library.corpus_documents"))
    conn.execute(text("DROP VIEW IF EXISTS library.corpus_books"))
    conn.execute(text("DROP TABLE IF EXISTS library.corpus_lists CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS library.corpus_sizes CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS library.corpora CASCADE"))


def downgrade() -> None:
    conn = op.get_bind()
    op.create_table(
        "corpora",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("language", sa.Text(), nullable=False),
        sa.Column("nation", sa.Text(), nullable=False),
        sa.Column("makeup", sa.Text(), nullable=False),
        sa.Column("about", sa.Text(), nullable=False, server_default=""),
        sa.Column("version_id", sa.Text(), nullable=True),
        schema="library",
    )
    op.create_table(
        "corpus_sizes",
        sa.Column("corpus", sa.Text(), nullable=False),
        sa.Column("size", sa.Text(), nullable=False),
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("selection", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("version_id", sa.Text(), nullable=True),
        schema="library",
    )
    op.create_table(
        "corpus_lists",
        sa.Column("corpus", sa.Text(), primary_key=True),
        sa.Column("list_path", sa.Text(), primary_key=True),
        schema="library",
    )
    conn.execute(
        text(
            """
            CREATE VIEW library.corpus_books AS
            SELECT DISTINCT cl.corpus,
                   d.id AS book,
                   d.language,
                   d.nation,
                   d."set",
                   d.filetype
            FROM library.corpus_lists cl
            JOIN library.list_rows lr ON lr.list = cl.list_path
            JOIN library.documents d ON d.id = lr.book
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE VIEW library.corpus_documents AS
            SELECT DISTINCT cl.corpus,
                   d.id AS document_id,
                   d.language,
                   d.nation,
                   d."set",
                   d.filetype,
                   d.licence_id,
                   d.wing
            FROM library.corpus_lists cl
            JOIN library.list_rows lr ON lr.list = cl.list_path
            JOIN library.documents d ON d.id = lr.book
            """
        )
    )
