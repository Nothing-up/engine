"""The Library's tree: wings, rooms, bookcases, and where each document sits (12 December 2026).

Justin: "Every bit of the library needs to be associated with a room, however some content will be associated with
multiple rooms, so the postgres relationships need to take that into consideration"; five wings, five rooms a wing,
and below a room the bookcase. A document sits in one or more bookcases (library.document_bookcases); exactly one of
them may be its primary home, which is the one training counts it under (a ship draws a document once however many
bookcases it sits in). The rows of the tree are seeded by thorp.corpus.library_tree, not here.

Revision ID: l9u4s5o6t7m8
Revises: k8t3r4n5s6l7
Create Date: 2026-12-12 12:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "l9u4s5o6t7m8"
down_revision: str | Sequence[str] | None = "k8t3r4n5s6l7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS library.wings (
                key      text PRIMARY KEY,
                name     text NOT NULL,
                about    text NOT NULL DEFAULT '',
                ordinal  integer NOT NULL DEFAULT 0
            )
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS library.rooms (
                key       text PRIMARY KEY,
                wing_key  text NOT NULL REFERENCES library.wings(key) ON DELETE RESTRICT,
                name      text NOT NULL,
                about     text NOT NULL DEFAULT '',
                ordinal   integer NOT NULL DEFAULT 0
            )
            """
        )
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS rooms_wing ON library.rooms (wing_key)"))
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS library.bookcases (
                key       text PRIMARY KEY,
                room_key  text NOT NULL REFERENCES library.rooms(key) ON DELETE RESTRICT,
                name      text NOT NULL,
                about     text NOT NULL DEFAULT '',
                ordinal   integer NOT NULL DEFAULT 0
            )
            """
        )
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS bookcases_room ON library.bookcases (room_key)"))
    # a document in a bookcase: many to many; at most one primary home per document
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS library.document_bookcases (
                document_id   text NOT NULL REFERENCES library.documents(id) ON DELETE CASCADE,
                bookcase_key  text NOT NULL REFERENCES library.bookcases(key) ON DELETE RESTRICT,
                is_primary    boolean NOT NULL DEFAULT false,
                how           text NOT NULL CHECK (how IN ('source', 'topic', 'title', 'collection', 'classifier', 'hand')),
                confidence    real NOT NULL DEFAULT 1 CHECK (confidence >= 0 AND confidence <= 1),
                placed_at     timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (document_id, bookcase_key)
            )
            """
        )
    )
    conn.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS document_bookcases_one_primary "
            "ON library.document_bookcases (document_id) WHERE is_primary"
        )
    )
    conn.execute(
        text(
            "CREATE INDEX IF NOT EXISTS document_bookcases_bookcase ON library.document_bookcases (bookcase_key)"
        )
    )


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP TABLE IF EXISTS library.document_bookcases"))
    conn.execute(text("DROP TABLE IF EXISTS library.bookcases"))
    conn.execute(text("DROP TABLE IF EXISTS library.rooms"))
    conn.execute(text("DROP TABLE IF EXISTS library.wings"))
