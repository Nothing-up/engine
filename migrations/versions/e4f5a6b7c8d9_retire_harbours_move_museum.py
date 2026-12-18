"""Retire fleet.harbours and move the museum tables into library.

`fleet.harbours` was a three-row, unused lookup.  Its only remaining tie was
`metasystem.s3_journeys.harbour_key` (one row: phaleron); the column and its
FK go too.

The Museum is part of the Library UI, so `museum.wings`, `museum.exhibits` and
`museum.lenders` move to `library` as `museum_wings`, `museum_exhibits` and
`museum_lenders` (library already has its own `wings`).  The `museum` schema
is dropped.

Revision ID: e4f5a6b7c8d9
Revises: d3e4f5a6b7c8
"""

from alembic import op
from sqlalchemy import text

revision = "e4f5a6b7c8d9"
down_revision = "d3e4f5a6b7c8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE metasystem.s3_journeys DROP CONSTRAINT journeys_harbour_key_fkey")
    op.execute("ALTER TABLE metasystem.s3_journeys DROP COLUMN harbour_key")
    op.execute("DROP TABLE fleet.harbours")

    op.execute("ALTER TABLE museum.wings RENAME TO museum_wings")
    op.execute("ALTER TABLE museum.exhibits RENAME TO museum_exhibits")
    op.execute("ALTER TABLE museum.lenders RENAME TO museum_lenders")
    op.execute("ALTER TABLE museum.museum_wings SET SCHEMA library")
    op.execute("ALTER TABLE museum.museum_exhibits SET SCHEMA library")
    op.execute("ALTER TABLE museum.museum_lenders SET SCHEMA library")
    op.execute("DROP SCHEMA museum")


def downgrade() -> None:
    op.execute("CREATE SCHEMA museum")
    op.execute("ALTER TABLE library.museum_wings SET SCHEMA museum")
    op.execute("ALTER TABLE library.museum_exhibits SET SCHEMA museum")
    op.execute("ALTER TABLE library.museum_lenders SET SCHEMA museum")
    op.execute("ALTER TABLE museum.museum_wings RENAME TO wings")
    op.execute("ALTER TABLE museum.museum_exhibits RENAME TO exhibits")
    op.execute("ALTER TABLE museum.museum_lenders RENAME TO lenders")

    op.execute(
        """
        CREATE TABLE fleet.harbours (
            key text NOT NULL,
            ordinal integer NOT NULL,
            name text NOT NULL,
            aka text NOT NULL DEFAULT '',
            lane text NOT NULL,
            location text NOT NULL DEFAULT '',
            about text NOT NULL DEFAULT '',
            depth bigint,
            ship_builder text NOT NULL DEFAULT '',
            foreign_only boolean NOT NULL DEFAULT false,
            CONSTRAINT harbours_pkey PRIMARY KEY (key),
            CONSTRAINT harbours_name_key UNIQUE (name),
            CONSTRAINT harbours_ordinal_key UNIQUE (ordinal)
        )
        """
    )
    conn = op.get_bind()
    conn.execute(
        text(
            """
            INSERT INTO fleet.harbours
                (key, ordinal, name, aka, lane, location, about, depth, ship_builder, foreign_only)
            VALUES
                (:key, :ordinal, :name, :aka, :lane, :location, :about, :depth, :ship_builder, :foreign_only)
            """
        ),
        [
            {
                "key": "phaleron",
                "ordinal": 0,
                "name": "Phaleron",
                "aka": "internal waters",
                "lane": "mac",
                "location": "this Mac mini",
                "about": "Athens' first harbour, where its early fleet lay and sailed from: the youngest ships, trained on this Mac.",
                "depth": 20000000,
                "ship_builder": "Justin",
                "foreign_only": False,
            },
            {
                "key": "piraeus",
                "ordinal": 1,
                "name": "Piraeus",
                "aka": "the deep waters",
                "lane": "vast",
                "location": "GPUs hired from Vast.ai",
                "about": "Themistocles' deep harbour beside Phaleron: our own 50m, 100m and 350m, the ships too deep for Phaleron and too big for this Mac.",
                "depth": None,
                "ship_builder": "",
                "foreign_only": False,
            },
            {
                "key": "zayton",
                "ordinal": 2,
                "name": "Zayton",
                "aka": "the Market Harbour",
                "lane": "foreign",
                "location": "the Market Harbour",
                "about": "Zayton (Quanzhou), the greatest trading harbour of the Silk Road's sea road: every foreign ship, read on our decks, not ours to build.",
                "depth": None,
                "ship_builder": "",
                "foreign_only": True,
            },
        ],
    )
    op.execute(
        """
        ALTER TABLE metasystem.s3_journeys
            ADD COLUMN harbour_key text REFERENCES fleet.harbours(key) ON DELETE SET NULL
        """
    )
    op.execute(
        "UPDATE metasystem.s3_journeys SET harbour_key = 'phaleron' "
        "WHERE key = 'invention-return'"
    )
