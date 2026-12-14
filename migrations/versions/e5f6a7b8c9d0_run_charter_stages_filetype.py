"""Bind a run to its charter, materialise its stages, and give every book a file type.

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-12-01 15:40:00.000000

Three bindings Justin asked for (1 December 2026):

1. ``s1.runs.charter_key`` + ``charter_version`` with a real foreign key to
   ``s1.charter_versions(charter, version)``. The generated ``spec_chartered_*`` columns stay (the dashboard and the
   gate read them), but they are not a constraint; the new pair is, backfilled from the canonical ``s1.run_specs``
   rows where that charter version exists, and NULL where it does not (the pre-charter fleet and the lifecycle hull
   bases, whose version numbers are not charter versions).
2. ``s1.run_stages``: the per-run, per-stage corpus binding (phase pretraining/posttraining, ordinal, the stage's
   list, passes), backfilled from each run's own spec -- ``data.stages`` where the voyage reads in stages, else its
   flat ``data.recipe`` as the single stage.
3. ``s1.books.filetype``: what each piece of content actually is (text, html, jsonl, epub, pdf, markdown, ...),
   backfilled from the source's own shape and surfaced through the ``s1.corpus_books`` view.
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "e5f6a7b8c9d0"
down_revision = "d4e5f6a7b8c9"
branch_labels = None
depends_on = None

FILETYPES = ("text", "html", "epub", "pdf", "markdown", "jsonl", "csv", "docx", "xml", "other")

_OLD_VIEW = """
    SELECT DISTINCT cl.corpus,
       b.id AS book,
       b.language,
       b.nation,
       b.set
      FROM s1.corpus_lists cl
      JOIN s1.list_rows lr ON lr.list = cl.list_path
      JOIN s1.books b ON b.id = lr.book;
"""

_NEW_VIEW = """
    SELECT DISTINCT cl.corpus,
       b.id AS book,
       b.language,
       b.nation,
       b.set,
       b.filetype
      FROM s1.corpus_lists cl
      JOIN s1.list_rows lr ON lr.list = cl.list_path
      JOIN s1.books b ON b.id = lr.book;
"""


def upgrade() -> None:
    conn = op.get_bind()

    # ---- 3. every bit of content says what it is ------------------------------------------------------------
    conn.execute(text("ALTER TABLE s1.books ADD COLUMN IF NOT EXISTS filetype text"))
    # the source's own shape backfills the column; the intake records it from here on (manifest.filetype_for)
    conn.execute(
        text(
            """
            UPDATE s1.books SET filetype = CASE
                WHEN source ILIKE 'fineweb%' OR source ILIKE '%web%' OR source ILIKE '%hansard%'
                  OR source ILIKE '%qwn%' OR source ILIKE '%robodebt%' OR source ILIKE '%wikipedia%'
                  OR source ILIKE '%wikisource%' THEN 'html'
                WHEN source ILIKE 'stack%' THEN 'jsonl'
                WHEN source ILIKE '%epub%' THEN 'epub'
                WHEN source ILIKE '%pdf%' THEN 'pdf'
                WHEN source ILIKE '%markdown%' OR source ILIKE '%md%' THEN 'markdown'
                ELSE 'text'
            END
            WHERE filetype IS NULL
            """
        )
    )
    conn.execute(text("ALTER TABLE s1.books ALTER COLUMN filetype SET DEFAULT 'text'"))
    conn.execute(text("ALTER TABLE s1.books ALTER COLUMN filetype SET NOT NULL"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'books_filetype_check'
                      AND conrelid = 's1.books'::regclass
                ) THEN
                    ALTER TABLE s1.books ADD CONSTRAINT books_filetype_check
                    CHECK (filetype = ANY (ARRAY['text','html','epub','pdf','markdown','jsonl','csv','docx','xml','other']))
                    NOT VALID;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER TABLE s1.books VALIDATE CONSTRAINT books_filetype_check"))
    conn.execute(text("DROP VIEW IF EXISTS s1.corpus_books"))
    conn.execute(text("CREATE VIEW s1.corpus_books AS " + _NEW_VIEW))

    # ---- 1. the run's charter is a foreign key, not a hope --------------------------------------------------
    conn.execute(text("ALTER TABLE s1.runs ADD COLUMN IF NOT EXISTS charter_key text"))
    conn.execute(text("ALTER TABLE s1.runs ADD COLUMN IF NOT EXISTS charter_version integer"))
    conn.execute(
        text(
            """
            UPDATE s1.runs r SET charter_key = rs.size, charter_version = rs.charter_version
            FROM s1.run_specs rs
            JOIN s1.charter_versions cv ON cv.charter = rs.size AND cv.version = rs.charter_version
            WHERE rs.run_id = r.run_id
              AND rs.size IS NOT NULL AND rs.charter_version IS NOT NULL
              AND r.charter_key IS NULL
            """
        )
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS runs_charter ON s1.runs (charter_key, charter_version)"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'runs_charter_fkey'
                      AND conrelid = 's1.runs'::regclass
                ) THEN
                    ALTER TABLE s1.runs ADD CONSTRAINT runs_charter_fkey
                    FOREIGN KEY (charter_key, charter_version) REFERENCES s1.charter_versions (charter, version)
                    NOT VALID;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER TABLE s1.runs VALIDATE CONSTRAINT runs_charter_fkey"))

    # ---- 2. the run's stages are rows, with the corpus each stage read --------------------------------------
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS s1.run_stages (
                run_id text NOT NULL REFERENCES s1.runs (run_id) ON DELETE CASCADE,
                phase text NOT NULL CHECK (phase = ANY (ARRAY['pretraining','posttraining'])),
                ordinal integer NOT NULL CHECK (ordinal >= 1),
                name text NOT NULL,
                purpose text NOT NULL DEFAULT '',
                list_path text,
                tokens bigint,
                passes integer NOT NULL DEFAULT 1 CHECK (passes >= 1),
                lr double precision,
                PRIMARY KEY (run_id, phase, ordinal)
            )
            """
        )
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS run_stages_list ON s1.run_stages (list_path)"))
    # (a) voyages that read in stages: one row a stage, in the spec's own order
    conn.execute(
        text(
            """
            INSERT INTO s1.run_stages (run_id, phase, ordinal, name, purpose, list_path, tokens, passes)
            SELECT r.run_id,
                   CASE WHEN s.spec ? 'seeded_from' THEN 'posttraining' ELSE 'pretraining' END,
                   t.ord::int,
                   COALESCE(NULLIF(t.st->>'name', ''), t.st->>'recipe', 'stage ' || t.ord),
                   COALESCE(t.st->>'purpose', ''),
                   t.st->>'recipe',
                   NULL,
                   COALESCE((t.st->>'passes')::int, 1)
            FROM s1.runs r
            CROSS JOIN LATERAL (SELECT r.spec_json::jsonb AS spec) s
            CROSS JOIN LATERAL jsonb_array_elements(s.spec->'data'->'stages') WITH ORDINALITY AS t(st, ord)
            WHERE r.spec_json LIKE '{%'
              AND jsonb_typeof(s.spec->'data'->'stages') = 'array'
            ON CONFLICT (run_id, phase, ordinal) DO NOTHING
            """
        )
    )
    # (b) voyages with one flat recipe: that recipe is the single stage
    conn.execute(
        text(
            """
            INSERT INTO s1.run_stages (run_id, phase, ordinal, name, purpose, list_path, tokens, passes)
            SELECT r.run_id,
                   CASE WHEN s.spec ? 'seeded_from' THEN 'posttraining' ELSE 'pretraining' END,
                   1, 'recipe', '', s.spec->'data'->>'recipe', NULL,
                   COALESCE((s.spec->'data'->>'passes')::int, 1)
            FROM s1.runs r
            CROSS JOIN LATERAL (SELECT r.spec_json::jsonb AS spec) s
            WHERE r.spec_json LIKE '{%'
              AND s.spec->'data'->>'recipe' IS NOT NULL
              AND COALESCE(jsonb_typeof(s.spec->'data'->'stages'), 'null') <> 'array'
            ON CONFLICT (run_id, phase, ordinal) DO NOTHING
            """
        )
    )


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP TABLE IF EXISTS s1.run_stages"))
    conn.execute(text("ALTER TABLE s1.runs DROP CONSTRAINT IF EXISTS runs_charter_fkey"))
    conn.execute(text("DROP INDEX IF EXISTS s1.runs_charter"))
    conn.execute(text("ALTER TABLE s1.runs DROP COLUMN IF EXISTS charter_version"))
    conn.execute(text("ALTER TABLE s1.runs DROP COLUMN IF EXISTS charter_key"))
    conn.execute(text("DROP VIEW IF EXISTS s1.corpus_books"))
    conn.execute(text("CREATE VIEW s1.corpus_books AS " + _OLD_VIEW))
    conn.execute(text("ALTER TABLE s1.books DROP CONSTRAINT IF EXISTS books_filetype_check"))
    conn.execute(text("ALTER TABLE s1.books DROP COLUMN IF EXISTS filetype"))
