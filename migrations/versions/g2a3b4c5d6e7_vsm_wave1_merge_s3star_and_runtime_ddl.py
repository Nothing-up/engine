"""VSM Wave 1: merge s3star into metasystem.s3_audits and formalize 5 runtime-DDL tables.

Revision ID: g2a3b4c5d6e7
Revises: f1a2b3c4d5e6
Create Date: 2026-12-02 13:00:00.000000

- Creates the `metasystem`, `library`, and `console` schemas.
- Moves `s3star.audits` -> `metasystem.s3_audits`, drops empty `s3star`, and attaches an
  append-only trigger (`metasystem.s3_audit_append_only`) so S3* audit records cannot be
  mutated or deleted row-by-row.
- Formalizes the 5 tables previously created lazily at runtime (eliminating S5 policy `postgres`
  violations) directly in their final recursive VSM schemas, migrating any existing rows:
    * `public.accounts`, `public.sessions`, `public.member_consent` (was `s4.*`)
    * `library.training_sample` (was `s4.training_sample`)
    * `console.harness_modules` (was `s5.harness_modules`)
"""

from __future__ import annotations

from alembic import op

revision = "g2a3b4c5d6e7"
down_revision = "f1a2b3c4d5e6"
branch_labels = None
depends_on = None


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
    op.execute("CREATE SCHEMA IF NOT EXISTS metasystem")
    op.execute("CREATE SCHEMA IF NOT EXISTS library")
    op.execute("CREATE SCHEMA IF NOT EXISTS console")

    # 1. Merge s3star.audits -> metasystem.s3_audits
    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('s3star.audits') IS NOT NULL
               AND to_regclass('metasystem.s3_audits') IS NULL THEN
                ALTER TABLE s3star.audits SET SCHEMA metasystem;
                ALTER TABLE metasystem.audits RENAME TO s3_audits;
            END IF;
        END $$;
        """
    )
    _drop_schema_if_empty("s3star")

    # Append-only trigger function for S3* audit tables inside merged metasystem.s3_*
    op.execute(
        """
        CREATE OR REPLACE FUNCTION metasystem.s3_audit_append_only() RETURNS trigger
            LANGUAGE plpgsql
            AS $$
        BEGIN
            RAISE EXCEPTION 'S3* audit table %.% is append-only (% refused)',
                TG_TABLE_SCHEMA, TG_TABLE_NAME, TG_OP
                USING ERRCODE = '23514';
        END $$;
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('metasystem.s3_audits') IS NOT NULL THEN
                DROP TRIGGER IF EXISTS s3_audits_append_only ON metasystem.s3_audits;
                CREATE TRIGGER s3_audits_append_only
                    BEFORE UPDATE OR DELETE ON metasystem.s3_audits
                    FOR EACH ROW EXECUTE FUNCTION metasystem.s3_audit_append_only();
            END IF;
        END $$;
        """
    )

    # 2. Formalize identity tables -> public.{accounts, sessions, member_consent}
    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('s4.accounts') IS NOT NULL
               AND to_regclass('public.accounts') IS NULL THEN
                ALTER TABLE s4.accounts SET SCHEMA public;
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.accounts (
            id bigserial PRIMARY KEY,
            created_at timestamptz NOT NULL DEFAULT now(),
            handle text NOT NULL UNIQUE,
            scope text NOT NULL DEFAULT 'member',
            key_id text NOT NULL UNIQUE,
            key_salt text NOT NULL,
            key_hash text NOT NULL,
            algo text NOT NULL DEFAULT 'scrypt-2^14-8-1',
            last_seen timestamptz
        )
        """
    )

    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('s4.sessions') IS NOT NULL
               AND to_regclass('public.sessions') IS NULL THEN
                ALTER TABLE s4.sessions SET SCHEMA public;
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.sessions (
            id bigserial PRIMARY KEY,
            created_at timestamptz NOT NULL DEFAULT now(),
            handle text NOT NULL,
            scope text NOT NULL,
            token_id text NOT NULL UNIQUE,
            token_salt text NOT NULL,
            token_hash text NOT NULL,
            expires_at timestamptz NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS sessions_expiry ON public.sessions (expires_at)")

    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('s4.member_consent') IS NOT NULL
               AND to_regclass('public.member_consent') IS NULL THEN
                ALTER TABLE s4.member_consent SET SCHEMA public;
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.member_consent (
            handle text PRIMARY KEY,
            post_training boolean NOT NULL DEFAULT false,
            terms text,
            updated_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )

    # 3. Formalize library.training_sample
    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('s4.training_sample') IS NOT NULL
               AND to_regclass('library.training_sample') IS NULL THEN
                ALTER TABLE s4.training_sample SET SCHEMA library;
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS library.training_sample (
            id bigserial PRIMARY KEY,
            created_at timestamptz NOT NULL DEFAULT now(),
            member text NOT NULL,
            question text NOT NULL,
            answer text NOT NULL,
            model text,
            consent_terms text,
            active boolean NOT NULL DEFAULT true
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS training_sample_member ON library.training_sample (member, active)"
    )

    # 4. Formalize console.harness_modules
    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('s5.harness_modules') IS NOT NULL
               AND to_regclass('console.harness_modules') IS NULL THEN
                ALTER TABLE s5.harness_modules SET SCHEMA console;
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS console.harness_modules (
            module_id text NOT NULL,
            kind text NOT NULL CHECK (kind IN ('prompts', 'skills', 'tool_rules', 'memory')),
            version integer NOT NULL,
            content text NOT NULL,
            sha text NOT NULL,
            current boolean NOT NULL DEFAULT false,
            held_reading text,
            promoted_at timestamptz,
            said text,
            PRIMARY KEY (module_id, version)
        )
        """
    )


def downgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS s3star")
    op.execute("DROP TRIGGER IF EXISTS s3_audits_append_only ON metasystem.s3_audits")
    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('metasystem.s3_audits') IS NOT NULL
               AND to_regclass('s3star.audits') IS NULL THEN
                ALTER TABLE metasystem.s3_audits RENAME TO audits;
                ALTER TABLE metasystem.audits SET SCHEMA s3star;
            END IF;
        END $$;
        """
    )
    op.execute("DROP FUNCTION IF EXISTS metasystem.s3_audit_append_only()")
    op.execute("DROP TABLE IF EXISTS console.harness_modules")
    op.execute("DROP TABLE IF EXISTS library.training_sample")
    op.execute("DROP TABLE IF EXISTS public.member_consent")
    op.execute("DROP TABLE IF EXISTS public.sessions")
    op.execute("DROP TABLE IF EXISTS public.accounts")
