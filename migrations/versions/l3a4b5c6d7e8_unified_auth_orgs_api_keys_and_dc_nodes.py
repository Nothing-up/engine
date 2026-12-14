"""Unified auth (email OTP, orgs, partner invites, scoped API keys, billing profile) and DC nodes.

Revision ID: l3a4b5c6d7e8
Revises: k2f3a4b5c6d7
Create Date: 2026-12-14 15:00:00.000000

Extends `public.dash_logins` with `email`, `billing_country`, and `billing_tax_id`, and adds:
- `public.email_otp_codes` (6-digit email verification codes with attempt limits and TTL)
- `public.orgs`, `public.org_memberships`, `public.org_invites` (Data Centre Partner orgs & RBAC)
- `public.api_keys` (scoped, revocable `nu_...` bearer keys)
- `fleet.au_dc_nodes` (Australian data centre GPU node telemetry for the Partner Portal)
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "l3a4b5c6d7e8"
down_revision: str | Sequence[str] | None = "k2f3a4b5c6d7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Extend public.dash_logins with email and deferred billing profile
    op.execute(
        """
        ALTER TABLE public.dash_logins
            ADD COLUMN IF NOT EXISTS email text,
            ADD COLUMN IF NOT EXISTS billing_country char(2) NOT NULL DEFAULT 'AU',
            ADD COLUMN IF NOT EXISTS billing_tax_id text NOT NULL DEFAULT '',
            ADD COLUMN IF NOT EXISTS sponsor_pool_id text
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = 'dash_logins_billing_country_iso2'
                  AND conrelid = 'public.dash_logins'::regclass
            ) THEN
                ALTER TABLE public.dash_logins
                    ADD CONSTRAINT dash_logins_billing_country_iso2
                    CHECK (billing_country ~ '^[A-Z]{2}$');
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS dash_logins_email_lower_uidx
            ON public.dash_logins (lower(email))
            WHERE email IS NOT NULL
        """
    )

    # 2. Email OTP codes (6-digit salted HMAC hash, max 5 attempts, 10m TTL)
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.email_otp_codes (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            email text NOT NULL,
            code_hash text NOT NULL,
            invite_token_hash text NULL,
            attempts integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
            expires_at timestamptz NOT NULL,
            consumed_at timestamptz NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS email_otp_codes_email_created_idx "
        "ON public.email_otp_codes (lower(email), created_at DESC)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS email_otp_codes_expires_idx "
        "ON public.email_otp_codes (expires_at)"
    )

    # 3. Organisations & memberships
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.orgs (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            slug text UNIQUE NOT NULL,
            name text NOT NULL,
            kind text NOT NULL CHECK (kind IN ('datacentre', 'startup', 'university', 'operator')),
            provider_id text NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS orgs_provider_id_idx "
        "ON public.orgs (provider_id) WHERE provider_id IS NOT NULL"
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.org_memberships (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            org_id uuid NOT NULL REFERENCES public.orgs(id) ON DELETE CASCADE,
            username text NOT NULL REFERENCES public.dash_logins(username) ON DELETE CASCADE,
            role text NOT NULL CHECK (role IN ('admin', 'ops', 'viewer')),
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (org_id, username)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS org_memberships_username_idx "
        "ON public.org_memberships (username)"
    )

    # 4. Organisation invites
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.org_invites (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            org_id uuid NOT NULL REFERENCES public.orgs(id) ON DELETE CASCADE,
            email text NOT NULL,
            role text NOT NULL CHECK (role IN ('admin', 'ops', 'viewer')),
            token_hash text UNIQUE NOT NULL,
            invited_by text NULL REFERENCES public.dash_logins(username) ON DELETE SET NULL,
            expires_at timestamptz NOT NULL,
            accepted_at timestamptz NULL,
            revoked_at timestamptz NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS org_invites_org_id_idx "
        "ON public.org_invites (org_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS org_invites_email_lower_idx "
        "ON public.org_invites (lower(email))"
    )

    # 5. Scoped, revocable API keys
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.api_keys (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            username text NOT NULL REFERENCES public.dash_logins(username) ON DELETE CASCADE,
            label text NOT NULL,
            prefix text NOT NULL,
            key_hash text UNIQUE NOT NULL,
            scope text NOT NULL CHECK (scope IN ('full', 'inference', 'training')),
            created_at timestamptz NOT NULL DEFAULT now(),
            last_used_at timestamptz NULL,
            revoked_at timestamptz NULL
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS api_keys_username_idx "
        "ON public.api_keys (username)"
    )

    # 6. Australian Data Centre GPU pool nodes (for Partner Portal live fleet telemetry)
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS fleet.au_dc_nodes (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            org_id uuid NULL REFERENCES public.orgs(id) ON DELETE SET NULL,
            provider_id text NULL,
            name text NOT NULL,
            facility text NOT NULL DEFAULT '',
            gpu_model text NOT NULL DEFAULT '',
            gpus_total integer NOT NULL DEFAULT 0 CHECK (gpus_total >= 0),
            gpus_active integer NOT NULL DEFAULT 0 CHECK (gpus_active >= 0),
            status text NOT NULL DEFAULT 'online' CHECK (status IN ('online', 'draining', 'offline')),
            pue double precision NULL,
            active_job text NULL,
            gpu_hours_month double precision NOT NULL DEFAULT 0.0 CHECK (gpu_hours_month >= 0),
            training_jobs_active integer NOT NULL DEFAULT 0 CHECK (training_jobs_active >= 0),
            inference_jobs_active integer NOT NULL DEFAULT 0 CHECK (inference_jobs_active >= 0),
            updated_at timestamptz NOT NULL DEFAULT now(),
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS au_dc_nodes_org_id_idx "
        "ON fleet.au_dc_nodes (org_id) WHERE org_id IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS au_dc_nodes_provider_id_idx "
        "ON fleet.au_dc_nodes (provider_id) WHERE provider_id IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS fleet.au_dc_nodes")
    op.execute("DROP TABLE IF EXISTS public.api_keys")
    op.execute("DROP TABLE IF EXISTS public.org_invites")
    op.execute("DROP TABLE IF EXISTS public.org_memberships")
    op.execute("DROP TABLE IF EXISTS public.orgs")
    op.execute("DROP TABLE IF EXISTS public.email_otp_codes")
    op.execute("DROP INDEX IF EXISTS public.dash_logins_email_lower_uidx")
    op.execute("ALTER TABLE public.dash_logins DROP CONSTRAINT IF EXISTS dash_logins_billing_country_iso2")
    op.execute(
        """
        ALTER TABLE public.dash_logins
            DROP COLUMN IF EXISTS billing_tax_id,
            DROP COLUMN IF EXISTS billing_country,
            DROP COLUMN IF EXISTS email
        """
    )
