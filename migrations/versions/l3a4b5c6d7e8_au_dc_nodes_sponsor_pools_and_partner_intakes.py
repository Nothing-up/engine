"""Australian sovereign DC SSH nodes, sponsor credit pools, university intakes, and au-dc lane constraint.

Revision ID: l3a4b5c6d7e8
Revises: k2f3a4b5c6d7
Create Date: 2026-12-08 11:15:00.000000

1. Widens `metasystem.s2_lanes` `lane_known` check constraint to admit `'au-dc'` alongside `'mac'` and `'vast'`.
2. Creates `fleet.au_dc_nodes` for Australian sovereign data-centre SSH compute hosts (`StaticSSHPoolProvider`).
3. Creates `metasystem.s5_sponsor_pools` + `public.dash_logins.sponsor_pool_id` for Cohort 1 Australian DC
   compute sponsorships (`A$100,000` AUD pool / `A$500/mo` per Founder team) and `/settings/training` attribution.
4. Creates `metasystem.s4_university_intakes` for Australian university workshops, Cohort 1 student founder teams,
   entrepreneurship hub nominations, and research/corpus partnerships.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "l3a4b5c6d7e8"
down_revision: str | Sequence[str] | None = "k2f3a4b5c6d7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Allow 'au-dc' on metasystem.s2_lanes
    op.execute("ALTER TABLE metasystem.s2_lanes DROP CONSTRAINT IF EXISTS lane_known")
    op.execute(
        "ALTER TABLE metasystem.s2_lanes "
        "ADD CONSTRAINT lane_known CHECK (lane IN ('mac', 'vast', 'au-dc'))"
    )

    # 2. Australian sovereign data-centre SSH node pool
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS fleet.au_dc_nodes (
            node_id text PRIMARY KEY,
            provider_id text NOT NULL DEFAULT 'au-dc',
            operator text NOT NULL,
            facility text NOT NULL,
            city text NOT NULL DEFAULT 'Melbourne',
            state text NOT NULL DEFAULT 'VIC',
            country text NOT NULL DEFAULT 'AU',
            host text NOT NULL,
            ssh_port integer NOT NULL DEFAULT 22,
            ssh_user text NOT NULL DEFAULT 'root',
            ssh_key_path text,
            gpu_model text NOT NULL,
            gpu_count integer NOT NULL DEFAULT 1,
            vram_gb integer NOT NULL DEFAULT 80,
            dph_aud double precision NOT NULL DEFAULT 0.0,
            dph_usd double precision NOT NULL DEFAULT 0.0,
            cooling text NOT NULL DEFAULT 'direct_liquid',
            pue double precision,
            container_isolation boolean NOT NULL DEFAULT true,
            docker_image text,
            status text NOT NULL DEFAULT 'idle',
            leased_by_run text,
            leased_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT au_dc_nodes_status_check CHECK (status IN ('idle', 'leased', 'draining', 'offline')),
            CONSTRAINT au_dc_nodes_gpu_count_pos CHECK (gpu_count >= 1)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS au_dc_nodes_status_idx "
        "ON fleet.au_dc_nodes (status, gpu_model)"
    )

    # 3. Australian DC sponsor pools + Founder attribution on dash_logins
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS metasystem.s5_sponsor_pools (
            pool_id text PRIMARY KEY,
            partner_name text NOT NULL,
            operator text NOT NULL,
            facility text NOT NULL,
            city text NOT NULL DEFAULT 'Melbourne',
            state text NOT NULL DEFAULT 'VIC',
            country text NOT NULL DEFAULT 'AU',
            cooling text NOT NULL DEFAULT 'direct_liquid',
            pue double precision,
            cohort_label text NOT NULL DEFAULT 'Nothing Up Founders · Cohort 1',
            badge_tagline text NOT NULL DEFAULT 'Majority Australian-owned sovereign GPU pool · 0% equity non-profit grant',
            website_url text NOT NULL DEFAULT '/partners/compute',
            pool_aud double precision NOT NULL DEFAULT 100000.0,
            per_founder_monthly_aud double precision NOT NULL DEFAULT 500.0,
            active boolean NOT NULL DEFAULT true,
            is_default_founder_pool boolean NOT NULL DEFAULT false,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        ALTER TABLE public.dash_logins
            ADD COLUMN IF NOT EXISTS sponsor_pool_id text
            REFERENCES metasystem.s5_sponsor_pools(pool_id) ON DELETE SET NULL
        """
    )
    op.execute(
        """
        INSERT INTO metasystem.s5_sponsor_pools (
            pool_id, partner_name, operator, facility, city, state, country, cooling, pue,
            cohort_label, badge_tagline, website_url, pool_aud, per_founder_monthly_aud, active, is_default_founder_pool
        ) VALUES (
            'cohort-1-au-founding',
            'Founding Australian Compute Partner',
            'Australian-Owned Sovereign Metal',
            'Cohort 1 Sovereign AI Pool',
            'Melbourne / Sydney',
            'AU',
            'AU',
            'direct_liquid',
            1.15,
            'Nothing Up Founders · Cohort 1',
            'Majority Australian-owned sovereign GPU pool · A$500/mo per team · 0% equity',
            '/partners/compute',
            100000.0,
            500.0,
            true,
            true
        ) ON CONFLICT (pool_id) DO NOTHING
        """
    )

    # 4. Australian University & Cohort 1 intakes
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS metasystem.s4_university_intakes (
            id bigserial PRIMARY KEY,
            kind text NOT NULL,
            institution text NOT NULL,
            hub_or_faculty text NOT NULL DEFAULT '',
            state text NOT NULL DEFAULT '',
            contact_name text NOT NULL,
            contact_email text NOT NULL,
            course_or_project text NOT NULL DEFAULT '',
            cohort_size integer,
            notes text NOT NULL DEFAULT '',
            status text NOT NULL DEFAULT 'new',
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uni_intakes_kind_check CHECK (kind IN ('workshop', 'founder_team', 'startup_hub', 'research_corpus')),
            CONSTRAINT uni_intakes_status_check CHECK (status IN ('new', 'contacted', 'approved', 'declined'))
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS uni_intakes_status_idx "
        "ON metasystem.s4_university_intakes (status, created_at DESC)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS metasystem.s4_university_intakes")
    op.execute("ALTER TABLE public.dash_logins DROP COLUMN IF EXISTS sponsor_pool_id")
    op.execute("DROP TABLE IF EXISTS metasystem.s5_sponsor_pools")
    op.execute("DROP TABLE IF EXISTS fleet.au_dc_nodes")
    op.execute("DELETE FROM metasystem.s2_lanes WHERE lane = 'au-dc'")
    op.execute("DELETE FROM metasystem.s2_lane_defs WHERE lane = 'au-dc'")
    op.execute("ALTER TABLE metasystem.s2_lanes DROP CONSTRAINT IF EXISTS lane_known")
    op.execute(
        "ALTER TABLE metasystem.s2_lanes "
        "ADD CONSTRAINT lane_known CHECK (lane IN ('mac', 'vast'))"
    )
