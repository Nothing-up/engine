"""Australian sovereign DC Slurm clusters (Mode A push & Mode B outbound bridge) and lease queue.

Revision ID: p3c4d5e6f7a8
Revises: o2x7v8r9w0p1
Create Date: 2026-12-14 18:30:00.000000

1. Creates `fleet.au_dc_slurm_clusters` for Australian data-centre Slurm scavenger partitions
   supporting Mode A (`mode_a_ssh` login-node SSH, `mode_a_rest` `slurmrestd` REST API) and
   Mode B (`mode_b_bridge` outbound-only pull bridge with zero inbound firewall holes).
2. Creates `fleet.au_dc_slurm_leases` for tracking Mode A submitted voyages and Mode B
   bridge-leased `au-only` training runs, including `sacct` GPU-hours and energy metering.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "p3c4d5e6f7a8"
down_revision: str | Sequence[str] | None = "o2x7v8r9w0p1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS fleet.au_dc_slurm_clusters (
            cluster_id text PRIMARY KEY,
            provider_id text NOT NULL DEFAULT 'au-dc',
            org_id uuid REFERENCES public.orgs(id) ON DELETE SET NULL,
            operator text NOT NULL,
            facility text NOT NULL,
            city text NOT NULL DEFAULT 'Melbourne',
            state text NOT NULL DEFAULT 'VIC',
            country text NOT NULL DEFAULT 'AU',
            mode text NOT NULL DEFAULT 'mode_b_bridge',
            login_host text,
            ssh_port integer NOT NULL DEFAULT 22,
            ssh_user text NOT NULL DEFAULT 'nothingup',
            ssh_key_path text,
            rest_url text,
            rest_api_version text NOT NULL DEFAULT 'v0.0.41',
            rest_token_env text,
            slurm_user text NOT NULL DEFAULT 'nothingup',
            partition text NOT NULL DEFAULT 'nothingup-idle',
            account text NOT NULL DEFAULT 'nothingup',
            qos text,
            container_runtime text NOT NULL DEFAULT 'pyxis',
            container_image text NOT NULL DEFAULT 'ghcr.io/demitonapp/thorp-box:latest',
            gpu_model text NOT NULL,
            gpu_count integer NOT NULL DEFAULT 8,
            gpus_idle integer NOT NULL DEFAULT 0,
            gpus_active integer NOT NULL DEFAULT 0,
            vram_gb integer NOT NULL DEFAULT 80,
            grace_time_s integer NOT NULL DEFAULT 90,
            max_walltime_hours double precision NOT NULL DEFAULT 12.0,
            dph_aud double precision NOT NULL DEFAULT 0.0,
            dph_usd double precision NOT NULL DEFAULT 0.0,
            cooling text NOT NULL DEFAULT 'direct_liquid',
            pue double precision,
            object_store_uri text,
            nem_region text,
            status text NOT NULL DEFAULT 'online',
            last_heartbeat_at timestamptz,
            bridge_version text,
            gpu_hours_month double precision NOT NULL DEFAULT 0.0,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT au_dc_slurm_mode_check CHECK (mode IN ('mode_a_ssh', 'mode_a_rest', 'mode_b_bridge')),
            CONSTRAINT au_dc_slurm_runtime_check CHECK (container_runtime IN ('pyxis', 'apptainer', 'singularity', 'docker', 'bare')),
            CONSTRAINT au_dc_slurm_status_check CHECK (status IN ('online', 'draining', 'offline')),
            CONSTRAINT au_dc_slurm_gpu_count_pos CHECK (gpu_count >= 1),
            CONSTRAINT au_dc_slurm_grace_nonneg CHECK (grace_time_s >= 0)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS au_dc_slurm_clusters_status_idx "
        "ON fleet.au_dc_slurm_clusters (status, mode, gpu_model)"
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS fleet.au_dc_slurm_leases (
            lease_id text PRIMARY KEY,
            cluster_id text REFERENCES fleet.au_dc_slurm_clusters(cluster_id) ON DELETE CASCADE,
            run_id text NOT NULL,
            spec_json text NOT NULL,
            mode text NOT NULL DEFAULT 'mode_b_bridge',
            slurm_job_id text,
            requested_gpus integer NOT NULL DEFAULT 1,
            gpu_model_filter text,
            status text NOT NULL DEFAULT 'queued',
            owner_username text,
            exit_code text,
            elapsed_seconds double precision NOT NULL DEFAULT 0.0,
            gpu_hours double precision NOT NULL DEFAULT 0.0,
            consumed_energy_joules double precision,
            progress_json text,
            error text,
            leased_at timestamptz,
            started_at timestamptz,
            ended_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT au_dc_slurm_leases_mode_check CHECK (mode IN ('mode_a_ssh', 'mode_a_rest', 'mode_b_bridge')),
            CONSTRAINT au_dc_slurm_leases_status_check CHECK (
                status IN ('queued', 'leased', 'submitted', 'running', 'completed', 'preempted', 'failed', 'cancelled')
            ),
            CONSTRAINT au_dc_slurm_leases_gpus_pos CHECK (requested_gpus >= 1)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS au_dc_slurm_leases_status_idx "
        "ON fleet.au_dc_slurm_leases (status, cluster_id, created_at ASC)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS au_dc_slurm_leases_run_idx "
        "ON fleet.au_dc_slurm_leases (run_id, created_at DESC)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS fleet.au_dc_slurm_leases")
    op.execute("DROP TABLE IF EXISTS fleet.au_dc_slurm_clusters")
