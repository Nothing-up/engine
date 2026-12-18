"""Move the data-centre tables to their own schema and use a country enum.

`fleet.au_dc_*` encoded the country in the table name even though both tables
already carry a ``country`` column.  Move nodes, Slurm clusters and Slurm
leases into ``datacentre``, drop the ``au_dc_`` prefixes from tables, indexes
and constraints, and make ``country`` a ``public.country_code`` enum.

Every data-centre resource belongs to a partner organistion (``public.orgs``),
so the nullable ``org_id`` becomes NOT NULL.  Row-level security is left for
the access-control pass.

Revision ID: c2d3e4f5a6b7
Revises: b1c2d3e4f5a6
"""

from alembic import op

revision = "c2d3e4f5a6b7"
down_revision = "b1c2d3e4f5a6"
branch_labels = None
depends_on = None


_COUNTRIES = (
    "AE", "AL", "AR", "AT", "AU", "BE", "BG", "BH", "BN", "BR", "CA", "CH",
    "CL", "CN", "CZ", "DE", "DK", "EE", "EG", "ES", "FI", "FR", "GB", "GR",
    "HK", "HR", "HU", "ID", "IE", "IL", "IN", "IS", "IT", "JP", "KH", "KR",
    "KW", "LA", "LI", "LT", "LU", "LV", "ME", "MK", "MM", "MX", "MY", "NL",
    "NO", "NZ", "OM", "PE", "PG", "PH", "PL", "PT", "QA", "RO", "RU", "SA",
    "SE", "SG", "SI", "SK", "TH", "TR", "TW", "US", "VN", "ZA",
)

_TABLES = ("nodes", "slurm_clusters", "slurm_leases")


def upgrade() -> None:
    op.execute("CREATE SCHEMA datacentre")
    op.execute("ALTER TABLE fleet.au_dc_nodes SET SCHEMA datacentre")
    op.execute("ALTER TABLE fleet.au_dc_slurm_clusters SET SCHEMA datacentre")
    op.execute("ALTER TABLE fleet.au_dc_slurm_leases SET SCHEMA datacentre")
    op.execute("ALTER TABLE datacentre.au_dc_nodes RENAME TO nodes")
    op.execute("ALTER TABLE datacentre.au_dc_slurm_clusters RENAME TO slurm_clusters")
    op.execute("ALTER TABLE datacentre.au_dc_slurm_leases RENAME TO slurm_leases")

    # Strip au_dc_ from the constraints, then from any standalone indexes.
    op.execute(
        """
        DO $$
        DECLARE
            r record;
            tbl text;
            new_name text;
        BEGIN
            FOREACH tbl IN ARRAY ARRAY['nodes', 'slurm_clusters', 'slurm_leases'] LOOP
                FOR r IN
                    SELECT conname
                    FROM pg_constraint
                    WHERE conrelid = ('datacentre.' || tbl)::regclass
                      AND conname LIKE 'au_dc_%'
                LOOP
                    new_name := regexp_replace(r.conname, '^au_dc_', '');
                    EXECUTE format(
                        'ALTER TABLE datacentre.%I RENAME CONSTRAINT %I TO %I',
                        tbl, r.conname, new_name
                    );
                END LOOP;
            END LOOP;
        END $$;
        """
    )
    op.execute(
        """
        DO $$
        DECLARE
            r record;
            tbl text;
            new_name text;
        BEGIN
            FOREACH tbl IN ARRAY ARRAY['nodes', 'slurm_clusters', 'slurm_leases'] LOOP
                FOR r IN
                    SELECT indexname
                    FROM pg_indexes
                    WHERE schemaname = 'datacentre'
                      AND tablename = tbl
                      AND indexname LIKE 'au_dc_%'
                LOOP
                    new_name := regexp_replace(r.indexname, '^au_dc_', '');
                    EXECUTE format('ALTER INDEX datacentre.%I RENAME TO %I', r.indexname, new_name);
                END LOOP;
            END LOOP;
        END $$;
        """
    )

    labels = ", ".join(f"'{label}'" for label in _COUNTRIES)
    op.execute(f"CREATE TYPE public.country_code AS ENUM ({labels})")
    for table in ("nodes", "slurm_clusters"):
        op.execute(
            f"""
            ALTER TABLE datacentre.{table}
                ALTER COLUMN country DROP DEFAULT,
                ALTER COLUMN country TYPE public.country_code USING country::public.country_code,
                ALTER COLUMN country SET DEFAULT 'AU'::public.country_code
            """
        )
    op.execute("ALTER TABLE datacentre.nodes ALTER COLUMN org_id SET NOT NULL")
    op.execute("ALTER TABLE datacentre.slurm_clusters ALTER COLUMN org_id SET NOT NULL")


def downgrade() -> None:
    op.execute("ALTER TABLE datacentre.nodes ALTER COLUMN org_id DROP NOT NULL")
    op.execute("ALTER TABLE datacentre.slurm_clusters ALTER COLUMN org_id DROP NOT NULL")
    for table in ("nodes", "slurm_clusters"):
        op.execute(
            f"""
            ALTER TABLE datacentre.{table}
                ALTER COLUMN country DROP DEFAULT,
                ALTER COLUMN country TYPE text USING country::text,
                ALTER COLUMN country SET DEFAULT 'AU'
            """
        )
    op.execute("DROP TYPE public.country_code")

    op.execute(
        """
        DO $$
        DECLARE
            r record;
            tbl text;
        BEGIN
            FOREACH tbl IN ARRAY ARRAY['nodes', 'slurm_clusters', 'slurm_leases'] LOOP
                FOR r IN
                    SELECT conname
                    FROM pg_constraint
                    WHERE conrelid = ('datacentre.' || tbl)::regclass
                      AND conname NOT LIKE 'au_dc_%'
                LOOP
                    EXECUTE format(
                        'ALTER TABLE datacentre.%I RENAME CONSTRAINT %I TO %I',
                        tbl, r.conname, 'au_dc_' || r.conname
                    );
                END LOOP;
            END LOOP;
        END $$;
        """
    )
    op.execute(
        """
        DO $$
        DECLARE
            r record;
            tbl text;
        BEGIN
            FOREACH tbl IN ARRAY ARRAY['nodes', 'slurm_clusters', 'slurm_leases'] LOOP
                FOR r IN
                    SELECT indexname
                    FROM pg_indexes
                    WHERE schemaname = 'datacentre'
                      AND tablename = tbl
                      AND indexname NOT LIKE 'au_dc_%'
                LOOP
                    EXECUTE format(
                        'ALTER INDEX datacentre.%I RENAME TO %I',
                        r.indexname, 'au_dc_' || r.indexname
                    );
                END LOOP;
            END LOOP;
        END $$;
        """
    )

    op.execute("ALTER TABLE datacentre.nodes RENAME TO au_dc_nodes")
    op.execute("ALTER TABLE datacentre.slurm_clusters RENAME TO au_dc_slurm_clusters")
    op.execute("ALTER TABLE datacentre.slurm_leases RENAME TO au_dc_slurm_leases")
    op.execute("ALTER TABLE datacentre.au_dc_nodes SET SCHEMA fleet")
    op.execute("ALTER TABLE datacentre.au_dc_slurm_clusters SET SCHEMA fleet")
    op.execute("ALTER TABLE datacentre.au_dc_slurm_leases SET SCHEMA fleet")
    op.execute("DROP SCHEMA datacentre")
