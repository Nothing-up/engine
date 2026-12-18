"""Fold fleet.ship_classes into fleet.models.

The four ship classes are already 1:1 with the four kind='ship' rows in fleet.models. Their
fields (class id, size, defaults, basis, visibility) move onto those rows; title is models.name
and slug is class_id. ship_bases.class_id now references fleet.models.class_id, and the
model-variants trigger joins through models instead of ship_classes.

Revision ID: f1e2d3c4b5a6
Revises: f0e1d2c3b4a5
"""

from alembic import op

revision = "f1e2d3c4b5a6"
down_revision = "f0e1d2c3b4a5"
branch_labels = None
depends_on = None

OLD_VARIANT_CHECK = r"""CREATE OR REPLACE FUNCTION fleet.model_variants_check_ship_base()
 RETURNS trigger
 LANGUAGE plpgsql
AS $function$
            DECLARE
                v_kind text;
                v_base_model_key text;
                v_base_track text;
            BEGIN
                SELECT kind INTO v_kind FROM fleet.models WHERE model_key = NEW.model_key;
                IF v_kind = 'outside' AND NEW.ship_base_id IS NOT NULL THEN
                    RAISE EXCEPTION 'outside model variant % cannot reference fleet.ship_bases (%)', NEW.variant_key, NEW.ship_base_id;
                END IF;
                IF NEW.ship_base_id IS NOT NULL THEN
                    SELECT sc.model_key, sb.licence_track
                      INTO v_base_model_key, v_base_track
                      FROM fleet.ship_bases sb
                      JOIN fleet.ship_classes sc ON sc.id = sb.class_id
                     WHERE sb.id = NEW.ship_base_id;
                    IF v_base_model_key IS DISTINCT FROM NEW.model_key THEN
                        RAISE EXCEPTION 'model_variant % (model_key=%) cannot bind to ship_base % (model_key=%)',
                            NEW.variant_key, NEW.model_key, NEW.ship_base_id, v_base_model_key;
                    END IF;
                    IF NEW.licence_track = 'commercial' AND v_base_track <> 'commercial' THEN
                        RAISE EXCEPTION 'commercial model_variant % cannot branch from non-commercial ship_base % (track=%)',
                            NEW.variant_key, NEW.ship_base_id, v_base_track;
                    END IF;
                    IF NEW.licence_track IS NULL THEN
                        NEW.licence_track := v_base_track;
                    END IF;
                END IF;
                RETURN NEW;
            END $function$

"""
NEW_VARIANT_CHECK = r"""CREATE OR REPLACE FUNCTION fleet.model_variants_check_ship_base()
 RETURNS trigger
 LANGUAGE plpgsql
AS $function$
            DECLARE
                v_kind text;
                v_base_model_key text;
                v_base_track text;
            BEGIN
                SELECT kind INTO v_kind FROM fleet.models WHERE model_key = NEW.model_key;
                IF v_kind = 'outside' AND NEW.ship_base_id IS NOT NULL THEN
                    RAISE EXCEPTION 'outside model variant % cannot reference fleet.ship_bases (%)', NEW.variant_key, NEW.ship_base_id;
                END IF;
                IF NEW.ship_base_id IS NOT NULL THEN
                    SELECT sc.model_key, sb.licence_track
                      INTO v_base_model_key, v_base_track
                      FROM fleet.ship_bases sb
                      JOIN fleet.models sc ON sc.class_id = sb.class_id AND sc.kind = 'ship'
                     WHERE sb.id = NEW.ship_base_id;
                    IF v_base_model_key IS DISTINCT FROM NEW.model_key THEN
                        RAISE EXCEPTION 'model_variant % (model_key=%) cannot bind to ship_base % (model_key=%)',
                            NEW.variant_key, NEW.model_key, NEW.ship_base_id, v_base_model_key;
                    END IF;
                    IF NEW.licence_track = 'commercial' AND v_base_track <> 'commercial' THEN
                        RAISE EXCEPTION 'commercial model_variant % cannot branch from non-commercial ship_base % (track=%)',
                            NEW.variant_key, NEW.ship_base_id, v_base_track;
                    END IF;
                    IF NEW.licence_track IS NULL THEN
                        NEW.licence_track := v_base_track;
                    END IF;
                END IF;
                RETURN NEW;
            END $function$

"""


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE fleet.models
            ADD COLUMN class_id text,
            ADD COLUMN size text,
            ADD COLUMN defaults jsonb,
            ADD COLUMN basis jsonb,
            ADD COLUMN visibility text
        """
    )
    op.execute(
        """
        UPDATE fleet.models m
        SET class_id = sc.id,
            size = sc.size,
            defaults = sc.defaults,
            basis = sc.basis,
            visibility = sc.visibility
        FROM fleet.ship_classes sc
        WHERE m.model_key = sc.model_key AND m.kind = 'ship'
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            IF (SELECT count(*) FROM fleet.models WHERE class_id IS NOT NULL)
               <> (SELECT count(*) FROM fleet.ship_classes) THEN
                RAISE EXCEPTION 'not every ship class mapped to a fleet.models row';
            END IF;
        END $$;
        """
    )
    op.execute("ALTER TABLE fleet.models ADD CONSTRAINT models_class_id_key UNIQUE (class_id)")
    op.execute(
        "ALTER TABLE fleet.models ADD CONSTRAINT models_class_only_ships "
        "CHECK (class_id IS NULL OR kind = 'ship')"
    )
    op.execute(
        "ALTER TABLE fleet.models ADD CONSTRAINT models_visibility_check "
        "CHECK (visibility IS NULL OR visibility IN ('public','unlisted'))"
    )
    op.execute(NEW_VARIANT_CHECK)
    op.execute("ALTER TABLE fleet.ship_bases DROP CONSTRAINT ship_bases_class_id_fkey")
    op.execute(
        "ALTER TABLE fleet.ship_bases ADD CONSTRAINT ship_bases_class_id_fkey "
        "FOREIGN KEY (class_id) REFERENCES fleet.models(class_id) ON DELETE CASCADE"
    )
    op.execute("DROP TABLE fleet.ship_classes")


def downgrade() -> None:
    op.execute(
        """
        CREATE TABLE fleet.ship_classes (
            id text NOT NULL,
            model_key text,
            title text NOT NULL,
            size text NOT NULL,
            slug text NOT NULL,
            defaults jsonb NOT NULL DEFAULT '{}'::jsonb,
            basis jsonb NOT NULL DEFAULT '{}'::jsonb,
            visibility text NOT NULL DEFAULT 'public',
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT ship_classes_pkey PRIMARY KEY (id),
            CONSTRAINT ship_classes_model_key_key UNIQUE (model_key),
            CONSTRAINT ship_classes_slug_key UNIQUE (slug),
            CONSTRAINT ship_classes_model_key_fkey FOREIGN KEY (model_key)
                REFERENCES fleet.models(model_key) ON DELETE SET NULL,
            CONSTRAINT ship_classes_id_check CHECK (id ~ '^[a-z0-9-]{2,48}$'),
            CONSTRAINT ship_classes_visibility_check CHECK (visibility IN ('public','unlisted'))
        )
        """
    )
    op.execute(
        """
        INSERT INTO fleet.ship_classes
            (id, model_key, title, size, slug, defaults, basis, visibility, created_at)
        SELECT class_id, model_key, name, size, class_id, defaults, basis, visibility, created_at
        FROM fleet.models
        WHERE class_id IS NOT NULL
        """
    )
    op.execute("ALTER TABLE fleet.ship_bases DROP CONSTRAINT ship_bases_class_id_fkey")
    op.execute(
        "ALTER TABLE fleet.ship_bases ADD CONSTRAINT ship_bases_class_id_fkey "
        "FOREIGN KEY (class_id) REFERENCES fleet.ship_classes(id) ON DELETE CASCADE"
    )
    op.execute(OLD_VARIANT_CHECK)
    op.execute("ALTER TABLE fleet.models DROP CONSTRAINT models_class_id_key")
    op.execute("ALTER TABLE fleet.models DROP CONSTRAINT models_class_only_ships")
    op.execute("ALTER TABLE fleet.models DROP CONSTRAINT models_visibility_check")
    op.execute(
        """
        ALTER TABLE fleet.models
            DROP COLUMN class_id,
            DROP COLUMN size,
            DROP COLUMN defaults,
            DROP COLUMN basis,
            DROP COLUMN visibility
        """
    )
