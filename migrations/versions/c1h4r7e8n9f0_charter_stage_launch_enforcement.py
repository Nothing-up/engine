"""Charter enforcement: versioned stages, generated launch rows, immutable approvals.

Revision ID: c1h4r7e8n9f0
Revises: t7c8d9e0f1a2
Create Date: 2026-12-18 14:30:00.000000

The 18 December charter enforcement plan, step 2.  The existing charters remained editable
recipes; this migration makes a charter version's stages the launch input:

* a stage carries the model, optimiser, phases, data, evals, checkpoints, seed and (after the
  first) its parent checkpoint;
* only an approved version (not ``draft``) can be launched;
* ``fleet.create_launch_row`` is the only way to write a launch row.  A launch row is immutable
  and its content-addressed id is the run id used by a new ``fleet.runs`` row;
* existing runs are marked ``legacy``.  A new row may not be legacy and must reference an
  approved charter version and stage by foreign key;
* experiments/bake-off variants must carry a token cap and a spend cap;
* approved versions, their values, stages and launch rows cannot be edited or deleted.

This migration changes no existing run.  On a copy of the real shape it marks the historical
rows legacy and leaves them otherwise untouched.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "c1h4r7e8n9f0"
down_revision: str | Sequence[str] | None = "t7c8d9e0f1a2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


MUON_CHECK = r"""
((
  (optim->>'name') IS NULL
  OR (optim->>'name') NOT IN ('adamw+muon', 'muon')
  OR COALESCE((
    jsonb_typeof(optim->'muon') = 'object'
    AND jsonb_typeof(optim->'muon'->'lr') = 'number'
    AND jsonb_typeof(optim->'muon'->'momentum') = 'number'
    AND jsonb_typeof(optim->'muon'->'weight_decay') = 'number'
    AND jsonb_typeof(optim->'muon'->'decoupled_wd') = 'boolean'
    AND jsonb_typeof(optim->'muon'->'rms_match') = 'boolean'
  ), false)
)
AND (
  (optim->>'name') IN ('adamw+muon', 'muon')
  OR NOT (optim ? 'muon')
))
"""


def _execute_block(sql: str) -> None:
    op.execute(sql)


def upgrade() -> None:
    # ---------------------------------------------------------------- approval is immutable
    _execute_block(
        r"""
        CREATE OR REPLACE FUNCTION fleet.charter_version_guard() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN
                IF old.status <> 'draft' THEN
                    RAISE EXCEPTION 'charter % version % is approved and cannot be deleted', old.charter, old.version;
                END IF;
                RETURN old;
            END IF;
            IF old.status <> 'draft' THEN
                -- The only legal change to an approved version is retiring the current version when
                -- a new one is approved.  Everything else, values included, is an immutable fact.
                IF (to_jsonb(new) - 'status') IS DISTINCT FROM (to_jsonb(old) - 'status')
                   OR (new.status <> old.status AND NOT (old.status = 'current' AND new.status = 'retired')) THEN
                    RAISE EXCEPTION 'charter % version % is approved and cannot be edited', old.charter, old.version;
                END IF;
            END IF;
            RETURN new;
        END $$;

        DROP TRIGGER IF EXISTS charter_version_guard ON fleet.charter_versions;
        CREATE TRIGGER charter_version_guard
            BEFORE UPDATE OR DELETE ON fleet.charter_versions
            FOR EACH ROW EXECUTE FUNCTION fleet.charter_version_guard();
        """
    )
    _execute_block(
        r"""
        CREATE OR REPLACE FUNCTION fleet.charter_value_frozen() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF (SELECT status FROM fleet.charter_versions
                WHERE charter = old.charter AND version = old.version) <> 'draft' THEN
                IF TG_OP = 'DELETE' THEN
                    RAISE EXCEPTION 'charter % version % is approved: its values cannot be deleted', old.charter, old.version;
                END IF;
                RAISE EXCEPTION 'charter % version % is approved: its values cannot be edited; change a value in a new version',
                    old.charter, old.version;
            END IF;
            IF TG_OP = 'DELETE' THEN
                RETURN old;
            END IF;
            RETURN new;
        END $$;
        """
    )

    # ---------------------------------------------------------------- the charter's stages
    _execute_block(
        f"""
        CREATE TABLE IF NOT EXISTS fleet.charter_stages (
            charter text NOT NULL,
            version integer NOT NULL,
            ordinal integer NOT NULL,
            name text NOT NULL,
            seed integer NOT NULL DEFAULT 1,
            parent_checkpoint text,
            model jsonb NOT NULL,
            tokeniser jsonb NOT NULL DEFAULT '{{}}'::jsonb,
            optim jsonb NOT NULL,
            phases jsonb NOT NULL DEFAULT '[]'::jsonb,
            data jsonb NOT NULL DEFAULT '{{}}'::jsonb,
            eval jsonb NOT NULL DEFAULT '{{}}'::jsonb,
            checkpoint jsonb NOT NULL DEFAULT '{{}}'::jsonb,
            rl jsonb,
            PRIMARY KEY (charter, version, ordinal),
            UNIQUE (charter, version, name),
            FOREIGN KEY (charter, version) REFERENCES fleet.charter_versions (charter, version) ON DELETE RESTRICT,
            CHECK (ordinal >= 1),
            CHECK (btrim(name) <> ''),
            CHECK (seed >= 0),
            CHECK (parent_checkpoint IS NULL OR btrim(parent_checkpoint) <> ''),
            CHECK (ordinal = 1 OR parent_checkpoint IS NOT NULL),
            CHECK (jsonb_typeof(model) = 'object'),
            CHECK (jsonb_typeof(tokeniser) = 'object'),
            CHECK (jsonb_typeof(optim) = 'object'),
            CHECK (jsonb_typeof(phases) = 'array'),
            CHECK (jsonb_typeof(data) = 'object'),
            CHECK (jsonb_typeof(eval) = 'object'),
            CHECK (jsonb_typeof(checkpoint) = 'object'),
            CHECK (rl IS NULL OR jsonb_typeof(rl) = 'object'),
            CONSTRAINT charter_stages_muon_check CHECK {MUON_CHECK}
        )
        """
    )
    _execute_block(
        """
        CREATE INDEX IF NOT EXISTS charter_stages_version_idx
            ON fleet.charter_stages (charter, version);

        CREATE OR REPLACE FUNCTION fleet.charter_stage_guard() RETURNS trigger
        LANGUAGE plpgsql AS $$
        DECLARE
            st text;
        BEGIN
            IF TG_OP IN ('UPDATE', 'DELETE') THEN
                SELECT status INTO st FROM fleet.charter_versions
                    WHERE charter = old.charter AND version = old.version;
                IF st IS NOT NULL AND st <> 'draft' THEN
                    RAISE EXCEPTION 'charter % version % is approved: its stages cannot be edited',
                        old.charter, old.version;
                END IF;
            END IF;
            IF TG_OP IN ('UPDATE', 'INSERT') THEN
                SELECT status INTO st FROM fleet.charter_versions
                    WHERE charter = new.charter AND version = new.version;
                IF st IS NOT NULL AND st <> 'draft' THEN
                    RAISE EXCEPTION 'charter % version % is approved: its stages cannot be edited',
                        new.charter, new.version;
                END IF;
            END IF;
            IF TG_OP = 'DELETE' THEN
                RETURN old;
            END IF;
            RETURN new;
        END $$;

        DROP TRIGGER IF EXISTS charter_stage_guard ON fleet.charter_stages;
        CREATE TRIGGER charter_stage_guard
            BEFORE INSERT OR UPDATE OR DELETE ON fleet.charter_stages
            FOR EACH ROW EXECUTE FUNCTION fleet.charter_stage_guard();
        """
    )

    # ---------------------------------------------------------------- variant limits
    _execute_block(
        """
        ALTER TABLE fleet.charter_variants ADD COLUMN IF NOT EXISTS token_cap bigint;
        ALTER TABLE fleet.charter_variants ADD COLUMN IF NOT EXISTS spend_cap numeric(14,2);
        """
    )
    for name, definition in (
        ("charter_variants_token_cap_check", "token_cap IS NULL OR token_cap > 0"),
        ("charter_variants_spend_cap_check", "spend_cap IS NULL OR spend_cap > 0"),
    ):
        _execute_block(
            f"""
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = '{name}' AND conrelid = 'fleet.charter_variants'::regclass
                ) THEN
                    ALTER TABLE fleet.charter_variants ADD CONSTRAINT {name} CHECK ({definition});
                END IF;
            END $$;
            """
        )
    _execute_block(
        """
        CREATE OR REPLACE FUNCTION fleet.charter_variant_caps_required() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF new.kind IN ('experiment', 'hull_experiment', 'rigged')
               AND (new.token_cap IS NULL OR new.spend_cap IS NULL) THEN
                RAISE EXCEPTION 'an experimental charter variant must set both token_cap and spend_cap';
            END IF;
            RETURN new;
        END $$;

        DROP TRIGGER IF EXISTS charter_variant_caps_required ON fleet.charter_variants;
        CREATE TRIGGER charter_variant_caps_required
            BEFORE INSERT ON fleet.charter_variants
            FOR EACH ROW EXECUTE FUNCTION fleet.charter_variant_caps_required();
        """
    )

    # ---------------------------------------------------------------- launch rows
    _execute_block(
        """
        CREATE TABLE IF NOT EXISTS fleet.launch_rows (
            launch_id text PRIMARY KEY,
            run_id text NOT NULL UNIQUE,
            charter_key text NOT NULL,
            charter_version integer NOT NULL,
            stage integer NOT NULL,
            variant text NOT NULL DEFAULT 'base',
            seed integer NOT NULL,
            parent_checkpoint text,
            token_cap bigint,
            spend_cap numeric(14,2),
            spec jsonb NOT NULL,
            spec_sha1 text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            created_by text NOT NULL DEFAULT CURRENT_USER,
            FOREIGN KEY (charter_key, charter_version)
                REFERENCES fleet.charter_versions (charter, version) ON DELETE RESTRICT,
            FOREIGN KEY (charter_key, charter_version, stage)
                REFERENCES fleet.charter_stages (charter, version, ordinal) ON DELETE RESTRICT,
            CHECK (btrim(launch_id) <> ''),
            CHECK (btrim(run_id) <> ''),
            CHECK (seed >= 0),
            CHECK (jsonb_typeof(spec) = 'object')
        )
        """
    )
    _execute_block(
        """
        CREATE INDEX IF NOT EXISTS launch_rows_charter_stage_idx
            ON fleet.launch_rows (charter_key, charter_version, stage, variant, seed);

        CREATE OR REPLACE FUNCTION fleet.launch_row_guard() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP <> 'INSERT' THEN
                RAISE EXCEPTION 'launch rows are immutable: % is not allowed', TG_OP;
            END IF;
            IF current_setting('fleet.launch_row_writer', true) IS DISTINCT FROM 'create_launch_row' THEN
                RAISE EXCEPTION 'launch rows are created only by fleet.create_launch_row';
            END IF;
            RETURN new;
        END $$;

        DROP TRIGGER IF EXISTS launch_row_guard ON fleet.launch_rows;
        CREATE TRIGGER launch_row_guard
            BEFORE INSERT OR UPDATE OR DELETE ON fleet.launch_rows
            FOR EACH ROW EXECUTE FUNCTION fleet.launch_row_guard();
        """
    )

    # Write one nested JSON value, creating missing intermediates (jsonb_set does not create them).
    _execute_block(
        """
        CREATE OR REPLACE FUNCTION fleet.charter_set_json_path(doc jsonb, path text[], val jsonb)
        RETURNS jsonb LANGUAGE plpgsql IMMUTABLE AS $$
        DECLARE
            k text;
            child jsonb;
        BEGIN
            IF doc IS NULL OR jsonb_typeof(doc) <> 'object' THEN
                doc := '{}'::jsonb;
            END IF;
            IF path IS NULL OR coalesce(cardinality(path), 0) = 0 THEN
                RETURN val;
            END IF;
            k := path[1];
            IF cardinality(path) = 1 THEN
                RETURN jsonb_set(doc, ARRAY[k], val, true);
            END IF;
            child := coalesce(doc -> k, '{}'::jsonb);
            RETURN jsonb_set(doc, ARRAY[k], fleet.charter_set_json_path(child, path[2:], val), true);
        END $$;
        """
    )

    _execute_block(
        r"""
        CREATE OR REPLACE FUNCTION fleet.create_launch_row(
            p_charter text,
            p_version integer,
            p_stage integer,
            p_variant text,
            p_seed integer
        ) RETURNS SETOF fleet.launch_rows
        LANGUAGE plpgsql SECURITY DEFINER SET search_path = fleet, public AS $$
        DECLARE
            st fleet.charter_stages;
            v_row fleet.charter_variants;
            v_status text;
            variant_key text := coalesce(nullif(btrim(p_variant), ''), 'base');
            spec jsonb;
            item record;
            sp text;
            dpath text[];
            token_cap bigint;
            spend_cap numeric(14,2);
            launch_id text;
            spec_sha1 text;
            made text;
            existing fleet.launch_rows;
        BEGIN
            SELECT status INTO v_status FROM fleet.charter_versions
                WHERE charter = p_charter AND version = p_version;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'charter % has no version %', p_charter, p_version;
            END IF;
            IF v_status = 'draft' THEN
                RAISE EXCEPTION 'charter % version % is a draft: only an approved version can launch',
                    p_charter, p_version;
            END IF;
            SELECT * INTO st FROM fleet.charter_stages
                WHERE charter = p_charter AND version = p_version AND ordinal = p_stage;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'charter % version % has no stage %', p_charter, p_version, p_stage;
            END IF;

            spec := jsonb_build_object(
                'seed', st.seed,
                'model', st.model,
                'tokeniser', st.tokeniser,
                'optim', st.optim,
                'phases', st.phases,
                'data', st.data,
                'eval', st.eval,
                'checkpoint', st.checkpoint
            );
            IF st.rl IS NOT NULL THEN
                spec := spec || jsonb_build_object('rl', st.rl);
            END IF;

            IF variant_key <> 'base' THEN
                SELECT * INTO v_row FROM fleet.charter_variants
                    WHERE charter = p_charter AND key = variant_key;
                IF NOT FOUND THEN
                    RAISE EXCEPTION 'charter % has no variant %', p_charter, variant_key;
                END IF;
                IF v_row.version IS DISTINCT FROM p_version THEN
                    RAISE EXCEPTION 'variant % belongs to version %, not %',
                        variant_key, v_row.version, p_version;
                END IF;
                IF v_row.kind <> 'base'
                   AND (v_row.token_cap IS NULL OR v_row.spend_cap IS NULL) THEN
                    RAISE EXCEPTION 'variant % has no token cap or no spend cap', variant_key;
                END IF;
                IF p_seed IS NULL OR NOT (p_seed = ANY (v_row.seeds)) THEN
                    RAISE EXCEPTION 'seed % is not one of variant %''s seeds', p_seed, variant_key;
                END IF;
                token_cap := v_row.token_cap;
                spend_cap := v_row.spend_cap;
                FOR item IN SELECT key, value FROM jsonb_each(v_row.delta) LOOP
                    SELECT spec_path INTO sp FROM fleet.params WHERE key = item.key;
                    IF sp IS NULL OR btrim(sp) = '' THEN
                        RAISE EXCEPTION 'variant % sets % which has no spec path', variant_key, item.key;
                    END IF;
                    dpath := string_to_array(sp, '.');
                    IF jsonb_typeof(item.value) = 'null' THEN
                        spec := spec #- dpath;
                    ELSE
                        spec := fleet.charter_set_json_path(spec, dpath, item.value);
                    END IF;
                END LOOP;
            END IF;

            spec := jsonb_set(spec, '{seed}', to_jsonb(p_seed), true);
            spec := jsonb_set(spec, '{name}', to_jsonb(format(
                '%s@c%s-s%s-%s-s%s', p_charter, p_version, p_stage, variant_key, p_seed
            )), true);
            spec := jsonb_set(spec, '{ship}', to_jsonb(format(
                'The %s charter, version %s, stage %s%s',
                p_charter, p_version, p_stage,
                CASE WHEN variant_key = 'base' THEN '' ELSE ', variant ' || variant_key END
            )), true);
            IF st.ordinal > 1 THEN
                spec := jsonb_set(spec, '{seeded_from}', jsonb_build_object('run', st.parent_checkpoint), true);
            END IF;
            spec := jsonb_set(spec, '{chartered}', jsonb_build_object(
                'size', p_charter,
                'version', p_version,
                'stage', p_stage,
                'arm', variant_key,
                'variant', variant_key,
                'seed', p_seed
            ), true);

            -- The id is content-addressed from the complete generated spec before the launch id
            -- itself is inserted.  Every charter value, stage setting and seed therefore moves it.
            made := substr(encode(sha256(convert_to(spec::text, 'UTF8')), 'hex'), 1, 40);
            spec := jsonb_set(spec, '{chartered,launch_id}', to_jsonb(made), true);
            spec_sha1 := encode(sha256(convert_to(spec::text, 'UTF8')), 'hex');

            SELECT * INTO existing FROM fleet.launch_rows WHERE fleet.launch_rows.launch_id = made;
            IF FOUND THEN
                RETURN QUERY SELECT * FROM fleet.launch_rows
                    WHERE fleet.launch_rows.launch_id = made;
                RETURN;
            END IF;

            PERFORM set_config('fleet.launch_row_writer', 'create_launch_row', true);
            INSERT INTO fleet.launch_rows (
                launch_id, run_id, charter_key, charter_version, stage, variant, seed,
                parent_checkpoint, token_cap, spend_cap, spec, spec_sha1
            ) VALUES (
                made, made, p_charter, p_version, p_stage, variant_key, p_seed,
                CASE WHEN st.ordinal > 1 THEN st.parent_checkpoint ELSE NULL END,
                token_cap, spend_cap, spec, spec_sha1
            );
            PERFORM set_config('fleet.launch_row_writer', '', true);

            RETURN QUERY SELECT * FROM fleet.launch_rows
                WHERE fleet.launch_rows.launch_id = made;
        END $$;
        """
    )

    # ---------------------------------------------------------------- runs: legacy vs launch-bound
    _execute_block(
        """
        ALTER TABLE fleet.runs ADD COLUMN IF NOT EXISTS charter_stage integer;
        ALTER TABLE fleet.runs ADD COLUMN IF NOT EXISTS launch_id text;
        ALTER TABLE fleet.runs ADD COLUMN IF NOT EXISTS legacy boolean NOT NULL DEFAULT false;
        UPDATE fleet.runs SET legacy = true WHERE legacy = false;
        ALTER TABLE fleet.runs ALTER COLUMN legacy SET DEFAULT false;
        """
    )
    for name, sql in (
        (
            "runs_stage_fkey",
            "ALTER TABLE fleet.runs ADD CONSTRAINT runs_stage_fkey "
            "FOREIGN KEY (charter_key, charter_version, charter_stage) "
            "REFERENCES fleet.charter_stages (charter, version, ordinal) ON DELETE RESTRICT",
        ),
        (
            "runs_launch_fkey",
            "ALTER TABLE fleet.runs ADD CONSTRAINT runs_launch_fkey "
            "FOREIGN KEY (launch_id) REFERENCES fleet.launch_rows (launch_id) ON DELETE RESTRICT",
        ),
        (
            "runs_new_launch_required",
            "ALTER TABLE fleet.runs ADD CONSTRAINT runs_new_launch_required "
            "CHECK (legacy OR (charter_key IS NOT NULL AND charter_version IS NOT NULL "
            "AND charter_stage IS NOT NULL AND launch_id IS NOT NULL))",
        ),
    ):
        _execute_block(
            f"""
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = '{name}' AND conrelid = 'fleet.runs'::regclass
                ) THEN
                    {sql};
                END IF;
            END $$;
            """
        )
    _execute_block(
        """
        CREATE INDEX IF NOT EXISTS runs_launch_idx ON fleet.runs (launch_id);

        CREATE OR REPLACE FUNCTION fleet.runs_charter_insert_guard() RETURNS trigger
        LANGUAGE plpgsql AS $$
        DECLARE
            prior_legacy boolean;
            launch_charter text;
            launch_version integer;
            launch_stage integer;
        BEGIN
            -- put_run upserts a run row on every heartbeat.  A legacy row being updated keeps its
            -- historical status; this is not a new legacy run.
            SELECT legacy INTO prior_legacy FROM fleet.runs WHERE run_id = new.run_id;
            IF FOUND THEN
                new.legacy := prior_legacy;
                RETURN new;
            END IF;
            IF new.legacy THEN
                RAISE EXCEPTION 'a new run cannot be marked legacy';
            END IF;
            IF new.launch_id IS NOT NULL THEN
                SELECT charter_key, charter_version, stage
                    INTO launch_charter, launch_version, launch_stage
                    FROM fleet.launch_rows WHERE launch_id = new.launch_id;
                IF NOT FOUND THEN
                    RAISE EXCEPTION 'run % names a launch row that does not exist', new.run_id;
                END IF;
                IF new.charter_key IS DISTINCT FROM launch_charter
                   OR new.charter_version IS DISTINCT FROM launch_version
                   OR new.charter_stage IS DISTINCT FROM launch_stage THEN
                    RAISE EXCEPTION 'run % does not match its launch row', new.run_id;
                END IF;
                IF EXISTS (
                    SELECT 1 FROM fleet.charter_versions
                    WHERE charter = new.charter_key AND version = new.charter_version
                      AND status = 'draft'
                ) THEN
                    RAISE EXCEPTION 'run % names a draft charter version', new.run_id;
                END IF;
            END IF;
            RETURN new;
        END $$;

        DROP TRIGGER IF EXISTS runs_charter_insert_guard ON fleet.runs;
        CREATE TRIGGER runs_charter_insert_guard
            BEFORE INSERT ON fleet.runs
            FOR EACH ROW EXECUTE FUNCTION fleet.runs_charter_insert_guard();

        CREATE OR REPLACE FUNCTION fleet.runs_legacy_guard() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF new.legacy IS DISTINCT FROM old.legacy THEN
                RAISE EXCEPTION 'a run''s legacy flag cannot be changed';
            END IF;
            RETURN new;
        END $$;

        DROP TRIGGER IF EXISTS runs_legacy_guard ON fleet.runs;
        CREATE TRIGGER runs_legacy_guard
            BEFORE UPDATE OF legacy ON fleet.runs
            FOR EACH ROW EXECUTE FUNCTION fleet.runs_legacy_guard();
        """
    )

    # ---------------------------------------------------------------- privileges where the roles exist
    # The runtime role is thorp_app on Azure; the coordinator has historically used the same
    # connection.  Revoking ordinary DML makes create_launch_row the only DML path; a table
    # owner can still ALTER/disable a trigger, which is why the coordinator should connect as a
    # non-owner role (documented in the migration plan).  The trigger also blocks owner DML.
    _execute_block(
        """
        REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON fleet.launch_rows FROM PUBLIC;
        DO $$
        DECLARE
            r text;
        BEGIN
            FOREACH r IN ARRAY ARRAY['thorp_app', 'thorp_coordinator'] LOOP
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
                    EXECUTE format('REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON fleet.launch_rows FROM %I', r);
                    EXECUTE format('GRANT SELECT ON fleet.launch_rows TO %I', r);
                    EXECUTE format('GRANT EXECUTE ON FUNCTION fleet.create_launch_row(text, integer, integer, text, integer) TO %I', r);
                END IF;
            END LOOP;
        END $$;
        """
    )


def downgrade() -> None:
    # This migration is deliberately hard to reverse: dropping the audit trail is not a normal
    # operation.  It exists for local scratch databases built by tests and for development.
    _execute_block(
        """
        DROP TRIGGER IF EXISTS runs_legacy_guard ON fleet.runs;
        DROP TRIGGER IF EXISTS runs_charter_insert_guard ON fleet.runs;
        ALTER TABLE fleet.runs DROP CONSTRAINT IF EXISTS runs_new_launch_required;
        ALTER TABLE fleet.runs DROP CONSTRAINT IF EXISTS runs_launch_fkey;
        ALTER TABLE fleet.runs DROP CONSTRAINT IF EXISTS runs_stage_fkey;
        DROP INDEX IF EXISTS fleet.runs_launch_idx;
        ALTER TABLE fleet.runs DROP COLUMN IF EXISTS legacy;
        ALTER TABLE fleet.runs DROP COLUMN IF EXISTS launch_id;
        ALTER TABLE fleet.runs DROP COLUMN IF EXISTS charter_stage;
        DROP FUNCTION IF EXISTS fleet.runs_charter_insert_guard();
        DROP FUNCTION IF EXISTS fleet.runs_legacy_guard();
        DROP TABLE IF EXISTS fleet.launch_rows;
        DROP FUNCTION IF EXISTS fleet.create_launch_row(text, integer, integer, text, integer);
        DROP FUNCTION IF EXISTS fleet.charter_set_json_path(jsonb, text[], jsonb);
        DROP TRIGGER IF EXISTS charter_variant_caps_required ON fleet.charter_variants;
        DROP FUNCTION IF EXISTS fleet.charter_variant_caps_required();
        ALTER TABLE fleet.charter_variants DROP CONSTRAINT IF EXISTS charter_variants_token_cap_check;
        ALTER TABLE fleet.charter_variants DROP CONSTRAINT IF EXISTS charter_variants_spend_cap_check;
        ALTER TABLE fleet.charter_variants DROP COLUMN IF EXISTS spend_cap;
        ALTER TABLE fleet.charter_variants DROP COLUMN IF EXISTS token_cap;
        DROP TRIGGER IF EXISTS charter_stage_guard ON fleet.charter_stages;
        DROP TABLE IF EXISTS fleet.charter_stages;
        DROP FUNCTION IF EXISTS fleet.charter_stage_guard();
        DROP TRIGGER IF EXISTS charter_version_guard ON fleet.charter_versions;
        DROP FUNCTION IF EXISTS fleet.charter_version_guard();
        """
    )
