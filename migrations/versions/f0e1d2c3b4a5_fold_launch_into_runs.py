"""Fold fleet.launch_rows and fleet.launch_charters into fleet.runs.

A launch row's fields move onto the run it created: the immutable spec, hash, seed, variant,
parent checkpoint, caps and authorship become columns on fleet.runs. The launch id stays the run id
and becomes unique on the run. Triggers guard the launch fields, while status/metrics may still be
updated by the heartbeat.

fleet.launch_charters (expedition version -> per-size charter version) is retired; the charter
version a size most recently sailed is read from the latest fleet.runs row for that size.

Revision ID: f0e1d2c3b4a5
Revises: a6b7c8d9e0f1
"""

from alembic import op

revision = "f0e1d2c3b4a5"
down_revision = "a6b7c8d9e0f1"
branch_labels = None
depends_on = None


NEW_CREATE_LAUNCH_ROW = r"""CREATE OR REPLACE FUNCTION fleet.create_launch_row(p_charter text, p_version integer, p_stage integer, p_variant text, p_seed integer)
 RETURNS SETOF fleet.runs
 LANGUAGE plpgsql
 SECURITY DEFINER
 SET search_path TO 'fleet', 'public'
AS $function$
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
            existing fleet.runs;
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
                spec := jsonb_set(spec, '{seeded_from}', fleet.charter_parent_ref(p_charter, p_version, st.parent_checkpoint), true);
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

            SELECT * INTO existing FROM fleet.runs WHERE fleet.runs.launch_id = made;
            IF FOUND THEN
                RETURN QUERY SELECT * FROM fleet.runs
                    WHERE fleet.runs.launch_id = made;
                RETURN;
            END IF;

            PERFORM set_config('fleet.launch_row_writer', 'create_launch_row', true);
            INSERT INTO fleet.runs (
                run_id, launch_id, charter_key, charter_version, charter_stage,
                variant, seed, parent_checkpoint, token_cap, spend_cap,
                spec, spec_sha1, name, ship, spec_json
            ) VALUES (
                made, made, p_charter, p_version, p_stage,
                variant_key, p_seed,
                CASE WHEN st.ordinal > 1 THEN st.parent_checkpoint ELSE NULL END,
                token_cap, spend_cap, spec, spec_sha1,
                spec ->> 'name', spec ->> 'ship', spec::text
            );
            PERFORM set_config('fleet.launch_row_writer', '', true);

            RETURN QUERY SELECT * FROM fleet.runs
                WHERE fleet.runs.launch_id = made;
        END $function$

"""

NEW_INSERT_GUARD = r"""CREATE OR REPLACE FUNCTION fleet.runs_charter_insert_guard() RETURNS trigger
LANGUAGE plpgsql AS $guard$
DECLARE
    prior_legacy boolean;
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
    IF current_setting('fleet.launch_row_writer', true) IS DISTINCT FROM 'create_launch_row' THEN
        RAISE EXCEPTION 'a new run must be launched from fleet.create_launch_row (runs_new_launch_required)';
    END IF;
    IF new.launch_id IS DISTINCT FROM new.run_id THEN
        RAISE EXCEPTION 'run % must carry launch_id = run_id', new.run_id;
    END IF;
    IF EXISTS (
        SELECT 1 FROM fleet.charter_versions
        WHERE charter = new.charter_key AND version = new.charter_version
          AND status = 'draft'
    ) THEN
        RAISE EXCEPTION 'run % names a draft charter version', new.run_id;
    END IF;
    RETURN new;
END $guard$;"""

NEW_LAUNCH_GUARD = r"""CREATE OR REPLACE FUNCTION fleet.runs_launch_guard() RETURNS trigger
LANGUAGE plpgsql AS $guard$
BEGIN
    IF TG_OP = 'DELETE' THEN
        IF old.launch_id IS NOT NULL THEN
            RAISE EXCEPTION 'launch rows are immutable: DELETE is not allowed';
        END IF;
        RETURN old;
    END IF;
    IF old.launch_id IS NOT NULL AND (
        new.launch_id IS DISTINCT FROM old.launch_id
        OR new.charter_key IS DISTINCT FROM old.charter_key
        OR new.charter_version IS DISTINCT FROM old.charter_version
        OR new.charter_stage IS DISTINCT FROM old.charter_stage
        OR new.variant IS DISTINCT FROM old.variant
        OR new.seed IS DISTINCT FROM old.seed
        OR new.parent_checkpoint IS DISTINCT FROM old.parent_checkpoint
        OR new.token_cap IS DISTINCT FROM old.token_cap
        OR new.spend_cap IS DISTINCT FROM old.spend_cap
        OR new.spec IS DISTINCT FROM old.spec
        OR new.spec_sha1 IS DISTINCT FROM old.spec_sha1
        OR new.created_at IS DISTINCT FROM old.created_at
        OR new.created_by IS DISTINCT FROM old.created_by
    ) THEN
        RAISE EXCEPTION 'launch rows are immutable: launch fields cannot be changed';
    END IF;
    RETURN new;
END $guard$;

DROP TRIGGER IF EXISTS runs_launch_guard ON fleet.runs;
CREATE TRIGGER runs_launch_guard
    BEFORE UPDATE OR DELETE ON fleet.runs
    FOR EACH ROW EXECUTE FUNCTION fleet.runs_launch_guard();"""

OLD_CREATE_LAUNCH_ROW = r"""CREATE OR REPLACE FUNCTION fleet.create_launch_row(p_charter text, p_version integer, p_stage integer, p_variant text, p_seed integer)
 RETURNS SETOF fleet.launch_rows
 LANGUAGE plpgsql
 SECURITY DEFINER
 SET search_path TO 'fleet', 'public'
AS $function$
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
                spec := jsonb_set(spec, '{seeded_from}', fleet.charter_parent_ref(p_charter, p_version, st.parent_checkpoint), true);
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
        END $function$

"""

OLD_INSERT_GUARD = r"""CREATE OR REPLACE FUNCTION fleet.runs_charter_insert_guard()
 RETURNS trigger
 LANGUAGE plpgsql
AS $function$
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
        END $function$

"""

OLD_LAUNCH_GUARD = r"""CREATE OR REPLACE FUNCTION fleet.launch_row_guard()
 RETURNS trigger
 LANGUAGE plpgsql
AS $function$
        BEGIN
            IF TG_OP <> 'INSERT' THEN
                RAISE EXCEPTION 'launch rows are immutable: % is not allowed', TG_OP;
            END IF;
            IF current_setting('fleet.launch_row_writer', true) IS DISTINCT FROM 'create_launch_row' THEN
                RAISE EXCEPTION 'launch rows are created only by fleet.create_launch_row';
            END IF;
            RETURN new;
        END $function$

"""



def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE fleet.runs
            ADD COLUMN variant text,
            ADD COLUMN seed integer,
            ADD COLUMN parent_checkpoint text,
            ADD COLUMN token_cap bigint,
            ADD COLUMN spend_cap numeric(14,2),
            ADD COLUMN spec jsonb,
            ADD COLUMN spec_sha1 text,
            ADD COLUMN created_at timestamp with time zone,
            ADD COLUMN created_by text
        """
    )
    op.execute(
        "ALTER TABLE fleet.runs ALTER COLUMN variant SET DEFAULT 'base', "
        "ALTER COLUMN created_at SET DEFAULT now(), "
        "ALTER COLUMN created_by SET DEFAULT CURRENT_USER"
    )
    op.execute(
        """
        UPDATE fleet.runs r
        SET launch_id = lr.launch_id,
            charter_key = lr.charter_key,
            charter_version = lr.charter_version,
            charter_stage = lr.stage,
            variant = lr.variant,
            seed = lr.seed,
            parent_checkpoint = lr.parent_checkpoint,
            token_cap = lr.token_cap,
            spend_cap = lr.spend_cap,
            spec = lr.spec,
            spec_sha1 = lr.spec_sha1,
            created_at = lr.created_at,
            created_by = lr.created_by
        FROM fleet.launch_rows lr
        WHERE r.run_id = lr.run_id
        """
    )
    op.execute(
        """
        INSERT INTO fleet.runs (
            run_id, launch_id, charter_key, charter_version, charter_stage,
            variant, seed, parent_checkpoint, token_cap, spend_cap,
            spec, spec_sha1, created_at, created_by, name, ship, spec_json
        )
        SELECT lr.run_id, lr.launch_id, lr.charter_key, lr.charter_version, lr.stage,
               lr.variant, lr.seed, lr.parent_checkpoint, lr.token_cap, lr.spend_cap,
               lr.spec, lr.spec_sha1, lr.created_at, lr.created_by,
               lr.spec ->> 'name', lr.spec ->> 'ship', lr.spec::text
        FROM fleet.launch_rows lr
        WHERE NOT EXISTS (SELECT 1 FROM fleet.runs r WHERE r.run_id = lr.run_id)
        """
    )
    op.execute("ALTER TABLE fleet.runs DROP CONSTRAINT runs_launch_fkey")
    op.execute("DROP FUNCTION fleet.create_launch_row(text, integer, integer, text, integer)")
    op.execute("DROP TABLE fleet.launch_rows")
    op.execute("DROP FUNCTION fleet.launch_row_guard()")
    op.execute("DROP TABLE fleet.launch_charters")
    op.execute(NEW_INSERT_GUARD)
    op.execute(NEW_LAUNCH_GUARD)
    op.execute(NEW_CREATE_LAUNCH_ROW)
    op.execute(
        "CREATE UNIQUE INDEX runs_launch_id_key ON fleet.runs (launch_id) "
        "WHERE launch_id IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX runs_charter_stage_idx ON fleet.runs "
        "(charter_key, charter_version, charter_stage, variant, seed)"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS runs_launch_guard ON fleet.runs")
    op.execute("DROP FUNCTION IF EXISTS fleet.runs_launch_guard()")
    op.execute("DROP INDEX IF EXISTS fleet.runs_launch_id_key")
    op.execute("DROP INDEX IF EXISTS fleet.runs_charter_stage_idx")
    op.execute("DROP FUNCTION fleet.create_launch_row(text, integer, integer, text, integer)")
    op.execute(
        """
        CREATE TABLE fleet.launch_rows (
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
    op.execute(
        "CREATE INDEX launch_rows_charter_stage_idx ON fleet.launch_rows "
        "(charter_key, charter_version, stage, variant, seed)"
    )
    op.execute(
        """
        CREATE TABLE fleet.launch_charters (
            expedition_version text NOT NULL,
            size text NOT NULL,
            charter_version integer NOT NULL,
            CONSTRAINT launch_charters_pkey PRIMARY KEY (expedition_version, size),
            CONSTRAINT launch_charters_size_charter_version_fkey
                FOREIGN KEY (size, charter_version)
                REFERENCES fleet.charter_versions (charter, version)
        )
        """
    )
    op.execute(
        """
        INSERT INTO fleet.launch_charters (expedition_version, size, charter_version)
        VALUES ('0.1', '100m', 1), ('0.1', '1m', 1), ('0.1', '21m', 1),
               ('0.1', '300k', 1), ('0.1', '50m', 1), ('0.1', '9m', 1)
        """
    )
    op.execute(
        """
        INSERT INTO fleet.launch_rows (
            launch_id, run_id, charter_key, charter_version, stage, variant, seed,
            parent_checkpoint, token_cap, spend_cap, spec, spec_sha1, created_at, created_by
        )
        SELECT launch_id, run_id, charter_key, charter_version, charter_stage, variant, seed,
               parent_checkpoint, token_cap, spend_cap, spec, spec_sha1, created_at, created_by
        FROM fleet.runs
        WHERE launch_id IS NOT NULL
        """
    )
    op.execute(OLD_LAUNCH_GUARD)
    op.execute(
        "CREATE TRIGGER launch_row_guard BEFORE INSERT OR UPDATE OR DELETE ON fleet.launch_rows "
        "FOR EACH ROW EXECUTE FUNCTION fleet.launch_row_guard()"
    )
    op.execute(OLD_INSERT_GUARD)
    op.execute(OLD_CREATE_LAUNCH_ROW)
    op.execute(
        "ALTER TABLE fleet.runs ADD CONSTRAINT runs_launch_fkey "
        "FOREIGN KEY (launch_id) REFERENCES fleet.launch_rows (launch_id) ON DELETE RESTRICT"
    )
    op.execute(
        """
        ALTER TABLE fleet.runs
            DROP COLUMN variant,
            DROP COLUMN seed,
            DROP COLUMN parent_checkpoint,
            DROP COLUMN token_cap,
            DROP COLUMN spend_cap,
            DROP COLUMN spec,
            DROP COLUMN spec_sha1,
            DROP COLUMN created_at,
            DROP COLUMN created_by
        """
    )
