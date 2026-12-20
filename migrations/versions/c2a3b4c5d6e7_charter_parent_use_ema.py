"""Charter stages: parent_use_ema, and a Stage 1 continuation from a prior version's run.

Adds fleet.charter_stages.parent_use_ema (boolean, NOT NULL DEFAULT false): a typed column so a stage can ask
for its parent's averaged weights (`seeded_from.use_ema: true`) without a hand-edited spec.

Teaches fleet.charter_parent_ref an explicit chartered `<run_id>@<step>` parent (for a stage 1 that continues
from a prior version's run, e.g. 2aa4147691cf@38000) beside the same-version `<stage_name>[@<step>]` form, and
makes fleet.create_launch_row fill `seeded_from` whenever `parent_checkpoint` is set (including ordinal 1).
It also carries `"use_ema": true` in `seeded_from` when the stage's parent_use_ema is true, and copies the
parent_checkpoint into fleet.runs for such a stage 1.

Revision ID: c2a3b4c5d6e7
Revises: a1c4e7f0b2d5
"""

from alembic import op

revision = "c2a3b4c5d6e7"
down_revision = "a1c4e7f0b2d5"
branch_labels = None
depends_on = None

OLD_CREATE_LAUNCH_ROW = r"""CREATE OR REPLACE FUNCTION fleet.create_launch_row(p_charter text, p_version integer, p_stage integer, p_variant text, p_seed integer)
 RETURNS SETOF fleet.runs
 LANGUAGE plpgsql
 SECURITY DEFINER
 SET search_path TO 'fleet', 'public'
AS $function$
        DECLARE
            st fleet.charter_stages;
            v_row fleet.charter_experiments;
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
                'model', jsonb_strip_nulls(jsonb_build_object(
                    'family', st.model_family,
                    'backend', st.model_backend,
                    'preset', st.model_preset,
                    'layers', st.model_layers,
                    'width', st.model_width,
                    'heads', st.model_heads,
                    'kv_heads', st.model_kv_heads,
                    'head_dim', st.model_head_dim,
                    'ffn_ratio', st.model_ffn_ratio,
                    'context', st.model_context,
                    'feed_forward', st.model_feed_forward,
                    'norm', st.model_norm,
                    'positions', st.model_positions,
                    'qk_norm', st.model_qk_norm,
                    'value_residual', st.model_value_residual,
                    'attn_gate', st.model_attn_gate,
                    'doc_mask', st.model_doc_mask,
                    'mtp', st.model_mtp,
                    'layout', st.model_layout
                )),
                'tokeniser', (select jsonb_build_object('id', t.id, 'kind', t.kind, 'vocab', t.vocab_size, 'symbols', t.symbols, 'byte_fallback', t.byte_fallback) from library.tokenisers t where t.id = st.tokeniser_id),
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
                SELECT * INTO v_row FROM fleet.charter_experiments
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
        END $function$"""

NEW_CREATE_LAUNCH_ROW = r"""CREATE OR REPLACE FUNCTION fleet.create_launch_row(p_charter text, p_version integer, p_stage integer, p_variant text, p_seed integer)
 RETURNS SETOF fleet.runs
 LANGUAGE plpgsql
 SECURITY DEFINER
 SET search_path TO 'fleet', 'public'
AS $function$
        DECLARE
            st fleet.charter_stages;
            v_row fleet.charter_experiments;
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
                'model', jsonb_strip_nulls(jsonb_build_object(
                    'family', st.model_family,
                    'backend', st.model_backend,
                    'preset', st.model_preset,
                    'layers', st.model_layers,
                    'width', st.model_width,
                    'heads', st.model_heads,
                    'kv_heads', st.model_kv_heads,
                    'head_dim', st.model_head_dim,
                    'ffn_ratio', st.model_ffn_ratio,
                    'context', st.model_context,
                    'feed_forward', st.model_feed_forward,
                    'norm', st.model_norm,
                    'positions', st.model_positions,
                    'qk_norm', st.model_qk_norm,
                    'value_residual', st.model_value_residual,
                    'attn_gate', st.model_attn_gate,
                    'doc_mask', st.model_doc_mask,
                    'mtp', st.model_mtp,
                    'layout', st.model_layout
                )),
                'tokeniser', (select jsonb_build_object('id', t.id, 'kind', t.kind, 'vocab', t.vocab_size, 'symbols', t.symbols, 'byte_fallback', t.byte_fallback) from library.tokenisers t where t.id = st.tokeniser_id),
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
                SELECT * INTO v_row FROM fleet.charter_experiments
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
            IF st.parent_checkpoint IS NOT NULL THEN
                spec := jsonb_set(spec, '{seeded_from}', fleet.charter_parent_ref(p_charter, p_version, st.parent_checkpoint), true);
                IF st.parent_use_ema THEN
                    spec := jsonb_set(spec, '{seeded_from,use_ema}', to_jsonb(true), true);
                END IF;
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
                st.parent_checkpoint,
                token_cap, spend_cap, spec, spec_sha1,
                spec ->> 'name', spec ->> 'ship', spec::text
            );
            PERFORM set_config('fleet.launch_row_writer', '', true);

            RETURN QUERY SELECT * FROM fleet.runs
                WHERE fleet.runs.launch_id = made;
        END $function$"""

OLD_CHARTER_PARENT_REF = r"""CREATE OR REPLACE FUNCTION fleet.charter_parent_ref(p_charter text, p_version integer, p_parent text)
 RETURNS jsonb
 LANGUAGE plpgsql
 STABLE
AS $function$
        DECLARE
            stage_name text := split_part(p_parent, '@', 1);
            step text := nullif(split_part(p_parent, '@', 2), '');
            parent fleet.charter_stages;
            ref jsonb;
        BEGIN
            SELECT * INTO parent FROM fleet.charter_stages
                WHERE charter = p_charter AND version = p_version AND name = stage_name;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'charter % version % has no stage named %', p_charter, p_version, stage_name;
            END IF;
            ref := jsonb_build_object('run', format('%s@c%s-s%s-base-s%s',
                                                   p_charter, p_version, parent.ordinal, parent.seed));
            IF step IS NOT NULL THEN
                ref := ref || jsonb_build_object('step', step::integer);
            END IF;
            RETURN ref;
        END $function$"""

NEW_CHARTER_PARENT_REF = r"""CREATE OR REPLACE FUNCTION fleet.charter_parent_ref(p_charter text, p_version integer, p_parent text)
 RETURNS jsonb
 LANGUAGE plpgsql
 STABLE
AS $function$
        DECLARE
            stage_name text := split_part(p_parent, '@', 1);
            step text := nullif(split_part(p_parent, '@', 2), '');
            parent fleet.charter_stages;
            run_row fleet.runs;
            ref jsonb;
        BEGIN
            SELECT * INTO parent FROM fleet.charter_stages
                WHERE charter = p_charter AND version = p_version AND name = stage_name;
            IF FOUND THEN
                ref := jsonb_build_object('run', format('%s@c%s-s%s-base-s%s',
                                                       p_charter, p_version, parent.ordinal, parent.seed));
                IF step IS NOT NULL THEN
                    ref := ref || jsonb_build_object('step', step::integer);
                END IF;
                RETURN ref;
            END IF;
            -- an explicit chartered run (a run id, e.g. an earlier version's stage checkpoint) at a step
            SELECT * INTO run_row FROM fleet.runs WHERE run_id = stage_name;
            IF FOUND THEN
                IF step IS NULL THEN
                    RAISE EXCEPTION 'charter % version %: parent % names run % with no step', p_charter, p_version, p_parent, stage_name;
                END IF;
                RETURN jsonb_build_object('run', run_row.run_id, 'step', step::integer);
            END IF;
            RAISE EXCEPTION 'charter % version % has no stage named % or chartered run %',
                p_charter, p_version, stage_name, stage_name;
        END $function$"""


def upgrade() -> None:
    op.execute(
        "ALTER TABLE fleet.charter_stages ADD COLUMN IF NOT EXISTS "
        "parent_use_ema boolean NOT NULL DEFAULT false"
    )
    op.execute(NEW_CHARTER_PARENT_REF)
    op.execute(NEW_CREATE_LAUNCH_ROW)


def downgrade() -> None:
    op.execute(OLD_CREATE_LAUNCH_ROW)
    op.execute(OLD_CHARTER_PARENT_REF)
    op.execute("ALTER TABLE fleet.charter_stages DROP COLUMN IF EXISTS parent_use_ema")
