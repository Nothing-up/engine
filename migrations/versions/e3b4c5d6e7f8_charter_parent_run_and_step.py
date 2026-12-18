"""A later stage names its parent's launch run, and the step it continues from (18 December 2026).

`create_launch_row` wrote the parent stage's name into `seeded_from.run`, but a launched run is named
`<charter>@c<version>-s<stage>-base-s<seed>`, so no run of that name existed and every stage after the
first failed on its box. A parent written as `<stage name>@<step>` also carries the step.

Revision ID: e3b4c5d6e7f8
Revises: d2a3t4a5p6k7
"""

from alembic import op

revision = "e3b4c5d6e7f8"
down_revision = "d2a3t4a5p6k7"
branch_labels = None
depends_on = None

_OLD = "jsonb_build_object('run', st.parent_checkpoint)"
_NEW = "fleet.charter_parent_ref(p_charter, p_version, st.parent_checkpoint)"


def _swap(old: str, new: str) -> None:
    op.execute(
        f"""
        DO $do$
        DECLARE src text;
        BEGIN
            src := pg_get_functiondef('fleet.create_launch_row(text,integer,integer,text,integer)'::regprocedure);
            IF position($old${old}$old$ IN src) = 0 THEN
                RAISE EXCEPTION 'create_launch_row is not the function this migration expects';
            END IF;
            EXECUTE replace(src, $old${old}$old$, $new${new}$new$);
        END $do$;
        """
    )


def upgrade() -> None:
    op.execute(
        r"""
        CREATE OR REPLACE FUNCTION fleet.charter_parent_ref(p_charter text, p_version integer, p_parent text)
        RETURNS jsonb LANGUAGE plpgsql STABLE AS $$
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
        END $$;
        """
    )
    _swap(_OLD, _NEW)


def downgrade() -> None:
    _swap(_NEW, _OLD)
    op.execute("DROP FUNCTION IF EXISTS fleet.charter_parent_ref(text, integer, text)")
