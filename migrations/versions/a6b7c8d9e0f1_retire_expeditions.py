"""Retire the expedition tables.

Drops `fleet.expeditions`, `fleet.expedition_goals` and `fleet.expedition_status`.
The model-approaches view was built on expedition goals, so it goes with them; the
public `/api/model-approaches` reader now returns no models.

Revision ID: a6b7c8d9e0f1
Revises: f5a6b7c8d9e0
"""

from alembic import op

revision = "a6b7c8d9e0f1"
down_revision = "f5a6b7c8d9e0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP VIEW metasystem.s4_model_approaches")
    op.execute("ALTER TABLE metasystem.s4_goal_models DROP CONSTRAINT goal_models_goal_id_fkey")
    op.execute("DROP TABLE fleet.expedition_goals")
    op.execute("DROP TABLE fleet.expedition_status")
    op.execute("DROP TABLE fleet.expeditions")


def downgrade() -> None:
    op.execute(
        """
        CREATE TABLE fleet.expeditions (
            key text NOT NULL,
            name text NOT NULL,
            goal text,
            fleet text,
            preset text,
            ship text,
            declared_status text,
            updated_at timestamp with time zone NOT NULL DEFAULT now(),
            CONSTRAINT expeditions_pkey PRIMARY KEY (key)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE fleet.expedition_goals (
            goal_id text NOT NULL,
            expedition_key text NOT NULL,
            "position" integer NOT NULL DEFAULT 0,
            text text NOT NULL DEFAULT '',
            detail text NOT NULL DEFAULT '',
            why text NOT NULL DEFAULT '',
            status text NOT NULL DEFAULT 'open',
            evidence text NOT NULL DEFAULT '',
            words text NOT NULL DEFAULT '',
            settled_at timestamp with time zone,
            updated_at timestamp with time zone NOT NULL DEFAULT now(),
            shown boolean NOT NULL DEFAULT true,
            CONSTRAINT expedition_goals_pkey PRIMARY KEY (goal_id),
            CONSTRAINT expedition_goals_expedition_key_position_key UNIQUE (expedition_key, "position"),
            CONSTRAINT expedition_goals_expedition_key_fkey FOREIGN KEY (expedition_key)
                REFERENCES fleet.expeditions(key) ON DELETE CASCADE,
            CONSTRAINT expedition_goals_position CHECK ("position" >= 0),
            CONSTRAINT expedition_goals_status CHECK (status = ANY (
                ARRAY['open'::text, 'partly'::text, 'done'::text, 'dropped'::text]
            ))
        )
        """
    )
    op.execute(
        """
        CREATE TABLE fleet.expedition_status (
            key text NOT NULL,
            status text NOT NULL,
            updated_at timestamp with time zone NOT NULL DEFAULT now(),
            CONSTRAINT expedition_status_pkey PRIMARY KEY (key),
            CONSTRAINT expedition_status_state CHECK (status = ANY (
                ARRAY['at sea'::text, 'under way'::text, 'in port'::text,
                      'home'::text, 'paused'::text, 'awaiting orders'::text]
            ))
        )
        """
    )
    op.execute(
        """
        CREATE VIEW metasystem.s4_model_approaches AS
        SELECT m.id AS model_id,
               m.name AS model_name,
               m.lab_key,
               l.country,
               m.params,
               m.url,
               gm.role,
               gm.note,
               g.goal_id,
               g.text AS goal_text,
               g.status AS goal_status,
               e.key AS expedition_key,
               e.name AS expedition_name
        FROM metasystem.s4_models m
        JOIN metasystem.s4_labs l ON l.key = m.lab_key
        JOIN metasystem.s4_goal_models gm ON gm.model_id = m.id
        JOIN fleet.expedition_goals g ON g.goal_id = gm.goal_id
        JOIN fleet.expeditions e ON e.key = g.expedition_key
        WHERE g.shown
        """
    )
    op.execute(
        """
        ALTER TABLE metasystem.s4_goal_models
            ADD CONSTRAINT goal_models_goal_id_fkey FOREIGN KEY (goal_id)
            REFERENCES fleet.expedition_goals(goal_id) ON DELETE CASCADE
            NOT VALID
        """
    )
