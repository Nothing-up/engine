"""Alembic's environment for Nothing Up's Postgres models (`nothingup/viable/s3_control/models.py`).

The database is configured via `NOTHINGUP_PG` (or `THORP_PG`, defaulting to localhost Postgres).

    uv run alembic upgrade head                          # bring the database to the latest models
    uv run alembic revision --autogenerate -m "what"     # after changing the models
"""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from nothingup.viable import (
    ledger_store,  # noqa: F401
    manifest_store,  # noqa: F401
    records,
    schema_tables,  # noqa: F401
    ship_tables,  # noqa: F401
)
from nothingup.viable.s2_coordination import queue_store  # noqa: F401
from nothingup.viable.s3_control import fitout_store, models

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = models.Base.metadata


def _url() -> str:
    u = fitout_store.url()
    return u.replace("postgresql://", "postgresql+psycopg://", 1) if u.startswith("postgresql://") else u


def _include(obj, name, type_, reflected, compare_to):
    if type_ != "table":
        return True
    schema = getattr(obj, "schema", None)
    if schema not in OURS:
        return False
    return (schema, name) in {(t.schema, t.name) for t in target_metadata.tables.values()}


OURS = (
    *records.SCHEMAS,
    "s1",
    "s2",
    "s3",
    "s3star",
    "s4",
    "s5",
    "fitout",
    "game",
    "ship",
)
VERSIONS = "public"


def _version_schema(connection) -> str:
    def has(schema: str, table: str = "alembic_version") -> bool:
        return bool(
            connection.exec_driver_sql(
                "select 1 from pg_class c join pg_namespace n on n.oid = c.relnamespace "
                "where n.nspname = %s and c.relname = %s",
                (schema, table),
            ).first()
        )

    def drop_if_empty(schema: str) -> None:
        connection.exec_driver_sql(
            f"""do $$ begin
                if exists (select 1 from pg_namespace where nspname = '{schema}')
                   and not exists (select 1 from pg_class c join pg_namespace n on n.oid = c.relnamespace where n.nspname = '{schema}')
                   and not exists (select 1 from pg_proc p join pg_namespace n on n.oid = p.pronamespace where n.nspname = '{schema}')
                then execute 'drop schema {schema}'; end if; end $$"""
        )

    if has(VERSIONS):
        return VERSIONS
    for legacy in ("s3", "fitout"):
        if has(legacy):
            connection.exec_driver_sql(f"alter table {legacy}.alembic_version set schema {VERSIONS}")
            drop_if_empty(legacy)
            return VERSIONS
    return VERSIONS


def run_migrations_offline() -> None:
    context.configure(
        url=_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        include_schemas=True,
        include_object=_include,
        version_table_schema=VERSIONS,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_url(), poolclass=pool.NullPool)
    lock_timeout = os.environ.get("NOTHINGUP_MIGRATION_LOCK_TIMEOUT") or os.environ.get("THORP_MIGRATION_LOCK_TIMEOUT", "5s")
    stmt_timeout = os.environ.get("NOTHINGUP_MIGRATION_STATEMENT_TIMEOUT") or os.environ.get("THORP_MIGRATION_STATEMENT_TIMEOUT", "60s")
    with engine.connect() as connection:
        connection.exec_driver_sql("SELECT set_config('lock_timeout', %s, false)", (lock_timeout,))
        connection.exec_driver_sql("SELECT set_config('statement_timeout', %s, false)", (stmt_timeout,))
        versions = _version_schema(connection)
        connection.commit()
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_schemas=True,
            include_object=_include,
            version_table_schema=versions,
            transaction_per_migration=True,
            compare_type=True,
            compare_server_default=True,
        )
        context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
