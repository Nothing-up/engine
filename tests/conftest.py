"""Shared test fixtures."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # `provider_contract` is a helper module beside the tests


@pytest.fixture(scope="session")
def pg_url(request):
    """The Postgres the SQL tests also run on, when `NOTHINGUP_TEST_PG` names a scratch database (else None, and the tests run
    on SQLite alone). Each xdist worker gets a database of its own (`<name>_<worker>`), created here, because the tests drop and
    recreate the tables they use and four workers sharing one would fight over them."""
    base = os.environ.get("NOTHINGUP_TEST_PG", "").strip()
    if not base:
        return None
    # xdist puts its worker's id in `config.workerinput`; without xdist (the container job installs pytest alone) there is one process
    worker_id = (getattr(request.config, "workerinput", None) or {}).get("workerid", "master")
    if worker_id == "master":
        return base
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    url = make_url(base)
    name = f"{url.database}_{worker_id}"
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        if not c.execute(text("select 1 from pg_database where datname = :n"), {"n": name}).first():
            c.execute(text(f'create database "{name}"'))
    admin.dispose()
    return url.set(database=name).render_as_string(hide_password=False)
