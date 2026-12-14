"""The queue line is a job with an owner (2 December).

`s2.queue_lines` has `added_by`, a free-text note of who asked, and nothing else about who it belongs to. That was
enough when one person ran the yard. With students it is not: a caller who can read the queue can read every line,
and "your job" cannot be shown without showing everyone's.

Three columns and one index. `job_id` is a ULID, not the position — a position changes as the queue drains, so it
cannot be the thing a student holds on to. `owner_username` names the account from `s5.dash_logins`; it is not a
foreign key yet, because the existing rows were added before accounts existed and a backfill must not fail on them.

`visibility` is `private` by default and `public` only where a line was already quoted in a public page.
"""

from __future__ import annotations

from alembic import op

revision = "c8d9e0f1a2b3"
down_revision = "b7c8d9e0f1a2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "alter table s2.queue_lines "
        "add column if not exists job_id text, "
        "add column if not exists owner_username text, "
        "add column if not exists visibility text not null default 'private', "
        "add column if not exists spec_id text"
    )
    op.execute("update s2.queue_lines set job_id = gen_random_uuid()::text where job_id is null")
    op.execute("create unique index if not exists queue_lines_job_id on s2.queue_lines (job_id)")
    op.execute("create index if not exists queue_lines_owner on s2.queue_lines (owner_username)")
    op.execute(
        "alter table s2.queue_lines drop constraint if exists queue_lines_visibility_check, "
        "add constraint queue_lines_visibility_check check (visibility in ('private','public'))"
    )


def downgrade() -> None:
    op.execute("drop index if exists s2.queue_lines_owner")
    op.execute("drop index if exists s2.queue_lines_job_id")
    op.execute(
        "alter table s2.queue_lines "
        "drop column if exists spec_id, "
        "drop column if exists visibility, "
        "drop column if exists owner_username, "
        "drop column if exists job_id"
    )
