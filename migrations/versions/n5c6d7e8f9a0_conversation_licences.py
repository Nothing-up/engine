"""library.licences: four licences for the Conversation wing's parliaments and transcripts.

Revision ID: n5c6d7e8f9a0
Revises: m4b5c6d7e8f9
Create Date: 2026-12-08 22:00:00.000000

8 December 2026 (Justin: "build it but also go fetch all the other suggestions"): UK committee evidence and Hansard come
under the Open Parliament Licence, the Northern Ireland Assembly under the OGL, New Zealand's debates carry no copyright
(Copyright Act 1994 s 27), and the Supreme Court transcripts, NASA oral histories and the Scottish Parliament's report
are held out of commercial builds until a legal read. The rows are LICENCES_SEED's (thorp/corpus/licences.py); groups
follow their posture. Rows only, no DDL.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "n5c6d7e8f9a0"
down_revision: str | Sequence[str] | None = "m4b5c6d7e8f9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

IDS = ("public-domain-nz", "open-parliament-licence-3.0", "ogl-3.0", "pending-legal-read")


def upgrade() -> None:
    from nothingup.corpus import licences as lic_mod

    conn = op.get_bind()
    for lic in lic_mod.LICENCES_SEED:
        if lic.id not in IDS:
            continue
        conn.execute(
            text(
                """
                INSERT INTO library.licences (
                    id, spdx, name, short_label, reader_label,
                    commercial_allowed, requires_attribution, share_alike, no_derivatives,
                    kindle_redistributable, readable_on_site, posture, url, nuances
                ) VALUES (
                    :id, :spdx, :name, :short_label, :reader_label,
                    :commercial_allowed, :requires_attribution, :share_alike, :no_derivatives,
                    :kindle_redistributable, :readable_on_site, :posture, :url, :nuances
                )
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name, commercial_allowed = EXCLUDED.commercial_allowed,
                    posture = EXCLUDED.posture, url = EXCLUDED.url, nuances = EXCLUDED.nuances
                """
            ),
            lic.as_dict(),
        )
    for gid, member_ids in lic_mod.GROUP_MEMBERS_SEED.items():
        for lid in member_ids:
            if lid in IDS:
                conn.execute(
                    text(
                        "INSERT INTO library.licence_group_members (group_id, licence_id) VALUES (:gid, :lid) "
                        "ON CONFLICT DO NOTHING"
                    ),
                    {"gid": gid, "lid": lid},
                )


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DELETE FROM library.licence_group_members WHERE licence_id = ANY(:ids)"), {"ids": list(IDS)})
    conn.execute(text("DELETE FROM library.licences WHERE id = ANY(:ids)"), {"ids": list(IDS)})
