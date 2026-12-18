"""Move content_pipelines to public and drop crownings.

`content_pipelines` is user-owned (its owner_username FK is public.dash_logins),
so it belongs beside the other user data in `public`.

`crownings` is an unused legacy table (its only reference is an ORM class that
no code calls); drop it.

Revision ID: f5a6b7c8d9e0
Revises: e4f5a6b7c8d9
"""

from alembic import op
from sqlalchemy import text

revision = "f5a6b7c8d9e0"
down_revision = "e4f5a6b7c8d9"
branch_labels = None
depends_on = None


_CROWNINGS = [
    ("1m", 1, "1m:6e9eefd4cd9d", "First Light: learning rate 1e-3", -0.0163, "2026-11-07T02:42:00+00:00"),
    ("1m", 2, "1m:24e8973b1de9", "Fitout: Ogden v0.1 @ 1m, pretraining", 0.0153, "2026-11-08T18:48:00+00:00"),
    ("21m", 1, "21m:60479e54110c", "Fitout: Ogden v0.1 @ 21m, pretraining", 0.0366, "2026-11-07T12:14:00+00:00"),
    ("300k", 1, "300k:fc2bedd1fc6f", "Two facts: the keel's baseline", 0.0111, "2026-11-07T02:42:00+00:00"),
    ("300k", 2, "300k:0c621d7c5973", "SOP v0.0.6 at 300k (6 layers)", 0.0646, "2026-11-09T23:56:00+00:00"),
    ("300k", 3, "300k:2980e0eca706", "SOP v0.0.6 at 300k (6 layers)", 0.1004, "2026-11-10T07:45:00+00:00"),
    ("300k-h4", 1, "300k-h4:0dbb6dd81ebd",
     "Fitout: Thorp 300k: the four cards, leaning on cause and effect ~ heads, pretraining",
     -0.0196, "2026-11-07T08:21:00+00:00"),
    ("300k-l3", 1, "300k-l3:0dbb6dd81ebd",
     "Fitout: Thorp 300k: the four cards, leaning on cause and effect ~ deeper, pretraining",
     -0.0113, "2026-11-07T08:21:00+00:00"),
    ("50m", 1, "50m:e44b67bb9ee2",
     "Fitout: Ogden v0.2 @ 50m ~ table-talk-reading (the first 50m, Table Talk's reading stage), the full deck staged, the copy tack, released",
     0.0107, "2026-11-08T07:01:00+00:00"),
    ("9m", 1, "9m:04290a4b69c9", "Argo", -0.0283, "2026-11-07T02:42:00+00:00"),
    ("9m", 2, "9m:90636ab5237c", "Fitout: Ogden v0.1 @ 9m, pretraining", 0.0124, "2026-11-08T05:20:00+00:00"),
]


def upgrade() -> None:
    op.execute("ALTER TABLE fleet.content_pipelines SET SCHEMA public")
    op.execute("DROP TABLE fleet.crownings")


def downgrade() -> None:
    op.execute("ALTER TABLE public.content_pipelines SET SCHEMA fleet")
    op.execute(
        """
        CREATE TABLE fleet.crownings (
            preset text NOT NULL,
            v integer NOT NULL,
            ship_key text NOT NULL,
            ship text NOT NULL,
            chaining_lift double precision NOT NULL,
            crowned timestamp with time zone NOT NULL,
            CONSTRAINT crownings_pkey PRIMARY KEY (preset, v)
        )
        """
    )
    op.execute("CREATE INDEX crownings_ship ON fleet.crownings (ship_key)")
    op.get_bind().execute(
        text(
            "insert into fleet.crownings "
            "(preset, v, ship_key, ship, chaining_lift, crowned) values "
            "(:preset, :v, :ship_key, :ship, :chaining_lift, :crowned)"
        ),
        [
            {"preset": p, "v": v, "ship_key": sk, "ship": sh, "chaining_lift": lift, "crowned": c}
            for p, v, sk, sh, lift, c in _CROWNINGS
        ],
    )
