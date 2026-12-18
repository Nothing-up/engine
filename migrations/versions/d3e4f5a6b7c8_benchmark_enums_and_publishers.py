"""Turn benchmark category/better into enums and normalise publishers.

`fleet.benchmarks.category` has a small controlled vocabulary, and `better` is
strictly higher/lower.  The free-text `publisher` string mixed multiple
institutions (`"AllenAI / UW"`, `"UC Berkeley, MIT, Cornell"`), so it becomes
`fleet.publishers` plus the many-to-many `fleet.benchmark_publishers`.

`primary_metric` stays text: it mirrors the free-text `fleet.scores.metric` on
the other side of the join.

Revision ID: d3e4f5a6b7c8
Revises: c2d3e4f5a6b7
"""

from alembic import op
from sqlalchemy import text

revision = "d3e4f5a6b7c8"
down_revision = "c2d3e4f5a6b7"
branch_labels = None
depends_on = None


_CATEGORIES = (
    "au_domain",
    "coding",
    "instruction_following",
    "knowledge",
    "language_modeling",
    "linguistics",
    "needle",
    "reasoning",
    "restraint",
    "safety",
    "tool_calling",
)

_PUBLISHERS = {
    "allenai": "AllenAI",
    "uw": "UW",
    "arc-prize": "ARC Prize",
    "artificial-analysis": "Artificial Analysis",
    "meta-ai": "Meta AI",
    "reflection-ai": "Reflection AI",
    "scale-ai": "Scale AI",
    "ucla": "UCLA",
    "evalplus": "EvalPlus (UIUC)",
    "google": "Google",
    "northeastern": "Northeastern (NuPRL)",
    "nothing-up": "Nothing Up",
    "nvidia": "NVIDIA",
    "nyu": "NYU",
    "openai": "OpenAI",
    "uc-berkeley": "UC Berkeley",
    "university-of-trento": "University of Trento",
    "cais": "CAIS",
    "mit": "MIT",
    "cornell": "Cornell",
    "university-of-oxford": "University of Oxford",
}

# The old free-text publisher, in its original left-to-right attribution order.
_OLD_PUBLISHER = {
    "AllenAI": ("allenai",),
    "AllenAI / UW": ("allenai", "uw"),
    "ARC Prize": ("arc-prize",),
    "Artificial Analysis": ("artificial-analysis",),
    "Artificial Analysis / Meta": ("artificial-analysis", "meta-ai"),
    "Artificial Analysis / Reflection AI": ("artificial-analysis", "reflection-ai"),
    "Artificial Analysis / Scale AI": ("artificial-analysis", "scale-ai"),
    "Artificial Analysis / UCLA": ("artificial-analysis", "ucla"),
    "EvalPlus (UIUC)": ("evalplus",),
    "Google": ("google",),
    "Meta AI": ("meta-ai",),
    "Northeastern (NuPRL)": ("northeastern",),
    "Nothing Up": ("nothing-up",),
    "NVIDIA": ("nvidia",),
    "NYU": ("nyu",),
    "NYU / Rein et al.": ("nyu",),
    "OpenAI": ("openai",),
    "OpenAI / UC Berkeley": ("openai", "uc-berkeley"),
    "OpenAI / University of Trento": ("openai", "university-of-trento"),
    "UC Berkeley / CAIS": ("uc-berkeley", "cais"),
    "UC Berkeley (Gorilla)": ("uc-berkeley",),
    "UC Berkeley, MIT, Cornell": ("uc-berkeley", "mit", "cornell"),
    "University of Oxford / OpenAI": ("university-of-oxford", "openai"),
    "UW / AllenAI": ("uw", "allenai"),
}

_OLD_VIEW_SQL = """
CREATE OR REPLACE VIEW fleet.leaderboard AS
WITH latest_primary AS (
    SELECT DISTINCT ON (s.benchmark_key, s.variant_key)
        s.benchmark_key, s.model_key, s.variant_key, s.step, s.metric, s.value,
        s.se, s.n, s.benchmark_version, s.clean, s.source, s.read_at
    FROM fleet.scores s
    JOIN fleet.benchmarks b_1
      ON b_1.key = s.benchmark_key AND b_1.primary_metric = s.metric
    ORDER BY s.benchmark_key, s.variant_key, s.step DESC, s.read_at DESC
)
SELECT
    b.key AS benchmark_key,
    b.name AS benchmark_name,
    b.publisher,
    b.category,
    b.primary_metric,
    b.better,
    rank() OVER (PARTITION BY b.key ORDER BY (
        CASE WHEN b.better = 'lower'::text THEN lp.value ELSE -lp.value END
    )) AS rank,
    m.model_key,
    v.variant_key,
    m.kind,
    m.name AS model_name,
    m.org,
    COALESCE(v.params_m, m.params_m) AS params_m,
    v.base,
    v.tuning,
    v.run_id,
    v.hf_repo,
    CASE WHEN lp.step < 0 THEN NULL::integer ELSE lp.step END AS step,
    lp.value,
    lp.se,
    lp.n,
    lp.clean,
    lp.read_at,
    v.ship_base_id,
    v.licence_track
FROM latest_primary lp
JOIN fleet.benchmarks b ON b.key = lp.benchmark_key
JOIN fleet.model_variants v ON v.variant_key = lp.variant_key
JOIN fleet.models m ON m.model_key = v.model_key
"""

_VIEW_SQL = """
CREATE OR REPLACE VIEW fleet.leaderboard AS
WITH latest_primary AS (
    SELECT DISTINCT ON (s.benchmark_key, s.variant_key)
        s.benchmark_key, s.model_key, s.variant_key, s.step, s.metric, s.value,
        s.se, s.n, s.benchmark_version, s.clean, s.source, s.read_at
    FROM fleet.scores s
    JOIN fleet.benchmarks b_1
      ON b_1.key = s.benchmark_key AND b_1.primary_metric = s.metric
    ORDER BY s.benchmark_key, s.variant_key, s.step DESC, s.read_at DESC
)
SELECT
    b.key AS benchmark_key,
    b.name AS benchmark_name,
    (
        SELECT string_agg(p.name, ' / ' ORDER BY bp.ordinal)
        FROM fleet.benchmark_publishers bp
        JOIN fleet.publishers p ON p.publisher_key = bp.publisher_key
        WHERE bp.benchmark_key = b.key
    ) AS publisher,
    b.category,
    b.primary_metric,
    b.better,
    rank() OVER (PARTITION BY b.key ORDER BY (
        CASE WHEN b.better = 'lower'::fleet.benchmark_direction THEN lp.value ELSE -lp.value END
    )) AS rank,
    m.model_key,
    v.variant_key,
    m.kind,
    m.name AS model_name,
    m.org,
    COALESCE(v.params_m, m.params_m) AS params_m,
    v.base,
    v.tuning,
    v.run_id,
    v.hf_repo,
    CASE WHEN lp.step < 0 THEN NULL::integer ELSE lp.step END AS step,
    lp.value,
    lp.se,
    lp.n,
    lp.clean,
    lp.read_at,
    v.ship_base_id,
    v.licence_track
FROM latest_primary lp
JOIN fleet.benchmarks b ON b.key = lp.benchmark_key
JOIN fleet.model_variants v ON v.variant_key = lp.variant_key
JOIN fleet.models m ON m.model_key = v.model_key
"""


def upgrade() -> None:
    op.execute("DROP VIEW fleet.leaderboard")
    op.execute("ALTER TABLE fleet.benchmarks DROP CONSTRAINT benchmarks_better_check")
    op.execute(
        "CREATE TYPE fleet.benchmark_category AS ENUM ("
        + ", ".join(f"'{c}'" for c in _CATEGORIES)
        + ")"
    )
    op.execute("CREATE TYPE fleet.benchmark_direction AS ENUM ('higher', 'lower')")
    op.execute(
        """
        ALTER TABLE fleet.benchmarks
            ALTER COLUMN category TYPE fleet.benchmark_category
                USING category::fleet.benchmark_category,
            ALTER COLUMN better TYPE fleet.benchmark_direction
                USING better::fleet.benchmark_direction
        """
    )

    op.execute(
        """
        CREATE TABLE fleet.publishers (
            publisher_key text PRIMARY KEY,
            name text NOT NULL UNIQUE
        )
        """
    )
    op.execute(
        """
        CREATE TABLE fleet.benchmark_publishers (
            benchmark_key text NOT NULL REFERENCES fleet.benchmarks(key) ON DELETE CASCADE,
            publisher_key text NOT NULL REFERENCES fleet.publishers(publisher_key) ON DELETE CASCADE,
            ordinal integer NOT NULL DEFAULT 0 CHECK (ordinal >= 0),
            PRIMARY KEY (benchmark_key, publisher_key)
        )
        """
    )
    op.execute(
        "CREATE INDEX benchmark_publishers_publisher_idx ON fleet.benchmark_publishers (publisher_key)"
    )

    conn = op.get_bind()
    for key, name in _PUBLISHERS.items():
        conn.execute(
            text("insert into fleet.publishers (publisher_key, name) values (:k, :n)"),
            {"k": key, "n": name},
        )
    rows = conn.execute(text("select key, publisher from fleet.benchmarks order by key")).all()
    missing = {r.publisher for r in rows if r.publisher not in _OLD_PUBLISHER}
    if missing:
        raise RuntimeError(f"unmapped benchmark publishers: {sorted(missing)}")
    for r in rows:
        for ordinal, publisher_key in enumerate(_OLD_PUBLISHER[r.publisher]):
            conn.execute(
                text(
                    "insert into fleet.benchmark_publishers (benchmark_key, publisher_key, ordinal) "
                    "values (:b, :p, :o)"
                ),
                {"b": r.key, "p": publisher_key, "o": ordinal},
            )
    count = conn.execute(text("select count(*) from fleet.benchmark_publishers")).scalar()
    expected = sum(len(_OLD_PUBLISHER[r.publisher]) for r in rows)
    if count != expected:
        raise RuntimeError(f"publisher links: expected {expected}, inserted {count}")

    op.execute("ALTER TABLE fleet.benchmarks DROP COLUMN publisher")
    op.execute(_VIEW_SQL)


def downgrade() -> None:
    op.execute("DROP VIEW fleet.leaderboard")
    op.execute("ALTER TABLE fleet.benchmarks ADD COLUMN publisher text NOT NULL DEFAULT ''")
    op.execute(
        """
        UPDATE fleet.benchmarks b
        SET publisher = (
            SELECT string_agg(p.name, ' / ' ORDER BY bp.ordinal)
            FROM fleet.benchmark_publishers bp
            JOIN fleet.publishers p ON p.publisher_key = bp.publisher_key
            WHERE bp.benchmark_key = b.key
        )
        """
    )
    op.execute(
        """
        ALTER TABLE fleet.benchmarks
            ALTER COLUMN category TYPE text USING category::text,
            ALTER COLUMN better TYPE text USING better::text
        """
    )
    op.execute(
        "ALTER TABLE fleet.benchmarks ADD CONSTRAINT benchmarks_better_check "
        "CHECK (better IN ('higher', 'lower'))"
    )
    op.execute("DROP TABLE fleet.benchmark_publishers")
    op.execute("DROP TABLE fleet.publishers")
    op.execute("DROP TYPE fleet.benchmark_category")
    op.execute("DROP TYPE fleet.benchmark_direction")
    op.execute(_OLD_VIEW_SQL)
