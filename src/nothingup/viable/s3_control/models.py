"""The fitout data model (SQLAlchemy), owned by S3 control: a fitout is a plan of what a voyage reads, and its
prechecks are what must be measured true before it may sail. Alembic (migrations/) creates and changes these
tables; nothing else does (Justin, 2026-11-07: "use alembic to manage the python data migrations and models").

Schema `s3` (S3 control; `fitout` until the systems took their schemas, 8 November):
- `fitouts`, `stages`: the fitout and its stages in order.
- `precheck_items`: the catalogue of checks (what is measured, the pass rule, the Liberty Machine system that owns it).
- `fitout_prechecks`: which items a fitout must pass (required) or carries as planned.
- `precheck_results`: every reading, kept; the views `current_results` (the latest per fitout and item) and
  `readiness` (per fitout: required, passed, outstanding, planned, and whether it may sail) are made in the
  first migration.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

METASYSTEM = "metasystem"
LIBRARY_SCHEMA = "library"
FLEET_SCHEMA = "fleet"
SCHEMA = METASYSTEM  # R0 Metasystem (S2-S5 tables prefixed s2_*, s3_*, s4_*, s5_*)
SYSTEMS = ("S1", "S2", "S3", "S3*", "S4", "S5")
KINDS = ("cleaning", "library", "tokeniser", "policy")


class Base(DeclarativeBase):
    metadata = MetaData(schema=METASYSTEM)


class Fitout(Base):
    __tablename__ = "s3_fitouts"
    __table_args__ = (
        CheckConstraint("status in ('draft', 'ready', 'sailing', 'home')", name="fitout_status"),
    )

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    aim: Mapped[str] = mapped_column(Text, default="", server_default="")
    clean: Mapped[str] = mapped_column(Text)  # the cleaning version its books are read with
    tokeniser: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    positions: Mapped[str] = mapped_column(Text, default="rope", server_default="rope")
    status: Mapped[str] = mapped_column(Text, default="draft", server_default="draft")
    adopted: Mapped[str] = mapped_column(Text, default="", server_default="")  # who adopted it, when
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    stages: Mapped[list[Stage]] = relationship(
        back_populates="fitout", cascade="all, delete-orphan", order_by="Stage.ordinal"
    )
    prechecks: Mapped[list[FitoutPrecheck]] = relationship(
        back_populates="fitout", cascade="all, delete-orphan"
    )


class Stage(Base):
    __tablename__ = "s3_stages"
    __table_args__ = (
        CheckConstraint("phase in ('pretraining', 'post-training')", name="stage_phase"),
    )

    fitout_key: Mapped[str] = mapped_column(
        Text, ForeignKey("s3_fitouts.key", ondelete="CASCADE"), primary_key=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, primary_key=True)
    phase: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    library: Mapped[str] = mapped_column(Text)  # a list in lists/
    tokens: Mapped[int | None] = mapped_column(BigInteger)  # None: the whole library
    selection: Mapped[str] = mapped_column(Text, default="all", server_default="all")
    passes: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    lr: Mapped[float | None] = mapped_column(Float)
    tack: Mapped[dict | None] = mapped_column(JSONB)
    purpose: Mapped[str] = mapped_column(Text, default="", server_default="")
    # the declared selection of the library's books (thorp/selection.py): weights by language, an Ogden-ness bar,
    # a period, filters by kind, voice and source. None: `library` is a list written by hand.
    compose: Mapped[dict | None] = mapped_column(JSONB)

    fitout: Mapped[Fitout] = relationship(back_populates="stages")


class Journey(Base):
    """A ship's journey: what it goes out to do (pretraining) and what it brings home (posttraining).

    A journey is a plan, not a run: its `pretraining` leg goes out from its harbour, its `posttraining`
    leg returns to it. The stages of each leg are `JourneyStage` rows, in ordinal order.
    """

    __tablename__ = "s3_journeys"
    __table_args__ = {"schema": METASYSTEM}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    ship_key: Mapped[str | None] = mapped_column(Text)  # the ship, when one is named; a plan may precede it
    harbour_key: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{FLEET_SCHEMA}.harbours.key", ondelete="SET NULL")
    )
    aim: Mapped[str] = mapped_column(Text, default="", server_default="")
    status: Mapped[str] = mapped_column(Text, default="draft", server_default="draft")
    signed_by: Mapped[str | None] = mapped_column(Text)  # the harbourmaster's name
    signed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    manifest_sha1: Mapped[str | None] = mapped_column(Text)  # the supplies this signature covers
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    stages: Mapped[list[JourneyStage]] = relationship(
        back_populates="journey", cascade="all, delete-orphan", order_by="JourneyStage.phase, JourneyStage.ordinal"
    )


class JourneyStage(Base):
    """One leg-stop of a journey: a pretraining or posttraining stage, with its purpose and supplies."""

    __tablename__ = "s3_journey_stages"
    __table_args__ = (
        CheckConstraint("phase in ('pretraining', 'posttraining')", name="journey_stage_phase"),
        {"schema": METASYSTEM},
    )

    journey_key: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{METASYSTEM}.s3_journeys.key", ondelete="CASCADE"), primary_key=True
    )
    phase: Mapped[str] = mapped_column(Text, primary_key=True)
    ordinal: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    purpose: Mapped[str] = mapped_column(Text, default="", server_default="")
    library: Mapped[str | None] = mapped_column(Text)  # a list in lists/, or None (not yet chosen)
    tokens: Mapped[int | None] = mapped_column(BigInteger)
    passes: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    lr: Mapped[float | None] = mapped_column(Float)
    compose: Mapped[dict | None] = mapped_column(JSONB)
    # the cards this stage carries, with their characteristics as they stood when the journey was planned:
    # [{"key","name","level","kind","metric","threshold","evaluator","shared_metric","about"}, ...]
    cards: Mapped[list | None] = mapped_column(JSONB)

    journey: Mapped[Journey] = relationship(back_populates="stages")


class PrecheckItem(Base):
    __tablename__ = "s3_precheck_items"
    __table_args__ = (
        CheckConstraint(f"system in {SYSTEMS}", name="item_system"),
        CheckConstraint(f"kind in {KINDS}", name="item_kind"),
        CheckConstraint("comparator in ('=', '<=', '>=')", name="item_comparator"),
    )

    key: Mapped[str] = mapped_column(Text, primary_key=True)  # e.g. clean.quotes, library.period
    name: Mapped[str] = mapped_column(Text)
    about: Mapped[str] = mapped_column(Text)  # what it checks and why
    system: Mapped[str] = mapped_column(Text)  # the Liberty Machine system that owns it
    kind: Mapped[str] = mapped_column(Text)
    measure: Mapped[str] = mapped_column(Text)  # what the value is
    comparator: Mapped[str] = mapped_column(Text)
    threshold: Mapped[float] = mapped_column(Float)
    clean_version: Mapped[str | None] = mapped_column(Text)  # the cleaning version it belongs to


class FitoutPrecheck(Base):
    __tablename__ = "s3_fitout_prechecks"

    fitout_key: Mapped[str] = mapped_column(
        Text, ForeignKey("s3_fitouts.key", ondelete="CASCADE"), primary_key=True
    )
    item_key: Mapped[str] = mapped_column(Text, ForeignKey("s3_precheck_items.key"), primary_key=True)
    required: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    note: Mapped[str] = mapped_column(Text, default="", server_default="")

    fitout: Mapped[Fitout] = relationship(back_populates="prechecks")
    item: Mapped[PrecheckItem] = relationship()


class PrecheckResult(Base):
    __tablename__ = "s3_precheck_results"
    __table_args__ = (
        Index("precheck_results_latest", "fitout_key", "item_key", "checked_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    fitout_key: Mapped[str] = mapped_column(Text, ForeignKey("s3_fitouts.key", ondelete="CASCADE"))
    item_key: Mapped[str] = mapped_column(Text, ForeignKey("s3_precheck_items.key"))
    value: Mapped[float | None] = mapped_column(Float)
    passed: Mapped[bool] = mapped_column(Boolean)
    evidence: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    checked_by: Mapped[str] = mapped_column(Text, default="", server_default="")


class LibraryFact(Base):
    """What the library knows of a book (thorp/library_facts.py): its language, writer's years, the year it is
    placed in and the rule that placed it, its kind and voice and the rules that gave them, its Ogden-ness. Rebuilt
    by `thorp select facts`; the table is the dashboard's and SQL's view of the rows a composition reads."""

    __tablename__ = "facts"
    __table_args__ = {"schema": LIBRARY_SCHEMA}

    book: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    author: Mapped[str] = mapped_column(Text, default="", server_default="")
    source: Mapped[str] = mapped_column(Text)  # the collection: gutenberg, archive, local
    set: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(Text)
    translated: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    born: Mapped[int | None] = mapped_column(Integer)
    died: Mapped[int | None] = mapped_column(Integer)
    gate_death: Mapped[int | None] = mapped_column(Integer)  # the latest death among every credited name (S5 'period')
    year: Mapped[int | None] = mapped_column(Integer)
    year_basis: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    kind_rule: Mapped[str] = mapped_column(Text)
    voice: Mapped[str] = mapped_column(Text)
    voice_rule: Mapped[str] = mapped_column(Text)
    ogden: Mapped[float | None] = mapped_column(Float)
    ogden_from: Mapped[str] = mapped_column(Text, default="", server_default="")
    words: Mapped[int] = mapped_column(BigInteger)
    fetched: Mapped[str] = mapped_column(Text, default="", server_default="")
    held_out: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    control: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    title_key: Mapped[str] = mapped_column(Text, default="", server_default="")
    shelves: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")
    facts_fingerprint: Mapped[str] = mapped_column(Text)  # the build these rows belong to
    built_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Composition(Base):
    """One composing of a reading list from a declared selection: which selection (and its hash), drawn from which
    facts, what list it wrote (and its sha1), what it yielded and what the S3 gate's library prechecks said of it.
    Every composing is kept, so a fitout's books can always be traced to the words that chose them."""

    __tablename__ = "s3_compositions"
    __table_args__ = (Index("compositions_fitout", "fitout_key", "composed_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    fitout_key: Mapped[str] = mapped_column(Text)  # not a foreign key: a selection may be tried before its fitout exists
    ordinal: Mapped[int | None] = mapped_column(Integer)  # the stage
    spec: Mapped[dict] = mapped_column(JSONB)
    spec_hash: Mapped[str] = mapped_column(Text)
    facts_fingerprint: Mapped[str] = mapped_column(Text)
    list_path: Mapped[str] = mapped_column(Text)
    list_sha1: Mapped[str] = mapped_column(Text)
    books: Mapped[int] = mapped_column(Integer)
    words: Mapped[int] = mapped_column(BigInteger)
    summary: Mapped[dict] = mapped_column(JSONB)  # counts by language, kind, voice, source, period, Ogden-ness
    funnel: Mapped[list] = mapped_column(JSONB)  # [rule, books left, what it did]
    notes: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")
    prechecks: Mapped[list] = mapped_column(JSONB)  # the S3 gate's library items read on the list
    passed: Mapped[bool] = mapped_column(Boolean)
    against: Mapped[str] = mapped_column(Text, default="", server_default="")  # a list it was set beside
    diff: Mapped[dict | None] = mapped_column(JSONB)
    composed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    composed_by: Mapped[str] = mapped_column(Text, default="", server_default="")


VIEWS = {
    "s3_current_results": """
        create or replace view metasystem.s3_current_results as
        select distinct on (fitout_key, item_key) *
        from metasystem.s3_precheck_results
        order by fitout_key, item_key, checked_at desc, id desc""",
    "s3_readiness": """
        create or replace view metasystem.s3_readiness as
        select f.key as fitout_key,
               count(*) filter (where fp.required)                                    as required,
               count(*) filter (where fp.required and r.passed)                       as passed,
               count(*) filter (where fp.required and r.passed is distinct from true) as outstanding,
               count(*) filter (where not fp.required)                                as planned,
               coalesce(bool_and(coalesce(r.passed, false)) filter (where fp.required), false)
                 and count(*) filter (where fp.required) > 0                           as ready
        from metasystem.s3_fitouts f
        join metasystem.s3_fitout_prechecks fp on fp.fitout_key = f.key
        left join metasystem.s3_current_results r on r.fitout_key = fp.fitout_key and r.item_key = fp.item_key
        group by f.key""",
}


# ---- the Navigator's Wager (S4 intelligence's game; thorp/viable/s4_intelligence/wager.py), schema `metasystem`
GAME_SCHEMA = METASYSTEM


class WagerRound(Base):
    """A round: one lever pulled on a control voyage. Dealt by the Navigator on the Bet tab (or one of Ogden
    v0.1's own pairs); `pull_spec` is the voyage the lever makes, queued when the Navigator says so."""

    __tablename__ = "s4_rounds"
    __table_args__ = {"schema": METASYSTEM}

    key: Mapped[str] = mapped_column(Text, primary_key=True)  # the pull voyage's name
    preset: Mapped[str] = mapped_column(Text)  # the class page it was dealt on
    lever: Mapped[str] = mapped_column(Text)
    control: Mapped[str] = mapped_column(Text)  # the control voyage's name
    pull: Mapped[str] = mapped_column(Text)  # the pull voyage's name
    pull_spec: Mapped[dict] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(Text, default="dealt", server_default="dealt")  # dealt, queued
    dealt_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    queued_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class WagerBet(Base):
    """A chip: the Navigator's call of how the pull moves one card (and, for a bonus, the layer it falls in)."""

    __tablename__ = "s4_bets"
    __table_args__ = {"schema": METASYSTEM}

    round_key: Mapped[str] = mapped_column(Text, primary_key=True)
    card: Mapped[str] = mapped_column(Text, primary_key=True)
    player: Mapped[str] = mapped_column(Text, primary_key=True, default="Justin", server_default="Justin")
    move: Mapped[str] = mapped_column(Text)
    layer: Mapped[int | None] = mapped_column(Integer)
    placed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    practice: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")  # placed after the pull sailed


class LabRecord(Base):
    """A house of Masaq' Reach: one outside lab, its profile and its funding. The Reach's houses used to be
    two tuples in `thorp/labs.py`; they are rows now (12 November, Justin: "labs should be in postgres not
    hardcoded"), read through `thorp/lab_store.py`. `listed` separates the houses the Labs page shows from
    the ones only the leaderboard names (EleutherAI, Hugging Face)."""

    __tablename__ = "s4_labs"
    __table_args__ = {"schema": METASYSTEM}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    ordinal: Mapped[int] = mapped_column(Integer, unique=True)  # the order the Labs page shows
    listed: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")  # on the Labs page, or only the leaderboard
    category: Mapped[str] = mapped_column(Text, default="lab", server_default="lab")  # lab or research
    kind: Mapped[str] = mapped_column(Text, default="", server_default="")  # company, university group, collective, national infrastructure
    name: Mapped[str] = mapped_column(Text, unique=True)
    short: Mapped[str] = mapped_column(Text, default="", server_default="")
    families: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")  # regexes that match its models
    orgs: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")  # its Hugging Face organisations
    url: Mapped[str] = mapped_column(Text, default="", server_default="")  # its model organisation
    site: Mapped[str] = mapped_column(Text, default="", server_default="")  # its own door
    country: Mapped[str] = mapped_column(Text, default="", server_default="")  # the flag key in frontend/public/flags
    country_name: Mapped[str] = mapped_column(Text, default="", server_default="")
    hq: Mapped[str] = mapped_column(Text, default="", server_default="")
    founded: Mapped[str] = mapped_column(Text, default="", server_default="")
    blurb: Mapped[str] = mapped_column(Text, default="", server_default="")  # the card's one line
    description: Mapped[str] = mapped_column(Text, default="", server_default="")  # the house page's paragraph
    purpose: Mapped[str] = mapped_column(Text, default="", server_default="")
    flagship: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")  # the models it had shipped by the as-of date
    focus: Mapped[str] = mapped_column(Text, default="research", server_default="research")  # frontier, open fleet, enterprise, agents, research
    open_weights: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    funding: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # the split, its note, and the rounds
    gov: Mapped[dict | None] = mapped_column(JSONB)  # Washington, for the American houses
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# ---- the ships (schema `s1`, S1 operations; was `ship`): what a ship is, held in the database, not in code (Justin, 2026-11-08:
# "these things shouldn't be hardcoded, we have postgres for a reason"; "a ship has characteristics: size,
# training content, training methodology, voyages, discoveries"). Read through thorp/ship_store.py.
SHIP_SCHEMA = FLEET_SCHEMA  # R1 fleet viable system (was `s1` / `ship`)


class Harbour(Base):
    """A harbour: where ships lie, how deep it is, and who signs for the supplies that enter it."""

    __tablename__ = "harbours"
    __table_args__ = {"schema": SHIP_SCHEMA}

    key: Mapped[str] = mapped_column(Text, primary_key=True)  # phaleron, piraeus, zayton
    ordinal: Mapped[int] = mapped_column(Integer, unique=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    aka: Mapped[str] = mapped_column(Text, default="", server_default="")
    lane: Mapped[str] = mapped_column(Text)  # mac, vast, or foreign
    location: Mapped[str] = mapped_column(Text, default="", server_default="")
    about: Mapped[str] = mapped_column(Text, default="", server_default="")
    depth: Mapped[int | None] = mapped_column(BigInteger)  # the most parameters that may lie here; None: no bottom
    ship_builder: Mapped[str] = mapped_column(Text, default="", server_default="")  # who builds and signs the supplies
    foreign_only: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")  # outside models, not ours


class Size(Base):
    """A ship's size: one rung of the ladder (a preset), with its name and its role (300k The keel, 100m The
    explorer, 350m The trader), where it trains, how it is judged and the metrics that judge it."""

    __tablename__ = "sizes"
    __table_args__ = {"schema": SHIP_SCHEMA}

    preset: Mapped[str] = mapped_column(Text, primary_key=True)
    # the name the size is shown by when it is not its key (21 November: the 9m is shown as the 6m; the key, the run
    # ids and the files keep "9m", thorp/models/sizes.py); None is shown by the key
    shown: Mapped[str | None] = mapped_column(Text)
    ordinal: Mapped[int] = mapped_column(Integer, unique=True)  # smallest first
    name: Mapped[str] = mapped_column(Text, unique=True)
    role: Mapped[str] = mapped_column(Text)  # what a ship of this size is for
    overview: Mapped[str] = mapped_column(Text, default="", server_default="")
    kind: Mapped[str | None] = mapped_column(Text)  # nursery, proxy, or none
    vocab: Mapped[int | None] = mapped_column(Integer)
    trains_where: Mapped[str] = mapped_column(Text, default="", server_default="")
    # the hull: its shape, set here rather than in code (9 November, Justin: "each model's layers, width,
    # heads, head dim and set ... they need to be able to set in the postgres db"). head_dim is derived.
    layers: Mapped[int | None] = mapped_column(Integer)
    width: Mapped[int | None] = mapped_column(Integer)
    heads: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(Text, default="planned", server_default="planned")
    scored: Mapped[str] = mapped_column(Text, default="", server_default="")
    # [[name, what it measures, "live" | "to come"], ...]
    metrics: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")


class ShipRecord(Base):
    """A ship: a size fitted out one way (training content and method, the fitout). Named once and never
    renamed. Its voyages are its runs, one per seed."""

    __tablename__ = "ships"
    __table_args__ = {"schema": SHIP_SCHEMA}

    key: Mapped[str] = mapped_column(Text, primary_key=True)  # "<preset>:<fitout id>"
    name: Mapped[str] = mapped_column(Text, unique=True)
    preset: Mapped[str] = mapped_column(Text)  # the exact shape, a size or a variant of one (300k-h4)
    size: Mapped[str] = mapped_column(Text, ForeignKey(f"{SHIP_SCHEMA}.sizes.preset"))
    # legacy (18 November, migration u4x7a0d3g6j9): a ship is a base version or an arm of one, and its
    # provenance is base_key plus the run's spec_sha; a ship that names no fitout writes none
    fitout_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    subtitle: Mapped[str] = mapped_column(Text, default="", server_default="")  # the fitout in a line
    archived: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    status: Mapped[str] = mapped_column(Text, default="in service", server_default="in service")  # or "retired"
    retired_note: Mapped[str | None] = mapped_column(Text)  # why it was retired, in Justin's words where he gave them
    seeded_from: Mapped[dict | str | None] = mapped_column(JSONB)  # the run whose trained mind it starts from
    expedition: Mapped[str | None] = mapped_column(Text)  # the expedition that commissioned it
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class VoyageRecord(Base):
    """A voyage: one run of a ship (the run itself, its metrics and status, stay in the ledger)."""

    __tablename__ = "voyages"
    __table_args__ = (Index("voyages_ship", "ship_key"), {"schema": SHIP_SCHEMA})

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    ship_key: Mapped[str] = mapped_column(Text, ForeignKey(f"{SHIP_SCHEMA}.ships.key", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(Text)
    seed: Mapped[int | None] = mapped_column(Integer)
    started: Mapped[str | None] = mapped_column(Text)  # as the ledger records it (UTC, ISO)
