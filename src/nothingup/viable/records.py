r"""Nothing Up's records in Postgres, by the viable system (DECISIONS.md, "One store: Postgres, by the viable system",
approved 2026-11-08 13:42, Justin: "Approve, start phase 1"). One schema per system: `s1` operations, `s2`
coordination, `s3` control, `s3star` audit, `s4` intelligence, `s5` policy. Alembic (migrations/) makes and
changes these tables; nothing else does. The models share `models.Base`, so one metadata holds the whole store.

Phase 1, the small state that used to be JSON and JSONL in data/:

- **S2:** `helm` (who holds this Mac's helm; was helm.json; the lock itself stays an flock, which dies with its
  process), `lanes` (what each lane has out; was lanes.json).
- **S3:** `gate_decisions` and `gate_policy_decisions` (every decision of the gate and each policy's part in it;
  was gate-log.jsonl), `spend_events` (the charter's spend log, one row per hire and release; was
  charter-log.jsonl).
- **S3\*:** `audits` (each orphan or ghost the charter audit found and what was done).
- **S4:** `market_reads` (each Vast.ai price read; was charter-market.jsonl).
- **S5:** `policy_switches` (S5's switch over a policy's default; was policies.json), `policy_exceptions` and
  `policy_exception_matches` (the runs a policy does not govern, by name or pattern, and why; was
  policy-exceptions.json), `charter_terms` (each change to a charter term, the latest in force; was charter.json).
  The policies themselves (statement, check, default) stay in code (liberty_machine.POLICIES): they are checks, not data.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from nothingup.viable.s3_control.models import Base

PUBLIC = "public"
METASYSTEM = "metasystem"
FLEET = "fleet"
DATACENTRE = "datacentre"
LIBRARY = "library"
LMS = "lms"
CONSOLE = "console"
MUSEUM = "museum"
SCHEMAS = (PUBLIC, METASYSTEM, FLEET, DATACENTRE, LIBRARY, LMS, CONSOLE, MUSEUM)

BENCHMARK_CATEGORIES = (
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


# ---------------------------------------------------------------- R0 Metasystem — S2, coordination


class Helm(Base):
    """Who is at sea on this Mac's helm now: one row while it is held, none when it is free."""

    __tablename__ = "s2_helm"
    __table_args__ = {"schema": METASYSTEM}

    helm: Mapped[str] = mapped_column(Text, primary_key=True, default="mac", server_default="mac")
    name: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    pid: Mapped[int] = mapped_column(Integer)
    since: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Lane(Base):
    """What a lane of the standing queue has out (the Mac, Vast.ai); line null when it is in port."""

    __tablename__ = "s2_lanes"
    __table_args__ = (CheckConstraint("lane in ('mac', 'vast', 'au-dc')", name="lane_known"), {"schema": METASYSTEM})

    lane: Mapped[str] = mapped_column(Text, primary_key=True)
    line: Mapped[str | None] = mapped_column(Text)
    pid: Mapped[int | None] = mapped_column(Integer)
    since: Mapped[str | None] = mapped_column(
        Text
    )  # as the coordinator writes it (its own clock, HH:MM:SS or ISO)
    # how many seats the lane is running with (9 November: "all this should be stored in postgres"), so the
    # dashboard reads the coordinator's concurrency rather than guessing it from its own environment
    seats: Mapped[int | None] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# ---------------------------------------------------------------- S3, control


class GateDecision(Base):
    """One decision of the S3 gate: a voyage (or a fitout, a charter) asked, passed or refused."""

    __tablename__ = "s3_gate_decisions"
    __table_args__ = (
        CheckConstraint("verdict in ('passed', 'refused')", name="gate_verdict"),
        Index("gate_decisions_at", "at"),
        Index("gate_decisions_name", "name"),
        {"schema": METASYSTEM},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    name: Mapped[str | None] = mapped_column(
        Text
    )  # the voyage's name (its run, once the ledger is here)
    ship: Mapped[str | None] = mapped_column(Text)
    place: Mapped[str] = mapped_column(Text)  # where it was asked: voyage, fitout builder, charter
    verdict: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(
        Text, default="here", server_default="here"
    )  # here, a box's papers, imported

    policies: Mapped[list[GatePolicyDecision]] = relationship(
        back_populates="decision",
        cascade="all, delete-orphan",
        order_by="GatePolicyDecision.ordinal",
    )


class GatePolicyDecision(Base):
    """A policy's part in a gate decision: how it was applied (kept, excepted, advisory, bargain, refused), why."""

    __tablename__ = "s3_gate_policy_decisions"
    __table_args__ = {"schema": METASYSTEM}

    decision_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey(f"{METASYSTEM}.s3_gate_decisions.id", ondelete="CASCADE"), primary_key=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, primary_key=True)
    policy: Mapped[str] = mapped_column(Text)
    how: Mapped[str] = mapped_column(Text)
    why: Mapped[str | None] = mapped_column(Text)

    decision: Mapped[GateDecision] = relationship(back_populates="policies")


class SpendEvent(Base):
    """The charter's spend: a ship hired, a ship released (with what it cost). The fields every event carries are
    columns; the rest of what was recorded (the quote, the preset, the measured rate) is `detail`."""

    __tablename__ = "s3_spend_events"
    # `spend_events_provider_ref` is created by migration t7c8d9e0f1a2; without it here the next `alembic revision --autogenerate`
    # proposes to drop it
    __table_args__ = (
        Index("spend_events_instance", "instance"),
        Index("spend_events_provider_ref", "provider", "instance_ref"),
        {"schema": METASYSTEM},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    event: Mapped[str] = mapped_column(Text)  # hired, released
    instance: Mapped[int | None] = mapped_column(BigInteger)
    run_id: Mapped[str | None] = mapped_column(Text)
    detail: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    # 16 December (audit finding 10): which provider hired it, and its own id as text (Vast's `instance` is an integer; another
    # provider's is not). Existing rows are Vast's, with `instance_ref` the integer as text.
    provider: Mapped[str] = mapped_column(Text, default="vast", server_default="vast")
    instance_ref: Mapped[str | None] = mapped_column(Text)


class Allocation(Base):
    """One call of the purser (S3, thorp/viable/s3_control/purser.py): a queued voyage's waters, local or
    foreign, with both estimates and the reason, so S3* can set the estimate against what the voyage took and
    the market against the bill (DECISIONS.md, "The purser", 8 November). A row is written when a line's call
    changes, and again when the line is taken; `applied` says whether the call routed the line (S5's
    `purser` term `routing`) or was only advice."""

    __tablename__ = "s3_allocations"
    __table_args__ = (Index("allocations_line_at", "line", "at"), {"schema": METASYSTEM})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    line: Mapped[str] = mapped_column(Text)  # the queue line as written
    name: Mapped[str | None] = mapped_column(Text)  # the voyage's name
    run_id: Mapped[str | None] = mapped_column(Text)
    expedition: Mapped[str | None] = mapped_column(Text)
    waters: Mapped[str] = mapped_column(Text)  # local or foreign
    gpu: Mapped[str | None] = mapped_column(Text)  # the class it would sail on abroad
    local_min: Mapped[float | None] = mapped_column(Float)  # its time on this Mac
    local_home_min: Mapped[float | None] = mapped_column(Float)  # minutes from the call until home, sailing here
    foreign_min: Mapped[float | None] = mapped_column(Float)  # its time abroad, set-up included
    foreign_home_min: Mapped[float | None] = mapped_column(Float)  # minutes from the call until home, abroad
    cost: Mapped[float | None] = mapped_column(Float)  # the hire, at the market's last price for the class
    allowance: Mapped[float | None] = mapped_column(Float)  # what the day's allowance had left for it
    mode: Mapped[str] = mapped_column(Text)  # the purser's mode when it called: advisory or routing
    applied: Mapped[bool] = mapped_column(Boolean, default=False)
    reason: Mapped[str] = mapped_column(Text)


class Cycle(Base):
    """One turn of the queue's planning cycle (S3, thorp/viable/s3_control/cycle.py; S5's `cycle_hours`, twelve):
    what S3* found setting the last plan against what happened, what S4 had measured, the envelope S5 allowed,
    the plan the purser made and what it proposes to S5. The purser steers inside it every five minutes; this is
    the record a person, and the next cycle's audit, reads."""

    __tablename__ = "s3_cycles"
    __table_args__ = (Index("cycles_at", "at"), {"schema": METASYSTEM})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    hours: Mapped[float] = mapped_column(Float)  # the cycle's length when it ran (S5's cycle_hours)
    how: Mapped[str] = mapped_column(Text, default="by hand", server_default="by hand")  # scheduled, or by hand
    audit: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # S3*: plan against actual
    measured: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # S4: set-up, failures, rates
    envelope: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # S5: the ceilings in force
    plan: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # S3: the fleets tried, the one chosen
    proposals: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")  # to S5: Justin signs
    judged: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")  # the judgments made this turn
    seconds: Mapped[float | None] = mapped_column(Float)


# ---------------------------------------------------------------- S3*, audit


class Audit(Base):
    """What the charter audit found: an orphan (hired, labelled, not sailing) or a ghost (logged out, not listed)."""

    __tablename__ = "s3_audits"
    __table_args__ = (
        CheckConstraint("finding in ('orphan', 'ghost')", name="audit_finding"),
        {"schema": METASYSTEM},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finding: Mapped[str] = mapped_column(Text)
    instance: Mapped[int] = mapped_column(BigInteger)
    run_id: Mapped[str | None] = mapped_column(Text)
    action: Mapped[str] = mapped_column(
        Text
    )  # released, closed in the log, left (not asked to release)
    cost: Mapped[float | None] = mapped_column(Float)


# ---------------------------------------------------------------- S4, intelligence


class MarketRead(Base):
    """One price read from Vast.ai for one GPU: the best offer keeping the terms, and what the voyage would cost."""

    __tablename__ = "s4_market_reads"
    __table_args__ = (Index("market_reads_gpu_at", "gpu", "at"), {"schema": METASYSTEM})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    gpu: Mapped[str] = mapped_column(Text)
    offer_id: Mapped[int | None] = mapped_column(BigInteger)
    dph: Mapped[float] = mapped_column(Float)
    reliability: Mapped[float | None] = mapped_column(Float)
    hours: Mapped[float | None] = mapped_column(Float)
    cost: Mapped[float | None] = mapped_column(Float)


class Judgment(Base):
    """One thing S5's judge (metasystem.s5_judges) was asked that a number cannot say: today, why a fit-out died
    (thorp/viable/s4_intelligence/judge.py). `known` is what a person had already said the cause was, where one
    did, so the judge can be read against it; `said` is all the model said, `verdict` what was read out of it."""

    __tablename__ = "s4_judgments"
    __table_args__ = (Index("judgments_subject", "kind", "subject", "at"), {"schema": METASYSTEM})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    judge: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)  # fitout
    subject: Mapped[str] = mapped_column(Text)  # the instance
    known: Mapped[str | None] = mapped_column(Text)
    verdict: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    said: Mapped[str] = mapped_column(Text, default="", server_default="")
    seconds: Mapped[float | None] = mapped_column(Float)
    outcome: Mapped[str] = mapped_column(Text, default="ok", server_default="ok")  # ok, unreadable, failed, timeout


# ---------------------------------------------------------------- S5, policy


class PolicyCategory(Base):
    """S5's five categories (liberty_machine.CATEGORIES): the question each group of policies answers."""

    __tablename__ = "s5_policy_categories"
    __table_args__ = {"schema": METASYSTEM}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    about: Mapped[str] = mapped_column(Text, default="", server_default="")
    ordinal: Mapped[int] = mapped_column(Integer)
    # the company category this group sits under (22 November): all five of the lab's groups sit under Lab
    company_category: Mapped[str] = mapped_column(
        ForeignKey(f"{METASYSTEM}.s5_company_categories.key"), default="lab", server_default="lab"
    )


class CompanyCategory(Base):
    """The company's five categories of policy, one per article of the charter (22 November): Purpose, Lab, Recall,
    Licence, Garden. The question each answers and who decides it (a recommendation: the board is not yet registered)."""

    __tablename__ = "s5_company_categories"
    __table_args__ = {"schema": METASYSTEM}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    article: Mapped[str] = mapped_column(Text, default="", server_default="")
    question: Mapped[str] = mapped_column(Text, default="", server_default="")
    about: Mapped[str] = mapped_column(Text, default="", server_default="")
    decider: Mapped[str] = mapped_column(Text, default="", server_default="")
    ordinal: Mapped[int] = mapped_column(Integer, default=0, server_default="0")


class CompanyPolicy(Base):
    """A policy of the company's other four categories, and where it stands: decided (Justin's words are on record),
    proposed (an S5 proposal asks it), owed (nothing yet) or charter (the charter says it, no rule yet). The lab's live
    policies are metasystem.s5_policies, not here."""

    __tablename__ = "s5_company_policies"
    __table_args__ = (
        CheckConstraint("status in ('decided', 'proposed', 'owed', 'charter')", name="company_policies_status_check"),
        {"schema": METASYSTEM},
    )

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    company_category: Mapped[str] = mapped_column(ForeignKey(f"{METASYSTEM}.s5_company_categories.key"), index=True)
    title: Mapped[str] = mapped_column(Text)
    says: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    basis: Mapped[str] = mapped_column(Text, default="", server_default="")
    proposal_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)  # metasystem.s5_proposals.id
    ordinal: Mapped[int] = mapped_column(Integer, default=0, server_default="0")


class PolicyRow(Base):
    """S5's policies as records (liberty_machine.POLICIES): the statement, when Justin adopted it, whether it is
    enforced, whether a written opt-in admits it, and the category it is read under. The check itself stays Python
    (liberty_machine's CHECKS, by key): a database cannot hold behaviour."""

    __tablename__ = "s5_policies"
    __table_args__ = {"schema": METASYSTEM}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    category: Mapped[str] = mapped_column(ForeignKey(f"{METASYSTEM}.s5_policy_categories.key"), index=True)
    where_at: Mapped[str] = mapped_column(Text, default="gate", server_default="gate")
    statement: Mapped[str] = mapped_column(Text)
    adopted: Mapped[str] = mapped_column(Text, default="", server_default="")
    enforced: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    opt_in: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    ordinal: Mapped[int] = mapped_column(Integer, default=0, server_default="0")


class PolicySwitch(Base):
    """S5's switch over a policy's default (liberty_machine.POLICIES): enforced or not, and in whose words."""

    __tablename__ = "s5_policy_switches"
    __table_args__ = {"schema": METASYSTEM}

    policy: Mapped[str] = mapped_column(Text, primary_key=True)
    enforced: Mapped[bool] = mapped_column(Boolean)
    words: Mapped[str] = mapped_column(Text, default="", server_default="")
    set_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RunVersion(Base):
    """S1: a plan's version, `1.2.3` (8 November, Justin: "we need a numbering version for runs. with 1.2.3 where
    major version is the journey of the ship, so order of the pretraining and postraining, the minor version is the
    content and the last number can be something else"). **Major** is the journey — the ordered stages a ship lives
    through (pretraining today; a tutor or a post-training stage when one exists). **Minor** is the content — the
    corpus list and its bytes, the tokeniser, the cleaning. **Patch** is everything else that changes the plan: the
    shape, the optimiser, the scaffold's cards and schedule, a teacher. A seed is not a version: two seeds are one
    plan sailed twice. The numbers are assigned on first sight and never reused, so a plan has one version and a
    name may have many runs."""

    __tablename__ = "run_versions"
    __table_args__ = (Index("run_versions_plan", "journey_fp", "content_fp", "params_fp"), {"schema": FLEET})

    version: Mapped[str] = mapped_column(Text, primary_key=True)  # "1.2.3"
    major: Mapped[int] = mapped_column(Integer)
    minor: Mapped[int] = mapped_column(Integer)
    patch: Mapped[int] = mapped_column(Integer)
    journey_fp: Mapped[str] = mapped_column(Text)  # sha1 of the stage sequence
    content_fp: Mapped[str] = mapped_column(Text)  # sha1 of the corpus, its bytes, the tokeniser, the cleaning
    params_fp: Mapped[str] = mapped_column(Text)  # sha1 of everything else that changes the plan
    journey: Mapped[str] = mapped_column(Text, default="", server_default="")  # the stages, in words
    first_spec: Mapped[str] = mapped_column(Text, default="", server_default="")  # the spec that made it
    last_run: Mapped[str | None] = mapped_column(Text)  # a run id that sailed it
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PolicyException(Base):
    """A written exception: the runs a policy does not govern, and the reason."""

    __tablename__ = "s5_policy_exceptions"
    __table_args__ = {"schema": METASYSTEM}

    policy: Mapped[str] = mapped_column(Text, primary_key=True)
    reason: Mapped[str] = mapped_column(Text)
    adopted: Mapped[str] = mapped_column(Text, default="", server_default="")
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # an exception with no end is a silent repeal
    extra: Mapped[dict] = mapped_column(
        JSONB, default=dict, server_default="{}"
    )  # what else was written (follow_ups)

    matches: Mapped[list[PolicyExceptionMatch]] = relationship(
        back_populates="exception",
        cascade="all, delete-orphan",
        order_by="PolicyExceptionMatch.ordinal",
    )


class PolicyExceptionMatch(Base):
    """A run an exception covers, by its name, or by a glob over names."""

    __tablename__ = "s5_policy_exception_matches"
    __table_args__ = (
        CheckConstraint("kind in ('run', 'pattern')", name="match_kind"),
        {"schema": METASYSTEM},
    )

    policy: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{METASYSTEM}.s5_policy_exceptions.policy", ondelete="CASCADE"), primary_key=True
    )
    kind: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[str] = mapped_column(Text, primary_key=True)
    ordinal: Mapped[int] = mapped_column(Integer)

    exception: Mapped[PolicyException] = relationship(back_populates="matches")


class CharterTerm(Base):
    """A change to one of the charter's terms (s5_policy/charter.DEFAULTS); the latest per term is in force."""

    __tablename__ = "s5_charter_terms"
    __table_args__ = (Index("charter_terms_term", "term", "id"), {"schema": METASYSTEM})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    term: Mapped[str] = mapped_column(Text)
    value: Mapped[dict | list | str | int | float | bool] = mapped_column(JSONB)
    words: Mapped[str] = mapped_column(Text, default="", server_default="")
    set_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# ---------------------------------------------------------------- phase 1b


class OutsideReading(Base):
    """S4: a reading of an outside model (or of the field): a deck, a knockout, the logic deck, a book list scored,
    the chain grades. `name` is what the file under data/compare/ was called (deck-EleutherAI--pythia-14m), so a
    reading is found as it always was; `kind` and `model` say what it is and of whom."""

    __tablename__ = "s4_outside_readings"
    __table_args__ = (Index("outside_readings_kind_model", "kind", "model"), {"schema": METASYSTEM})

    name: Mapped[str] = mapped_column(Text, primary_key=True)
    kind: Mapped[str] = mapped_column(
        Text
    )  # chain-grades, deck, knockout, knockout-deck, logic, scored, other
    model: Mapped[str | None] = mapped_column(Text)
    reading: Mapped[dict] = mapped_column(JSONB)
    read_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BacklogItem(Base):
    """S4: the backlog (DECISIONS.md, "The catch-up rule"): work that may run when a lane would otherwise idle while
    a decision waits. An item is a queue line that was displaced, or a next step an expedition named, **with the
    decision it still feeds**. It is valid only when it still sails (the gate would pass it today) and still decides
    (the decision it feeds is open); the audit writes that verdict and its reason, and a struck item keeps its reason,
    so the list can be read and kept finite."""

    __tablename__ = "s4_backlog"
    __table_args__ = (
        CheckConstraint(
            "state in ('valid', 'blocked', 'struck', 'sailed', 'unknown')", name="backlog_state"
        ),
        Index("backlog_state", "state"),
        {"schema": METASYSTEM},
    )

    line: Mapped[str] = mapped_column(Text, primary_key=True)  # as it would be written in the queue
    expedition: Mapped[str] = mapped_column(
        Text, default="", server_default=""
    )  # the expedition it belongs to
    decision: Mapped[str] = mapped_column(
        Text, default="", server_default=""
    )  # the open decision it still feeds
    control: Mapped[str] = mapped_column(
        Text, default="", server_default=""
    )  # the voyage it is read against
    prediction: Mapped[str] = mapped_column(
        Text, default="", server_default=""
    )  # pre-registered, as written then
    minutes: Mapped[float | None] = mapped_column(
        Float
    )  # its last like it on this Mac (waters._like_run)
    gain: Mapped[float | None] = mapped_column(
        Float
    )  # expected gain an hour on its ship's objective
    state: Mapped[str] = mapped_column(Text, default="unknown", server_default="unknown")
    why: Mapped[str] = mapped_column(
        Text, default="", server_default=""
    )  # the audit's reason, or the striker's
    source: Mapped[str] = mapped_column(Text, default="", server_default="")  # where it came from
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Crowning(Base):
    """S1: a ship crowned its size's version n (Nothing Up 9m v2): the ship, its chaining lift, when. Was
    thorp-versions.json. A version rises only when a new ship beats the last by more than the noise."""

    __tablename__ = "crownings"
    __table_args__ = (Index("crownings_ship", "ship_key"), {"schema": FLEET})

    preset: Mapped[str] = mapped_column(Text, primary_key=True)
    v: Mapped[int] = mapped_column(Integer, primary_key=True)
    ship_key: Mapped[str] = mapped_column(Text)
    ship: Mapped[str] = mapped_column(Text)
    chaining_lift: Mapped[float] = mapped_column(Float)
    crowned: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class StoreList(Base):
    """S1: a ship's store, frozen (scripts/make_stores.py): the list it is, its books and tokens, how it was ranked,
    the list's content hash (the stores rule refuses a store changed since). Was stores.json."""

    __tablename__ = "stores"
    __table_args__ = {"schema": LIBRARY}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    path: Mapped[str] = mapped_column(Text)
    books: Mapped[int] = mapped_column(Integer)
    tokens: Mapped[int] = mapped_column(BigInteger)
    sha1: Mapped[str] = mapped_column(Text)
    measures: Mapped[dict] = mapped_column(
        JSONB, default=dict, server_default="{}"
    )  # ranked_by, repeat_rate, ...
    frozen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Intake(Base):
    """S1: an intake, a book list put through the intake gate (thorp acquire). Was acquisition/intakes/<id>.json."""

    __tablename__ = "intakes"
    __table_args__ = {"schema": LIBRARY}

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    list: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)
    started: Mapped[str | None] = mapped_column(Text)
    finished: Mapped[str | None] = mapped_column(Text)
    record: Mapped[dict] = mapped_column(
        JSONB
    )  # the whole record as acquisition writes it (counts, rules, bytes)


class IntakeVerdict(Base):
    """S1: one book's verdict at the intake gate (or by an older path), as logged. Was acquisition/log.jsonl."""

    __tablename__ = "intake_verdicts"
    __table_args__ = (Index("intake_verdicts_intake", "intake_id"), Index("intake_verdicts_book", "book_id"),
                      {"schema": LIBRARY})  # fmt: skip

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    intake_id: Mapped[str | None] = mapped_column(Text)  # none for a book taken in by an older path
    how: Mapped[str | None] = mapped_column(Text)
    book_id: Mapped[str | None] = mapped_column(Text)
    verdict: Mapped[str | None] = mapped_column(Text)
    entry: Mapped[dict] = mapped_column(
        JSONB
    )  # the rest: title, authors, source, set, refused, notes, ...


class IntakeHolder(Base):
    """S2's record of the intake taking books in now (the lock stays an flock). Was acquisition/intake.json."""

    __tablename__ = "intake_holder"
    __table_args__ = {"schema": LIBRARY}

    lock: Mapped[str] = mapped_column(
        Text, primary_key=True, default="intake", server_default="intake"
    )
    id: Mapped[str] = mapped_column(Text)
    list: Mapped[str | None] = mapped_column(Text)
    pid: Mapped[int] = mapped_column(Integer)
    since: Mapped[str] = mapped_column(Text)


class TokeniserRecord(Base):
    """Library (`library.tokenisers`): normalised tokeniser registry with typed settings, summary BPT metrics,
    lineage (`pieces_of_id`), and official preset governance."""

    __tablename__ = "tokenisers"
    __table_args__ = (
        CheckConstraint("kind IN ('spm-bpe', 'byte-bpe', 'hf')", name="tokenisers_kind_check"),
        CheckConstraint("vocab_size > 0", name="tokenisers_vocab_size_check"),
        CheckConstraint("clean IN ('raw', 'unwrap-v1', 'unwrap-v2', 'marks-v1')", name="tokenisers_clean_check"),
        {"schema": LIBRARY},
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    preset_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    kind: Mapped[str] = mapped_column(Text, nullable=False, default="spm-bpe", server_default="spm-bpe")
    vocab_size: Mapped[int] = mapped_column(Integer, nullable=False, default=16384, server_default="16384")
    clean: Mapped[str] = mapped_column(Text, nullable=False, default="raw", server_default="raw")
    byte_fallback: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    split_digits: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    commercial_clean: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    symbols: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, default=list, server_default="{}")
    pieces_of_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{LIBRARY}.tokenisers.id", ondelete="RESTRICT"), nullable=True
    )
    doc_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    sample_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    prose_bpt: Mapped[float | None] = mapped_column(Float, nullable=True)
    code_bpt: Mapped[float | None] = mapped_column(Float, nullable=True)
    byte_fallback_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    storage_uri: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    trainer_config: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict, server_default="{}")
    official: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    why: Mapped[str | None] = mapped_column(Text, nullable=True)
    decision_slug: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{METASYSTEM}.s5_decisions.slug", ondelete="SET NULL"), nullable=True
    )
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    def settings_dict(self) -> dict:
        """Reconstruct the full canonical build settings dict from typed columns + `trainer_config`."""
        out: dict = {
            "kind": self.kind,
            "vocab": int(self.vocab_size),
            "byte_fallback": bool(self.byte_fallback),
            "clean": self.clean,
            "split_digits": bool(self.split_digits),
            "symbols": list(self.symbols or []),
        }
        if self.pieces_of_id:
            out["pieces_of"] = self.pieces_of_id
        for k, v in (self.trainer_config or {}).items():
            out.setdefault(k, v)
        return out


class TokeniserDocument(Base):
    """Library (`library.tokeniser_documents`): a document sampled to train a tokeniser's merges, with per-doc stats."""

    __tablename__ = "tokeniser_documents"
    __table_args__ = (Index("tokeniser_documents_document_idx", "document_id"), {"schema": LIBRARY})

    tokeniser_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{LIBRARY}.tokenisers.id", ondelete="CASCADE"), primary_key=True
    )
    document_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{LIBRARY}.documents.id", ondelete="RESTRICT"), primary_key=True
    )
    bucket: Mapped[str | None] = mapped_column(Text, nullable=True)
    bytes_sampled: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    token_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    byte_fallback_rate: Mapped[float | None] = mapped_column(Float, nullable=True)


# Backwards-compatible symbol alias for callers importing `TokeniserBook`
TokeniserBook = TokeniserDocument


class TableTalk(Base):
    """Fleet: a question put to a ship at the table and its answer (thorp/table.py). Was table/<voyage>.jsonl."""

    __tablename__ = "table_talk"
    __table_args__ = (Index("table_talk_voyage", "voyage", "at"), {"schema": FLEET})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    voyage: Mapped[str] = mapped_column(Text)  # the voyage's name, as the file was named
    run_id: Mapped[str | None] = mapped_column(Text)
    step: Mapped[int | None] = mapped_column(Integer)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    temperature: Mapped[float | None] = mapped_column(Float)
    seed: Mapped[int | None] = mapped_column(Integer)
    stopped: Mapped[str | None] = mapped_column(Text)


def tables():
    """The tables this module defines (the records), not the fitouts, the Wager or the ships beside them."""
    return [m.local_table for m in Base.registry.mappers if m.class_.__module__ == __name__]


# ---------------------------------------------------------------- the schedule (S2), and its judge (S5)


class ScheduledJob(Base):
    """S2: a job Nothing Up runs on a schedule (Justin, 8 November: "thorps schedules tasks shouldn't be in claude code, but
    rather part of our Liberty Machine model and in postgres"). A cron (five fields, this Mac's local time) or one time; a job is
    either a command, or a prompt put to the judge (S5's choice of Nothing Up's most capable model). `system` is the Liberty Machine
    system that owns the job's purpose; `limits` its bounds (max_minutes, cwd)."""

    __tablename__ = "s2_schedule_jobs"
    __table_args__ = (
        CheckConstraint("kind in ('judge', 'command')", name="job_kind"),
        CheckConstraint("(cron is null) <> (fire_at is null)", name="job_when"),
        CheckConstraint("system in ('S1', 'S2', 'S3', 'S3*', 'S4', 'S5')", name="job_system"),
        {"schema": METASYSTEM},
    )

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text, default="", server_default="")
    system: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    cron: Mapped[str | None] = mapped_column(Text)
    fire_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    prompt: Mapped[str | None] = mapped_column(Text)  # for the judge, word for word
    command: Mapped[str | None] = mapped_column(Text)  # for a command (sh -c)
    limits: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    source: Mapped[str] = mapped_column(Text, default="", server_default="")  # where it came from
    words: Mapped[str] = mapped_column(
        Text, default="", server_default=""
    )  # who set it up or changed it, when
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    enabled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )  # due times before this are not owed

    firings: Mapped[list[JobFiring]] = relationship(back_populates="job", order_by="JobFiring.id")


class JobFiring(Base):
    """S2: one firing of a job: the time it was due, who judged it (or the command), how it ended, what it said."""

    __tablename__ = "s2_schedule_firings"
    __table_args__ = (
        Index(
            "schedule_firings_once", "job_key", "due_at", unique=True
        ),  # a due time fires once, whatever ticks
        CheckConstraint(
            "outcome in ('running', 'ok', 'failed', 'timeout', 'missed')", name="firing_outcome"
        ),
        {"schema": METASYSTEM},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_key: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{METASYSTEM}.s2_schedule_jobs.key", ondelete="CASCADE")
    )
    due_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    judge: Mapped[str | None] = mapped_column(
        Text
    )  # the judge's name (claude, a Nothing Up ship), or 'command'
    outcome: Mapped[str] = mapped_column(Text, default="running", server_default="running")
    exit_code: Mapped[int | None] = mapped_column(Integer)
    pid: Mapped[int | None] = mapped_column(Integer)
    summary: Mapped[str] = mapped_column(
        Text, default="", server_default=""
    )  # the end of what it said
    output_path: Mapped[str | None] = mapped_column(Text)  # all it said, under data/runs/schedule/

    job: Mapped[ScheduledJob] = relationship(back_populates="firings")


class Judge(Base):
    """S5: which model judges the jobs that need judgment, "Nothing up my sleeve's most capable model" (Justin: "claude initially but
    eventually a thorp model"). Every choice kept; the latest is in force. `command` is the argv the prompt is given to
    (on stdin), so a Nothing Up model takes over by a new row, not a change of code."""

    __tablename__ = "s5_judges"
    __table_args__ = {"schema": METASYSTEM}

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(Text)  # claude, or thorp:<ship>
    command: Mapped[list] = mapped_column(
        JSONB
    )  # e.g. ["claude", "-p"]; the prompt arrives on stdin
    words: Mapped[str] = mapped_column(Text, default="", server_default="")
    set_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PersonaMaster(Base):
    """S4: the master list of persona directions: one row per character trait, with the two contrasting system
    prompts that define it. The vectors (PersonaVector) point here, so a trait is named once and every model's
    reading of it hangs off the same key."""

    __tablename__ = "s4_persona_master"
    __table_args__ = {"schema": METASYSTEM}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    positive: Mapped[str] = mapped_column(Text)
    negative: Mapped[str] = mapped_column(Text)
    about: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PersonaVector(Base):
    """S4: one trait's direction in one model at one layer: the residual-stream difference between the trait's
    and its opposite's system prompt, with the norm, its projection on a plain prompt, and the cosine. A model's
    reading is replaced whole when the probe is run again."""

    __tablename__ = "s4_persona_vectors"
    __table_args__ = (
        UniqueConstraint("model", "trait_key", "layer", name="persona_vectors_model_trait_layer"),
        Index("persona_vectors_model", "model"),
        {"schema": METASYSTEM},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    model: Mapped[str] = mapped_column(Text)
    trait_key: Mapped[str] = mapped_column(ForeignKey(f"{METASYSTEM}.s4_persona_master.key", ondelete="CASCADE"))
    layer: Mapped[int] = mapped_column(Integer)
    width: Mapped[int] = mapped_column(Integer)
    vector: Mapped[list] = mapped_column(JSONB)
    norm: Mapped[float] = mapped_column(Float)
    projection: Mapped[float | None] = mapped_column(Float)
    cosine: Mapped[float | None] = mapped_column(Float)
    read_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Yard(Base):
    """S1: a yard that runs voyages — this machine, or a contributor's. The id is stable per machine; the
    compute it describes is what a coordinator needs to decide what work it can be given."""

    __tablename__ = "yards"
    __table_args__ = {"schema": FLEET}

    yard_id: Mapped[str] = mapped_column(Text, primary_key=True)
    owner: Mapped[str | None] = mapped_column(Text)
    compute: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Work(Base):
    """Fleet: a unit of work a yard can claim — one spec, its goal, and the run and bundle that answered it.
    The local queue is the degenerate case: one yard claims every line."""

    __tablename__ = "work"
    __table_args__ = (Index("work_status", "status"), {"schema": FLEET})

    work_id: Mapped[str] = mapped_column(Text, primary_key=True)  # the spec's SHA-1, as the run id
    spec_sha: Mapped[str] = mapped_column(Text)
    goal: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, default="open")  # open, claimed, posted, verified, rejected
    claimed_by: Mapped[str | None] = mapped_column(Text)
    run_id: Mapped[str | None] = mapped_column(Text)
    bundle_sha: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    posted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ProviderCredential(Base):
    """Public substrate: a compute provider's credential, in the store rather than a file (Vast.ai's API key)."""

    __tablename__ = "provider_credentials"
    __table_args__ = {"schema": PUBLIC}

    provider: Mapped[str] = mapped_column(Text, primary_key=True)
    key: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ComputeResource(Base):
    """S3 control: a machine the yard can run on — this Mac or a hired cloud box. `specs` is what it is, `bench` is
    what a test measured (tokens/s, peak memory, the preset tested), and `caps` is what it may spend or run
    per day and week."""

    __tablename__ = "s3_compute_resources"
    __table_args__ = {"schema": METASYSTEM}

    resource_id: Mapped[str] = mapped_column(Text, primary_key=True)
    yard_id: Mapped[str | None] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)  # mac | cloud
    name: Mapped[str] = mapped_column(Text)
    specs: Mapped[dict | None] = mapped_column(JSONB)
    bench: Mapped[dict | None] = mapped_column(JSONB)
    caps: Mapped[dict | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(Text, default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RunSpecRow(Base):
    """Fleet: immutable canonical RunSpec JSONB document in Postgres (`fleet.run_specs`)."""

    __tablename__ = "run_specs"
    __table_args__ = (
        Index("run_specs_charter_idx", "size", "charter_version", "arm"),
        {"schema": FLEET},
    )

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    schema_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    size: Mapped[str | None] = mapped_column(Text)
    charter_version: Mapped[int | None] = mapped_column(Integer)
    arm: Mapped[str | None] = mapped_column(Text)
    seed: Mapped[int | None] = mapped_column(Integer)
    spec: Mapped[dict] = mapped_column(JSONB)
    canonical_sha1: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_by: Mapped[str | None] = mapped_column(Text)


class Benchmark(Base):
    """Fleet: canonical benchmark/test registry (`fleet.benchmarks`)."""

    __tablename__ = "benchmarks"
    __table_args__ = {"schema": FLEET}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(
        Enum(*BENCHMARK_CATEGORIES, name="benchmark_category", schema=FLEET, create_type=False)
    )
    primary_metric: Mapped[str] = mapped_column(Text)
    better: Mapped[str] = mapped_column(
        Enum("higher", "lower", name="benchmark_direction", schema=FLEET, create_type=False)
    )
    version: Mapped[str] = mapped_column(Text, default="", server_default="")
    description: Mapped[str] = mapped_column(Text, default="", server_default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Publisher(Base):
    """Fleet: a benchmark's publishing institution (`fleet.publishers`)."""

    __tablename__ = "publishers"
    __table_args__ = {"schema": FLEET}

    publisher_key: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)


class BenchmarkPublisher(Base):
    """Fleet: benchmark → publisher, in attribution order (`fleet.benchmark_publishers`)."""

    __tablename__ = "benchmark_publishers"
    __table_args__ = (
        Index("benchmark_publishers_publisher_idx", "publisher_key"),
        {"schema": FLEET},
    )

    benchmark_key: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{FLEET}.benchmarks.key", ondelete="CASCADE"), primary_key=True
    )
    publisher_key: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{FLEET}.publishers.publisher_key", ondelete="CASCADE"), primary_key=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, default=0, server_default="0")


class LeaderboardModel(Base):
    """Fleet: canonical model registry — strictly 1 row per model (`fleet.models`)."""

    __tablename__ = "models"
    __table_args__ = (
        CheckConstraint("kind IN ('ship', 'outside')", name="models_kind_check"),
        UniqueConstraint("org", "name", name="models_org_name_key"),
        Index("models_kind_idx", "kind"),
        {"schema": FLEET},
    )

    model_key: Mapped[str] = mapped_column(Text, primary_key=True)
    kind: Mapped[str] = mapped_column(Text)  # 'ship' | 'outside'
    name: Mapped[str] = mapped_column(Text)
    org: Mapped[str] = mapped_column(Text, default="", server_default="")
    params_m: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class LeaderboardModelVariant(Base):
    """Fleet: per-(base, tuning) variant of a canonical model (`fleet.model_variants`)."""

    __tablename__ = "model_variants"
    __table_args__ = (
        CheckConstraint(
            "licence_track IS NULL OR licence_track IN ('research', 'commercial')",
            name="model_variants_licence_track_check",
        ),
        UniqueConstraint("model_key", "base", "tuning", name="model_variants_unique_slot"),
        Index("model_variants_model_idx", "model_key"),
        Index("model_variants_run_id_idx", "run_id"),
        Index("model_variants_ship_base_idx", "ship_base_id"),
        {"schema": FLEET},
    )

    variant_key: Mapped[str] = mapped_column(Text, primary_key=True)
    model_key: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{FLEET}.models.model_key", ondelete="CASCADE")
    )
    base: Mapped[str] = mapped_column(Text, default="", server_default="")
    tuning: Mapped[str] = mapped_column(Text, default="base", server_default="base")
    params_m: Mapped[float | None] = mapped_column(Float)
    run_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{FLEET}.runs.run_id", ondelete="SET NULL")
    )
    ship_base_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{FLEET}.ship_bases.id", ondelete="SET NULL"), nullable=True
    )
    licence_track: Mapped[str | None] = mapped_column(Text, nullable=True)
    hf_repo: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class LeaderboardScore(Base):
    """Fleet: relational score row linked to a benchmark, model, and variant (`fleet.scores`)."""

    __tablename__ = "scores"
    __table_args__ = (
        UniqueConstraint(
            "benchmark_key",
            "variant_key",
            "step",
            "metric",
            "benchmark_version",
            name="scores_unique_reading",
        ),
        Index("scores_benchmark_metric_idx", "benchmark_key", "metric"),
        Index("scores_model_benchmark_idx", "model_key", "benchmark_key"),
        Index("scores_variant_benchmark_idx", "variant_key", "benchmark_key"),
        {"schema": FLEET},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    benchmark_key: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{FLEET}.benchmarks.key", ondelete="CASCADE")
    )
    model_key: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{FLEET}.models.model_key", ondelete="CASCADE")
    )
    variant_key: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{FLEET}.model_variants.variant_key", ondelete="CASCADE")
    )
    step: Mapped[int] = mapped_column(Integer, default=-1, server_default="-1")
    metric: Mapped[str] = mapped_column(Text)
    value: Mapped[float] = mapped_column(Float)
    se: Mapped[float | None] = mapped_column(Float)
    n: Mapped[int | None] = mapped_column(Integer)
    benchmark_version: Mapped[str] = mapped_column(Text, default="", server_default="")
    clean: Mapped[str] = mapped_column(Text, default="", server_default="")
    source: Mapped[str] = mapped_column(Text, default="", server_default="")
    read_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuDcNode(Base):
    """Fleet: Australian sovereign data-centre SSH compute host (`datacentre.nodes`)."""

    __tablename__ = "nodes"
    __table_args__ = (
        CheckConstraint("status IN ('idle', 'leased', 'draining', 'offline')", name="nodes_status_check"),
        CheckConstraint("gpu_count >= 1", name="nodes_gpu_count_pos"),
        Index("nodes_status_idx", "status", "gpu_model"),
        {"schema": DATACENTRE},
    )

    node_id: Mapped[str] = mapped_column(Text, primary_key=True)
    provider_id: Mapped[str] = mapped_column(Text, default="au-dc", server_default="au-dc")
    operator: Mapped[str] = mapped_column(Text)
    facility: Mapped[str] = mapped_column(Text)
    city: Mapped[str] = mapped_column(Text, default="Melbourne", server_default="Melbourne")
    state: Mapped[str] = mapped_column(Text, default="VIC", server_default="VIC")
    country: Mapped[str] = mapped_column(Text, default="AU", server_default="AU")
    host: Mapped[str] = mapped_column(Text)
    ssh_port: Mapped[int] = mapped_column(Integer, default=22, server_default="22")
    ssh_user: Mapped[str] = mapped_column(Text, default="root", server_default="root")
    ssh_key_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    gpu_model: Mapped[str] = mapped_column(Text)
    gpu_count: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    vram_gb: Mapped[int] = mapped_column(Integer, default=80, server_default="80")
    dph_aud: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0")
    dph_usd: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0")
    cooling: Mapped[str] = mapped_column(Text, default="direct_liquid", server_default="direct_liquid")
    pue: Mapped[float | None] = mapped_column(Float, nullable=True)
    container_isolation: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    docker_image: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(Text, default="idle", server_default="idle")
    leased_by_run: Mapped[str | None] = mapped_column(Text, nullable=True)
    leased_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuDcSlurmCluster(Base):
    """Fleet: Australian sovereign data-centre Slurm cluster (Mode A push & Mode B outbound bridge)."""

    __tablename__ = "slurm_clusters"
    __table_args__ = (
        CheckConstraint("mode IN ('mode_a_ssh', 'mode_a_rest', 'mode_b_bridge')", name="slurm_mode_check"),
        CheckConstraint(
            "container_runtime IN ('pyxis', 'apptainer', 'singularity', 'docker', 'bare')",
            name="slurm_runtime_check",
        ),
        CheckConstraint("status IN ('online', 'draining', 'offline')", name="slurm_status_check"),
        CheckConstraint("gpu_count >= 1", name="slurm_gpu_count_pos"),
        CheckConstraint("grace_time_s >= 0", name="slurm_grace_nonneg"),
        Index("slurm_clusters_status_idx", "status", "mode", "gpu_model"),
        {"schema": DATACENTRE},
    )

    cluster_id: Mapped[str] = mapped_column(Text, primary_key=True)
    provider_id: Mapped[str] = mapped_column(Text, default="au-dc", server_default="au-dc")
    org_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False), nullable=True)
    operator: Mapped[str] = mapped_column(Text)
    facility: Mapped[str] = mapped_column(Text)
    city: Mapped[str] = mapped_column(Text, default="Melbourne", server_default="Melbourne")
    state: Mapped[str] = mapped_column(Text, default="VIC", server_default="VIC")
    country: Mapped[str] = mapped_column(Text, default="AU", server_default="AU")
    mode: Mapped[str] = mapped_column(Text, default="mode_b_bridge", server_default="mode_b_bridge")
    login_host: Mapped[str | None] = mapped_column(Text, nullable=True)
    ssh_port: Mapped[int] = mapped_column(Integer, default=22, server_default="22")
    ssh_user: Mapped[str] = mapped_column(Text, default="nothingup", server_default="nothingup")
    ssh_key_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    rest_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    rest_api_version: Mapped[str] = mapped_column(Text, default="v0.0.41", server_default="v0.0.41")
    rest_token_env: Mapped[str | None] = mapped_column(Text, nullable=True)
    slurm_user: Mapped[str] = mapped_column(Text, default="nothingup", server_default="nothingup")
    partition: Mapped[str] = mapped_column(Text, default="nothingup-idle", server_default="nothingup-idle")
    account: Mapped[str] = mapped_column(Text, default="nothingup", server_default="nothingup")
    qos: Mapped[str | None] = mapped_column(Text, nullable=True)
    container_runtime: Mapped[str] = mapped_column(Text, default="pyxis", server_default="pyxis")
    container_image: Mapped[str] = mapped_column(
        Text,
        default="ghcr.io/demitonapp/thorp-box:latest",
        server_default="ghcr.io/demitonapp/thorp-box:latest",
    )
    gpu_model: Mapped[str] = mapped_column(Text)
    gpu_count: Mapped[int] = mapped_column(Integer, default=8, server_default="8")
    gpus_idle: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    gpus_active: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    vram_gb: Mapped[int] = mapped_column(Integer, default=80, server_default="80")
    grace_time_s: Mapped[int] = mapped_column(Integer, default=90, server_default="90")
    max_walltime_hours: Mapped[float] = mapped_column(Float, default=12.0, server_default="12.0")
    dph_aud: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0")
    dph_usd: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0")
    cooling: Mapped[str] = mapped_column(Text, default="direct_liquid", server_default="direct_liquid")
    pue: Mapped[float | None] = mapped_column(Float, nullable=True)
    object_store_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    nem_region: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(Text, default="online", server_default="online")
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    bridge_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    gpu_hours_month: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuDcSlurmLease(Base):
    """Fleet: Slurm job lease & telemetry record for Mode A push and Mode B outbound bridge."""

    __tablename__ = "slurm_leases"
    __table_args__ = (
        CheckConstraint("mode IN ('mode_a_ssh', 'mode_a_rest', 'mode_b_bridge')", name="slurm_leases_mode_check"),
        CheckConstraint(
            "status IN ('queued', 'leased', 'submitted', 'running', 'completed', 'preempted', 'failed', 'cancelled')",
            name="slurm_leases_status_check",
        ),
        CheckConstraint("requested_gpus >= 1", name="slurm_leases_gpus_pos"),
        Index("slurm_leases_status_idx", "status", "cluster_id", "created_at"),
        Index("slurm_leases_run_idx", "run_id", "created_at"),
        {"schema": DATACENTRE},
    )

    lease_id: Mapped[str] = mapped_column(Text, primary_key=True)
    cluster_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{DATACENTRE}.slurm_clusters.cluster_id", ondelete="CASCADE"), nullable=True
    )
    run_id: Mapped[str] = mapped_column(Text)
    spec_json: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(Text, default="mode_b_bridge", server_default="mode_b_bridge")
    slurm_job_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    requested_gpus: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    gpu_model_filter: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(Text, default="queued", server_default="queued")
    owner_username: Mapped[str | None] = mapped_column(Text, nullable=True)
    exit_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    elapsed_seconds: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0")
    gpu_hours: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0")
    consumed_energy_joules: Mapped[float | None] = mapped_column(Float, nullable=True)
    progress_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    leased_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SponsorPool(Base):
    """S5 policy: Australian data-centre compute credit sponsorship pool (`metasystem.s5_sponsor_pools`)."""

    __tablename__ = "s5_sponsor_pools"
    __table_args__ = {"schema": METASYSTEM}

    pool_id: Mapped[str] = mapped_column(Text, primary_key=True)
    partner_name: Mapped[str] = mapped_column(Text)
    operator: Mapped[str] = mapped_column(Text)
    facility: Mapped[str] = mapped_column(Text)
    city: Mapped[str] = mapped_column(Text, default="Melbourne", server_default="Melbourne")
    state: Mapped[str] = mapped_column(Text, default="VIC", server_default="VIC")
    country: Mapped[str] = mapped_column(Text, default="AU", server_default="AU")
    cooling: Mapped[str] = mapped_column(Text, default="direct_liquid", server_default="direct_liquid")
    pue: Mapped[float | None] = mapped_column(Float, nullable=True)
    cohort_label: Mapped[str] = mapped_column(
        Text, default="Nothing Up Founders · Cohort 1", server_default="Nothing Up Founders · Cohort 1"
    )
    badge_tagline: Mapped[str] = mapped_column(
        Text,
        default="Majority Australian-owned sovereign GPU pool · 0% equity non-profit grant",
        server_default="Majority Australian-owned sovereign GPU pool · 0% equity non-profit grant",
    )
    website_url: Mapped[str] = mapped_column(Text, default="/partners/compute", server_default="/partners/compute")
    pool_aud: Mapped[float] = mapped_column(Float, default=100000.0, server_default="100000.0")
    per_founder_monthly_aud: Mapped[float] = mapped_column(Float, default=500.0, server_default="500.0")
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    is_default_founder_pool: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class UniversityIntake(Base):
    """S4 intelligence: Australian university workshops, Cohort 1 applications, and corpus partnerships."""

    __tablename__ = "s4_university_intakes"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('workshop', 'founder_team', 'startup_hub', 'research_corpus')",
            name="uni_intakes_kind_check",
        ),
        CheckConstraint(
            "status IN ('new', 'contacted', 'approved', 'declined')",
            name="uni_intakes_status_check",
        ),
        Index("uni_intakes_status_idx", "status", "created_at"),
        {"schema": METASYSTEM},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(Text)
    institution: Mapped[str] = mapped_column(Text)
    hub_or_faculty: Mapped[str] = mapped_column(Text, default="", server_default="")
    state: Mapped[str] = mapped_column(Text, default="", server_default="")
    contact_name: Mapped[str] = mapped_column(Text)
    contact_email: Mapped[str] = mapped_column(Text)
    course_or_project: Mapped[str] = mapped_column(Text, default="", server_default="")
    cohort_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="", server_default="")
    status: Mapped[str] = mapped_column(Text, default="new", server_default="new")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
