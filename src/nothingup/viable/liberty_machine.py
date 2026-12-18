r"""Nothing Up as the Liberty Machine: a viable system (2026-11-07, Justin: "how do those types of rules get governed? We need to
implement Beer's Viable System Model, making sure this codebase for running Nothing Up has the S1 to S5 units encoded into its
way of operating").

Stafford Beer's Viable System Model, mapped onto Nothing Up, each system with its members in the codebase:

- **S1, operations**: the expeditions (fleet.EXPEDITIONS) and the voyages (runs) they sail; each is an operation with its own
  goal, levers and stop rule. And acquisition, the books the voyages read: a viable system of its own, one
  level down (Beer's recursion), with its own S1 to S5 (thorp/acquisition.py: intakes, the intake lock, the
  intake gate and its audit, the sources, the rules).
- **S2, coordination**: what keeps the operations from colliding: one GPU and one standing queue
  (scripts/queue.sh), run ids, log folders, seeding order, the ledger; and the two Claude sessions (this one
  and the dashboard's) that share the files. `lint_queue()` finds collisions before they cost a run.
- **S3, control**: the gate every run passes (`gate(spec)`, called from train.prepare and the fitout
  builder): the enforced policies applied to the spec; and the bargain, a written opt-in (`data.opt_in`)
  that a policy admits. Every decision the gate makes is kept (`gate_log()`, metasystem.s3_gate_decisions in Postgres).
  **S3\*, audit**: `audit()`, over the queue and the ledger, sporadic and independent of the gate
  (the night watches and steering tasks call it too).
- **S4, intelligence**: the outside world and the future: the competitors and the reference ladder
  (fleet.COMPETITORS, metasystem.s4_outside_readings), the leaderboard and Smoking Qwen's forecast, the research the tests
  rest on.
- **S5, policy**: Nothing Up's identity: the POLICIES below, each adopted by Justin on a date, enforced or
  advisory; metasystem.s5_decisions is S5's record (the decision book). A policy changes only by a new entry there and here.

    uv run python -m thorp.liberty_machine audit     # S3*: the whole system's state, S1 to S5
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from typing import TYPE_CHECKING

from nothingup.kernel.errors import NotFound

if TYPE_CHECKING:  # the `_when` annotation; the function's own imports are local
    from datetime import datetime
from dataclasses import dataclass


@dataclass(frozen=True)
class System:
    key: str
    name: str
    purpose: str
    members: tuple[str, ...]


SYSTEMS: dict[str, System] = {
    s.key: s
    for s in (
        System(
            "S1",
            "Operations",
            "the expeditions and the voyages they sail; and acquisition, the books they read (a viable system of its own)",
            (
                "thorp/fleet.py EXPEDITIONS",
                "specs/",
                "data/runs/",
                "thorp/train.py",
                "thorp/train_torch.py",
                "thorp/acquisition.py",
                "thorp/gather.py",
                "thorp/viable/s1_operations/charter.py",
                "thorp/viable/s1_operations/vast.py",
            ),
        ),
        System(
            "S2",
            "Coordination",
            "keep the operations from colliding: one GPU, one queue, shared files",
            (
                "scripts/queue.sh",
                "metasystem.s2_queue_lines",
                "thorp/ledger.py",
                "data/ships.json",
                "thorp/liberty_machine.py lint_queue",
                "thorp/viable/s2_coordination/charter.py",
                "thorp/viable/s2_coordination/lanes.py",
                "thorp/viable/s2_coordination/schedule.py",
            ),
        ),
        System(
            "S3",
            "Control",
            "the gate every run passes, the opt-in bargain, and the audit (S3*)",
            (
                "thorp/liberty_machine.py gate, audit",
                "thorp/stores.py",
                "tests/",
                "thorp/viable/s3_control/charter.py",
                "thorp/viable/s3_control/purser.py",
                "thorp/viable/s3_control/cycle.py",
                "metasystem.s3_cycles",
                "thorp/viable/s3star_audit/charter.py",
                "thorp/viable/s3star_audit/cycle.py",
            ),
        ),
        System(
            "S4",
            "Intelligence",
            "the outside world and the future: competitors, forecasts, research",
            (
                "thorp/fleet.py COMPETITORS, REFERENCE_LADDER",
                "thorp/sources/catalog.py",
                "thorp/sources/bulk.py",
                "metasystem.s4_outside_readings",
                "thorp/leaderboard.py",
                "thorp/smoking_qwen.py",
                "thorp/knockout.py",
                "thorp/viable/s4_intelligence/market.py",
                "thorp/viable/s4_intelligence/hires.py",
                "thorp/viable/s4_intelligence/judge.py",
                "thorp/viable/s4_intelligence/record_book.py",
                # 17 November: the outward instruments — who carries the field, what we publish, and the pack a
                # journalist is sent. The press desk and the claim base are S4's own kind of reading: the world
                # outside, measured and answered.
                "thorp/media.py (the press desk)",
                "thorp/press.py (the pack)",
                "thorp/canary.py (the claim base)",
                "metasystem.s4_media_outlets, metasystem.s4_media_contacts",
                "metasystem.s4_judgments",
                # 17 November: the Reach's game data -- the forums the factions sit in, the trade within them,
                # the country facets and notes, the registry and leanings, the Hub's categories, the model
                # catalogue, the continents, the overlays, the houses' money and the page documents. Read by
                # thorp/game_store.py and served at /api/groupings and the rest; the pages no longer read JSON.
                "thorp/game_store.py (the Reach's game data)",
                "metasystem.s4_groupings, metasystem.s4_forum_trade, metasystem.s4_country_ai, metasystem.s4_country_ai_subs, metasystem.s4_country_notes",
                "metasystem.s4_faction_registry, metasystem.s4_faction_leanings, metasystem.s4_hub_categories, metasystem.s4_faction_market",
                "metasystem.s4_model_market, metasystem.s4_model_facets, metasystem.s4_continents, metasystem.s4_overlays, metasystem.s4_documents",
            ),
        ),
        System(
            "S5",
            "Policy",
            "Nothing Up's identity: the rules, adopted by Justin, recorded in the decision book",
            ("thorp/liberty_machine.py POLICIES", "metasystem.s5_policies and metasystem.s5_policy_categories", "metasystem.s5_policy_switches",
             "metasystem.s5_proposals", "metasystem.s5_decisions", "thorp/decisions.py", "thorp/viable/s5_policy/charter.py", "metasystem.s5_judges"),
        ),
    )
}



from nothingup.viable.liberty_policy_checks import (  # noqa: E402, F401
    _HELD_DECKS,
    _TITLES,
    CATEGORIES,
    CATEGORY_NAMES,
    GENERAL_SHELF,
    OGDEN,
    QUANTISABLE_FROM,
    Policy,
    _at,
    _charter_required,
    _chartered,
    _chartered_to_its_version,
    _cleaned,
    _deaths,
    _decks_refused,
    _general_shelf,
    _gqa,
    _held_decks,
    _hf_cargo,
    _known_to_the_ledger_or_queue,
    _locked_options,
    _named_fitout,
    _needs_a_standard,
    _no_check,
    _no_spec_check,
    _ogden_only,
    _passes,
    _passport_emitted,
    _period_only,
    _postgres_only,
    _pre_registered,
    _prechecked,
    _quantisable,
    _reads,
    _sop_names_a_standard,
    _stores,
    _titles,
    _tool_marks,
    check_commercial_licence_track,
    size_params,
)


class _Policies(dict):
    """The policies, with the store's rows laid over the code's (15 November: the categories and every policy are in
    metasystem.s5_policies and metasystem.s5_policy_categories, so the Liberty Machine's page, the gate and the CLI read one record).

    The code stays the shape: the check functions are Python (`CHECKS`, by key) and the statements here are the
    fallback when the store has not been migrated or cannot be read. A row the code does not check is ignored: a
    policy with no check is not a spec rule. The read is lazy, so importing this module never needs Postgres; a test
    that puts a row in the store calls `POLICIES.reload()`."""

    def __init__(self, code: dict[str, Policy]):
        super().__init__(code)
        self._code = dict(code)
        self._pinned: set[str] = set()  # a key set in code after it was built (a test's override) is never overwritten
        self._loaded = False

    def __setitem__(self, key, value) -> None:  # noqa: ANN001
        self._pinned.add(key)
        dict.__setitem__(self, key, value)

    def code(self) -> dict[str, Policy]:
        """The code's own definitions, before any store row or override: what the migration seeded."""
        return dict(self._code)

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            from sqlalchemy import select

            from nothingup.viable import store
            from nothingup.viable.records import PolicyRow

            with store.session() as s:
                rows = list(s.scalars(select(PolicyRow)))
        except Exception:  # noqa: BLE001  no store, or not migrated yet: the code's own rows stand
            return
        for row in rows:
            if row.key in self._pinned:
                continue
            cur = dict.get(self, row.key)
            if cur is None:
                continue
            dict.__setitem__(
                self,
                row.key,
                dataclasses.replace(
                    cur,
                    statement=row.statement or cur.statement,
                    adopted=row.adopted or cur.adopted,
                    enforced=bool(row.enforced),
                    opt_in=bool(row.opt_in),
                    category=row.category or cur.category,
                    where=getattr(row, "where_at", None) or cur.where,
                ),
            )

    def reload(self) -> None:
        """Forget the store's rows and read them again (a test, or a save made by another process)."""
        dict.clear(self)
        dict.update(self, self._code)
        self._pinned.clear()
        self._loaded = False

    def __getitem__(self, key):  # noqa: ANN001
        self._load()
        return dict.__getitem__(self, key)

    def get(self, key, default=None):  # noqa: ANN001
        self._load()
        return dict.get(self, key, default)

    def items(self):
        self._load()
        return dict.items(self)

    def values(self):
        self._load()
        return dict.values(self)

    def keys(self):
        self._load()
        return dict.keys(self)

    def __iter__(self):
        self._load()
        return dict.__iter__(self)

    def __len__(self):
        self._load()
        return dict.__len__(self)

    def __contains__(self, key):
        self._load()
        return dict.__contains__(self, key)


POLICIES: dict[str, Policy] = _Policies({
    p.key: p
    for p in (
        Policy(
            "standard",
            "Every voyage names the ship's size: the size is the shape, the charter is everything else. The SOP "
            "register this policy once read is deleted (17 November); a legacy spec that still names a version is "
            "judged by policy `sop`, and a new voyage is rendered from a charter (policy `charter_required`).",
            '2026-11-17, Justin: "all sop tables should be deprecated and deleted"',
            True,
            _needs_a_standard,
            category="ship",
        ),
        Policy(
            "decks",
            "Every run refuses the held-out decks (the hole cards and the Forgotten Tomes), so no "
            "score is on a book it read.",
            "2026-11-06, Justin",
            True,
            _decks_refused,
            category="text",
        ),
        Policy(
            "period",
            "Nothing Up trains only on text it may: English; every Gutenberg author dead by 1955 (the legal rule); modern text only on its source's own licence (Hansard and the statute book, admitted on their licence, not their year) or as written by code. A claim that a ship is Australian (the Aussiest aussie record, a passport's Aussie stamp) holds only when every human-written word it read is Australian-written; code-written traces and openly released shelves (smol-smoltalk, the maths shelves, a teacher model's kept solutions) are opted in by name in data.opt_in, and the passport says so.",
            '2026-11-07 14:35, Justin; rewritten 2026-11-21, Justin: "anything written by code, or released in the public domains like smol-smoltalk are fine. Same thing for the maths shelves. We can explicitly opt in for those", then "All six"',
            True,
            _period_only,
            category="text",
        ),
        Policy(
            "general",
            "A modern general shelf is allowed for a general-knowledge charter only with Justin's explicit "
            "'modern general shelf' opt-in. The shelf is retrieval first; current news is linked and quoted "
            "briefly, not copied into training.",
            "2026-11-15, Justin",
            True,
            _general_shelf,
            category="text",
        ),
        Policy(
            "stores",
            "Retired (1 December): legacy prose/trigram stores opt-in replaced by the five canonical Library Wings.",
            "2026-11-07 15:55, Justin; retired 2026-12-01, Justin",
            False,
            _stores,
            opt_in=False,
            category="text",
        ),
        Policy(
            "expedition",
            "Every voyage belongs to an expedition, written up (goal, levers, rule) in the decision book (metasystem.s5_decisions) "
            "before it sails.",
            "2026-11-07, Justin",
            False,
            _pre_registered,
            category="voyage",
        ),
        Policy(
            "clean",
            "Nothing Up reads text cleaned by a named current version: unwrap-v2 (Gutenberg's hard wraps joined back into paragraphs, verse kept line for line) for plain prose, or marks-v1 (unwrap-v2 with the control marks written in: every document <bos> ... <eos>, a catechism's turns marked), which every Ned Kelly ship reads. It is scored on held-out books cleaned the same way; a voyage on other text opts out in words.",
            '2026-11-07 18:45, Justin; marks-v1 made current beside unwrap-v2 , Justin: "All six" (the six stale policies, rewritten)',
            True,
            _cleaned,
            opt_in=True,
            category="text",
        ),
        Policy(
            "corpus",
            "A voyage reads a corpus grouping, not a list: EN-AUS-TOOL, EN-AUS-CHAT, EN-AUS-REASON or "
            "EN-AUS-GENERAL — language, nation and makeup — resolved through the library. The grouping a goal "
            "reads is this policy's value.",
            "2026-11-18, Justin",
            False,
            _no_check,
            category="text",
        ),
        Policy(
            "tokeniser",
            'Every size reads its family\'s official tokeniser: the 400k on the small family\'s 2,048-piece plan; the 7m on its own 8,192-piece plan, trained on the Aussie mix (21 November, Justin: "yeah let\'s lock 8k tokensier and 4k context to the 7m"); the 50m on the 16,384-piece plan the 21m was given (the 21m folded into the 50m, 21 November: at 384 wide the big plan\'s embedding would be nearly half the ship); and the 0.5B and up on the big family\'s 32,768-piece plan. All carry the eleven marks and the marks cleaning; the 7m\'s and the 50m\'s also carry the child-safe control tokens. This is a policy decision, not a base\'s choice.',
            "2026-11-18, Justin",
            False,
            _no_check,
            category="text",
        ),
        Policy(
            "quantisable",
            "From 250M parameters up (the 0.5B and every larger ship) a hull's width is a multiple of 32, so the model can be quantised: MLX quantises a Linear by a group of 32, 64 or 128 along its last dimension, and a width that divides by none of them cannot be squeezed at all. Below that (the 400k, the 7m and the 50m) a model is at most ~0.25 GB in fp16, its browser decode is held by the per-step dispatch rather than the weights, and small models lose the most to 4-bit, so the width is free. Enforced at the gate and in the base factory.",
            '2026-11-18, Justin: "so all 300k ned kelly models must be quantisable"; relaxed 2026-11-20 ("relax the policy", at 250m); the sizes renamed 2026-11-21, Justin: "All six" (the six stale policies, rewritten)',
            True,
            _quantisable,
            category="ship",
        ),
        Policy(
            "options",
            "The training options that are locked: an option is variable by arm until it is locked, and once "
            "locked it is this policy's value (`{path: value}`) and a spec that disagrees is refused.",
            "2026-11-18, Justin",
            True,
            _locked_options,
            category="ship",
        ),
        Policy(
            "fitout",
            "Every voyage names the ship base or charter version it was rendered from — its `chartered` block or "
            "`fleet.ship_bases` entry — or, for a legacy spec written before the charters, the fitout it is a variation "
            "of, and that fitout exists. The fitout is a legacy label, not a requirement.",
            "2026-11-07 18:10, Justin",
            False,
            _named_fitout,
            category="ship",
        ),
        Policy(
            "sop",
            "A voyage is built to the SOP version it names: the same content, tokeniser and size parameters, and "
            "the standard's cards in the standard's order. The SOP is retired (14 November): the charters replaced "
            "it, and its register is deleted (17 November). A new spec that names a version is refused with 'render "
            "it from a charter'; a spec already in the ledger or the queue is carried as it was. A declared "
            "departure is recorded, not refused.",
            '2026-11-17, Justin: "all sop tables should be deprecated and deleted"',
            False,
            _sop_names_a_standard,
            category="ship",
        ),
        Policy(
            "chartered",
            "A voyage rendered from a size's charter (its spec carries `chartered`) is that charter version's: every value equals the version's or "
            "is in the arm's delta, and a rigged arm is labelled RIGGED. The charters replaced the SOP (14 November, \"reitre the SOP\").",
            "2026-11-14, Justin",
            True,
            _chartered_to_its_version,
            category="ship",
        ),
        Policy(
            "ogden",
            'Legacy, superseded by `charter_required` (18 November): a spec written before the charters sails only as a version of the Ogden fitout. A chartered voyage is judged by its charter, not by this rule.',
            '2026-11-07 19:30, Justin; marked legacy , Justin: "All six" (the six stale policies, rewritten)',
            False,
            _ogden_only,
            category="text",
        ),
        Policy(
            "charter_required",
            "A new voyage is rendered from a base version: a spec with no `chartered` block (the base version it was "
            "rendered from) is refused. The queue lines that predate this rule are named in thorp/charter_policy.py "
            "LEGACY_UNCHARTERED until they are re-rendered.",
            "2026-11-15, Justin",
            True,
            _charter_required,
            category="ship",
        ),
        Policy(
            "gqa",
            "Grouped-query attention is constrained by the size: the K/V groups must divide the query heads. The 400k, the 7m and the 50m each have four query heads (MHA, a GQA group of two, or MQA); the 300k's MQA trial cost the mover and the bridge, so every size keeps MHA, one K/V a head, until a trial says otherwise.",
            '2026-11-15, Justin; the reasoning brought up to four heads , Justin: "All six" (the six stale policies, rewritten)',
            True,
            _gqa,
            category="ship",
        ),
        Policy(
            "charter",
            "A voyage sails on a hired GPU only within the charter's terms: a class the terms hire at or under its "
            "ceiling an hour, a datacenter-verified and reliable host, the quote within what is left of the week's "
            "budget (one voyage has no ceiling of its own from 20 November), the account's credit covering it, and no "
            "more ships out than the terms allow (thorp/viable/s5_policy/charter.py; S5 sets the numbers in "
            "metasystem.s5_charter_terms, `thorp s5 term`).",
            "2026-11-08, Justin (Vast.ai chosen; the terms adopted as proposed); 2026-11-20, Justin: \"i don't care "
            "about per voyage limits we should only weekly limits for now\"",
            True,
            _chartered,
            category="spend",
        ),
        Policy(
            "hf_cargo",
            "Every Vast voyage pulls its training shards from the cloud shard store, the Hugging Face shard bucket "
            "(`hf://buckets/...`) or the house's Azure container (`az://thorp-shards`), pushed with `thorp cargo push "
            "<spec>`, never over the home uplink. Cloud-megashard-only voyages already send zero shard bytes from home.",
            '2026-12-01, Justin: "we should have a rule that we only use HF and never local"; 2026-12-09, Justin: '
            '"It\'s not like we\'re not going to use azure" (Azure allowed beside HF)',
            True,
            _hf_cargo,
            category="voyage",
        ),
        Policy(
            "postgres",
            "Everything a database does happens in Postgres, and Python is a client. Atomicity, consistency, isolation and "
            "durability: every write is a transaction the database commits or refuses. The relations between records are "
            "foreign keys, not ids that code keeps in step; the rules on a record are constraints and checks; uniqueness, "
            "order, joins and aggregates are the database's (a view, not code that stitches rows together); counters and "
            "queues are rows. Every schema change is an Alembic migration, never DDL at run time. No JSON file, SQLite file, "
            "in-memory table or cache stands in for a table, and a new kind of record starts as a migration, before any "
            "code reads it.",
            "2026-11-13, Justin",
            False,
            _postgres_only,
            category="record",
            where="none",
        ),
        Policy(
            "passport",
            "Every voyage that ends emits a passport: the corpus version and its digest, the weights' hash, the "
            "persona vector and its verdict, and the reading, written to fleet.passports and to data/passports/. A "
            "voyage that ends without one is not finished, and the record book will not hold it.",
            '2026-11-18, Justin: "we should have a passport in the postgres data model and then in the liberty machine '
            'policy i make the decision that all voyages have to emit a passport at the end"',
            True,
            _passport_emitted,
            category="voyage",
            where="finish",
        ),
        Policy(
            "prechecks",
            "A voyage sails only when its fitout's prechecks pass: each item measured and recorded in the "
            "fitout store (Postgres), every required one passing, the voyage reading the cleaning its fitout "
            "was checked on.",
            "2026-11-07 19:45, Justin",
            False,
            _prechecked,
            category="voyage",
        ),
        Policy(
            "queue",
            "Only the coordinator (S2) edits the queue, or an explicit instruction from Justin, kept in his words: "
            "no other system, script or session adds, moves, drops or reorders a line on its own. One that wants a "
            "line queued files an S5 proposal for him (`thorp proposals add`). Enforced where the queue is written "
            "(s2_coordination/queue_store.authorise), and every edit is logged with who asked (data/runs/"
            "queue-edits.jsonl).",
            '2026-11-13, Justin: "only the coordinator or an explicit instruction from me can edit the queue"',
            True,
            _no_spec_check,
            category="voyage",
            where="queue",
        ),
        Policy(
            "language",
            "The site speaks the language Justin chose in the chat terminal's settings (public.site_language), or "
            "the one a visitor picks in their own browser, and the Liberty Machine reads that choice on every page. "
            "The site's own text is translated ahead of time and shipped a file a language (frontend "
            "public/i18n/<code>.json, made from the build by scripts/i18n-extract.ts); the 14 languages picked for "
            "the site's readers are offered (public.languages), each with its file. What a file does not hold (text "
            "drawn after the page loads, new text since the last run) stays in English unless the reader asks PLaMo "
            "3 Translate 0.8B, run in their browser, to translate it. The Book stays in English. A translation is a "
            "view of the English, never written back, and never a training text: English is the source and the "
            "record, and DECISIONS.md, the policies and the ledger stay English. The site's own name is localised: "
            "each language's signed name for Nothing Up is its record (public.languages.site_name). The other names "
            "(Thorp, Demiton, the Orbitals) are left as they are.",
            '2026-12-10, Justin: "Yes, build it"',
            False,
            _no_spec_check,
            category="record",
            where="site",
        ),
        Policy(
            "dash_api",
            "The dashboard's JSON API runs on FastAPI under uvicorn; the OpenAPI schema FastAPI emits is the one "
            "contract between the backend and the frontend, and the frontend's API types are generated from it, "
            "never hand-written. The hand-rolled stdlib server (http.server) is retired. An MCP server for the "
            "chat terminal mounts into the same ASGI process when it lands.",
            '2026-11-17, Justin: "lets adopt fastapi: standardisation and type safety between backend and frontend, '
            "a server that takes the January press-release spike, and MCP for the chat terminal\"",
            False,
            _no_spec_check,
            category="record",
            where="site",
        ),
        Policy(
            "tool_marks",
            "Every model in the Ned Kelly range calls tools in one format, Qwen 3's: tools declared in "
            "<tools></tools>, each call one {\"name\", \"arguments\"} object inside <tool_call></tool_call>, "
            "results in <tool_response></tool_response>, reasoning in <think></think>; the marks single tokens "
            "in every tokeniser, the same marks in every lesson, the same parse in every evaluator.",
            '2026-11-18, Justin: "lets adopt qwen 3\'s please"; enforced 19 November, Justin: "So every ship size '
            'gets the reasoning control tokens"',
            False,
            _tool_marks,
            category="text",
            where="gate",
        ),
        Policy(
            "tokens",
            'Tokens per parameter is a decided budget, not an accident of the corpus, counted on total parameters (embeddings in) and reported by every voyage. The bands: the 400k 1,000 to 10,000 (cheap either way); the 7m about 1,000 (the 2k flagship sailed at 1,000, the Aussie 7m about 900); the 70m (key 50m) about 1,000, as the 7m (26 November, Justin: "nah i want 1000 at 70m", then "Yes, draw it": the Australian web and law read four times; it was 200 to 500, bounded by its data); the 0.5B 20 to 100, set by the data and the budget. How many times a shelf is read is policy `passes` (26 November: four at most, the Australian authors included).',
            '2026-11-19, Justin: "let\'s lock in 10k, 20k will drown us" (the trial); the bands , Justin: "All six" (the six stale policies, rewritten)',
            False,
            _no_spec_check,
            category="ship",
            where="gate",
        ),
        Policy(
            "passes",
            "Every shelf a voyage reads names its wing, what it is read for (English, Knowledge, Skills, Conversation, "
            "Character; mixed; the five since 28 November, each with rooms), and no shelf is read more than four times "
            "unless that shelf (a collection, never a whole wing) is named above 4x, with its own ceiling and the words "
            "behind it: only Identity, in Character's Who she is (her name and maker, said word for word, up to 16). "
            "Evil is read for safety, a room of Character. A list with no wing is held to 4x. The passport shows each stage's wing and each wing's share. "
            "A voyage that has already sailed keeps the passes it sailed with.",
            '2026-11-26, Justin: "we shouldn\'t go above 4x unless it\'s an explicit above 4x category. Optimising for '
            'english is clearly only ever 4x", then "Yes, build it", and "evil goes to safety"',
            True,
            _passes,
            category="text",
            where="gate",
        ),
    )
})


class GateRefused(ValueError):
    pass


def policy_categories() -> list[dict]:
    """The five categories, from metasystem.s5_policy_categories (15 November), or the code's own when the store is not
    migrated. Each: key, name, about, and how many policies it holds."""
    from sqlalchemy import select

    rows: list[dict] = []
    try:
        from nothingup.viable import store
        from nothingup.viable.records import PolicyCategory

        with store.session() as s:
            rows = [{"key": r.key, "name": r.name, "about": r.about or ""} for r in s.scalars(select(PolicyCategory).order_by(PolicyCategory.ordinal))]
    except Exception:  # noqa: BLE001  no store, or not migrated yet
        rows = []
    if not rows:
        rows = [{"key": key, "name": name, "about": about} for key, name, about in CATEGORIES]
    counts: dict[str, int] = {}
    for p in POLICIES.values():
        counts[p.category] = counts.get(p.category, 0) + 1
    return [{**r, "policies": counts.get(r["key"], 0)} for r in rows]


_SWITCH_CACHE: tuple[float, dict] | None = None


def _switch_ttl() -> float:
    """How long a process may reuse S5's switches. 5 s keeps a page's many `enforced()` calls to one read of
    the two-row table (24 November audit, item 5: 540k sequential scans of metasystem.s5_policy_switches) while a switch
    changed by another process takes effect within a moment. NOTHINGUP_SWITCH_CACHE_SECONDS=0 disables the cache."""
    try:
        return max(float(os.environ.get("NOTHINGUP_SWITCH_CACHE_SECONDS", "5")), 0.0)
    except ValueError:
        return 5.0


def invalidate_switch_cache() -> None:
    """Drop this process's copy of S5's switches (set_switch does it; tests do it after truncating the table)."""
    global _SWITCH_CACHE
    _SWITCH_CACHE = None


def _enforcement() -> dict:
    """S5's switches ({key: true|false}, metasystem.s5_policy_switches), over each policy's default. A hired box reads them
    from its papers (thorp/store.py). Cached for a few seconds in-process; set_switch invalidates it."""
    from nothingup.viable import store

    if store.papers():
        return dict(store.read_papers().get("switches") or {})
    global _SWITCH_CACHE
    now = time.monotonic()
    ttl = _switch_ttl()
    if _SWITCH_CACHE is not None and ttl > 0 and now - _SWITCH_CACHE[0] < ttl:
        return dict(_SWITCH_CACHE[1])
    from sqlalchemy import select

    from nothingup.viable.records import PolicySwitch

    with store.session() as s:
        out = {r.policy: r.enforced for r in s.scalars(select(PolicySwitch))}
    _SWITCH_CACHE = (now, out)
    return dict(out)


def set_switch(key: str, enforced_: bool, words: str) -> None:
    """S5 switches a policy on or off, in Justin's words (metasystem.s5_policy_switches)."""
    from nothingup.viable import store
    from nothingup.viable.records import PolicySwitch

    if key not in POLICIES and key != "intake":
        raise NotFound(f"no policy {key!r}; the policies: {sorted(POLICIES)}")
    with store.session() as s:
        s.merge(PolicySwitch(policy=key, enforced=enforced_, words=words))
    invalidate_switch_cache()


def enforced(key: str) -> bool:
    return bool(_enforcement().get(key, POLICIES[key].enforced))


def except_policy(
    policy: str,
    *,
    reason: str,
    adopted: str,
    runs: tuple[str, ...] = (),
    patterns: tuple[str, ...] = (),
    extra: dict | None = None,
    expires_at: str | None = None,
) -> int:
    """S5 writes an exception: the runs a policy does not govern, by name or by glob, and why (metasystem.s5_policy_exceptions;
    was the exceptions in policies.json). The reason and the adoption are kept, so a reader can see whose word let
    the run through; an expiry, when given (an ISO timestamp), stops governing afterwards. Returns how many runs and
    patterns the exception now covers."""
    from nothingup.viable import store
    from nothingup.viable.records import PolicyException, PolicyExceptionMatch

    if policy not in POLICIES and policy != "intake":
        raise NotFound(f"no policy {policy!r}; the policies: {sorted(POLICIES)}")
    want = [("run", x) for x in runs] + [("pattern", x) for x in patterns]
    with store.session() as s:
        r = s.get(PolicyException, policy)
        if r is None:
            r = PolicyException(policy=policy)
            s.add(r)
        r.reason, r.adopted, r.extra = reason, adopted, extra or {}
        r.expires_at = _when(expires_at)
        r.matches = [
            PolicyExceptionMatch(kind=k, value=v, ordinal=i)
            for i, (k, v) in enumerate(dict.fromkeys(want))
        ]
    return len(want)


def _when(value) -> datetime | None:
    """A moment from a string (ISO) or a datetime, or None: an exception's expiry, read by both the gate and the page."""
    from datetime import UTC, datetime

    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    try:
        got = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return got if got.tzinfo else got.replace(tzinfo=UTC)


def _expired(expires_at) -> bool:
    from datetime import UTC, datetime

    at = _when(expires_at)
    return bool(at and at < datetime.now(UTC))


def retire_exception(policy: str) -> bool:
    """Take an exception out of force: the policy governs every run again. Returns whether there was one."""
    from nothingup.viable import store
    from nothingup.viable.records import PolicyException

    with store.session() as s:
        r = s.get(PolicyException, policy)
        if r is None:
            return False
        s.delete(r)
        return True


def _exceptions() -> dict:
    """S5's written exceptions ({key: {"reason", "adopted", "runs": [names], "patterns": [globs]}}, from
    metasystem.s5_policy_exceptions and its matches): the runs a policy does not govern, by name, with the reason. A hired box
    reads them from its papers."""
    from nothingup.viable import store

    if store.papers():
        return dict(store.read_papers().get("exceptions") or {})
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    from nothingup.viable.records import PolicyException

    with store.session() as s:
        out = {}
        for e in s.scalars(select(PolicyException).options(selectinload(PolicyException.matches))):
            d = {"reason": e.reason, "adopted": e.adopted, "runs": [m.value for m in e.matches if m.kind == "run"],
                 "expires_at": e.expires_at.isoformat() if getattr(e, "expires_at", None) else None,
                 **(e.extra or {})}  # fmt: skip
            if pats := [m.value for m in e.matches if m.kind == "pattern"]:
                d["patterns"] = pats
            out[e.policy] = d
        return out


def excepted(key: str, spec: dict) -> str:
    import fnmatch

    e = _exceptions().get(key) or {}
    if _expired(e.get("expires_at")):
        return ""
    n = spec.get("name") or ""
    hit = n in set(e.get("runs") or []) or any(
        fnmatch.fnmatch(n, p) for p in e.get("patterns") or []
    )
    return e.get("reason", "") if hit else ""


def gate(spec: dict, known_run: bool = False, *, where: str = "voyage") -> list[str]:
    """S3: every enforced policy applied to a new run; refuse on a violation (unless the policy admits a
    written opt-in and the spec has one). Returns the advisory findings, for the log. Every decision is
    kept in the gate's log (`gate_log()`), with where it was asked (a voyage sailing, the fitout builder)."""
    if known_run:
        return []
    from nothingup.viable import charter_policy

    optimizer_problems = charter_policy.check_optimizer(spec)
    if optimizer_problems:
        decisions = [{"policy": "optim", "how": "refused", "why": "; ".join(optimizer_problems)}]
        _record_gate(spec, where, "refused", decisions)
        raise GateRefused(f"S3 gate, policy 'optim': {'; '.join(optimizer_problems)}")
    phase_problems = charter_policy.check_phase_settings(spec)
    if phase_problems:
        decisions = [{"policy": "data_path", "how": "refused", "why": "; ".join(phase_problems)}]
        _record_gate(spec, where, "refused", decisions)
        raise GateRefused(f"S3 gate, policy 'data_path': {'; '.join(phase_problems)}")
    from nothingup.kernel.rl_settings import unread_settings

    if unread := unread_settings(spec):
        _record_gate(spec, where, "refused", [{"policy": "unread_settings", "how": "refused", "why": "; ".join(unread)}])
        raise GateRefused(f"S3 gate, policy 'unread_settings': {'; '.join(unread)}")
    notes, decisions = [], []
    if isinstance(spec.get("chartered"), dict) and spec["chartered"].get("launch_id"):
        from nothingup.viable import charter_stages

        machine = charter_stages.allowed_machine_differences(spec)
        if machine:
            decisions.append(
                {
                    "policy": "machine_settings",
                    "how": "recorded",
                    "why": "differs from the generated launch row: " + ", ".join(machine),
                }
            )
    opt_in = (spec.get("data", {}).get("opt_in") or "").strip()
    for key, pol in POLICIES.items():
        if pol.where != "gate":
            continue  # enforced at the queue's edge, on the site, or not yet (metasystem.s5_policies.where_at)
        found = pol.check(spec)
        if not found:
            continue
        if why := excepted(key, spec):
            notes.append(f"policy '{key}' does not govern this run: {why}")
            decisions.append({"policy": key, "how": "excepted", "why": why})
            continue
        if enforced(key) and not (pol.opt_in and opt_in):
            decisions.append({"policy": key, "how": "refused", "why": "; ".join(found)})
            _record_gate(spec, where, "refused", decisions)
            raise GateRefused(f"S3 gate, policy '{key}' ({pol.statement}): {'; '.join(found)}")
        bargain = pol.opt_in and bool(opt_in)
        notes.append(
            f"policy '{key}'" + (f" opted out: {opt_in}" if bargain else f": {'; '.join(found)}")
        )
        decisions.append(
            {
                "policy": key,
                "how": "bargain" if bargain else "advisory",
                "why": opt_in if bargain else "; ".join(found),
            }
        )
    _record_gate(spec, where, "passed", decisions)
    return notes


def gate_refusals(spec: dict, *, lane: str | None = None) -> list[str]:
    """S3's verdict on a spec, without recording it and without raising (gate's twin, read-only). For a question
    asked away from the helm — S4's backlog audit — which must not write gate-log rows for voyages that never
    sail. Returns the refusals `gate` would raise on; an advisory is not one (a policy that is switched off, or
    admits a written opt-in, does not stop a voyage)."""
    from nothingup.viable import charter_policy

    out = [
        f"policy 'optim' refused: {why}"
        for why in charter_policy.check_optimizer(spec)
    ]
    if out:
        return out
    data_problems = charter_policy.check_phase_settings(spec)
    if data_problems:
        return [f"policy 'data_path' refused: {why}" for why in data_problems]
    from nothingup.kernel.rl_settings import unread_settings

    if unread := unread_settings(spec):
        return [f"policy 'unread_settings' refused: {why}" for why in unread]
    opt_in = (spec.get("data", {}).get("opt_in") or "").strip()
    for key, pol in POLICIES.items():
        if pol.where != "gate":
            continue
        target = (
            {**spec, "charter": {**(spec.get("charter") or {}), "lane": "vast"}}
            if key == "hf_cargo" and lane == "vast"
            else spec
        )
        try:
            found = pol.check(target)
        except Exception as e:  # noqa: BLE001 — a check that cannot be read refuses, never passes
            out.append(f"policy '{key}' could not be read: {e}")
            continue
        if not found or excepted(key, spec):
            continue
        if enforced(key) and not (pol.opt_in and opt_in):
            out.append(f"policy '{key}' refused: {'; '.join(found)}")
    return out


def gate_one(key: str, spec: dict, *, where: str) -> list[str]:
    """S3 asks one policy of a spec, as `gate` asks them all (a charter's quote is checked by 'charter' alone, so a
    voyage resumed on a hired GPU is not re-judged by policies adopted after it first sailed). Refuses when the
    policy is enforced and broken; the decision is kept in the gate's log."""
    pol = POLICIES[key]
    if pol.where != "gate":
        raise NotFound(f"policy {key!r} is enforced at the {pol.where}, not at the gate")
    found = pol.check(spec)
    if not found:
        _record_gate(spec, where, "passed", [{"policy": key, "how": "kept"}])
        return []
    if why := excepted(key, spec):
        _record_gate(spec, where, "passed", [{"policy": key, "how": "excepted", "why": why}])
        return [f"policy '{key}' does not govern this run: {why}"]
    if enforced(key):
        _record_gate(
            spec, where, "refused", [{"policy": key, "how": "refused", "why": "; ".join(found)}]
        )
        raise GateRefused(f"S3 gate, policy '{key}' ({pol.statement}): {'; '.join(found)}")
    _record_gate(
        spec, where, "passed", [{"policy": key, "how": "advisory", "why": "; ".join(found)}]
    )
    return [f"policy '{key}': {'; '.join(found)}"]


GATE_TIME = (
    "%Y-%m-%dT%H:%M:%S"  # the gate's clock, this Mac's local time, as the log has always been read
)


def _record_gate(spec: dict, where: str, verdict: str, decisions: list[dict]) -> None:
    """S3's record: one row per decision of the gate (metasystem.s3_gate_decisions, each policy's part beside it). A decision
    that cannot be recorded is not made: if the store is down this raises, and the voyage does not sail. On a hired
    box the line goes beside its papers, brought home when it docks."""
    from nothingup.viable import store

    line = {
        "at": time.strftime(GATE_TIME),
        "name": spec.get("name"),
        "ship": spec.get("ship"),
        "where": where,
        "verdict": verdict,
        "decisions": decisions,
    }
    if store.papers():
        with store.papers_log().open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return
    insert_gate_decision(line)


def _gate_at(at: str):
    from datetime import datetime

    d = datetime.fromisoformat(at)
    return d if d.tzinfo else d.astimezone()  # a naive time is this Mac's local time


def insert_gate_decision(line: dict, *, source: str = "here", once: bool = False) -> int:
    """One gate decision (the log's line shape) into the store; with `once`, skipped if already there. Returns
    the number written (0 or 1)."""
    from sqlalchemy import select

    from nothingup.viable import store
    from nothingup.viable.records import GateDecision, GatePolicyDecision

    at = _gate_at(line["at"])
    with store.session() as s:
        if once and s.scalar(
            select(GateDecision.id).where(
                GateDecision.at == at,
                GateDecision.name.is_not_distinct_from(line.get("name")),
                GateDecision.place == line.get("where", "voyage"),
                GateDecision.verdict == line["verdict"],
            )
        ):
            return 0
        d = GateDecision(at=at, name=line.get("name"), ship=line.get("ship"), place=line.get("where", "voyage"),
                         verdict=line["verdict"], source=source)  # fmt: skip
        d.policies = [
            GatePolicyDecision(
                ordinal=i, policy=x.get("policy", ""), how=x.get("how", ""), why=x.get("why")
            )
            for i, x in enumerate(line.get("decisions") or [])
        ]
        s.add(d)
    return 1


def gate_log(limit: int = 60) -> list[dict]:
    """The gate's latest decisions, newest first, in the log's line shape."""
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    from nothingup.viable import store
    from nothingup.viable.records import GateDecision

    with store.session() as s:
        rows = s.scalars(
            select(GateDecision).options(selectinload(GateDecision.policies))
            .order_by(GateDecision.at.desc(), GateDecision.id.desc()).limit(limit)
        ).all()  # fmt: skip
        return [
            {
                "at": r.at.astimezone().strftime(GATE_TIME),
                "name": r.name,
                "ship": r.ship,
                "where": r.place,
                "verdict": r.verdict,
                "decisions": [
                    {
                        "policy": p.policy,
                        "how": p.how,
                        **({"why": p.why} if p.why is not None else {}),
                    }
                    for p in r.policies
                ],
            }
            for r in rows
        ]


# S2's helm: one GPU, so one voyage at sea at a time (Justin, 16:35: "surely only one can be running at

from nothingup.viable.liberty_audit import (  # noqa: E402, F401
    _clean_of,
    _compute_expedition_states,
    _helm_paths,
    _helm_read,
    _helm_write,
    _label_of,
    _line_label,
    _policy_counts,
    _queued_line,
    _refusal_command,
    _refusal_key,
    _sailing_without_helm,
    at_sea,
    audit,
    budget,
    clean_audit,
    exceptions_register,
    expedition_states,
    helm,
    helm_slots,
    helms,
    lint_queue,
    refresh_expedition_states,
    refusals,
    s2_report,
    site_language,
)

if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["audit"]:
        a = audit()
        print(
            "S1 operations:",
            sum(1 for s in a["S1"]["expeditions"].values() if s == "under way"),
            "expeditions under way,",
            sum(1 for s in a["S1"]["expeditions"].values() if s == "at sea"),
            "at sea,",
            a["S1"]["queued"],
            "runs queued",
        )
        print(
            "S2 coordination: at the helm:",
            (a["S2"]["helm"] or {}).get("name", "nobody"),
            "|",
            len(a["S2"]["queue_lints"]),
            "lints",
        )
        for x in a["S2"]["queue_lints"][:10]:
            print("   ", x)
        print("S3 control:")
        for k, v in a["S3"]["policies"].items():
            print(
                f"    {k:8} {'ENFORCED' if v['enforced'] else 'advisory'}  queued runs breaking it: {v['queued_runs_breaking_it']}, excepted: {v['queued_runs_excepted']}"
            )
        print(
            "S4 intelligence:",
            len(a["S4"]["competitors"]),
            "competitors,",
            len(a["S4"]["reference_ladder"]),
            "reference models",
        )
        print("S5 policy:", ", ".join(f"{k} ({v['adopted']})" for k, v in a["S5"].items()))
