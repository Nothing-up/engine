"""Seven policies' statements agree again, between the code and the store.

Revision ID: u6c7d8e9f0a1
Revises: t5c6d7e8f9a0
Create Date: 2026-12-03 09:00:00.000000

Found by tests/viable/test_policies_store.py; Justin, 3 December, "Yes, reconcile them" (his words from production, the
schema names from the code):

- charter, expedition, fitout, language, passport: the rows named tables by the schemas they had before the renames
  (s1.bases, s5.decisions, ...); they say what the tables are called now.
- passes: the row still listed the six wings before 28 November; the code has the five with rooms (decision of 28
  November, "Yes, five with rooms"), which a store built from the migrations already had.
- tokens: the store has Justin's words on the 70m ("nah i want 1000 at 70m"); the code took them, so no row changes.

A row is changed only while it reads as it did, so a later edit by hand is left alone.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "u6c7d8e9f0a1"
down_revision: str | Sequence[str] | None = "t5c6d7e8f9a0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# key: (the statement as it read, the statement as it reads now)
STATEMENTS = {
    "charter": (
        "A voyage sails on a hired GPU only within the charter's terms: a class the terms hire at or under its ceiling an hour, a datacenter-verified and reliable host, the quote within what is left of the week's budget (one voyage has no ceiling of its own from 20 November), the account's credit covering it, and no more ships out than the terms allow (thorp/viable/s5_policy/charter.py; S5 sets the numbers in s5.charter_terms, `thorp s5 term`).",
        "A voyage sails on a hired GPU only within the charter's terms: a class the terms hire at or under its ceiling an hour, a datacenter-verified and reliable host, the quote within what is left of the week's budget (one voyage has no ceiling of its own from 20 November), the account's credit covering it, and no more ships out than the terms allow (thorp/viable/s5_policy/charter.py; S5 sets the numbers in metasystem.s5_charter_terms, `thorp s5 term`).",
    ),
    "expedition": (
        'Every voyage belongs to an expedition, written up (goal, levers, rule) in the decision book (s5.decisions) before it sails.',
        'Every voyage belongs to an expedition, written up (goal, levers, rule) in the decision book (metasystem.s5_decisions) before it sails.',
    ),
    "fitout": (
        'Every voyage names the base version it was rendered from — its `chartered` block, a size and a version in s1.bases — or, for a legacy spec written before the lifecycle, the fitout it is a variation of, and that fitout exists. From 18 November a voyage is a base version or an arm of one: the fitout is a legacy label, not a requirement.',
        'Every voyage names the base version it was rendered from — its `chartered` block, a size and a version in fleet.bases — or, for a legacy spec written before the lifecycle, the fitout it is a variation of, and that fitout exists. From 18 November a voyage is a base version or an arm of one: the fitout is a legacy label, not a requirement.',
    ),
    "language": (
        "The site speaks the language Justin chose in the chat terminal's settings (s5.site_language), and the Liberty Machine reads that choice on every page. The translator is PLaMo 3 Translate 0.8B (Preferred Networks), run in the visitor's browser (frontend lib/browserTranslator.ts): only the 43 languages it names are offered (s5.languages), and a translation is a view of the English made on the way to the screen and kept in the browser, never written back. English is the source and the record: DECISIONS.md, the policies and the ledger stay English. The site's own name is localised: each language's signed name for Nothing Up is its record (s5.languages.site_name, signed 17 November in plamo-localised-names.md), and the browser translator asks PLaMo for it as a glossary pair, the English in and the signed name out. The other names (Thorp, Demiton, the Orbitals) are left as they are.",
        "The site speaks the language Justin chose in the chat terminal's settings (public.site_language), and the Liberty Machine reads that choice on every page. The translator is PLaMo 3 Translate 0.8B (Preferred Networks), run in the visitor's browser (frontend lib/browserTranslator.ts): only the 43 languages it names are offered (public.languages), and a translation is a view of the English made on the way to the screen and kept in the browser, never written back. English is the source and the record: DECISIONS.md, the policies and the ledger stay English. The site's own name is localised: each language's signed name for Nothing Up is its record (public.languages.site_name, signed 17 November in docs/research/plamo-localised-names.md), and the browser translator asks PLaMo for it as a glossary pair, the English in and the signed name out. The other names (Thorp, Demiton, the Orbitals) are left as they are.",
    ),
    "passes": (
        "Every shelf a voyage reads names its wing, what it is read for (English, Safety, Tool calling, Reasoning, Chat, Who she is; mixed), and no shelf is read more than four times unless that shelf (a collection, never a whole wing) is named above 4x, with its own ceiling and the words behind it: only Identity, in Who she is (her name and maker, said word for word, up to 16). Evil is read for safety. A list with no wing is held to 4x. The passport shows each stage's wing and each wing's share. A voyage that has already sailed keeps the passes it sailed with.",
        "Every shelf a voyage reads names its wing, what it is read for (English, Knowledge, Skills, Conversation, Character; mixed; the five since 28 November, each with rooms), and no shelf is read more than four times unless that shelf (a collection, never a whole wing) is named above 4x, with its own ceiling and the words behind it: only Identity, in Character's Who she is (her name and maker, said word for word, up to 16). Evil is read for safety, a room of Character. A list with no wing is held to 4x. The passport shows each stage's wing and each wing's share. A voyage that has already sailed keeps the passes it sailed with.",
    ),
    "passport": (
        "Every voyage that ends emits a passport: the corpus version and its digest, the weights' hash, the persona vector and its verdict, and the reading, written to s1.passports and to data/passports/. A voyage that ends without one is not finished, and the record book will not hold it.",
        "Every voyage that ends emits a passport: the corpus version and its digest, the weights' hash, the persona vector and its verdict, and the reading, written to fleet.passports and to data/passports/. A voyage that ends without one is not finished, and the record book will not hold it.",
    ),
}


def _set(pairs: dict[str, tuple[str, str]]) -> None:
    for key, (was, now) in pairs.items():
        op.get_bind().execute(
            sa.text("update metasystem.s5_policies set statement = :now where key = :key and statement = :was"),
            {"key": key, "was": was, "now": now},
        )


def upgrade() -> None:
    _set(STATEMENTS)


def downgrade() -> None:
    # `passes` stays: a store built from the migrations had the new text before this revision
    _set({key: (now, was) for key, (was, now) in STATEMENTS.items() if key != "passes"})
