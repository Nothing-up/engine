"""The invention-return journey's first pretraining stage gets its seven basic cards back.

Revision ID: t5c6d7e8f9a0
Revises: s4b5c6d7e8f9
Create Date: 2026-12-02 23:55:00.000000

The cards a journey stage carries were written by a9c3e5b7d1f2 (11 November, now in migrations/archive): the basic
cards, each with its level, metric, threshold and meaning as they stood when the journey was written. The squash
into the pg18 baseline kept the column and lost the row's value, so a store built from the migrations had a stage
with no cards (test_harbours_journeys). The Azure store has them; these are its seven, copied as they are. A stage
that already has cards is left alone, so on the Azure store this changes nothing.
"""

import json
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "t5c6d7e8f9a0"
down_revision: str | Sequence[str] | None = "s4b5c6d7e8f9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CARDS = [
 {
  "key": "previous_word",
  "kind": "star",
  "name": "The Previous Word",
  "about": "An attention head that looks at the word just before. The building block a Nevermore is made from.",
  "level": 0,
  "metric": "stars/previous_word/max_score",
  "evaluator": "stars",
  "threshold": 0.5,
  "shared_metric": "stars/previous_word/shared_score"
 },
 {
  "key": "duplicate_word",
  "kind": "star",
  "name": "The Duplicate Word",
  "about": "An attention head that, at a word, looks back to where the same word appeared before: noticing that Darcy has been mentioned already.",
  "level": 0,
  "metric": "stars/duplicate_word/max_score",
  "evaluator": "stars",
  "threshold": 0.3,
  "shared_metric": "stars/duplicate_word/shared_score"
 },
 {
  "key": "offset_2",
  "kind": "star",
  "name": "Two Words Back",
  "about": "A positional head that looks two words back, as the previous-word head looks one.",
  "level": 0,
  "metric": "stars/offset_2/max_score",
  "evaluator": "stars",
  "threshold": 0.3,
  "shared_metric": "stars/offset_2/shared_score"
 },
 {
  "key": "offset_3",
  "kind": "star",
  "name": "Three Words Back",
  "about": "A positional head that looks three words back.",
  "level": 0,
  "metric": "stars/offset_3/max_score",
  "evaluator": "stars",
  "threshold": 0.3,
  "shared_metric": "stars/offset_3/shared_score"
 },
 {
  "key": "attention_sink",
  "kind": "star",
  "name": "The Sink",
  "about": "A head that parks most of its attention on the window's first token (the opening end-of-text mark) when it has nothing better to look at: a resting place, not a reading.",
  "level": 0,
  "metric": "stars/attention_sink/max_score",
  "evaluator": "stars",
  "threshold": 0.5,
  "shared_metric": ""
 },
 {
  "key": "delimiter",
  "kind": "star",
  "name": "The Delimiter",
  "about": "A head that looks at punctuation and line breaks: its attention on them over their share of the text it can see (1 is indifferent; lit at 3, three times their share).",
  "level": 0,
  "metric": "stars/delimiter/max_score",
  "evaluator": "stars",
  "threshold": 3.0,
  "shared_metric": ""
 },
 {
  "key": "rare_word",
  "kind": "star",
  "name": "The Rare Word",
  "about": "A head whose attention follows how rare a word is on the shelf: the correlation between the attention a word receives and its rarity (-log frequency), -1 to 1.",
  "level": 0,
  "metric": "stars/rare_word/max_score",
  "evaluator": "stars",
  "threshold": 0.3,
  "shared_metric": ""
 }
]

_WHERE = "journey_key = 'invention-return' and phase = 'pretraining' and ordinal = 0"


def upgrade() -> None:
    op.get_bind().execute(
        sa.text(f"update metasystem.s3_journey_stages set cards = cast(:cards as jsonb) where {_WHERE} and cards is null"),
        {"cards": json.dumps(CARDS)},
    )


def downgrade() -> None:
    op.get_bind().execute(
        sa.text(f"update metasystem.s3_journey_stages set cards = null where {_WHERE} and cards = cast(:cards as jsonb)"),
        {"cards": json.dumps(CARDS)},
    )
