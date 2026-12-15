"""Royal commissions' final reports (Commonwealth of Australia, CC BY 4.0)."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "royal-commissions"
PREFIX = "rc-"
NAME = "Royal commissions' final reports (Commonwealth of Australia)"

RoyalCommissions = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence="cc-by-4.0",
    default_author="Commonwealth Royal Commission",
    author_field="commission",
    title_template="{commission}: {title}",
)
register_bulk(RoyalCommissions)
