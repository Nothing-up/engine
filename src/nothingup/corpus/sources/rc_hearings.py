"""Royal Commission hearing transcripts (Commonwealth of Australia, CC BY 4.0)."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "rc-hearings"
PREFIX = "rch-"
NAME = "Royal Commission hearing transcripts (Commonwealth of Australia)"

RcHearings = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence="cc-by-4.0",
    default_author="Commonwealth Royal Commission",
    author_field="commission",
    extra_fields=("type", "commission", "date"),
    bool_fields=("sensitive",),
    skip_sensitive=True,
    pack=True,
)
register_bulk(RcHearings)
