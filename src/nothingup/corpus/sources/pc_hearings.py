"""Productivity Commission public hearing transcripts (CC BY 4.0)."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "pc-hearings"
PREFIX = "pch-"
NAME = "Productivity Commission public hearing transcripts"

PcHearings = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence="cc-by-4.0",
    default_author="Productivity Commission",
    extra_fields=("type", "inquiry", "date"),
    extra_static={"commission": "Productivity Commission"},
    bool_fields=("sensitive",),
    skip_sensitive=True,
    pack=True,
)
register_bulk(PcHearings)
