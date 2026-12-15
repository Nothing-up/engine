"""FOMC meeting transcripts: the Federal Reserve's own record of its policy meetings, 1976 on."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "fomc"
PREFIX = "fomc-"
NAME = "FOMC meeting transcripts (Federal Reserve)"

Fomc = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence="public-domain-us-gov",
    default_author="Federal Open Market Committee",
    pack=True,
)
register_bulk(Fomc)
