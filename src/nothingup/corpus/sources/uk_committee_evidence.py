"""UK select committee oral evidence, 2010-2026 (Open Parliament Licence v3)."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "uk-committee-evidence"
PREFIX = "ukce-"
NAME = "UK select committee oral evidence"
LICENCE = "open-parliament-licence-3.0"

UkCommitteeEvidence = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence=LICENCE,
    default_author="UK select committee oral evidence",
    author_field="committee",
    extra_fields=("date", "committee", "hc"),
    pack=True,
)
register_bulk(UkCommitteeEvidence)
