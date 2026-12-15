"""NT Legislative Assembly Hansard: Debates of the Parliamentary Record, 1974 to now (CC BY 4.0)."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "nt-hansard"
PREFIX = "nth-"
NAME = "Northern Territory Legislative Assembly debates (Parliamentary Record)"

NtHansard = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence="cc-by-4.0",
    default_author="Legislative Assembly of the Northern Territory",
    volumes_glob="volumes*.json",
    sort_by_date=True,
    extra_fields=("type", "assembly", "date"),
    pack=True,
)
register_bulk(NtHansard)
