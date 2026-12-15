"""PM Transcripts: Department of the Prime Minister and Cabinet (CC BY 4.0)."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "pm-transcripts"
PREFIX = "pmt-"
NAME = "PM Transcripts (Department of the Prime Minister and Cabinet)"

PmTranscripts = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence="cc-by-4.0",
    default_author="Prime Minister of Australia",
    author_field="prime_minister",
    title_fallback="PM transcript {id}",
    extra_fields=("type", "date", "prime_minister"),
    pack=True,
)
register_bulk(PmTranscripts)
