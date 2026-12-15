"""NASA Johnson Space Center Oral History Project interviews."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "nasa-oral-history"
PREFIX = "nasa-"
NAME = "NASA JSC Oral History Project"

NasaOralHistory = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence="pending-legal-read",
    default_author="NASA JSC Oral History Project",
    author_field="interviewee",
    unsigned=True,
    extra_fields=("rights_note",),
    pack=True,
)
register_bulk(NasaOralHistory)
