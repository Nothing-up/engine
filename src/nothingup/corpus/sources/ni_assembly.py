"""Northern Ireland Assembly Official Report, plenary sittings 1998 on (Open Government Licence v3)."""

from __future__ import annotations

from nothingup.corpus.sources.bulk import VolumeDirSource, register_bulk

KEY = "ni-assembly"
PREFIX = "niassem-"
NAME = "Northern Ireland Assembly Official Report"
LICENCE = "ogl-3.0"

NiAssembly = VolumeDirSource(
    key=KEY,
    prefix=PREFIX,
    name=NAME,
    licence=LICENCE,
    default_author="Northern Ireland Assembly Official Report",
    author_field="body",
    extra_fields=("date",),
    pack=True,
)
register_bulk(NiAssembly)
