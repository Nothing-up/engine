"""The engine image has no ships/ folder, so the Library document must ship inside the package (23 December 2026:
every /api/factory/compose and /api/factory/library-eligibility call failed in production without it)."""

from __future__ import annotations

from nothingup.corpus import library_doc


def test_packaged_library_document_is_present() -> None:
    assert library_doc._PACKAGED_DOC.is_file()
    assert library_doc.CURRENT.is_file()


def test_library_view_loads_without_a_ships_folder() -> None:
    view = library_doc.view(library_doc.load(library_doc._PACKAGED_DOC))
    keys = {w["key"] for w in view["wings"]}
    assert {"english", "knowledge", "skills", "conversation", "character"} <= keys
