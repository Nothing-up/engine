"""Text sources. load_text(book_id, clean) returns the text of any registered book as the cleaning version
reads it (thorp/cleaning.py; "raw" is the source's own stripped text)."""

from __future__ import annotations

from nothingup.corpus import manifest
from nothingup.kernel import paths


def load_text(book_id: str, clean: str = "raw") -> str:
    from nothingup.corpus import cleaning

    return cleaning.clean(_source_text(book_id), clean)


def _source_text(book_id: str) -> str:
    try:
        return _drive_text(book_id)
    except FileNotFoundError:
        got = _cloud_text(book_id)
        if got is None:
            raise
        return got


def _cloud_text(book_id: str) -> str | None:
    """Where the drive is not (the deployed API, 9 December 2026: "the UI able to read any book in the library"), the
    book from the Library's cloud copy (`nothingup.corpus.library_cloud.site_text`), with its source's own header taken
    off as on the drive. Only when NOTHINGUP_LIBRARY_PRIVATE names that copy, so training and hired boxes never reach for
    it; None when the register does not let the site show the book, or it is not exported yet."""
    import os

    if not (
        os.environ.get("NOTHINGUP_LIBRARY_PRIVATE", "").strip()
        or os.environ.get("THORP_LIBRARY_PRIVATE", "").strip()
    ):
        return None
    from nothingup.corpus import library_cloud

    raw = library_cloud.site_text(book_id)
    if raw is None:
        return None
    book = manifest.get(book_id)
    if (book.source if book else "gutenberg") == "gutenberg":
        from nothingup.corpus.sources import gutenberg

        return gutenberg.strip(raw)
    return raw


def _drive_text(book_id: str) -> str:
    book = manifest.get(book_id)
    if book is None:
        # a book with no manifest row: a local text (a test's, or a scratch fetch) is read where it lies, and
        # anything else is the Gutenberg id it looks like. Before 17 November this fell straight through to
        # gutenberg.book_text, which asserts a `pg` id — so a fixture's `loc-a` failed in a long run while
        # passing on its own.
        local = paths.texts_dir("local") / f"{book_id}.txt"
        if local.exists():
            return local.read_text(encoding="utf-8")
    source = book.source if book else "gutenberg"
    if source == "gutenberg":
        from nothingup.corpus.sources import gutenberg

        return gutenberg.book_text(book_id)
    return (paths.texts_dir(source) / f"{book_id}.txt").read_text(
        encoding="utf-8"
    )  # any other source
