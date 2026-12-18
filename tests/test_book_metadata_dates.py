"""The library's textual date parser: a harvest path beats an issue number, and future years are not dates."""

from __future__ import annotations

from datetime import datetime

from nothingup.corpus.book_metadata import _date_of, _plausible_year


def test_leading_published_year_is_read():
    assert _date_of("published 1806; https://archive.org/details/x") == (1806, "year", "book.text")


def test_harvest_path_beats_the_issue_number_a_hansard_record_calls_its_year():
    record = (
        "published 2084; https://parlinfo.aph.gov.au/ "
        "(harvest: hofreps/2002/2084-3.xml; research-only, CC BY-NC-ND)"
    )
    assert _date_of(record) == (2002, "year", "harvest path")


def test_implausible_years_are_not_dates():
    assert _date_of("published 2027; https://example.org/x") == (None, "unknown", None)
    assert _date_of("published 2811; https://example.org/28112017/x.pdf") == (None, "unknown", None)
    assert _date_of("AU") == (None, "unknown", None)
    assert not _plausible_year(datetime.now().year + 1)
