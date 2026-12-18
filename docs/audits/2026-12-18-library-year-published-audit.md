# Library year-published audit — 18 December 2026

Scope: every row of `library.documents` (908,654) and every `library.document_metadata` row behind the
`Year published` facet on `/library/<wing>/<room>` (`library_rooms.py`), read from the live Postgres store.
Before the audit, 9,442 of 908,654 documents (1.04%) had a `published_year`; the bulk of the metadata was
written on 2026-11-15 (50,944 rows), with 780 more on 12 December and 49 on 15 December.

## Before → after

| Measure | Before | After |
| --- | ---: | ---: |
| Documents | 908,654 | 908,654 |
| `document_metadata` rows | 51,773 | 864,716 |
| Documents with `published_year` | 9,442 (1.04%) | 822,385 (90.5%) |
| Documents with no `published_year` | 899,212 | 86,269 |
| Documents with no metadata row | 856,881 | 43,938 |
| Dated rows with `date_precision` still `unknown` | 49 | 0 |
| Implausible (future) years left in a date | — | 0 |
| Blank titles | 2 | 0 |
| Blank authors | 340,819 | 323,577 |

## What was wrong

- **The date backfill was stale.** `library.documents.text` carries the fetched record in its leading
  `published YYYY; …` form for 495,947 documents, but only 8,663 of those years had reached
  `library.document_metadata`. The metadata fill only covered the then-51,773-document library.
- **`ratings-ncd` (315,132 documents) had no dates at all.** The adapter's decision year exists in every
  record's title as `(DD Month YYYY)` (314,784 of them), but nothing had written it to metadata.
- **Hansard's record year can be an issue number, not a year.** 49 records said
  `published 2084` etc.; their harvest paths (`hofreps/2002/2084-3.xml`) name the real sitting year.
  184 more Hansard records disagreed with their harvest path without being in the future.
- **Two Productivity Commission hearings** had `published 2811` / `published 2911` — the day and month of
  `28112017` / `29112017` in the source URL, parsed as a year.
- **49 dated rows had no provenance** (`date_precision='unknown'`, `date_source IS NULL`), although their
  text held the same year.
- **Two common-pile-pre-1929 documents** had no title, author or date (their Archive.org metadata does).
- **Authors were absent where the reader already had a fallback**: `hansard` (13,238) and
  `legislation`/`legislation-text` (4,002) had a blank `author`; `library_books.SOURCE_AUTHOR` names
  Parliament of Australia / the Commonwealth for the reader, but the room list never saw it.

## What was written (live store, 18 December 2026)

Dates were taken in this order, only where the document had none: Hansard harvest path → leading
`published YYYY` → `ratings-ncd` title date → other harvest path; afterwards the two Wikipedia snapshot
sources were filled from their own recorded dump dates. Years outside 1400‥2026 were rejected (the same
plausibility rule as `library_books._published`).

| Change | Rows |
| --- | ---: |
| Date from the leading `book.text` year (not Hansard) | 458,485 |
| Date from a Hansard harvest path (includes the 184 disagreements and the 49 future issue numbers) | 30,794 |
| Date from the `ratings-ncd` title's `(DD Month YYYY)` | 314,784 |
| `wikipedia-en-2026` snapshot year (the dump date in every title: 1 November 2026) | 5,759 |
| `wikipedia-talk` snapshot year (the dump URL `20261201`) | 3,117 |
| `pc-hearings` dates corrected to 2017 from the URL's `28112017` / `29112017` | 2 |
| `archive.org` metadata for the two titleless common-pile documents (1899, 1922) | 2 |
| Provenance restored on the 49 dated rows that had none (`date_precision='year'`, `date_source='book.text'`) | 49 |
| Titles + authors restored from Archive.org metadata | 2 |
| Authors filled with the reader's existing source fallback (Hansard 13,238; legislation 4,002) | 17,240 |

`library.bookcase_books` was refreshed (`REFRESH MATERIALIZED VIEW CONCURRENTLY`) and analysed, so the
room pages' year facets now read the new years. The room API confirmed e.g. english/literature 6,411 →
96,604 dated, character/rating-and-declining 0 → 314,983, knowledge/history 1,499 → 13,088,
skills/logic-and-reasoning 43 → 86,269.

Four future years were not converted to a date: one `epmc-oa-en-cc-by` document (Europe PMC itself gives
firstPublicationDate 2027-01-01, so it may be an ahead-of-issue date), one `govinfo-chrg` (2028), and two
`common-pile-code-*` volumes (2032/2036 — their title ranges suggest the source year is the last year in
the content, not a publication year). They remain undated rather than carry a date we cannot justify.

## Still missing (reported, not guessed)

- **86,269 documents (9.5%) are undated.** The largest groups are `local` 39,012, `dolma3-longmino-synth`
  12,680, `fineweb-edu` 11,753, `gutenberg` 4,556, `common-pile-doab` 3,310, `gutenberg-australia` 3,291,
  `physics-arxiv-cc-by` 2,003, `land-qld` 1,587, `mcp-toucan-qwen3` 1,108, `mcp-toucan-kimi` 880,
  `esafety` 663, `au-localised` 519. Their captured records do not carry a year. The 3,503 `floruit` and
  16 `late` years in `library.facts` are writer-life **estimates**, not publication years, and were left
  out of `published_year` (the old `/library` facts view shows them under its own `year_basis`).
- **Authors** remain blank for 323,577 documents: 315,132 of them are `ratings-ncd` classifications
  (the adapter records no author: the Board is the source, named in the source column), 5,917
  common-pile-pre-1929 items (a sample of their Archive.org records also gave no creator; not fetched in bulk), 2,098 `blbooks`, 239 `etcsl`,
  135 `gutenberg`, and 65 in smaller sources.
- **`family` is blank for 755,859 documents** and **`documents.wing` is null for 75,452** (26 sources that
  were never in `licence.SOURCE_DEFAULT_WING`; the room tree has its own placement rules and places the
  library separately). **`rights` is blank for 462,804**, but `licence_id` is recorded for all 908,654 and
  is what the room licence facet reads; `nation='unprovenanced'` for 255,272 (only AU is recorded).
  `collection` is empty for 901,131 (its default).
- **`content_type` for the 812,943 newly inserted metadata rows is the column default `other`** (they were
  not re-classified); `word_count` / `vocab_types` exist for only 1,728 documents (they need the shards).
- **87 documents are not placed in any room**: 68 `dolma3-mix-150b` (set `modern`) and 19
  `repacked-legacy` documents, which the 18 December `library_tree` change deliberately keeps out of the
  tree.
- Source-catalogue fields were not rewritten: of 312 sources, 26 have no wing, 51 no publisher, 294 no
  nation, 41 no holds/how, 31 no URL, 86 no rights_raw, 29 no licence_notes, 17 no kind.

## Changes in this repository

- `src/nothingup/corpus/book_metadata.py`: `_date_of` now prefers a harvest-path year over an issue number,
  rejects implausible years (before 1400 or after the current year), and `backfill_dates` no longer
  overwrites an existing date/source with a null — a rerun preserves the harvest, title and Archive dates.
- `src/nothingup/corpus/library_rooms.py`: docstring corrected (it still said the year was recorded for
  about 1% of the library).
- `tests/test_book_metadata_dates.py`: regression tests for the parser rules above.

The database audit was run directly against the live Postgres store (the room API has no write endpoint);
the per-run SQL is reproducible from the rules and counts above.
