"""The corpus chain's first link: the register's digest, and the run that points at it

18 November (Justin: "for aussiest aussie olmo and dolma are our competitors ... what do we need to do to match them
and then beat them in the chain"). Olmo and Dolma bind a model to a corpus *documentarily* -- a config, a paper, a
dataset name. The chain binds it arithmetically:

    the register of titles -> one digest -> carried on the run's own row -> in the passport with the weights hash

This module is the middle of that sentence. It does four things and nothing else:

- **canonical(row)**: one title as one line -- `id`, `sha256`, `source`, `nation`, `rights`, tab-separated. The
  order is fixed, so the same register always hashes the same.
- **digest(rows)**: the SHA-256 of those lines, sorted by id. Change one title's bytes, nation or rights and every
  digest after it changes: that is the whole point -- a receipt cannot quietly keep pointing at a different corpus.
- **record(id)**: store the digest as a *version* (`library.corpus_versions`) with its rows, bytes and **holes** -- rows
  still carrying no sha256, nation or rights. A version with holes is recorded, not refused; `thorp corpus stamp`
  is where holes become refusals, because a run may not claim a corpus that is not yet provenanced.
- **stamp(run)**: write the version's digest on `fleet.runs.corpus_sha`, beside `spec_sha` and `artifact_root`.

The hash is of the *stored text* (UTF-8), because that is the only bytes a third party can recompute from what we
publish. A title's original file hash would be stronger and is not knowable now for the books already fetched.

    thorp corpus backfill --nation AU --rights public-domain-au   # fill the empty fields (sha256 always)
    thorp corpus digest --id au-v1 --note "the Australian corpus, first cut"
    thorp corpus show                                            # the digest now, and the latest version
    thorp corpus stamp 300k@c19                                  # the latest version onto a run
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

from nothingup.kernel import protocols as _protocols

#: What one canonical line is made of, in this order. `sha256` of the stored text is the title's identity; `source`,
#: `nation` and `rights` are its provenance; the id is its handle.
FIELDS = ("id", "sha256", "source", "nation", "rights")

#: The rating a row carries when nobody has proven anything about it (18 November, Justin: "unprovenance is the
#: correct rating for nation. Then the users can review the content that is unprovenanced and they can decide
#: themselves"). A rating is not a hole: the register has answered, and the answer is "we do not know".
UNPROVENANCED = "unprovenanced"

#: The rights rows the house can state from a source's own published terms. Everything else is `unprovenanced`, and
#: is an opinion until someone disputes it -- which is the point of publishing it.
RIGHTS_BY_SOURCE = {
    "hansard": "cc-by-nc-nd",            # the Parliament's terms: attribution, non-commercial, no derivatives
    "gutenberg-australia": "public-domain-au",
    "gutenberg": "public-domain-us",
    "common-pile-pre-1929": "public-domain-us",
    "common-corpus-english": "public-domain-us",  # Common Corpus's public-domain pieces (28 November)
    "us-pd-news": "public-domain-us",
    "wikipedia-simple": "cc-by-sa-4.0",
    "wikipedia-en-2026": "cc-by-sa-4.0",  # Wikimedia's official dump of 1 November 2026
    "legislation-text": "cc-by-4.0",  # the statute book's own text: Commonwealth material, CC BY 4.0
    "esafety": "cc-by-4.0",  # esafety.gov.au, less the licence's exceptions (thorp/sources/esafety.py)
    "childsafety": "cc-by-4.0",  # childsafety.gov.au, the Office's own pages (thorp/sources/child_safety.py)
    "royal-commissions": "cc-by-4.0",  # three commissions' final reports (thorp/sources/royal_commissions.py)
    # the open corpora for the 200m (19 November, thorp/sources/open_corpus.py): each dataset card's own licence
    "fineweb-edu": "odc-by-1.0",
    "finemath": "odc-by-1.0",
    "finemath-3": "odc-by-1.0",
    "openmathreasoning": "cc-by-4.0",
    "tinygsm": "mit",
    "smol-smoltalk": "apache-2.0",
    "hermes-function-calling": "apache-2.0",
    # Stack-Edu (20 November, thorp/sources/stack_edu.py): no licence of its own; each file is read only when its
    # detected licence is a permissive one, and the file's own header names it
    "stack-edu-python": "permissive-per-file",
    "stack-edu-javascript": "permissive-per-file",
    "stack-edu-c": "permissive-per-file",
    "stack-edu-cpp": "permissive-per-file",
    "stack-edu-rust": "permissive-per-file",
    "stack-edu-shell": "permissive-per-file",
    "stack-edu-sql": "permissive-per-file",
    # the tool-calling corpus (28 November, thorp/sources/tool_corpus.py): each source's own licence, in its header
    # (tests/corpus/test_tool_corpus.py checks these are the adapter's SOURCES[key]["rights"])
    "tool-whatwg": "cc-by-4.0",
    "tool-ecma262": "ecma-alternative-copyright",
    "tool-w3c": "w3c-software-and-document",
    "tool-mdn": "cc-by-sa-2.5",
    "tool-nodejs": "mit",
    "tool-react": "cc-by-4.0",
    "tool-v8": "cc-by-3.0",
    "tool-typescript": "cc-by-4.0",
    "tool-vue": "cc-by-4.0",
    "tool-svelte": "mit",
    "tool-ui-sdk": "apache-2.0",
    "tool-shadcn": "mit",
    "tool-eloquent-js": "cc-by-nc-3.0",
    "tool-arxiv-abstracts": "cc0-1.0",
    # the second web docs (28 November, thorp/sources/tool_corpus.py): each source's own licence, in its header
    "tool-webdev": "cc-by-3.0",
    "tool-chrome-dev": "cc-by-sa-4.0",
    "tool-w3c-notes": "w3c-software-and-document",
    "tool-github-docs": "cc-by-4.0",
    "tool-python-docs": "psf-2.0",
    "tool-web-almanac": "apache-2.0",
    "tool-deno": "mit",
    "tool-bun": "mit",
    "tool-vite": "mit",
    "tool-astro": "mit",
    # target edge devices (28 November, thorp/sources/tool_corpus.py): each source's own licence
    "tool-transformers-js": "apache-2.0",
    "tool-litert": "apache-2.0",
    "tool-android": "cc-by-2.5",
    "tool-swift": "apache-2.0",
    "tool-llama-cpp": "mit",
    "tool-mlx": "mit",
    "tool-coremltools": "bsd-3-clause",
    "tool-raspberry-pi": "cc-by-sa-4.0",
    "tool-ubuntu-desktop": "cc-by-sa-4.0",
    "tool-linux-docs": "gpl-2.0",  # copyleft, allowed for the lab
    "tool-man-pages": "permissive-per-page",
    "tool-arch-wiki": "gfdl-1.3",
    "tool-debian-handbook": "cc-by-sa-3.0",
    # open mathematics (28 November, thorp/sources/open_maths.py): each source's own licence, in its header
    "maths-mathlib4": "apache-2.0",
    "maths-proofwiki": "cc-by-sa-4.0",
    "maths-stacks": "gfdl-1.2",
    "maths-hott": "cc-by-sa-3.0",
    "maths-judson": "gfdl-1.3",
    "maths-beezer": "gfdl-1.2",
    "maths-hefferon": "cc-by-sa-2.5",
    "maths-openstax": "cc-by-nc-sa-4.0",  # decision 578: lab use only
    # arXiv's open maths (decision 578, thorp/sources/arxiv_maths.py): each paper's own licence, named in its piece
    "maths-arxiv-cc-by": "cc-by",
    "maths-arxiv-cc-by-sa": "cc-by-sa",
    "maths-arxiv-cc0": "cc0-1.0",
    "maths-arxiv-cc-by-nc-sa": "cc-by-nc-sa",  # lab use only
    # arXiv's open physics and astronomy (12 December, sources/arxiv_physics.py): each paper's own licence
    "physics-arxiv-cc-by": "cc-by",
    "physics-arxiv-cc-by-sa": "cc-by-sa",
    "physics-arxiv-cc0": "cc0-1.0",
    # Beer, the VSM and the cybernetists (28 November, thorp/sources/cybernetics.py): each text's own licence, named in
    # its piece (the Ashby edition: the estate's non-profit notice, lab use only)
    "cyber-arxiv-cc-by": "cc-by",
    "cyber-arxiv-cc-by-sa": "cc-by-sa",
    "cyber-arxiv-cc0": "cc0-1.0",
    "cyber-arxiv-cc-by-nc-sa": "cc-by-nc-sa",  # lab use only
    "cyber-papers-cc-by": "cc-by",
    "cyber-papers-cc-by-sa": "cc-by-sa",
    "cyber-papers-cc0": "cc0-1.0",
    "cyber-papers-cc-by-nc": "cc-by-nc",  # lab use only
    "cyber-papers-cc-by-nc-sa": "cc-by-nc-sa",  # lab use only
    "cyber-ashby-intro": "ashby-estate-noncommercial",  # lab use only
    # Land, food, water and energy (28 November, thorp/sources/land_open.py): each source's own licence
    # (tests/corpus/test_land_open.py checks these are the adapter's SOURCES[key]["rights"])
    "land-daff": "cc-by-4.0",
    "land-ga": "cc-by-4.0",
    "land-qld": "cc-by-4.0",
    "land-usda": "public-domain-us-gov",
    "land-fao-by": "cc-by",  # CC BY 4.0 or CC BY 3.0 IGO, each item's own licence in its header
    "land-fao-nc": "cc-by-nc-sa-3.0-igo",  # lab use only (decision 578)
    # Plain-level knowledge (3 December, thorp/sources/plain_knowledge.py): each source's own licence, in its header
    # (tests/corpus/test_plain_knowledge.py checks these are the adapter's SOURCES[key]["rights"])
    "kno-wikibooks": "cc-by-sa-4.0",
    "kno-wikiversity": "cc-by-sa-4.0",
    "kno-openstax": "cc-by-4.0",
    "kno-openstax-nc": "cc-by-nc-sa-4.0",  # lab use only
    "kno-stackexchange": "cc-by-sa",  # 2.5, 3.0 or 4.0 by the date posted
    "kno-generics": "cc-by-4.0",
    "kno-acara": "cc-by-4.0",
    "kno-arc-corpus": "ai2-arc-nc",  # AI2's own terms: non-commercial research, no redistribution; lab use only
    "restraint-taught": "cc-by-sa-4.0",  # model-written from CC BY-SA sources (scripts/make/make_70m_restraint_pack.py)
    # Core STEM & four vertical packs (6 December, thorp/corpus/sources/verticals.py)
    "kno-stackexchange-tech": "cc-by-sa",
    "vert-robotics-ros2-docs": "cc-by-4.0",
    "vert-robotics-ros2-interfaces": "apache-2.0",
    "vert-robotics-px4-docs": "cc-by-4.0",
    "vert-robotics-mavlink": "mit",
    "vert-robotics-ardupilot-wiki": "cc-by-sa-3.0",
    "vert-robotics-sim-rtos": "apache-2.0",
    "vert-robotics-stackexchange": "cc-by-sa",
    "vert-robotics-arxiv-cc-by": "cc-by",
    "vert-robotics-arxiv-nc": "cc-by-nc-sa",  # lab use only
    "vert-ag-usda-handbooks": "public-domain-us-gov",
    "vert-ag-apvma": "cc-by-4.0",
    "vert-ag-stackexchange": "cc-by-sa",
    "vert-ag-epmc-cc-by": "cc-by",
    "vert-ag-epmc-nc": "cc-by-nc",  # lab use only
    "vert-mining-usgs": "public-domain-us-gov",
    "vert-mining-usbm-niosh": "public-domain-us-gov",
    "vert-mining-ga-au": "cc-by-4.0",
    "vert-mining-omf": "mit",
    "vert-mining-stackexchange": "cc-by-sa",
    "vert-mining-epmc-oa": "cc-by",
    "vert-mining-epmc-nc": "cc-by-nc",  # lab use only
    "vert-health-openfda": "public-domain-us-gov",
    "vert-health-medlineplus": "public-domain-us-gov",
    "vert-health-fhir": "cc0-1.0",
    "vert-health-stackexchange": "cc-by-sa",
    "vert-health-epmc-cc-by": "cc-by",
    "vert-health-epmc-nc": "cc-by-nc",  # lab use only
    # Intellectual forums, open peer review & technical mailing lists (15 December, sources/forums.py)
    "for-se-maths-logic": "cc-by-sa",
    "for-se-sciences": "cc-by-sa",
    "for-se-humanities-gov": "cc-by-sa",
    "for-open-peer-review": "cc-by",
    "for-biostars": "cc-by-4.0",
    "for-discourse-rust": "cc-by-nc-sa",  # lab use only
    "for-discourse-python": "cc-by-nc-sa",  # lab use only
    "for-discourse-ethresearch": "cc-by-nc-sa",  # lab use only
    "for-ml-ietf": "noncommercial-archive",  # lab use only
    "for-ml-w3c": "noncommercial-archive",  # lab use only
    "for-ml-python": "noncommercial-archive",  # lab use only
    "for-ml-lkml": "noncommercial-archive",  # lab use only
    # Commercial Model Context Protocol (MCP) corpus (15 December, sources/mcp_corpus.py)
    "tool-mcp-spec": "apache-2.0",
    "tool-mcp-docs": "cc-by-4.0",
    "tool-mcp-extensions": "apache-2.0",
    "tool-mcp-sdks": "permissive-per-file",
    "for-mcp-discussions": "permissive-per-file",
    # Character wing expansion — Levers 2-5 + South African TRC (15 December)
    "char-au-inquiries": "cc-by-4.0",
    "char-us-tribunals-oversight": "public-domain-us-gov",
    "char-uk-inquiries": "ogl-3.0",
    "char-intl-human-rights": "public-domain",
    "char-za-trc-report": "pending-legal-read",
    "char-za-trc-hearings": "pending-legal-read",
    "char-za-trc-decisions": "pending-legal-read",
    "char-oa-ethics-philosophy": "cc-by",
    "char-open-philosophy-books": "cc-by-4.0",
    "char-wikisource-character": "cc-by-sa-4.0",
    "char-se-character-forums": "cc-by-sa",
    "char-safety-wildjailbreak": "odc-by-1.0",
    "char-safety-aegis": "cc-by-4.0",
    "char-safety-pku-nc": "cc-by-nc-4.0",
    "char-who-she-is-synth": "own",
    "char-traits-dialogues": "thorp-code-written",
    "char-ratings-synth": "thorp-code-written",
    "char-authors-explained": "apache-2.0",
    "char-moral-reasoning": "apache-2.0",
    # Bertrand Russell compliant sources (15 December, sources/bertrand_russell.py)
    "uk-hansard-lords-russell": "open-parliament-licence-3.0",
    "oa-bertrand-russell": "cc-by",
    # Common Pile v0.1 expansion (15 December, sources/common_pile_open.py)
    "common-pile-arxiv": "cc-by-sa",
    "common-pile-pubmed": "cc-by",
    "common-pile-pes2o": "cc-by-sa",
    "common-pile-uspto": "public-domain-us-gov",
    "common-pile-caselaw": "public-domain-us",
    "common-pile-usgpo": "public-domain-us-gov",
    "common-pile-regulations": "public-domain-us-gov",
    "common-pile-bhl": "cc-by",
    "common-pile-peps": "cc0-1.0",
    "common-pile-pdr": "cc-by-sa",
    "common-pile-news": "cc-by",
    "common-pile-wikimedia-extra": "cc-by-sa-4.0",
    # Open knowledge, formal proof, standards & ANZ sovereign expansion (15 December, sources/open_knowledge_expansion.py)
    "tool-rust-rfcs": "apache-2.0",
    "maths-isabelle-afp": "bsd-3-clause",
    "maths-oeis": "cc-by-sa-4.0",
    "sci-nasa-ntrs": "public-domain-us-gov",
    "sci-nist-pubs": "public-domain-us-gov",
    "gov-nz-legislation": "public-domain-nz",
    "gov-au-pc-reports": "cc-by-4.0",
    "kno-wiktionary": "cc-by-sa-4.0",
    "kno-mit-ocw": "cc-by-nc-sa-4.0",  # lab use only
    # Irish (Gaeilge) & Hiberno-English commercial-clean wing (21 December, sources/irish_sources.py)
    "irish-hplt-ga": "cc0-1.0",
    "irish-fineweb2-ga": "odc-by-1.0",
    "irish-wikipedia-ga": "cc-by-sa-3.0",
    "irish-oireachtas-ga": "cc-by-4.0",
    "irish-statute-book": "cc-by-4.0",
    "irish-opus-parallel-ga-en": "cc-by-4.0",
    "irish-pd-literature": "public-domain",
    "irish-sft-bilingual-v1": "apache-2.0",
    # Ai2's Dolma 3 (9 December): each dataset card's own licence
    "dolma3-mix-150b": "odc-by-1.0",
    "dolma3-cranemath": "odc-by-1.0",
    "dolma3-megamatt": "odc-by-1.0",
    "dolma3-wiki-rcqa": "cc-by-sa-4.0",
    "dolma3-qwq-traces": "odc-by-1.0",
    "dolma3-longmino-synth": "odc-by-1.0",
    "dolma3-nemotron-qa": "odc-by-1.0",
    "dolma3-math-books": "odc-by-1.0",
    "dolma3-cranecode": "permissive-per-file",
}

# Dolma 3's cool-down sets with the 37 industry tests' items taken out (11 December, decision 607,
# sources/dolma3_clean.py): each `<parent>-c37` copies its parent's row
for _p in ("dolma3-nemotron-qa", "dolma3-cranemath", "dolma3-wiki-rcqa", "dolma3-qwq-traces", "dolma3-math-books", "dolma3-cranecode"):
    RIGHTS_BY_SOURCE[_p + "-c37"] = RIGHTS_BY_SOURCE[_p]

# Keep RIGHTS_BY_SOURCE aligned with canonical licences.SOURCE_DEFAULT_LICENCE so new/existing adapters never drift.
from nothingup.corpus import licences as _licences  # noqa: E402

for _src_key, _lic_id in _licences.SOURCE_DEFAULT_LICENCE.items():
    RIGHTS_BY_SOURCE.setdefault(_src_key, _lic_id)
del _src_key, _lic_id

#: The value a missing field is written as, so a line is always five fields and two registers differ only where they
#: differ (a hole is visible as a hole, not as a shifted column).
HOLE = "-"

BATCH = 500


def _value(row: Mapping | object, key: str) -> str:
    raw = row.get(key) if isinstance(row, Mapping) else getattr(row, key, None)
    return "" if raw is None else str(raw)


def canonical(row: Mapping | object) -> str:
    """One title as one line: `id \\t sha256 \\t source \\t nation \\t rights`, with a missing field as `-`."""
    return "\t".join(_value(row, k) or HOLE for k in FIELDS)


def digest(rows: Iterable[Mapping | object]) -> str:
    """The SHA-256 of the register: every canonical line, sorted by id, joined by newlines."""
    lines = sorted(canonical(r) for r in rows)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def holes(rows: Iterable[Mapping | object]) -> list[str]:
    """The ids of the titles that cannot be provenanced yet: no sha256, nation or rights."""
    out = []
    for r in rows:
        if not (_value(r, "sha256") and _value(r, "nation") and _value(r, "rights")):
            out.append(_value(r, "id"))
    return out


def summarise(rows: Iterable[Mapping | object]) -> dict:
    """A register's digest and its shape: rows, bytes, holes and the nations it holds."""
    rows = list(rows)
    total = 0
    nations: dict[str, int] = {}
    for r in rows:
        b = _value(r, "bytes")
        total += int(b) if b.isdigit() else 0
        n = _value(r, "nation") or ""
        nations[n] = nations.get(n, 0) + 1
    rights: dict[str, int] = {}
    for r in rows:
        k = _value(r, "rights") or ""
        rights[k] = rights.get(k, 0) + 1
    return {
        "digest": digest(rows),
        "rows": len(rows),
        "bytes": total,
        "holes": len(holes(rows)),
        "nations": dict(sorted(nations.items(), key=lambda kv: -kv[1])),
        "rights": dict(sorted(rights.items(), key=lambda kv: -kv[1])),
        "unprovenanced": sum(1 for r in rows if _value(r, "nation") == UNPROVENANCED),
    }


#: Prefix for per-run corpus digests derived directly from `fleet.run_documents JOIN library.documents`
#: (7 December 2026: supersedes global `library.corpus_versions` snapshots for all new voyages).
RUN_VERSION_PREFIX = "run:"


def is_run_version(version_id: str | None) -> bool:
    """Whether `version_id` names a per-run `fleet.run_documents` digest rather than a legacy global snapshot."""
    return bool(version_id and str(version_id).startswith(RUN_VERSION_PREFIX))


def run_version_id(run_id: str) -> str:
    """Canonical per-run corpus version label (`run:<rid[:12]>`)."""
    return f"{RUN_VERSION_PREFIX}{str(run_id)[:12]}"


def for_book_ids(book_ids: Iterable[str], *, run_id: str | None = None) -> dict | None:
    """Compute a deterministic per-run corpus digest directly from the exact `library.documents` rows in `book_ids`.

    Unlike legacy global `library.corpus_versions`, adding unrelated verticals or user documents to `library.documents`
    never shifts another run's digest.
    """
    from sqlalchemy import text

    ids = sorted({str(b).strip() for b in book_ids if str(b).strip()})
    if not ids:
        return None
    store = _protocols.get_hook("store_mod")()
    rows: list[dict] = []
    with store.session() as s:
        for i in range(0, len(ids), 5000):
            batch = ids[i : i + 5000]
            got = (
                s.execute(
                    text(
                        "SELECT id, sha256, source, nation, "
                        "COALESCE(NULLIF(rights, ''), licence_id) AS rights, bytes "
                        "FROM library.documents WHERE id = ANY(:ids)"
                    ),
                    {"ids": batch},
                )
                .mappings()
                .all()
            )
            rows.extend(dict(r) for r in got)
    if not rows:
        return None
    shape = summarise(rows)
    return {
        **shape,
        "scope": "run_documents",
        "version": run_version_id(run_id) if run_id else f"{RUN_VERSION_PREFIX}{shape['digest'][:12]}",
    }


def run_shape(run_id: str) -> dict | None:
    """Compute the deterministic per-run corpus digest from `fleet.run_documents JOIN library.documents` for `run_id`."""
    from sqlalchemy import text

    if not run_id:
        return None
    store = _protocols.get_hook("store_mod")()
    with store.session() as s:
        got = (
            s.execute(
                text(
                    "SELECT DISTINCT ON (d.id) "
                    "d.id, d.sha256, d.source, d.nation, "
                    "COALESCE(NULLIF(d.rights, ''), d.licence_id) AS rights, d.bytes "
                    "FROM fleet.run_documents rd "
                    "JOIN library.documents d ON d.id = rd.document_id "
                    "WHERE rd.run_id = :rid "
                    "ORDER BY d.id"
                ),
                {"rid": run_id},
            )
            .mappings()
            .all()
        )
    if not got:
        return None
    shape = summarise([dict(r) for r in got])
    return {
        **shape,
        "scope": "run_documents",
        "version": run_version_id(run_id),
    }


def stamp_run(run_id: str, digest_sha: str, version_label: str | None = None) -> dict:
    """Stamp a per-run `corpus_sha` and `corpus_version` directly on `fleet.runs` (no global `corpus_versions` row needed)."""
    from sqlalchemy import text

    store = _protocols.get_hook("store_mod")()
    ver = version_label or run_version_id(run_id)
    with store.session() as s:
        done = s.execute(
            text("update fleet.runs set corpus_sha = :sha, corpus_version = :version where run_id = :run"),
            {"sha": digest_sha, "version": ver, "run": run_id},
        ).rowcount
    if not done:
        raise SystemExit(f"no run {run_id!r} in fleet.runs")
    return {"run": run_id, "version": ver, "corpus_sha": digest_sha}


# ---------------------------------------------------------------- the register


def read_register() -> list[dict]:
    """Every title as a dict, from the register the readers use (`thorp.manifest.all_books`)."""
    from nothingup.corpus import manifest

    return [vars(b) for b in manifest.all_books()]


def _summarise_pg(batch_size: int = 5000) -> dict:
    """Stream `library.documents` via a server-side cursor so digest checks stay O(1) in Python RAM."""
    from sqlalchemy import text

    store = _protocols.get_hook("store_mod")()
    h = hashlib.sha256()
    rows = 0
    total = 0
    holes_count = 0
    unprovenanced = 0
    nations: dict[str, int] = {}
    rights: dict[str, int] = {}
    stmt = text(
        'SELECT id, sha256, source, nation, rights, bytes '
        'FROM library.documents ORDER BY id COLLATE "C"'
    )
    with store.session() as s:
        result = s.execute(stmt, execution_options={"stream_results": True, "yield_per": batch_size})
        for doc_id, sha256, source, nation, doc_rights, nbytes in result:
            line = "\t".join(
                str(v) if v not in (None, "") else HOLE
                for v in (doc_id, sha256, source, nation, doc_rights)
            )
            if rows:
                h.update(b"\n")
            h.update(line.encode("utf-8"))
            rows += 1
            b_str = "" if nbytes is None else str(nbytes)
            total += int(b_str) if b_str.isdigit() else 0
            if not (sha256 and nation and doc_rights):
                holes_count += 1
            nat = "" if nation is None else str(nation)
            nations[nat] = nations.get(nat, 0) + 1
            rig = "" if doc_rights is None else str(doc_rights)
            rights[rig] = rights.get(rig, 0) + 1
            if nat == UNPROVENANCED:
                unprovenanced += 1
    return {
        "digest": h.hexdigest(),
        "rows": rows,
        "bytes": total,
        "holes": holes_count,
        "nations": dict(sorted(nations.items(), key=lambda kv: -kv[1])),
        "rights": dict(sorted(rights.items(), key=lambda kv: -kv[1])),
        "unprovenanced": unprovenanced,
    }


def now() -> dict:
    """The digest and shape of the register as it stands, without recording a version."""
    from nothingup.corpus import manifest

    if manifest._pg():
        return _summarise_pg()
    return summarise(read_register())


# ---------------------------------------------------------------- versions


def _insert_version(s, version_id: str, shape: dict, note: str, manifest_path: str) -> None:
    from sqlalchemy import text

    s.execute(
        text(
            "insert into library.corpus_versions (id, digest, rows, bytes, holes, note, manifest_path) "
            "values (:id, :digest, :rows, :bytes, :holes, :note, :manifest_path) "
            "on conflict (id) do update set digest = excluded.digest, rows = excluded.rows, "
            "bytes = excluded.bytes, holes = excluded.holes, note = excluded.note, "
            "manifest_path = excluded.manifest_path, recorded_at = now()"
        ),
        {
            "id": version_id,
            **{k: shape[k] for k in ("digest", "rows", "bytes", "holes")},
            "note": note,
            "manifest_path": manifest_path,
        },
    )


def record(version_id: str, note: str = "", manifest_path: str = "") -> dict:
    """Record the register as it stands under `version_id` (re-recording an id replaces its digest)."""
    store = _protocols.get_hook("store_mod")()

    shape = now()
    with store.session() as s:
        _insert_version(s, version_id, shape, note, manifest_path)
    return {"id": version_id, **shape, "note": note, "manifest_path": manifest_path}


def _row_dict(row) -> dict:
    m = row._mapping if hasattr(row, "_mapping") else row
    return {
        "id": m["id"],
        "digest": m["digest"],
        "rows": int(m["rows"]),
        "bytes": int(m["bytes"]),
        "holes": int(m["holes"]),
        "note": m["note"],
        "manifest_path": m["manifest_path"],
        "recorded_at": str(m["recorded_at"]),
    }


def get(version_id: str) -> dict | None:
    from sqlalchemy import text

    store = _protocols.get_hook("store_mod")()

    with store.session() as s:
        row = s.execute(
            text("select * from library.corpus_versions where id = :id"), {"id": version_id}
        ).one_or_none()
    return _row_dict(row) if row else None


def latest() -> dict | None:
    """The most recently recorded version (by recorded_at, then id, so a tie is decided)."""
    from sqlalchemy import text

    store = _protocols.get_hook("store_mod")()

    with store.session() as s:
        row = s.execute(
            text("select * from library.corpus_versions order by recorded_at desc, id desc limit 1")
        ).one_or_none()
    return _row_dict(row) if row else None


def verify(version_id: str | None = None) -> dict:
    """Recompute the register's digest and compare it with a recorded version (the latest by default).

    The check a reader can run: if the corpus moved under a receipt, this is where it shows."""
    version = get(version_id) if version_id else latest()
    if version is None:
        raise SystemExit("no corpus version recorded: run `thorp corpus digest --id <name>` first")
    current = now()
    return {
        "version": version["id"],
        "stored": version["digest"],
        "now": current["digest"],
        "matches": version["digest"] == current["digest"],
        "rows": {"stored": version["rows"], "now": current["rows"]},
        "holes": {"stored": version["holes"], "now": current["holes"]},
    }


def stamp(run_id: str, version_id: str | None = None, allow_holes: bool = False) -> dict:
    """Write a version's digest onto a run's row (`fleet.runs.corpus_sha`), where its spec hash already sits.

    A version with holes is refused unless `allow_holes`: a run may not claim a corpus that is not yet provenanced,
    or the claim would be the sort of thing this project exists to catch."""
    from sqlalchemy import text

    store = _protocols.get_hook("store_mod")()

    version = get(version_id) if version_id else latest()
    if version is None:
        raise SystemExit("no corpus version recorded: run `thorp corpus digest --id <name>` first")
    if version["holes"] and not allow_holes:
        raise SystemExit(
            f"corpus version {version['id']!r} has {version['holes']} unprovenanced titles "
            "(no sha256, nation or rights): fill them, or record a version that has none"
        )
    with store.session() as s:
        done = s.execute(
            text(
                "update fleet.runs set corpus_sha = :sha, corpus_version = :version where run_id = :run"
            ),
            {"sha": version["digest"], "version": version["id"], "run": run_id},
        ).rowcount
    if not done:
        raise SystemExit(f"no run {run_id!r} in fleet.runs")
    return {"run": run_id, "version": version["id"], "corpus_sha": version["digest"]}


# ---------------------------------------------------------------- the backfill


def backfill(
    nation: str | None = None, rights: str | None = None, dry_run: bool = False, per_source: bool = True, log=print
) -> dict:
    """Fill the register's new fields: `sha256` for every title (objective, always), and `nation`/`rights` for the
    rows that have none, from the values given. Nothing is overwritten that is already set.

    Hashing reads every title's text, so it runs in pages (BATCH) and says where it is; `dry_run` computes the counts
    without writing."""
    from sqlalchemy import text

    from nothingup.corpus import licences as _licences
    from nothingup.corpus import manifest
    store = _protocols.get_hook("store_mod")()

    counts = {"seen": 0, "sha256": 0, "nation": 0, "rights": 0}
    last = ""
    while True:
        with store.session() as s:
            rows = s.execute(
                text(
                    "select id, source, sha256, nation, rights from library.documents "
                    "where id > :last order by id limit :n"
                ),
                {"last": last, "n": BATCH},
            ).all()
        if not rows:
            break
        sha, nat, rig = [], [], []
        for r in rows:
            counts["seen"] += 1
            if not (r.sha256 or ""):
                h = manifest.book_sha256(manifest.Book(id=r.id, source=r.source, title="", author="", language="",
                                                       family="", text="", chars=0, bytes=0, sha1="", fetched_at="",
                                                       set=""))
                if h:
                    sha.append({"id": r.id, "sha256": h})
                    counts["sha256"] += 1
            if nation and not (r.nation or ""):
                nat.append({"id": r.id, "nation": nation})
                counts["nation"] += 1
            want_rights = (RIGHTS_BY_SOURCE.get(r.source, "") if per_source else "") or rights
            if want_rights and not (r.rights or ""):
                rig.append(
                    {
                        "id": r.id,
                        "rights": want_rights,
                        "licence_id": _licences.normalise_licence_id(want_rights, r.source),
                    }
                )
                counts["rights"] += 1
        if not dry_run and (sha or nat or rig):
            with store.session() as s:
                if sha:
                    s.execute(text("update library.documents set sha256 = :sha256 where id = :id"), sha)
                if nat:
                    s.execute(text("update library.documents set nation = :nation where id = :id"), nat)
                if rig:
                    s.execute(
                        text("update library.documents set rights = :rights, licence_id = :licence_id where id = :id"),
                        rig,
                    )
        last = rows[-1].id
        log(
            f"  {counts['seen']:,} read, {counts['sha256']:,} hashed{' (dry run)' if dry_run else ''}"
        )
    return counts
