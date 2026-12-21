"""The Library's catalogue of sources, and the houses that published them.

`thorp/sources/catalog.py` is the record of where text may come from and on what terms. This module is the
Library's view of it: one row a source, with the organisation or project that published the collection, and
the corpora a house published in the Reach (`for_house`). A source whose publisher is a house names it in
`publisher_key` (ROOTS -> BigScience, 16 November; the House page reads it back).

The Library page's Sources panel and the house page's "In the Library" panel both read `rows()`; nothing here
is a second list of sources, so a source added to the catalogue must be given a publisher here before it shows
(`tests/corpus/test_library_sources.py` checks every catalogue key is named).

A source with no books yet is still catalogued and says so. ROOTS is the first: `status = gated`, and the
Library's shelf does not read it, so its row counts no books and the panel says "gated, not gathered".

Known catalogue pair: `chronicling-america` and `chronicling-america-direct` are two routes to the same
newspaper text (the working adapter and the walled loc.gov API). They are distinct keys on purpose, and the
walled one is not a source the Library draws on.
"""

from __future__ import annotations

from nothingup.corpus.sources import (
    arxiv_maths,
    arxiv_physics,
    catalog,
    common_pile_open,
    cybernetics,
    irish_sources,
    land_open,
    open_knowledge_expansion,
    open_maths,
    tool_corpus,
)

# source key -> (the publisher a reader sees, the house's key in metasystem.s4_labs or "")
PUBLISHERS: dict[str, tuple[str, str]] = {
    # the Australian shelf (16 November): the state libraries' digitised collections, the national
    # parliament's Hansard and the federal legislation register, and Wikisource's transcriptions
    "slnsw": ("State Library of New South Wales", ""),
    "slq": ("State Library of Queensland", ""),
    "slv": ("State Library of Victoria", ""),
    "hansard": ("Commonwealth Parliament of Australia", ""),
    "legislation": ("legislation.gov.au", ""),
    "legislation-text": ("Federal Register of Legislation (Office of Parliamentary Counsel)", ""),
    "esafety": ("eSafety Commissioner", ""),
    "childsafety": ("National Office for Child Safety", ""),
    "royal-commissions": ("Royal Commissions (Commonwealth of Australia)", ""),
    "common-pile-ubuntu-irc": ("Ubuntu IRC (Common Pile)", ""),
    "common-pile-stackexchange": ("Stack Exchange threads (Common Pile)", ""),
    "common-pile-github-threads": ("GitHub issues and pull requests (Common Pile)", ""),
    "common-pile-libretexts": ("LibreTexts open textbooks (Common Pile)", ""),
    "common-pile-oercommons": ("OER Commons lessons (Common Pile)", ""),
    "common-pile-pressbooks": ("Pressbooks open textbooks (Common Pile)", ""),
    "common-pile-doab": ("Directory of Open Access Books (Common Pile)", ""),
    "common-pile-youtube": ("CC BY video transcripts (Common Pile)", ""),
    "common-pile-code-python": ("Stack v2 Edu · Python (Common Pile)", ""),
    "common-pile-code-javascript": ("Stack v2 Edu · JavaScript (Common Pile)", ""),
    "common-pile-code-typescript": ("Stack v2 Edu · TypeScript (Common Pile)", ""),
    "common-pile-code-shell": ("Stack v2 Edu · Shell (Common Pile)", ""),
    "common-pile-code-c": ("Stack v2 Edu · C (Common Pile)", ""),
    "common-pile-code-cpp": ("Stack v2 Edu · C++ (Common Pile)", ""),
    "common-pile-code-rust": ("Stack v2 Edu · Rust (Common Pile)", ""),
    "common-pile-code-go": ("Stack v2 Edu · Go (Common Pile)", ""),
    "common-pile-code-java": ("Stack v2 Edu · Java (Common Pile)", ""),
    "govinfo-chrg": ("US congressional hearings (GovInfo CHRG)", ""),
    "fomc": ("FOMC meeting transcripts (Federal Reserve)", ""),
    "scotus-arguments": ("US Supreme Court oral arguments (supremecourt.gov)", ""),
    "nasa-oral-history": ("NASA JSC Oral History Project", ""),
    "pm-transcripts": ("PM Transcripts (Department of the Prime Minister and Cabinet)", ""),
    "rc-hearings": ("Royal commissions' hearing transcripts (Commonwealth of Australia)", ""),
    "uk-committee-evidence": ("UK select committee oral evidence", ""),
    "common-pile-uk-hansard": ("UK Hansard, Commons and Lords (Common Pile)", ""),
    "scottish-parliament": ("Scottish Parliament Official Report", ""),
    "ni-assembly": ("Northern Ireland Assembly Official Report", ""),
    "oireachtas": ("Houses of the Oireachtas debates", ""),
    "wikipedia-talk": ("English Wikipedia talk pages (before 2023)", ""),
    "pc-hearings": ("Productivity Commission public hearing transcripts", ""),
    "nt-hansard": ("NT Legislative Assembly Hansard (Territory Stories)", ""),
    "wikisource": ("Wikisource", ""),
    "gutenberg": ("Project Gutenberg", ""),
    "archive": ("Internet Archive", ""),
    "common-pile-pre-1929": ("Common Pile", ""),
    "common-pile-loc": ("Common Pile", ""),
    "common-corpus-english": ("Pleias (Common Corpus)", ""),
    "blbooks": ("British Library", ""),
    "incunabula": ("Boston Public Library", ""),
    "perseus-latin": ("Perseus Digital Library", ""),
    "perseus-greek": ("Perseus Digital Library", ""),
    "etcsl": ("University of Oxford", ""),
    "cdli": ("Cuneiform Digital Library Initiative", ""),
    "wikipedia-simple": ("Wikimedia Foundation", ""),
    "wikipedia-en": ("Wikimedia Foundation", ""),
    "wikipedia-en-2026": ("Wikimedia Foundation", ""),
    # four sources catalogued without a publisher row until 26 November (the wing pages name each from here)
    "australian-web-1b": ("JoeyLLM", ""),
    "australian-web-5b": ("JoeyLLM", ""),
    "open-australian-legal": ("Isaacus (Open Australian Legal Corpus)", ""),
    "ratings-ncd": ("Australian Classification Board (National Classification Database)", ""),
    "gutenberg-australia": ("Project Gutenberg Australia", ""),
    "faded-page": ("Faded Page", ""),
    "arc-corpus": ("Allen Institute for AI", ""),
    "chronicling-america": ("Library of Congress", ""),
    "chronicling-america-direct": ("Library of Congress", ""),
    "us-pd-news": ("PleIAs", ""),
    "institutional-books": ("Harvard Library", ""),
    "hathitrust": ("HathiTrust", ""),
    "google-books": ("Google", ""),
    "eebo": ("ProQuest and the Text Creation Partnership", ""),
    "americanstories": ("Dell Research, Harvard", ""),
    "trove": ("National Library of Australia", ""),
    "roots": ("BigScience", "bigscience"),
    "reasoning-traces": ("Thorp", ""),
    "fineweb-edu": ("Hugging Face", ""),
    "fineweb-full": ("Hugging Face", ""),
    "fineweb-edu-full": ("Hugging Face", ""),
    "biorxiv-en-cc-by": ("bioRxiv (Cold Spring Harbor Laboratory)", ""),
    "medrxiv-en-cc-by": ("medRxiv (Cold Spring Harbor Laboratory)", ""),
    "wikisource-en-all": ("Wikisource", ""),
    "standard-ebooks": ("Standard Ebooks", ""),
    "us-federal-register": ("Office of the Federal Register (NARA)", ""),
    "us-ecfr": ("Electronic Code of Federal Regulations (US GPO)", ""),
    "oapen-en-cc-by": ("OAPEN Foundation", ""),
    "epmc-oa-en-cc-by": ("Europe PMC (EMBL-EBI)", ""),
    "uk-legislation-en": ("The National Archives (legislation.gov.uk)", ""),
    "worldbank-okr-en": ("World Bank", ""),
    "otl-en-cc-by": ("Open Textbook Library (University of Minnesota)", ""),
    "us-code-en": ("Office of the Law Revision Counsel (US House)", ""),
    "doaj-en-cc-by": ("Directory of Open Access Journals (DOAJ)", ""),
    "eu-regulations-en": ("European Union (EUR-Lex)", ""),
    "oecd-economic-outlook-en": ("OECD", ""),
    "abs-cpi-en": ("Australian Bureau of Statistics", ""),
    "finemath": ("Hugging Face", ""),
    "finemath-3": ("Hugging Face", ""),
    "openmathreasoning": ("NVIDIA", ""),
    "tinygsm": ("TinyGSM (Liu et al.)", ""),
    "smol-smoltalk": ("Hugging Face", ""),
    "hermes-function-calling": ("Nous Research", ""),
    # the open function-calling pack (26 November): ToolACE, Hermes and When2Call's training split, in our form
    "function-calling-open": ("Team-ACE, Nous Research and NVIDIA", ""),
    # Stack-Edu's code, permissive files only (20 November, thorp/sources/stack_edu.py)
    "stack-edu-python": ("Hugging Face", ""),
    "stack-edu-javascript": ("Hugging Face", ""),
    # the sources catalogued since the 20 November batch: the country's screen culture, and the Tsotsi class's
    # isiXhosa shelf (22 November). Every catalogue key must be named here before its row can show.
    "cultural-icons": ("Australian Screen Online / NFSA", ""),
    "masakhane-mt": ("Masakhane", ""),
    "xhosa-nlp": ("Silvano Solutions", ""),
    "nchlt-xhosa": ("SADiLaR", ""),
    # 27 November open chat, safety & Robodebt hearing collections
    "chat-open": ("Allen Institute for AI (Tulu 3 SFT, open subset)", ""),
    "safety-open": ("Allen Institute for AI (Tulu 3 SFT, open safety subset)", ""),
    "chat-human": ("Google Research (Taskmaster)", ""),
    "robodebt-hearings": ("Royal Commission into the Robodebt Scheme", ""),
    # the tool-calling corpus (28 November, thorp/sources/tool_corpus.py): each source's own publisher
    **{k: (s["publisher"], "") for k, s in tool_corpus.SOURCES.items()},
    # open mathematics (28 November, thorp/sources/open_maths.py): each source's own publisher
    **{k: (s["publisher"], "") for k, s in open_maths.SOURCES.items()},
    **{k: (s["publisher"], "") for k, s in arxiv_maths.FAMILIES.items()},
    **{k: (s["publisher"], "") for k, s in arxiv_physics.FAMILIES.items()},
    # Beer, the VSM and the cybernetists (28 November, thorp/sources/cybernetics.py): each family's publisher
    **{k: (s["publisher"], "") for k, s in cybernetics.FAMILIES.items()},
    # Land, food, water and energy (28 November, thorp/sources/land_open.py): each source's own publisher
    **{k: (s["publisher"], "") for k, s in land_open.SOURCES.items()},
    # plain-level knowledge for the 70m (3 December, thorp/sources/plain_knowledge.py)
    "kno-wikibooks": ("Wikimedia Foundation", ""),
    "kno-wikiversity": ("Wikimedia Foundation", ""),
    "kno-openstax": ("OpenStax (Rice University)", ""),
    "kno-openstax-nc": ("OpenStax (Rice University)", ""),
    "kno-stackexchange": ("Stack Exchange", ""),
    "kno-generics": ("Allen Institute for AI", ""),
    "kno-acara": ("Australian Curriculum, Assessment and Reporting Authority", ""),
    "kno-arc-corpus": ("Allen Institute for AI", ""),
    "restraint-taught": ("Nothing Up (written by Thinking Machines' Inkling 2 Mini, graded by Ai2's Olmo 3.1 32B)", ""),
    # Ai2's Dolma 3, the parts that pass the commercial-base test (9 December, catalog.DOLMA3_KEYS)
    "dolma3-mix-150b": ("Allen Institute for AI", ""),
    "dolma3-mix-6t": ("Allen Institute for AI", ""),
    "dolma3-cranemath": ("Allen Institute for AI (written by Qwen3)", ""),
    "dolma3-megamatt": ("Allen Institute for AI (written by Qwen3)", ""),
    "dolma3-wiki-rcqa": ("Allen Institute for AI (written by Qwen2.5 32B Instruct)", ""),
    "dolma3-qwq-traces": ("Allen Institute for AI (written by QwQ-32B)", ""),
    "dolma3-longmino-synth": ("Allen Institute for AI (written by OLMo 2 Instruct 32B)", ""),
    "dolma3-nemotron-qa": ("Allen Institute for AI, from NVIDIA's Nemotron-CC (QA by Mistral NeMo 12B)", ""),
    "dolma3-math-books": ("Allen Institute for AI, from M-A-P's Matrix", ""),
    "dolma3-cranecode": ("Allen Institute for AI (written by Qwen2.5-Coder-32B)", ""),
    # Intellectual forums, open peer review & technical mailing lists (15 December, sources/forums.py)
    "for-se-maths-logic": ("Stack Exchange (MathOverflow, Math, CSTheory)", ""),
    "for-se-sciences": ("Stack Exchange (Sustainability)", ""),
    "for-se-humanities-gov": ("Stack Exchange (History, Philosophy, Law, Politics & Humanities)", ""),
    "for-open-peer-review": ("Open Peer Review (eLife, F1000Research, PeerJ & PLOS)", ""),
    "for-biostars": ("Biostars Bioinformatics Q&A", ""),
    "for-discourse-rust": ("Rust Project (internals.rust-lang.org)", ""),
    "for-discourse-python": ("Python Software Foundation (discuss.python.org)", ""),
    "for-discourse-ethresearch": ("Ethereum Research (ethresear.ch)", ""),
    "for-ml-ietf": ("Internet Engineering Task Force (IETF)", ""),
    "for-ml-w3c": ("World Wide Web Consortium (W3C)", ""),
    "for-ml-python": ("Python Software Foundation (mail.python.org)", ""),
    "for-ml-lkml": ("Linux Kernel Mailing Lists (lore.kernel.org)", ""),
    # Commercial Model Context Protocol (MCP) specifications, extensions, SDKs & discussions (15 December, sources/mcp_corpus.py)
    "tool-mcp-spec": ("Model Context Protocol (Linux Foundation / AAIF)", ""),
    "tool-mcp-docs": ("Model Context Protocol (Linux Foundation / AAIF)", ""),
    "tool-mcp-extensions": ("Model Context Protocol (Official Extensions & Working Groups)", ""),
    "tool-mcp-sdks": ("Model Context Protocol (Official SDKs & Reference Servers)", ""),
    "for-mcp-discussions": ("Model Context Protocol (GitHub Discussions & SEPs)", ""),
    # Common Pile v0.1 high-value expansion (15 December, sources/common_pile_open.py)
    **{s.key: (s.publisher, "") for s in common_pile_open.EXPANSION_SOURCES},
    # Open knowledge, formal proof, standards & ANZ sovereign expansion (15 December, sources/open_knowledge_expansion.py)
    **{k: (s["publisher"], "") for k, s in open_knowledge_expansion.SOURCES.items()},
    # Irish (Gaeilge) & Hiberno-English commercial-clean wing (21 December, sources/irish_sources.py)
    **{k: (s["publisher"], "") for k, s in irish_sources.SOURCES.items()},
    # Character wing expansion — Levers 2-5 + South African TRC (15 December)
    "char-au-inquiries": ("Commonwealth & State Inquiries (Australia)", ""),
    "char-us-tribunals-oversight": ("Library of Congress / US Federal Government", ""),
    "char-uk-inquiries": ("UK Statutory Public Inquiries (OGL v3)", ""),
    "char-intl-human-rights": ("United Nations / International Law Commission / ICRC", ""),
    "char-za-trc-report": ("Truth and Reconciliation Commission of South Africa (DoJ)", ""),
    "char-za-trc-hearings": ("Truth and Reconciliation Commission of South Africa (DoJ)", ""),
    "char-za-trc-decisions": ("TRC Amnesty Committee / Parliament of South Africa", ""),
    "char-oa-ethics-philosophy": ("Open-Access Philosophy & Ethics Journals (EuropePMC / OpenAlex / arXiv)", ""),
    "char-open-philosophy-books": ("OpenStax / Rebus Community / Open Book Publishers", ""),
    "char-wikisource-character": ("Wikisource (English)", ""),
    "char-se-character-forums": ("Stack Exchange (Parenting, Interpersonal, Workplace, Academia)", ""),
    "char-safety-wildjailbreak": ("Allen Institute for AI (WildJailbreak)", ""),
    "char-safety-aegis": ("NVIDIA (Aegis Content Safety 2.0)", ""),
    "char-safety-pku-nc": ("PKU-Alignment (SafeRLHF)", ""),
    "char-who-she-is-synth": ("Nothing Up", ""),
    "char-traits-dialogues": ("Nothing Up (deterministic code-written)", ""),
    "char-ratings-synth": ("Nothing Up (deterministic code-written)", ""),
    "char-authors-explained": ("Nothing Up (Apache-2.0 grounded commentaries)", ""),
    "char-moral-reasoning": ("Nothing Up (Apache-2.0 grounded moral reasoning)", ""),
    # Bertrand Russell compliant sources (15 December, sources/bertrand_russell.py)
    "uk-hansard-lords-russell": ("Parliament of the United Kingdom (Hansard)", ""),
    "oa-bertrand-russell": ("Open-Access Philosophy & Logic Journals (OpenAlex / EuropePMC / arXiv)", ""),
}

# Dolma 3's cool-down sets with the 37 industry tests' items taken out (11 December, decision 607,
# sources/dolma3_clean.py): each `<parent>-c37` copies its parent's row
for _p in ("dolma3-nemotron-qa", "dolma3-cranemath", "dolma3-wiki-rcqa", "dolma3-qwq-traces", "dolma3-math-books", "dolma3-cranecode"):
    PUBLISHERS[_p + "-c37"] = PUBLISHERS[_p]

# access, after_rule and how were added on 20 November for a source's own page (/library/sources/<key>)
FIELDS = ("key", "name", "holds", "licence", "url", "status", "publisher", "publisher_key", "access", "after_rule", "how")

# Sources whose individual documents carry distinct licences (cannot be collapsed to one licence_id per source).
MIXED_LICENCE_SOURCES: frozenset[str] = frozenset(
    {
        "archive",
        "au-localised",
        "au-ratings",
        "chat-human",
        "chat-open",
        "cultural-icons",
        "function-calling-open",
        "google-books",
        "local",
        "oa-bertrand-russell",
        "ratings-ncd",
        "reasoning-traces",
        "roots",
        "xhosa-nlp",
    }
)

# Known provenance metadata overrides for catalogued synthetic / distilled sources.
CATALOG_PROVENANCE: dict[str, dict] = {
    "restraint-taught": {
        "origin_kind": "teaching",
        "teacher_model_id": "inkling-2-mini",
        "grader_model_id": "olmo-3.1-32b-instruct",
    },
    "char-who-she-is-synth": {"origin_kind": "internal"},
    "char-traits-dialogues": {"origin_kind": "internal"},
    "char-ratings-synth": {"origin_kind": "internal"},
    "char-authors-explained": {
        "origin_kind": "teaching",
        "teacher_model_id": "olmo-3.1-32b-instruct",
    },
    "char-moral-reasoning": {
        "origin_kind": "teaching",
        "teacher_model_id": "qwen3-32b",
    },
    "reasoning-traces": {
        "origin_kind": "distillation",
    },
    # Dolma 3's model-written parts (9 December): the writer each passed the commercial-base test on
    "dolma3-cranemath": {"origin_kind": "distillation", "teacher_model_id": "qwen3"},
    "dolma3-megamatt": {"origin_kind": "distillation", "teacher_model_id": "qwen3"},
    "dolma3-wiki-rcqa": {"origin_kind": "distillation", "teacher_model_id": "qwen2.5-32b-instruct"},
    "dolma3-qwq-traces": {"origin_kind": "distillation", "teacher_model_id": "qwq-32b"},
    "dolma3-longmino-synth": {"origin_kind": "distillation", "teacher_model_id": "olmo-2-32b-instruct"},
    "dolma3-nemotron-qa": {"origin_kind": "distillation", "teacher_model_id": "mistral-nemo-12b-instruct"},
    "dolma3-math-books": {"origin_kind": "distillation", "teacher_model_id": "mixtral-8x7b-instruct"},
    "dolma3-cranecode": {"origin_kind": "distillation", "teacher_model_id": "qwen2.5-coder-32b-instruct"},
}

# Dolma 3's cool-down sets with the 37 industry tests' items taken out (11 December, decision 607,
# sources/dolma3_clean.py): each `<parent>-c37` copies its parent's row
for _p in ("dolma3-nemotron-qa", "dolma3-cranemath", "dolma3-wiki-rcqa", "dolma3-qwq-traces", "dolma3-math-books", "dolma3-cranecode"):
    CATALOG_PROVENANCE[_p + "-c37"] = CATALOG_PROVENANCE[_p]

# Live internal / derived / taught sources present in `library.documents` or Factory caches outside `catalog.SOURCES`.
INTERNAL_SOURCES: tuple[dict, ...] = (
    {
        "id": "au-identity",
        "name": "Australian identity shelf",
        "publisher": "Nothing Up",
        "publisher_key": "",
        "licence_id": "own",
        "is_mixed_licence": False,
        "licence_notes": "Nothing Up house-written Australian identity lessons",
        "nation": "AU",
        "status": "internal",
        "kind": "internal",
        "origin_kind": "internal",
    },
    {
        "id": "au-localised",
        "name": "Australian localised shelf",
        "publisher": "Nothing Up",
        "publisher_key": "",
        "licence_id": "unprovenanced",
        "is_mixed_licence": True,
        "licence_notes": "per document: inherits upstream source licence",
        "nation": "AU",
        "status": "internal",
        "kind": "derived",
        "origin_kind": "derived",
    },
    {
        "id": "au-ratings",
        "name": "Australian ratings shelf",
        "publisher": "Nothing Up",
        "publisher_key": "",
        "licence_id": "commonwealth-au",
        "is_mixed_licence": True,
        "licence_notes": "per document: Commonwealth AU / CC BY-NC-ND / Thorp code-written",
        "nation": "AU",
        "status": "internal",
        "kind": "derived",
        "origin_kind": "derived",
    },
    {
        "id": "hansard-qwn",
        "name": "Australian Hansard (Questions Without Notice)",
        "publisher": "Commonwealth Parliament of Australia",
        "publisher_key": "",
        "licence_id": "cc-by-nc-nd",
        "is_mixed_licence": False,
        "licence_notes": "CC BY-NC-ND 3.0 AU (Parliament of Australia)",
        "nation": "AU",
        "status": "admitted",
        "kind": "api",
        "origin_kind": "external",
    },
    {
        "id": "hansard-speech",
        "name": "Australian Hansard (Speeches)",
        "publisher": "Commonwealth Parliament of Australia",
        "publisher_key": "",
        "licence_id": "cc-by-nc-nd",
        "is_mixed_licence": False,
        "licence_notes": "CC BY-NC-ND 3.0 AU (Parliament of Australia)",
        "nation": "AU",
        "status": "admitted",
        "kind": "api",
        "origin_kind": "external",
    },
    {
        "id": "ice-aus",
        "name": "ICE-AUS (Australian English)",
        "publisher": "International Corpus of English",
        "publisher_key": "",
        "licence_id": "ice-academic-nc",
        "is_mixed_licence": False,
        "licence_notes": "ICE-AUS academic / non-commercial terms",
        "nation": "AU",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
    },
    {
        "id": "local",
        "name": "Local documents",
        "publisher": "Nothing Up",
        "publisher_key": "",
        "licence_id": "unprovenanced",
        "is_mixed_licence": True,
        "licence_notes": "per document: local / house-authored or test files",
        "nation": "",
        "status": "internal",
        "kind": "local",
        "origin_kind": "internal",
    },
    {
        "id": "taught-robotics",
        "name": "Taught vertical pack: Robotics",
        "publisher": "Nothing Up (Factory teaching)",
        "publisher_key": "",
        "licence_id": "apache-2.0",
        "is_mixed_licence": False,
        "licence_notes": "Teacher-distilled robotics lessons (Apache-2.0 open teacher & grader)",
        "wing": "verticals",
        "nation": "",
        "status": "admitted",
        "kind": "teaching",
        "origin_kind": "teaching",
    },
    {
        "id": "taught-agriculture",
        "name": "Taught vertical pack: Agriculture",
        "publisher": "Nothing Up (Factory teaching)",
        "publisher_key": "",
        "licence_id": "apache-2.0",
        "is_mixed_licence": False,
        "licence_notes": "Teacher-distilled agriculture lessons (Apache-2.0 open teacher & grader)",
        "wing": "verticals",
        "nation": "",
        "status": "admitted",
        "kind": "teaching",
        "origin_kind": "teaching",
    },
    {
        "id": "taught-mining",
        "name": "Taught vertical pack: Mining",
        "publisher": "Nothing Up (Factory teaching)",
        "publisher_key": "",
        "licence_id": "apache-2.0",
        "is_mixed_licence": False,
        "licence_notes": "Teacher-distilled mining lessons (Apache-2.0 open teacher & grader)",
        "wing": "verticals",
        "nation": "",
        "status": "admitted",
        "kind": "teaching",
        "origin_kind": "teaching",
    },
    {
        "id": "taught-health",
        "name": "Taught vertical pack: Health",
        "publisher": "Nothing Up (Factory teaching)",
        "publisher_key": "",
        "licence_id": "apache-2.0",
        "is_mixed_licence": False,
        "licence_notes": "Teacher-distilled health lessons (Apache-2.0 open teacher & grader)",
        "wing": "verticals",
        "nation": "",
        "status": "admitted",
        "kind": "teaching",
        "origin_kind": "teaching",
    },
)


def seed_rows() -> list[dict]:
    """Canonical seed rows for `library.sources` combining `catalog.SOURCES`, `PUBLISHERS`,
    `licences.SOURCE_DEFAULT_LICENCE`, `corpus_digest.RIGHTS_BY_SOURCE`, and `INTERNAL_SOURCES`."""
    from nothingup.corpus import corpus_digest, licences

    out: list[dict] = []
    seen: set[str] = set()
    for s in catalog.SOURCES:
        key = str(s["key"])
        seen.add(key)
        publisher, house = PUBLISHERS.get(key, ("", ""))
        raw_rights = corpus_digest.RIGHTS_BY_SOURCE.get(key, "")
        lic_id = licences.SOURCE_DEFAULT_LICENCE.get(key) or licences.normalise_licence_id(raw_rights, key)
        prov = CATALOG_PROVENANCE.get(key, {})
        out.append(
            {
                "id": key,
                "name": str(s.get("name") or key),
                "publisher": publisher,
                "publisher_key": house,
                "licence_id": lic_id,
                "is_mixed_licence": key in MIXED_LICENCE_SOURCES,
                "licence_notes": str(s.get("licence") or ""),
                "rights_raw": raw_rights,
                "wing": licences.wing_for_source(key),
                "nation": "",
                "status": str(s.get("status") or "admitted"),
                "kind": str(s.get("kind") or ""),
                "origin_kind": str(prov.get("origin_kind") or "external"),
                "teacher_model_id": prov.get("teacher_model_id"),
                "grader_model_id": prov.get("grader_model_id"),
                "teaching_job_id": prov.get("teaching_job_id"),
                "parent_run_id": prov.get("parent_run_id"),
                "adapter": str(s.get("adapter") or ""),
                "holds": str(s.get("holds") or ""),
                "access": str(s.get("access") or ""),
                "after_rule": str(s.get("after_rule") or ""),
                "url": str(s.get("url") or ""),
                "how": str(s.get("how") or ""),
                "unsigned": bool(s.get("unsigned") or False),
            }
        )
    for item in INTERNAL_SOURCES:
        key = item["id"]
        if key in seen:
            continue
        seen.add(key)
        raw_rights = corpus_digest.RIGHTS_BY_SOURCE.get(key, "")
        out.append(
            {
                "id": key,
                "name": item["name"],
                "publisher": item.get("publisher", ""),
                "publisher_key": item.get("publisher_key", ""),
                "licence_id": item["licence_id"],
                "is_mixed_licence": bool(item.get("is_mixed_licence", False)),
                "licence_notes": item.get("licence_notes", ""),
                "rights_raw": raw_rights,
                "wing": item.get("wing") or licences.wing_for_source(key),
                "nation": item.get("nation", ""),
                "status": item.get("status", "internal"),
                "kind": item.get("kind", "internal"),
                "origin_kind": item.get("origin_kind", "internal"),
                "teacher_model_id": item.get("teacher_model_id"),
                "grader_model_id": item.get("grader_model_id"),
                "teaching_job_id": item.get("teaching_job_id"),
                "parent_run_id": item.get("parent_run_id"),
                "adapter": "",
                "holds": "",
                "access": "",
                "after_rule": "",
                "url": "",
                "how": "",
                "unsigned": False,
            }
        )
    return out


_DESCRIBED = ("name", "publisher", "publisher_key", "licence_notes", "rights_raw", "nation", "kind", "origin_kind",
              "adapter", "holds", "access", "after_rule", "url", "how")  # fmt: skip


def _db_rows(include_internal: bool = False) -> list[dict] | None:
    """Read `library.sources` joined with `library.licences` from Postgres, or None if unavailable."""
    try:
        from sqlalchemy import text

        from nothingup.kernel import protocols

        store = protocols.get_hook("store_mod")()
        where = "" if include_internal else "WHERE s.status NOT IN ('internal', 'user')"
        with store.session() as sess:
            db_rows = (
                sess.execute(
                    text(
                        f"""
                        SELECT s.id, s.name, s.publisher, s.publisher_key,
                               s.licence_id, s.is_mixed_licence, s.licence_notes, s.rights_raw,
                               s.wing, s.nation, s.status, s.kind, s.origin_kind,
                               s.teacher_model_id, s.grader_model_id, s.teaching_job_id, s.parent_run_id,
                               s.adapter, s.holds, s.access, s.after_rule, s.url, s.how, s.unsigned,
                               l.short_label AS licence_label, l.posture AS licence_posture,
                               l.commercial_allowed
                        FROM library.sources s
                        JOIN library.licences l ON l.id = s.licence_id
                        {where}
                        """
                    )
                )
                .mappings()
                .all()
            )
        if not db_rows:
            return None
        order = {s["key"]: i for i, s in enumerate(catalog.SOURCES)}
        # 11 Dec: a gather registers a bare row (id, licence, wing, status), and only a migration copies the seed's
        # description in, so sources gathered after the last fill showed on /library/sources as their bare ids. A row
        # whose publisher is still blank reads its descriptive fields from the seed; a described row is left as it is.
        seed = {s["id"]: s for s in seed_rows()}
        out = []
        for r in sorted(db_rows, key=lambda x: (order.get(x["id"], 10_000), x["id"])):
            s = seed.get(r["id"])
            if s and not (r["publisher"] or "").strip() and (s.get("publisher") or "").strip():
                r = {**r, **{f: s.get(f) for f in _DESCRIBED}}
            out.append(
                {
                    "key": r["id"],
                    "name": r["name"],
                    "holds": r["holds"],
                    "licence": r["licence_notes"],
                    "url": r["url"],
                    "status": r["status"],
                    "publisher": r["publisher"],
                    "publisher_key": r["publisher_key"],
                    "access": r["access"],
                    "after_rule": r["after_rule"],
                    "how": r["how"],
                    "licence_id": r["licence_id"],
                    "is_mixed_licence": bool(r["is_mixed_licence"]),
                    "licence_label": r["licence_label"],
                    "licence_posture": r["licence_posture"],
                    "commercial_allowed": bool(r["commercial_allowed"]),
                    "rights_raw": r["rights_raw"],
                    "wing": r["wing"],
                    "nation": r["nation"],
                    "origin_kind": r["origin_kind"],
                    "teacher_model_id": r["teacher_model_id"],
                    "grader_model_id": r["grader_model_id"],
                    "teaching_job_id": r["teaching_job_id"],
                    "parent_run_id": r["parent_run_id"],
                }
            )
        return out
    except Exception:  # noqa: BLE001
        return None


def rows(*, include_internal: bool = False) -> list[dict]:
    """The catalogue as the Library reads it, in the catalogue's order: every source, its publisher, its
    canonical `licence_id`, and its terms. Reads from `library.sources` in Postgres first, falling back to the
    in-memory seed when the store is unavailable."""
    from_db = _db_rows(include_internal=include_internal)
    if from_db is not None:
        return from_db
    from nothingup.corpus import licences

    out = []
    for s in seed_rows():
        if not include_internal and s["status"] in ("internal", "user"):
            continue
        lic = licences.LICENCES_BY_ID.get(s["licence_id"])
        out.append(
            {
                "key": s["id"],
                "name": s["name"],
                "holds": s["holds"],
                "licence": s["licence_notes"],
                "url": s["url"],
                "status": s["status"],
                "publisher": s["publisher"],
                "publisher_key": s["publisher_key"],
                "access": s["access"],
                "after_rule": s["after_rule"],
                "how": s["how"],
                "licence_id": s["licence_id"],
                "is_mixed_licence": s["is_mixed_licence"],
                "licence_label": lic.short_label if lic else s["licence_id"],
                "licence_posture": lic.posture if lic else "unprovenanced",
                "commercial_allowed": bool(lic.commercial_allowed) if lic else False,
                "rights_raw": s["rights_raw"],
                "wing": s["wing"],
                "nation": s["nation"],
                "origin_kind": s["origin_kind"],
                "teacher_model_id": s["teacher_model_id"],
                "grader_model_id": s["grader_model_id"],
                "teaching_job_id": s["teaching_job_id"],
                "parent_run_id": s["parent_run_id"],
            }
        )
    return out


def get(source_id: str) -> dict | None:
    """Return one source row (including internal/user sources) by `id`, or None."""
    sid = str(source_id or "").strip()
    if not sid:
        return None
    for row in rows(include_internal=True):
        if row["key"] == sid:
            return row
    return None


def for_house(lab: str) -> list[dict]:
    """The corpora a house published, for its page (`/api/lab`): a source whose `publisher_key` is the house.
    BigScience publishes ROOTS; most houses publish no corpus, and answer []."""
    key = str(lab or "").strip().lower()
    if not key:  # no house, no corpora: an empty `publisher_key` is not a match for every source
        return []
    return [row for row in rows() if row["publisher_key"] == key]
