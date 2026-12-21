"""The sources beyond Gutenberg, as S4 sees them (acquisition's intelligence): what each holds, what it
takes to get it, what Nothing Up's period rule leaves of it, and the wall where there is one.

The catalogue is data, not a promise. `status` says whether the pipeline may fetch a source now:

- **admitted**: an open source the acquisition gate has admitted (an entry in DECISIONS.md names it).
- **gated**: open only after an agreement or a token; the adapter exists, the fetch fails until the
  terms are met.
- **walled**: no lawful bulk full text reaches Nothing Up (a licence, an institution, or no full-text API).
  The wall says why, so a later reader does not fetch it by accident.
- **awaits S5**: the text is open but the policy question is Justin's (unsigned newspapers, whose
  authors cannot be checked against the death rule).
- **set aside**: open and once admitted, but Justin has taken it out of training (its `after_rule` quotes him);
  the gather refuses it, the raw download stays on the drive.

`adapter` names a bulk source in thorp/sources/bulk.py; `how` is the command that fetches a pilot.
Sizes and token counts are the estimates measured in ships/plans/corpus-ceiling.md, with the tokeniser
named there; they are estimates, not a count of what was fetched.

ROOTS (BigScience) is catalogued but never fetched: a 59-language corpus, released subset by subset and
gated per subset, not the English books the shelves read (16 November). Its publisher, and which house
published which source, is `thorp/library_sources.py` (the Library's view of this catalogue).
"""

from __future__ import annotations

from nothingup.corpus.sources.catalog_base_sources import BASE_SOURCES
from nothingup.kernel.errors import NotFound

SOURCES: list[dict] = list(BASE_SOURCES)



TOOL_RULE = ("the modern shelf: a licence, not a death year, admits it; read for Tool calling (Justin, 28 November "
             "2026: \"for the tool calling, turn the raw data into text\")")
DEVICES_RULE = ("the modern shelf: a licence, not a death year, admits it; read for The web's workings, the edge "
                "devices Nothing Up models run on (web runtimes, V8, Android Dev, iOS Dev, Linux and edge boards)")


def _tool_source(key: str, name: str, holds: str, licence: str, url: str, tokens: float, books: int,
                 wall: str = "", rule: str = TOOL_RULE) -> dict:  # fmt: skip
    return {
        "key": key,
        "name": name,
        "holds": holds,
        "after_rule": rule,
        "licence": licence,
        "access": "on the drive: data/sources/tool-corpus (backend/scripts/tool_corpus_fetch.py, its manifest.json "
                  "pins each commit) and data/sources/arxiv-cs-meta (tool_corpus_inventory.py arxiv-harvest)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": False,
        "tokens": [tokens, tokens],
        "books": books,
        "url": url,
        "wall": wall,
        "how": f"uv run thorp gather {key} --set modern",
    }


# The tool-calling corpus (28 November 2026): the inventory's sources whose `period` is "in"
# (the report tool-corpus-inventory-2026-11-28 in metasystem.s4_reports), one key a licence, as plain text by
# thorp/sources/tool_corpus.py. Tokens are the converted characters at 0.25 a character, as gathered.
SOURCES += [
    _tool_source("tool-whatwg", "WHATWG Living Standards", "24 standards, one a book: HTML, DOM, Fetch, URL, Streams, "
                 "Web IDL, Encoding, Infra and the rest", "CC BY 4.0", "https://spec.whatwg.org/", 1.6e6, 24,
                 "Web Bluetooth and WebUSB are hosted there but published by W3C Community Groups under the "
                 "Community CLA, not CC BY: held; WebNFC is a stub"),
    _tool_source("tool-ecma262", "ECMA-262 (the JavaScript language)", "the ECMAScript 2027 draft as one book",
                 "Ecma International's alternative copyright notice: copy, modify, prepare derivative works",
                 "https://tc39.es/ecma262/", 5.5e5, 1),
    _tool_source("tool-w3c", "W3C technical reports (standards track)", "Recommendations, Candidate "
                 "Recommendations and Drafts on /TR, one a book; Notes, Statements and Registries left out",
                 "W3C Software and Document License (each report's own copyright paragraph)",
                 "https://www.w3.org/TR/", 9.9e6, 381,
                 "335 standards-track reports, most of the older Recommendations, name the W3C Document License, "
                 "which grants no right to derivatives outside software, and 5 name no licence: held for Justin "
                 "with the no-derivatives works (inventory decision 2)"),
    _tool_source("tool-mdn", "MDN Web Docs (en-US)", "every en-US page, in volumes of ~4M characters a section "
                 "(Web/API, JavaScript, CSS, HTML, HTTP, Add-ons, Learn ...); KumaScript macros reduced to their text",
                 "prose CC BY-SA 2.5, code samples CC0", "https://github.com/mdn/content", 1.2e7, 22),
    _tool_source("tool-nodejs", "Node.js API documentation", "doc/api, every module", "MIT",
                 "https://github.com/nodejs/node/tree/main/doc/api", 9.9e5, 1),
    _tool_source("tool-react", "react.dev", "the React docs: learn, reference, blog", "CC BY 4.0",
                 "https://github.com/reactjs/react.dev", 8.8e5, 1),
    _tool_source("tool-v8", "V8 blog, features and docs", "v8.dev's posts, feature explainers and docs, text only",
                 "prose CC BY 3.0, code samples BSD", "https://github.com/v8/v8.dev", 4.5e5, 1),
    _tool_source("tool-typescript", "TypeScript handbook (en)", "the handbook and the documentation pages",
                 "CC BY 4.0", "https://github.com/microsoft/TypeScript-Website", 4.4e5, 1),
    _tool_source("tool-vue", "Vue docs", "the guide and the API reference", "CC BY 4.0, except images (left out)",
                 "https://github.com/vuejs/docs", 2.1e5, 1),
    _tool_source("tool-svelte", "Svelte docs", "documentation/docs", "MIT",
                 "https://github.com/sveltejs/svelte/tree/main/documentation", 1.0e5, 1),
    _tool_source("tool-ui-sdk", "UI SDK (@ui-sdk/core@0.1.0-beta.16)", "the docs (React and the framework-neutral "
                 "pages) and the core and react packages' source, at the frontend's own version", "Apache-2.0",
                 "https://github.com/vercel-labs/ui", 1.3e6, 3,
                 "the Solid, Svelte, Vue and web-components docs repeat the React pages for other frameworks: "
                 "left out, as shadcn/ui's other bases are"),
    _tool_source("tool-shadcn", "shadcn/ui (docs and the new-york-v4 registry)", "the v4 docs and the new-york-v4 "
                 "components, the style frontend/components.json names", "MIT", "https://github.com/shadcn-ui/ui",
                 7.5e5, 2),
    _tool_source("tool-eloquent-js", "Eloquent JavaScript, 4th edition", "Marijn Haverbeke's book, 22 chapters",
                 "CC BY-NC 3.0 (non-commercial; LICENSE-DATA matches), code MIT", "https://eloquentjavascript.net/",
                 1.8e5, 1),
    _tool_source("tool-arxiv-abstracts", "arXiv cs abstracts", "every cs record updated since 2018: volumes by "
                 "year and primary category, and the LLM and agent papers as a series of their own by year",
                 "CC0 1.0 (arXiv's metadata, abstracts included)", "https://arxiv.org/", 3.0e8, 397,
                 "abstracts of papers licensed CC BY-NC-ND are left out (held with the no-derivatives works); "
                 "papers' full text is not read (inventory decisions 2 and 3)"),
]

# The second web docs (28 November 2026; Justin's "Yes" to growing The web's workings with more open documentation),
# fetched by backend/scripts/tool_corpus_fetch.py web-docs and read by thorp/sources/tool_corpus.py; one list,
# lists/tool-web-docs-v2.csv. Tokens are the converted characters at 0.25 a character.
SOURCES += [
    _tool_source("tool-webdev", "web.dev (archived repo)", "web.dev's articles, blog, Learn courses and patterns as "
                 "the GoogleChrome/web.dev repo held them when it was archived (March 2024)",
                 "content CC BY 3.0, code samples Apache-2.0 (the repo's LICENSE)", "https://github.com/GoogleChrome/web.dev",
                 2.8e6, 4, "the site's pages since March 2024 (now CC BY 4.0) are not fetched; a sitemap crawl could add them"),
    _tool_source("tool-chrome-dev", "developer.chrome.com (archived repo)", "Chrome for Developers' docs (extensions, "
                 "DevTools, Privacy Sandbox ...), blog and articles as the archived repo held them (March 2024)",
                 "content CC BY-SA 4.0, code samples Apache-2.0 (the repo's LICENSE)",
                 "https://github.com/GoogleChrome/developer.chrome.com", 3.2e6, 5,
                 "the Native Client HTML reference pages are left out (only Markdown is read)"),
    _tool_source("tool-w3c-notes", "W3C technical reports (Notes, Statements and Registries)", "Group Notes, Draft "
                 "Notes, Statements and Draft Registries on /TR whose own copyright paragraph names the Software and "
                 "Document License, one a book", "W3C Software and Document License (each report's own copyright paragraph)",
                 "https://www.w3.org/TR/", 2.4e6, 209,
                 "303 Notes name the W3C Document License (no derivatives outside software) and 8 name no licence: "
                 "held with the standards-track ones (inventory decision 2)"),
    _tool_source("tool-github-docs", "GitHub Docs", "docs.github.com's articles, rendered as the default (Free, Pro and "
                 "Team) version shows them, by product", "content CC BY 4.0, code MIT", "https://github.com/github/docs",
                 4.4e6, 7, "the REST and GraphQL endpoint references are generated from OpenAPI data the repo's "
                 "content does not hold, so those pages keep only their introductions; landing pages that are a "
                 "title and a list of children are left out"),
    _tool_source("tool-python-docs", "The Python documentation (3.15)", "the tutorial, library and language "
                 "references, HOWTOs, C API and What's New, from Sphinx's plain-text build",
                 "PSF License Version 2 (Python's associated documentation); code also Zero-Clause BSD",
                 "https://docs.python.org/3/", 3.2e6, 5, "the changelog (issue-number lines) and the contents page "
                 "are left out"),
    _tool_source("tool-web-almanac", "The Web Almanac (HTTP Archive)", "every English chapter, 2019-2025, a volume "
                 "a year; figures kept as their captions and descriptions", "Apache-2.0",
                 "https://almanac.httparchive.org/", 1.2e6, 6),
    _tool_source("tool-deno", "Deno docs", "the runtime and Deploy docs, the tutorials and Deno by Example's scripts",
                 "MIT", "https://github.com/denoland/docs", 5.9e5, 6),
    _tool_source("tool-bun", "Bun docs", "docs/: the runtime, bundler, package manager and test runner", "MIT",
                 "https://github.com/oven-sh/bun/tree/main/docs", 1.0e6, 2),
    _tool_source("tool-vite", "Vite docs", "the guide, config and plugin API", "MIT",
                 "https://github.com/vitejs/vite/tree/main/docs", 1.2e5, 1),
    _tool_source("tool-astro", "Astro docs (en)", "the English docs: guides, reference and recipes", "MIT",
                 "https://github.com/withastro/docs", 6.1e5, 1),
]

# Target edge devices (28 November 2026): the browser (WebGPU and WebAssembly, whose specifications tool-w3c
# already reads), Android (LiteRT), Apple's devices (Swift and Apple's open Core ML Tools and MLX; Apple's developer
# documentation is all rights reserved and refused) and Linux and edge boards. Fetched by
# backend/scripts/tool_corpus_fetch.py devices, read by thorp/sources/tool_corpus.py; one list,
# lists/tool-devices-v1.csv. Tokens are the converted characters at 0.25 a character.
SOURCES += [
    _tool_source("tool-transformers-js", "Transformers.js docs", "the library's docs pages (running models in the "
                 "browser with ONNX Runtime Web, WebGPU and WASM)", "Apache-2.0",
                 "https://github.com/huggingface/transformers.js", 2.4e4, 1, rule=DEVICES_RULE),
    _tool_source("tool-litert", "LiteRT and TensorFlow Lite docs", "LiteRT's own docs and README (google-ai-edge) and "
                 "the TensorFlow Lite guide (tensorflow/lite/g3doc), API reference pages left out", "Apache-2.0",
                 "https://github.com/google-ai-edge/LiteRT", 2.3e5, 2,
                 "ai.google.dev/edge's pages (CC BY 4.0) are not crawled: the two repos hold the docs", DEVICES_RULE),
    _tool_source("tool-android", "Android developer docs (platform fundamentals)", "app fundamentals and architecture, "
                 "the NDK, on-device AI, permissions and privacy, performance and battery, background work; never the "
                 "API reference", "documentation and code Apache-2.0, other content CC BY 2.5 (developer.android.com/"
                 "license)", "https://developer.android.com/", 1.1e6, 7, "the rest of the site (the API reference, "
                 "Compose, Wear, TV, Play) is not fetched", DEVICES_RULE),
    _tool_source("tool-swift", "The Swift Programming Language and swift.org docs", "the Swift book (swift-book, "
                 "TSPL.docc) and swift.org's documentation pages", "Apache-2.0 (the book with the Runtime Library "
                 "Exception)", "https://github.com/swiftlang/swift-book", 4.3e5, 2,
                 "swift.org's blog (_posts, CC BY 4.0) is not fetched", DEVICES_RULE),
    _tool_source("tool-llama-cpp", "llama.cpp docs and the GGUF format", "llama.cpp's docs, its tools' READMEs "
                 "(server, quantize, bench ...) and ggml's docs (the GGUF specification)", "MIT",
                 "https://github.com/ggml-org/llama.cpp", 2.5e5, 2, rule=DEVICES_RULE),
    _tool_source("tool-mlx", "MLX docs", "MLX's guides, examples and C++/Metal extension pages", "MIT",
                 "https://github.com/ml-explore/mlx", 4.7e4, 1,
                 "the API reference pages are autodoc directives filled from the source: left out", DEVICES_RULE),
    _tool_source("tool-coremltools", "Core ML Tools guides", "coremltools' guides: converting PyTorch and TensorFlow "
                 "models, optimisation, quantisation and palettisation, MIL", "BSD-3-Clause",
                 "https://github.com/apple/coremltools", 1.3e5, 1,
                 "Apple's own developer documentation (Core ML, developer.apple.com) is all rights reserved: refused",
                 DEVICES_RULE),
    _tool_source("tool-raspberry-pi", "Raspberry Pi documentation", "the computers, accessories, the OS, "
                 "configuration, the camera software and the microcontrollers", "CC BY-SA 4.0",
                 "https://github.com/raspberrypi/documentation", 4.1e5, 3, rule=DEVICES_RULE),
    _tool_source("tool-ubuntu-desktop", "Ubuntu Desktop documentation", "the Ubuntu Desktop docs (tutorials, how-to, "
                 "reference, explanation)", "CC BY-SA 4.0", "https://github.com/canonical/ubuntu-desktop-documentation",
                 1.0e5, 1, "Ubuntu Server's docs name no licence (their conf.py's licence is an empty TODO): not "
                 "fetched", DEVICES_RULE),
    _tool_source("tool-linux-docs", "The Linux kernel's Documentation/", "the kernel's own docs in English: admin "
                 "guide, process, core API, drivers, filesystems, architectures", "GPL-2.0 (copyleft, allowed for the "
                 "lab; a file's own SPDX line names any other)", "https://www.kernel.org/doc/html/latest/", 6.7e6, 10,
                 "translations, the ABI files, devicetree bindings and Sphinx's own files are left out", DEVICES_RULE),
    _tool_source("tool-man-pages", "The Linux man-pages project (permissive pages)", "sections 1-8 of man-pages, "
                 "rendered by mandoc, only the pages whose own SPDX line is permissive", "per page: MIT, BSD, "
                 "Linux-man-pages-1-para and kin (78 of the 1,558 pages)", "https://www.kernel.org/doc/man-pages/", 1.3e5, 2,
                 "the pages under GPL or Linux-man-pages-copyleft (share-alike) are left out", DEVICES_RULE),
    _tool_source("tool-arch-wiki", "The Arch Wiki (English)", "every English article as the arch-wiki-docs package "
                 "holds it", "GNU FDL 1.3 or later", "https://wiki.archlinux.org/", 5.0e6, 6,
                 "read from Arch's own offline package, not crawled", DEVICES_RULE),
    _tool_source("tool-debian-handbook", "The Debian Administrator's Handbook", "the Debian 11 edition (en-US) from "
                 "the debian-handbook package", "CC BY-SA 3.0 or GPL-2.0+", "https://debian-handbook.info/", 2.9e5, 1,
                 "the salsa repo is behind robots.txt for git; Debian Reference is GPL-2+ only (not CC BY-SA): "
                 "not fetched", DEVICES_RULE),
]

# Set aside (28 November 2026): the fast-moving frameworks, runtimes and build tools, whose docs are out of date
# within a year of a model's training. Their raw downloads stay on the drive (data/sources/tool-corpus); a register
# row already gathered (tool-svelte) stays, harmless while no list names it. The model looks them up live instead,
# with an Exa search among her tools (not built). The standards and evergreen references stay admitted.
FAST_MOVING = ("tool-nodejs", "tool-react", "tool-typescript", "tool-vue", "tool-svelte", "tool-shadcn", "tool-deno",
               "tool-bun", "tool-vite", "tool-astro")  # fmt: skip
FAST_MOVING_RULE = (
    "set aside, not read for training (Justin, 28 November 2026: \"Bun, Astro, Deno and Vite and all associated "
    "technology like that whereby new major versions are released almost yearly shouldn't have their docus included "
    "but rather they should be fetched via the exa tool call\")"
)
for _s in SOURCES:
    if _s["key"] in FAST_MOVING:
        _s.update(status="set aside", after_rule=FAST_MOVING_RULE,
                  wall="a framework, runtime or build tool with a new major version almost every year: looked up live "
                       "with an Exa search tool call, not trained in; the raw download is kept on the drive")  # fmt: skip
del _s


def _maths_source(key: str, name: str, holds: str, licence: str, url: str, tokens: float, books: int,
                  wall: str = "") -> dict:  # fmt: skip
    return {
        "key": key,
        "name": name,
        "holds": holds,
        "after_rule": "the modern shelf: a licence, not a death year, admits it; read for the Reasoning wing's maths "
                      "(Justin, 28 November 2026: \"bring the maths up to a world class level, so whatever gets it to "
                      "have the corpus of the top mathematicians of the day\")",
        "licence": licence,
        "access": "on the drive: data/sources/open-maths (git clones at depth 1 and the Zenodo file; "
                  "thorp/sources/open_maths.py SNAPSHOTS pins each)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": False,
        "tokens": [tokens, tokens],
        "books": books,
        "url": url,
        "wall": wall,
        "how": f"uv run thorp gather {key} --set modern",
    }


# Open mathematics (28 November 2026): formal proofs, ProofWiki and five open textbooks, one key a licence, as plain
# text by thorp/sources/open_maths.py. Tokens are the converted characters at 0.25 a character.
SOURCES += [
    _maths_source("maths-mathlib4", "Lean 4 mathlib", "the Mathlib/ tree, 8,741 Lean files, in volumes of ~4M "
                  "characters", "Apache-2.0", "https://github.com/leanprover-community/mathlib4", 2.4e7, 25),
    _maths_source("maths-proofwiki", "ProofWiki", "19,734 theorems with their proofs, 12,420 definitions and the "
                  "axioms, as NaturalProofs extracted them (2021)", "CC BY-SA 4.0 (NaturalProofs' ProofWiki file; "
                  "ProofWiki's own text CC BY-SA)", "https://zenodo.org/records/4902289", 6.6e6, 7,
                  "NaturalProofs' Trench real-analysis file is CC BY-NC-SA 4.0: held for Justin"),
    _maths_source("maths-stacks", "The Stacks project", "the whole project's LaTeX, chapter by chapter",
                  "GFDL 1.2", "https://github.com/stacks/stacks-project", 6.9e6, 8),
    _maths_source("maths-hott", "Homotopy Type Theory: Univalent Foundations of Mathematics", "the book's LaTeX",
                  "CC BY-SA 3.0", "https://github.com/HoTT/book", 3.7e5, 1),
    _maths_source("maths-judson", "Judson, Abstract Algebra: Theory and Applications", "the book's PreTeXt as text",
                  "GFDL 1.3, no invariant sections", "https://github.com/twjudson/aata", 2.5e5, 1),
    _maths_source("maths-beezer", "Beezer, A First Course in Linear Algebra", "the book's XML as text",
                  "GFDL 1.2, no invariant sections", "https://github.com/rbeezer/fcla", 4.6e5, 1),
    _maths_source("maths-hefferon", "Hefferon, Linear Algebra", "the book's LaTeX with its answers",
                  "CC BY-SA 2.5 or GFDL, at the reader's choice", "https://gitlab.com/jim.hefferon/linear-algebra",
                  7.5e5, 1),
    {**_maths_source("maths-openstax", "OpenStax mathematics", "13 books, one a volume: Prealgebra, Elementary and "
                     "Intermediate Algebra, College Algebra (and its corequisite edition), Algebra and Trigonometry, "
                     "Precalculus, Calculus 1-3, Introductory and Business Statistics, Healthcare Foundations; a "
                     "module shared by two books read once", "CC BY-NC-SA 4.0: non-commercial, share-alike",
                     "https://openstax.org/subjects/math", 3.8e6, 13,
                     "non-commercial: lab use only, never the commercial arm's models"),
     "after_rule": "the modern shelf, on a non-commercial licence: read for the Reasoning wing's maths by the lab only, "
                   "not for the commercial arm (Justin, 28 November 2026, decision 578: \"openstax matchs and arxivs "
                   "are fine\")"},
]

# arXiv's openly licensed mathematics (28 November 2026, decision 578), one key a licence family, by
# thorp/sources/arxiv_maths.py from the e-prints on the drive; ND and arXiv-only papers are never read.
_ARXIV_RULE = ("the modern shelf: each paper's own licence admits it (Justin, 28 November 2026, decision 578: "
               "\"openstax matchs and arxivs are fine\"); primary-maths papers only, never arXiv-only or no-derivatives")
SOURCES += [
    {**_maths_source(k, n, "arXiv papers whose primary category is mathematics and whose own licence is " + lic,
                     lic, "https://arxiv.org/", 0, 0, wall), "after_rule": _ARXIV_RULE,
     "access": "on the drive: data/sources/arxiv-math-meta (OAI-PMH metadata, CC0) and "
               "data/sources/arxiv-math-open/eprints (the e-prints, `python -m thorp.sources.arxiv_maths fetch`)"}
    for k, n, lic, wall in (
        ("maths-arxiv-cc-by", "arXiv mathematics (CC BY)", "CC BY", ""),
        ("maths-arxiv-cc-by-sa", "arXiv mathematics (CC BY-SA)", "CC BY-SA", ""),
        ("maths-arxiv-cc0", "arXiv mathematics (CC0 and public domain)", "CC0 or a public-domain dedication", ""),
        ("maths-arxiv-cc-by-nc-sa", "arXiv mathematics (CC BY-NC-SA)", "CC BY-NC-SA: non-commercial, share-alike",
         "non-commercial: lab use only, never the commercial arm's models"),
    )
]

# arXiv's openly licensed physics and astronomy (12 December 2026; Justin, on the measured sample: "All physics"), one
# key a licence family, by thorp/corpus/sources/arxiv_physics.py; an archive is offered once all its papers are held.
_ARXIV_PHYSICS_RULE = ("the modern shelf: each paper's own licence admits it (the physics and astronomy audit of 11 "
                       "December 2026; Justin, 12 December: \"All physics\"); primary-physics papers only, never "
                       "arXiv-only, no-derivatives or non-commercial")
SOURCES += [
    {**_maths_source(k, n, "arXiv papers whose primary archive is physics or astronomy (astro-ph, cond-mat, gr-qc, "
                     "hep, nucl, nlin, physics, quant-ph) and whose own licence is " + lic, lic, "https://arxiv.org/",
                     0, 0), "after_rule": _ARXIV_PHYSICS_RULE,
     "access": "on the drive: data/sources/arxiv-physics-meta (OAI-PMH metadata, CC0) and "
               "data/sources/arxiv-physics-open/eprints (each paper's TeX alone, "
               "`python -m nothingup.corpus.sources.arxiv_physics fetch`)"}
    for k, n, lic in (
        ("physics-arxiv-cc-by", "arXiv physics (CC BY)", "CC BY"),
        ("physics-arxiv-cc-by-sa", "arXiv physics (CC BY-SA)", "CC BY-SA"),
        ("physics-arxiv-cc0", "arXiv physics (CC0 and public domain)", "CC0 or a public-domain dedication"),
    )
]

# Plain-level knowledge (3 December 2026): school and first-year text for the 70m's Knowledge wing, one key a source
# and licence, as plain text by thorp/sources/plain_knowledge.py from the raw copies in data/sources/knowledge. A
# key whose raw-manifest row is "held" yields no books. Tokens are unknown until counted
# (`python -m nothingup.corpus.sources.plain_knowledge count`).
_KNOWLEDGE_RULE = ("the modern shelf: a licence, not a death year, admits it; read for the Knowledge wing at the "
                   "level the industry knowledge tests ask (workstream A, 3 December 2026), "
                   "every unit checked against those tests' questions before it is packed")


def _knowledge_source(key: str) -> dict:
    from nothingup.corpus.sources import plain_knowledge as pk

    s = pk.SOURCES[key]
    rule = _KNOWLEDGE_RULE
    if s.get("wall"):
        rule += ("; on non-commercial terms, so by the lab only and never for the commercial arm (that plan's "
                 "decision 2, as decision 578 read OpenStax's maths)")
    return {
        "key": key,
        "name": s["name"],
        "holds": s["holds"],
        "after_rule": rule,
        "licence": s["licence"],
        "access": "on the drive: data/sources/knowledge (backend/scripts/knowledge_sources_fetch.py; its "
                  "manifest.json pins each source and says whether it is in or held)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": False,
        "tokens": [0, 0],
        "books": 0,
        "url": s["url"],
        "wall": s.get("wall", ""),
        "how": f"uv run thorp gather {key} --set modern",
    }


SOURCES += [_knowledge_source(k) for k in ("kno-wikibooks", "kno-wikiversity", "kno-openstax", "kno-openstax-nc",
                                           "kno-stackexchange", "kno-generics", "kno-acara", "kno-arc-corpus")]

# The restraint lessons (3 December 2026): model-written, from sources the house reads, kept by verifier and grader
# (backend/scripts/make/make_70m_restraint_pack.py; thorp/app/restraint_box.py on a hired H100).
SOURCES += [{
    "key": "restraint-taught",
    "name": "Restraint lessons, model-written",
    "holds": "short marked turns: a question an article answers with its answer, a question it does not with a plain "
             "\"I don't know\", and ordinary questions that use an alarming word answered directly; written by Inkling 2 "
             "Mini (Thinking Machines, Apache 2.0) from Simple English Wikipedia and Stack Exchange (CC BY-SA), checked "
             "by the RLVR verifier and graded by Olmo 3.1 32B Instruct (Ai2, Apache 2.0)",
    "after_rule": "the modern shelf: model-written text from licensed sources, by teachers whose licences put no name "
                  "on the ship (Justin, 3 December 2026: \"I dont' want to have to call my models qwen or llama\", then "
                  "\"let's just do it on vast\"); the passport says the text is model-written",
    "licence": "CC BY-SA 4.0 (the sources' licence carries to text drawn from them)",
    "access": "local: the restraint-teacher errand, then backend/scripts/make/make_70m_restraint_pack.py",
    "status": "admitted",
    "kind": "bulk",
    "adapter": "restraint-taught",
    "unsigned": False,
    "tokens": [0, 0],
    "books": 0,
    "url": "",
    "wall": "",
    "how": "PYTHONPATH=backend backend/.venv/bin/python backend/scripts/make/make_70m_restraint_pack.py",
}]

# Land, food, water and energy (28 November 2026): the Knowledge wing's self-sufficiency room for the 300M, open
# public works fetched politely by thorp/sources/land_open.py into data/sources/land/<family>, one key a publisher
# and licence. Tokens are unknown until the fetches finish (`python -m thorp.sources.land_open count`).
_LAND_RULE = ("the modern shelf: a licence, not a death year, admits it; read for the Knowledge wing's room \"Land, "
              "food, water and energy\" (Justin, 28 November 2026: \"start a Land, food, water and energy gather from "
              "those sources\")")


def _land_source(key: str, family: str, name: str, holds: str, licence: str, access: str, url: str,
                 wall: str = "", rule: str = _LAND_RULE) -> dict:  # fmt: skip
    return {
        "key": key,
        "name": name,
        "holds": holds,
        "after_rule": rule,
        "licence": licence,
        "access": access,
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": url,
        "wall": wall,
        "how": f"cd backend && uv run --no-sync --with pypdf python -m nothingup.corpus.sources.land_open fetch {family}; "
               f"uv run thorp gather {key} --set modern --allow-unsigned",
    }


SOURCES += [
    _land_source("land-daff", "daff", "Department of Agriculture, Fisheries and Forestry (ABARES)",
                 "agriculture.gov.au's ABARES reports, insights and research topics and its agriculture and land "
                 "pages, a page a book; PDFs on agriculture.gov.au itself when their own text names CC BY",
                 "CC BY 4.0 (agriculture.gov.au/about/copyright, read 28/11/2026), except the Coat of Arms, logos and "
                 "third-party content",
                 "the site's pages from /abares and /agriculture-land, one request every three seconds; the ABARES "
                 "library's PDFs (daff.ent.sirsidynix.net.au) are disallowed by its robots.txt and not fetched",
                 "https://www.agriculture.gov.au/abares"),
    _land_source("land-ga", "ga", "Geoscience Australia", "ga.gov.au's water (groundwater, surface water), energy "
                 "resources, earth-science disciplines and education pages, a page a book",
                 "CC BY 4.0 (ga.gov.au/copyright, read 28/11/2026), except products with their own statements and "
                 "third-party content", "the site's pages under /scientific-topics/water, /energy, /disciplines and "
                 "/education, one request every three seconds", "https://www.ga.gov.au/scientific-topics"),
    _land_source("land-qld", "qld", "Business Queensland (farms, fishing, forestry, water, energy)",
                 "business.qld.gov.au's farms, fishing and forestry guides and its water and energy pages, a page a "
                 "book", "CC BY 4.0 (the Queensland Government's terms, qld.gov.au/legal/copyright, read 28/11/2026), "
                 "except coats of arms, logos and third-party content", "the site's sitemap, one request every three "
                 "seconds", "https://www.business.qld.gov.au/industries/farms-fishing-forestry"),
    _land_source("land-usda", "usda", "USDA Farmers' Bulletins and Yearbooks of Agriculture",
                 "the National Agricultural Library's scans on the Internet Archive: the Farmers' Bulletins and the "
                 "Yearbooks of Agriculture (1895-1992), an item a book, from its OCR text",
                 "public domain: works of the United States Government (17 U.S.C. 105), before 1930 and after",
                 "archive.org's advanced search of the collections usda-farmersbulletin and "
                 "usda-yearbookofagriculture, then each item's _djvu.txt; one request every three seconds",
                 "https://archive.org/details/usdanationalagriculturallibrary"),
    _land_source("land-fao-by", "fao", "FAO publications (CC BY)", "FAO's English publications whose own licence "
                 "is CC BY (or CC0), from the repository's text layer of each PDF, a publication a book",
                 "each item's own dc.rights.license: CC BY 4.0, CC BY 3.0 IGO",
                 "openknowledge.fao.org's sitemaps, each item's page and its TEXT bitstream; robots.txt's crawl-delay "
                 "of 10 seconds; the search and REST API it disallows are not used", "https://openknowledge.fao.org/"),
    _land_source("land-fao-nc", "fao", "FAO publications (CC BY-NC-SA 3.0 IGO)", "FAO's English publications "
                 "licensed CC BY-NC-SA 3.0 IGO, from the repository's text layer of each PDF, a publication a book",
                 "CC BY-NC-SA 3.0 IGO: non-commercial, share-alike",
                 "openknowledge.fao.org's sitemaps, each item's page and its TEXT bitstream; robots.txt's crawl-delay "
                 "of 10 seconds", "https://openknowledge.fao.org/",
                 "non-commercial: lab use only, never the commercial arm's models",
                 _LAND_RULE + "; non-commercial text is for the lab's models only, never the commercial arm "
                 "(decision 578)"),
]

# Stafford Beer, the VSM and the cybernetists (28 November 2026), read for the Skills wing's Tool calling room, one key
# a licence family, by thorp/sources/cybernetics.py; no-derivatives, arXiv-only and read-only texts are never read.
_CYBER_RULE = ("the modern shelf: each text's own licence admits it, read for Tool calling (Justin, 28 November 2026: "
               "\"tool calling will be heavily influenced by stafford beer's VSM and the cybernetists, so can you give "
               "me a proposal to gather as much content as we can\", then \"gather as much beer and cybernetistics as "
               "possible i'll reach out to the beer estate in a few weeks\")")
_CYBER_NC = "non-commercial: lab use only, never the commercial arm's models"


def _cyber_source(key: str, name: str, holds: str, licence: str, access: str, url: str, wall: str = "") -> dict:
    return {"key": key, "name": name, "holds": holds,
            "after_rule": _CYBER_RULE + ("; non-commercial text is for the lab's models only, never the commercial "
                                         "arm (decision 578)" if wall else ""),
            "licence": licence, "access": access, "status": "admitted", "kind": "bulk", "adapter": key,
            "unsigned": False, "tokens": None, "books": None, "url": url, "wall": wall,
            "how": f"uv run thorp gather {key} --set modern"}  # fmt: skip


_CYBER_ARXIV = ("on the drive: data/sources/arxiv-cs-meta (OAI-PMH metadata, CC0) and data/sources/cybernetics/"
                "arxiv-eprints (`python -m thorp.sources.cybernetics arxiv`, one request every three seconds, 5 GB cap)")
_CYBER_PAPERS = ("OpenAlex's API (CC0 metadata) finds the papers; each one's text from Europe PMC's XML or its own "
                 "open PDF (`uv run --with pypdf python -m thorp.sources.cybernetics papers`), two seconds a host, "
                 "robots.txt obeyed, 5 GB cap; the licence checked against the paper's own words")
SOURCES += [
    *(_cyber_source(k, n, "arXiv papers (2018 on) that name cybernetics, the VSM or requisite variety, then primary "
                    "cs.MA (multi-agent systems), then primary eess.SY/cs.SY (systems and control), whose own licence "
                    "is " + lic, lic, _CYBER_ARXIV, "https://arxiv.org/", wall)
      for k, n, lic, wall in (
          ("cyber-arxiv-cc-by", "arXiv cybernetics, multi-agent and control papers (CC BY)", "CC BY", ""),
          ("cyber-arxiv-cc-by-sa", "arXiv cybernetics, multi-agent and control papers (CC BY-SA)", "CC BY-SA", ""),
          ("cyber-arxiv-cc0", "arXiv cybernetics, multi-agent and control papers (CC0 and public domain)",
           "CC0 or a public-domain dedication", ""),
          ("cyber-arxiv-cc-by-nc-sa", "arXiv cybernetics, multi-agent and control papers (CC BY-NC-SA)",
           "CC BY-NC-SA: non-commercial, share-alike", _CYBER_NC))),
    *(_cyber_source(k, n, "open-access papers on the viable system model, Stafford Beer, Cybersyn, organisational, "
                    "management and second-order cybernetics, requisite variety, Ashby, Pask, von Foerster, "
                    "autopoiesis, soft systems and systems thinking, whose own licence is " + lic, lic, _CYBER_PAPERS,
                    "https://openalex.org/", wall)
      for k, n, lic, wall in (
          ("cyber-papers-cc-by", "Open papers on the VSM and cybernetics (CC BY)", "CC BY", ""),
          ("cyber-papers-cc-by-sa", "Open papers on the VSM and cybernetics (CC BY-SA)", "CC BY-SA", ""),
          ("cyber-papers-cc0", "Open papers on the VSM and cybernetics (CC0 and public domain)",
           "CC0 or public domain", ""),
          ("cyber-papers-cc-by-nc", "Open papers on the VSM and cybernetics (CC BY-NC)", "CC BY-NC: non-commercial",
           _CYBER_NC),
          ("cyber-papers-cc-by-nc-sa", "Open papers on the VSM and cybernetics (CC BY-NC-SA)",
           "CC BY-NC-SA: non-commercial, share-alike", _CYBER_NC))),
    _cyber_source("cyber-ashby-intro", "W. Ross Ashby, An Introduction to Cybernetics (Principia Cybernetica "
                  "electronic edition, 1999)", "the whole book (Chapman & Hall, 1956) as the 1999 electronic edition",
                  "the edition's own title page: \"Copyright (c) 1956, 1999 by The Estate of W. Ross Ashby. Non-profit "
                  "reproduction and distribution of this text for educational and research reasons is permitted "
                  "providing this copyright statement is included\"", "http://pespmc1.vub.ac.be/books/IntroCyb.pdf "
                  "(`uv run --with pypdf python -m thorp.sources.cybernetics editions`)",
                  "http://pespmc1.vub.ac.be/ASHBBOOK.html", _CYBER_NC + "; the notice permits non-profit "
                  "reproduction and distribution and says nothing of derivatives: ask the estate when writing"),
]

# Systems & data languages from Stack-Edu (permissive files only, 6 December 2026)
SOURCES += [
    {
        "key": k,
        "name": f"Stack-Edu · {label}",
        "holds": f"educational {label} from GitHub, scored as teaching code; permissive files only (MIT, Apache, BSD)",
        "after_rule": "permissive files only (Justin, 20 November & 6 December 2026): no-licence files are never fetched",
        "licence": "per file: each file's detected permissive licence, named in its header",
        "access": "file IDs on Hugging Face Hub (HuggingFaceTB/stack-edu); blobs from Software Heritage",
        "status": "admitted",
        "kind": "bulk",
        "adapter": k,
        "unsigned": False,
        "tokens": None,
        "url": "https://huggingface.co/datasets/HuggingFaceTB/stack-edu",
        "how": f"uv run thorp gather {k} --set modern --limit 15",
    }
    for k, label in (
        ("stack-edu-c", "C"),
        ("stack-edu-cpp", "C++"),
        ("stack-edu-rust", "Rust"),
        ("stack-edu-shell", "Shell"),
        ("stack-edu-sql", "SQL"),
    )
]

# Four industry vertical packs (Robotics, Agriculture, Mining, Health) + Core STEM Stack Exchange (6 December 2026)
_VERTICAL_RULE = (
    "the modern shelf: each source's own open licence admits it for the Factory's vertical packs "
    "(Justin, 6 December 2026: Robotics, Agriculture, Mining, Health in parallel); No-Derivatives (ND) and "
    "GPLv3 firmware excluded"
)


def _vertical_catalog_entry(key: str) -> dict:
    from nothingup.corpus.sources import verticals as vert_mod

    s = vert_mod.SOURCES[key]
    wall = s.get("wall", "")
    rule = _VERTICAL_RULE + ("; non-commercial text is for Research builds only, never Commercial" if wall else "")
    return {
        "key": key,
        "name": s["name"],
        "holds": s["holds"],
        "after_rule": rule,
        "licence": s["licence"],
        "access": f"on the drive: data/sources/verticals/{s['vertical']} (backend/scripts/verticals_fetch.py {s['vertical']})",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": s["url"],
        "wall": wall,
        "how": f"uv run thorp gather {key} --set modern --allow-unsigned",
    }


SOURCES += [
    _vertical_catalog_entry(k)
    for k in (
        "kno-stackexchange-tech",
        "vert-robotics-ros2-docs",
        "vert-robotics-ros2-interfaces",
        "vert-robotics-px4-docs",
        "vert-robotics-mavlink",
        "vert-robotics-ardupilot-wiki",
        "vert-robotics-sim-rtos",
        "vert-robotics-stackexchange",
        "vert-robotics-arxiv-cc-by",
        "vert-robotics-arxiv-nc",
        "vert-ag-usda-handbooks",
        "vert-ag-apvma",
        "vert-ag-stackexchange",
        "vert-ag-epmc-cc-by",
        "vert-ag-epmc-nc",
        "vert-mining-usgs",
        "vert-mining-usbm-niosh",
        "vert-mining-ga-au",
        "vert-mining-omf",
        "vert-mining-stackexchange",
        "vert-mining-epmc-oa",
        "vert-mining-epmc-nc",
        "vert-health-openfda",
        "vert-health-medlineplus",
        "vert-health-fhir",
        "vert-health-stackexchange",
        "vert-health-epmc-cc-by",
        "vert-health-epmc-nc",
    )
]


# Intellectual forums, open peer review & technical mailing lists (15 December 2026)
_FORUMS_RULE = (
    "the modern shelf: high-rigour human discussion corpora (Stack Exchange intellectual expansion, "
    "CC BY open peer review, Biostars, plus lab-only Discourse and standards/OSS mailing lists); "
    "No-Derivatives (ND) excluded and NC/archive sources strictly walled to Research builds"
)


def _forums_catalog_entry(key: str) -> dict:
    from nothingup.corpus.sources import forums as forums_mod

    s = forums_mod.SOURCES[key]
    wall = s.get("wall", "")
    rule = _FORUMS_RULE + ("; non-commercial text is for Research builds only, never Commercial" if wall else "")
    return {
        "key": key,
        "name": s["name"],
        "holds": s["holds"],
        "after_rule": rule,
        "licence": s["licence"],
        "access": f"on the drive: data/sources/forums/{s['group']} (scripts/forums_fetch.py --source {key})",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": s["url"],
        "wall": wall,
        "how": f"uv run thorp gather {key} --set modern --allow-unsigned",
    }


SOURCES += [
    _forums_catalog_entry(k)
    for k in (
        "for-se-maths-logic",
        "for-se-sciences",
        "for-se-humanities-gov",
        "for-open-peer-review",
        "for-biostars",
        "for-discourse-rust",
        "for-discourse-python",
        "for-discourse-ethresearch",
        "for-ml-ietf",
        "for-ml-w3c",
        "for-ml-python",
        "for-ml-lkml",
    )
]


# Commercial Model Context Protocol (MCP) specifications, docs, extensions, SDKs & discussions (15 December 2026)
_MCP_RULE = (
    "the modern shelf: commercial-permissive Model Context Protocol specifications, SEPs, documentation, "
    "official extensions, SDKs and GitHub standard discussions (Justin, 15 December 2026: "
    "\"yup get as much as you can for commercial\"); every repo's LICENSE is verified Apache-2.0 / MIT / CC BY 4.0 "
    "and jsonrpc.org (No-Derivatives) and unlicensed repos are excluded"
)


def _mcp_catalog_entry(key: str) -> dict:
    from nothingup.corpus.sources import mcp_corpus as mcp_mod

    s = mcp_mod.SOURCES[key]
    return {
        "key": key,
        "name": s["name"],
        "holds": s["holds"],
        "after_rule": _MCP_RULE,
        "licence": s["licence"],
        "access": f"on the drive: data/sources/mcp/{s['group']} (scripts/mcp_fetch.py --source {key})",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": s["url"],
        "wall": s.get("wall", ""),
        "how": f"uv run thorp gather {key} --set modern --allow-unsigned",
    }


SOURCES += [
    _mcp_catalog_entry(k)
    for k in (
        "tool-mcp-spec",
        "tool-mcp-docs",
        "tool-mcp-extensions",
        "tool-mcp-sdks",
        "for-mcp-discussions",
    )
]


# Character wing expansion — Levers 2-5 + South African TRC (15 December 2026)
_CHAR_RULE = (
    "the modern shelf: Character wing expansion across public inquiries & tribunals, South African TRC "
    "(held pending legal read), open-access ethics/philosophy/Wikisource, commercial safety & trait "
    "calibration, and Apache-2.0 grounded author commentaries; non-commercial and pending-legal-read "
    "sources are strictly walled out of Commercial builds"
)


def _character_catalog_entries() -> list[dict]:
    from nothingup.corpus.sources import (
        character_distill,
        character_humanities,
        character_inquiries,
        character_safety,
    )

    out: list[dict] = []
    families = (
        ("inquiries", character_inquiries.SOURCES, "scripts/character_fetch.py --source {k}"),
        ("humanities", character_humanities.SOURCES, "scripts/character_fetch.py --source {k}"),
        ("safety", character_safety.SOURCES, "scripts/character_fetch.py --source {k}"),
        ("distill", character_distill.SOURCES, "scripts/character_distill.py --target {k}"),
    )
    for fam, tbl, cmd_tpl in families:
        for k, s in tbl.items():
            wall = s.get("wall", "")
            rule = _CHAR_RULE + (f"; {wall}" if wall else "")
            if k in ("char-who-she-is-synth", "char-traits-dialogues", "char-ratings-synth"):
                access = f"deterministic first-party synthesizer ({k})"
            else:
                access = f"on the drive: data/sources/character/{fam}/{s['group']} ({cmd_tpl.format(k=k)})"
            out.append(
                {
                    "key": k,
                    "name": s["name"],
                    "holds": s["holds"],
                    "after_rule": rule,
                    "licence": s["licence"],
                    "access": access,
                    "status": "admitted",
                    "kind": "bulk",
                    "adapter": k,
                    "unsigned": True,
                    "tokens": None,
                    "books": None,
                    "url": s["url"],
                    "wall": wall,
                    "how": f"uv run thorp gather {k} --set modern --allow-unsigned",
                }
            )
    return out


SOURCES += _character_catalog_entries()


def _bertrand_russell_catalog_entries() -> list[dict]:
    from nothingup.corpus.sources import bertrand_russell

    rule = (
        "the modern shelf: Australian-copyright-compliant Bertrand Russell material — his six UK House of Lords "
        "speeches under the Open Parliament Licence v3.0 and verified English CC BY / CC BY-SA / CC0 open-access "
        "scholarship on his philosophy and logic (primary books remain in AU copyright until 1 January 2041)"
    )
    return [
        {
            "key": k,
            "name": s["name"],
            "holds": s["holds"],
            "after_rule": rule,
            "licence": s["licence"],
            "access": f"on the drive: data/sources/bertrand-russell/{s['file']} (scripts/bertrand_russell_fetch.py)",
            "status": "admitted",
            "kind": "bulk",
            "adapter": k,
            "unsigned": False,
            "tokens": None,
            "books": None,
            "url": s["url"],
            "wall": s["wall"],
            "how": f"uv run thorp gather {k} --set modern",
        }
        for k, s in bertrand_russell.SOURCES.items()
    ]


SOURCES += _bertrand_russell_catalog_entries()


# Common Pile v0.1 high-value expansion (15 December 2026): strictly commercial-eligible `_filtered` subsets
_CP_EXPANSION_RULE = (
    "the modern shelf: commercial-permissive Common Pile v0.1 `_filtered` subsets (arXiv all categories, "
    "PubMed Central OA, peS2o, USPTO patents, Caselaw Access Project, USGPO, Regulations.gov, BHL, Python PEPs, "
    "Public Domain Review, open-licence news and Wiktionary/Wikivoyage); every record is licence-checked and "
    "benchmark-decontaminated"
)


def _cp_expansion_catalog_entry(src) -> dict:
    return {
        "key": src.key,
        "name": src.name,
        "holds": src.holds,
        "after_rule": _CP_EXPANSION_RULE,
        "licence": src.licence_note or src.licence,
        "access": f"open Hugging Face dataset ({src.repo}), streamed and decontaminated",
        "status": "admitted",
        "kind": "bulk",
        "adapter": src.key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": f"https://huggingface.co/datasets/{src.repo}",
        "wall": "",
        "how": f"uv run thorp gather {src.key} --set modern --allow-unsigned --limit 50",
    }


def _cp_expansion_entries() -> list[dict]:
    from nothingup.corpus.sources import common_pile_open as cpo

    return [_cp_expansion_catalog_entry(s) for s in cpo.EXPANSION_SOURCES]


SOURCES += _cp_expansion_entries()


# Open knowledge, formal proof, technical standards & ANZ sovereign expansion (15 December 2026)
_EXPANSION_RULE = (
    "the modern shelf: high-signal open technical, formal proof, US Gov public-domain and ANZ sovereign corpora "
    "(Rust RFCs, Isabelle AFP BSD subset, OEIS, NASA NTRS, NIST publications, NZ Legislation XML, Australian "
    "Productivity Commission reports, English Wiktionary, plus lab-only MIT OCW); NC/LGPL/ND strictly walled or excluded"
)


def _expansion_catalog_entry(key: str) -> dict:
    from nothingup.corpus.sources import open_knowledge_expansion as exp_mod

    s = exp_mod.SOURCES[key]
    wall = s.get("wall", "")
    rule = _EXPANSION_RULE + ("; non-commercial text is for Research builds only, never Commercial" if wall else "")
    return {
        "key": key,
        "name": s["name"],
        "holds": s["holds"],
        "after_rule": rule,
        "licence": s["licence"],
        "access": f"on the drive: data/sources/expansion/{s['group']} (scripts/expansion_fetch.py --source {key})",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": s["url"],
        "wall": wall,
        "how": f"uv run thorp gather {key} --set modern --allow-unsigned",
    }


SOURCES += [
    _expansion_catalog_entry(k)
    for k in (
        "tool-rust-rfcs",
        "maths-isabelle-afp",
        "maths-oeis",
        "sci-nasa-ntrs",
        "sci-nist-pubs",
        "gov-nz-legislation",
        "gov-au-pc-reports",
        "kno-wiktionary",
        "kno-mit-ocw",
    )
]


# Ai2's Dolma 3 (9 December 2026). Justin: "I don't mind if we use training on model outputs as long as we can
# use it for a commercial base", then "Yes, add them" for the parts that pass that test. The test is the writer's
# licence, source by source: a model-written source passes only when the model that wrote it puts no limit and no
# naming duty on models trained from its outputs (Apache 2.0 here). Dolmino's GPT-4o-mini, GPT-4.1/o4-mini, Gemini,
# GeneralThought (Claude, o3-mini, Gemini answers), Llama Nemotron and WildChat parts fail it and are not catalogued.
# Writers are from the Olmo 3 paper (arXiv 2512.13961, s3.5.2 and s3.6.2) and the rows' own source fields.
_DOLMA3_RULE = (
    "the modern shelf: a licence admits it; Justin, 9 December 2026, on the Dolma 3 sources that pass the "
    "commercial-base test: \"Yes, add them\""
)
SOURCES += [
    {
        "key": "dolma3-mix-150b",
        "name": "Dolma 3 Mix (150B sample)",
        "holds": "Ai2's pre-training mix for Olmo 3, sampled to 150B tokens with the full mix's upsampling. The 5.9T "
        "mix is Common Crawl web pages 76%, olmOCR science PDFs 14%, Stack-Edu code 7%, FineMath 2.6%, arXiv and "
        "Wikipedia about 1% (Olmo 3 paper, Table 4); none of it is model-written",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 on the dataset, which Ai2 says is 'intended for research and educational use' (its "
        "guidelines, not licence terms); each page and PDF keeps its own copyright, and Ai2 has withdrawn some "
        "PDFs (text '[REMOVED]': 10 of 37 rows in one Dolmino PDF shard read on 9 December)",
        "access": "open Hugging Face jsonl.zst, one folder per Common Crawl topic",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-mix-150b",
        "unsigned": True,
        "tokens": [1.5e11, 1.5e11],
        "url": "https://huggingface.co/datasets/allenai/dolma3_mix-150B-1025",
        "how": "uv run thorp gather dolma3-mix-150b --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-cranemath",
        "name": "CraneMath (Dolma 3 Dolmino)",
        "holds": "FineMath 4+ maths pages rewritten by Qwen3 into clean worked explanations: 5.62B tokens, 7.24M "
        "documents",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 (the dataset); written by Qwen3, Apache 2.0, which puts no limit or naming duty on "
        "models trained from its outputs",
        "access": "open Hugging Face jsonl.zst (data/cranemath, 192 shards)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-cranemath",
        "unsigned": True,
        "tokens": [5.6e9, 5.6e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-cranemath --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-megamatt",
        "name": "MegaMatt (Dolma 3 Dolmino)",
        "holds": "maths-bearing Common Crawl pages regenerated by Qwen3, each row keeping the original page and its "
        "crawl path: 1.73B tokens, 3.23M documents. A rewrite keeps the page's claims (the row read on 9 December "
        "was a tidy restatement of a fringe page against relativity)",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 (the dataset); written by Qwen3, Apache 2.0",
        "access": "open Hugging Face jsonl.zst (data/megamatt)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-megamatt",
        "unsigned": True,
        "tokens": [1.7e9, 1.7e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-megamatt --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-wiki-rcqa",
        "name": "Wiki to RCQA (Dolma 3 Dolmino)",
        "holds": "reading-comprehension questions and answers written by Qwen2.5 32B Instruct over Wikipedia "
        "passages: 3.0B tokens, 16.3M documents in three parts",
        "after_rule": _DOLMA3_RULE,
        "licence": "the passages are Wikipedia's (CC BY-SA 4.0); the questions are Qwen2.5 32B Instruct's, Apache "
        "2.0 (not the 72B, whose licence asks for 'Built with Qwen'); ODC-By 1.0 on the dataset",
        "access": "open Hugging Face jsonl.zst (data/wiki_to_rcqa-part1 to part3)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-wiki-rcqa",
        "unsigned": True,
        "tokens": [3e9, 3e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-wiki-rcqa --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-qwq-traces",
        "name": "QwQ reasoning traces (Dolma 3 Dolmino)",
        "holds": "maths reasoning traces by QwQ-32B on OpenMathReasoning's problems (allenai/OpenMathReasoning-QwQ): "
        "1.87B tokens, 401K traces of about 6,000 words each; the same problems as `openmathreasoning`",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 (the dataset); written by QwQ-32B, Apache 2.0; the problems are NVIDIA's "
        "OpenMathReasoning (CC BY 4.0)",
        "access": "open Hugging Face jsonl.zst (data/qwq-reasoning-traces, 88 shards)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-qwq-traces",
        "unsigned": True,
        "tokens": [1.87e9, 1.87e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-qwq-traces --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-longmino-synth",
        "name": "Longmino synthetic long documents (Dolma 3)",
        "holds": "long science PDFs (32k to 64k tokens) with synthetic tasks written by OLMo 2 Instruct 32B, the two "
        "sets the paper names REX (6.08B tokens) and CWE (1.94B tokens), for long-context extension",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 (the dataset); written by OLMo 2 Instruct 32B, Apache 2.0; the PDFs keep their own "
        "copyright",
        "access": "open Hugging Face jsonl.zst (dolma3_longmino_mix-50B-1025)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-longmino-synth",
        "unsigned": True,
        "tokens": [8e9, 8e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_longmino_mix-50B-1025",
        "how": "uv run thorp gather dolma3-longmino-synth --set modern --allow-unsigned",
    },
]

_DOLMA3_RULE2 = (
    "the modern shelf: a licence admits it; Justin, 9 December 2026, on the second-round Dolma 3 sources that pass "
    "the commercial-base test with a row filter: \"Yes, add them\""
)
SOURCES += [
    {
        "key": "dolma3-nemotron-qa",
        "name": "Nemotron synthetic QA (Dolma 3 Dolmino)",
        "holds": "Common Crawl pages, each followed by question-and-answer pairs written by Mistral NeMo 12B Instruct "
        "(NVIDIA's Nemotron-CC, the 'diverse QA pairs' set): 5.0B tokens, 10.6M documents",
        "after_rule": _DOLMA3_RULE2,
        "licence": "ODC-By 1.0 (the dataset); the QA by Mistral NeMo 12B Instruct, Apache 2.0; the pages fall under "
        "Common Crawl's terms of use and keep their own copyright",
        "access": "open Hugging Face jsonl.zst (data/nemotron-synth-qa)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-nemotron-qa",
        "unsigned": True,
        "tokens": [5e9, 5e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-nemotron-qa --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-math-books",
        "name": "Maths and science books, Matrix (Dolma 3 Dolmino)",
        "holds": "Dolmino Math's Matrix book_math (Cosmopedia's auto_math_text: each row is Cosmopedia's 'Write an "
        "educational piece suited for college students' prompt over a forum or web snippet, then Mixtral's completion; "
        "the rows' own Meta_Link says SMolInstruct, which they are not; checked 10 December for decision 604) and book_science (human-written mini-peS2o papers): about "
        "3.7B tokens. Dolmino Math's TinyGSM-MIND, ajibawa, personahub, MetaMath sets and its GSM8K test file are "
        "not read",
        "after_rule": _DOLMA3_RULE2,
        "licence": "ODC-By 1.0 (the dataset); book_math by Mixtral-8x7B-Instruct, Apache 2.0, no naming duty (Cosmopedia, "
        "Apache 2.0); book_science "
        "from peS2o, ODC-By; LibreTexts chemistry rows (mostly non-commercial) left out",
        "access": "open Hugging Face jsonl.zst (data/dolmino-math, the Matrix book files)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-math-books",
        "unsigned": True,
        "tokens": [3.7e9, 3.7e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-math-books --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-cranecode",
        "name": "CraneCode, permissive rows (Dolma 3 Dolmino)",
        "holds": "Python from The Stack v2 rewritten by Qwen2.5-Coder-32B-Instruct, only rows whose original code was "
        "permissively licensed (about a fifth to a quarter of the 10B tokens, ~2.5B; the rest is code published "
        "with no licence and is not read)",
        "after_rule": _DOLMA3_RULE2,
        "licence": "per row: the original file's permissive licence (metadata.license_type); the rewrite by "
        "Qwen2.5-Coder-32B-Instruct, Apache 2.0; ODC-By 1.0 on the dataset",
        "access": "open Hugging Face jsonl.zst (data/cranecode, 506 shards)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-cranecode",
        "unsigned": True,
        "tokens": [2e9, 2.8e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-cranecode --set modern --allow-unsigned",
    },
]

DOLMA3_KEYS = (
    "dolma3-nemotron-qa",
    "dolma3-math-books",
    "dolma3-cranecode",
    "dolma3-mix-150b",
    "dolma3-cranemath",
    "dolma3-megamatt",
    "dolma3-wiki-rcqa",
    "dolma3-qwq-traces",
    "dolma3-longmino-synth",
)


# Dolma 3's cool-down sets with the 37 industry tests' items taken out, a row at a time (11 December 2026, decision
# 607; sources/dolma3_clean.py). Each copies its parent's entry: same licence, writer and rule, its own adapter.
DOLMA3_C37_PARENTS = ("dolma3-nemotron-qa", "dolma3-cranemath", "dolma3-wiki-rcqa", "dolma3-qwq-traces",
                      "dolma3-math-books", "dolma3-cranecode")  # fmt: skip
for _parent in [s for s in SOURCES if s["key"] in DOLMA3_C37_PARENTS]:
    _key = _parent["key"] + "-c37"
    SOURCES.append({
        **_parent,
        "key": _key,
        "name": _parent["name"] + ", 37 tests out",
        "holds": "The parent's volumes, each row that shares an 8-word run with any of the 37 industry tests' items "
                 "taken out (thorp/eval/industry_runs.py). " + _parent["holds"],
        "after_rule": _parent["after_rule"] + "; Justin, 11 December 2026, on cool-down sets: \"Yes, include them\"",
        "access": f"the Library's own copy of {_parent['key']}, re-read and filtered",
        "adapter": _key,
        "how": f"uv run thorp gather {_key} --set modern --allow-unsigned --limit N",
    })  # fmt: skip
DOLMA3_KEYS = DOLMA3_KEYS + tuple(k + "-c37" for k in DOLMA3_C37_PARENTS)


# The English-only acquisition list (17 December 2026). Three expansions of sources already admitted: the full
# FineWeb, the full FineWeb-Edu, and the full six-trillion-token Dolma 3 Mix. Same licences and same gates as the
# samples they extend; these are the web sets' full shards, not a new pipeline.
_ENGLISH_WEB_RULE = (
    "the modern shelf: a licence, not a death year, admits it; the English-only list of 17 December 2026"
)
SOURCES += [
    {
        "key": "fineweb-full",
        "name": "FineWeb (full)",
        "holds": "the full FineWeb English web corpus from Common Crawl: about 15T GPT-2 tokens after cleaning and "
        "deduplication, 2013 to 2024 crawls",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "ODC-By 1.0 (the dataset); Common Crawl's Terms of Use also apply; the pages keep their own authors",
        "access": "open Hugging Face parquet, data/<crawl>/*.parquet (the full shelves; fineweb-edu is the sample)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "fineweb-full",
        "unsigned": False,
        "tokens": [1.5e13, 1.8e13],
        "books": None,
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb",
        "how": "uv run thorp gather fineweb-full --set modern --limit 2",
    },
    {
        "key": "fineweb-edu-full",
        "name": "FineWeb-Edu (full)",
        "holds": "every educational page in FineWeb-Edu, scored 3+ for teaching value: about 1.3T GPT-2 tokens; the "
        "catalogue's fineweb-edu holds only the 10BT sample",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "ODC-By 1.0 (the dataset); Common Crawl's Terms of Use also apply",
        "access": "open Hugging Face parquet, data/<crawl>/*.parquet",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "fineweb-edu-full",
        "unsigned": False,
        "tokens": [1.3e12, 1.3e12],
        "books": None,
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "how": "uv run thorp gather fineweb-edu-full --set modern --limit 2",
    },
    {
        "key": "dolma3-mix-6t",
        "name": "Dolma 3 Mix (full, 5.9T)",
        "holds": "Ai2's full pre-training mix for Olmo 3: 5.9T tokens, Common Crawl web pages 76%, olmOCR science PDFs "
        "14%, Stack-Edu code 7%, FineMath 2.6%, arXiv and Wikipedia about 1%; the catalogue's dolma3-mix-150b is only "
        "the sampled mix",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 on the dataset; each page and PDF keeps its own copyright, and Ai2 has withdrawn some "
        "PDFs (text '[REMOVED]' is skipped); the adult_content folder is excluded as in the sample",
        "access": "open Hugging Face jsonl.zst, data/<folder>/shard_*.jsonl.zst, the same layout as the 150B sample",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-mix-6t",
        "unsigned": True,
        "tokens": [5.9e12, 5.9e12],
        "books": None,
        "url": "https://huggingface.co/datasets/allenai/dolma3_mix-6T",
        "how": "uv run thorp gather dolma3-mix-6t --set modern --allow-unsigned",
    },
]
SOURCES += [
    {
        "key": "biorxiv-en-cc-by",
        "name": "bioRxiv preprints (English, CC BY 4.0)",
        "holds": "bioRxiv life-science preprints posted since December 2013 whose own licence is CC BY 4.0; the "
        "full text comes from each record's JATS XML, not the abstract alone",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY 4.0 per preprint; preprints choosing cc_no, CC BY-NC, CC BY-ND or CC BY-NC-ND are not read",
        "access": "api.biorxiv.org/details/biorxiv (pages by cursor, newest day first) + each record's jatsxml URL",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "biorxiv-en-cc-by",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.biorxiv.org/",
        "how": "uv run thorp gather biorxiv-en-cc-by --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "medrxiv-en-cc-by",
        "name": "medRxiv preprints (English, CC BY 4.0)",
        "holds": "medRxiv clinical and health preprints posted since June 2019 whose own licence is CC BY 4.0; the "
        "full text comes from each record's JATS XML",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY 4.0 per preprint; preprints choosing cc_no, CC BY-NC, CC BY-ND or CC BY-NC-ND are not read",
        "access": "api.biorxiv.org/details/medrxiv (pages by cursor, newest day first) + each record's jatsxml URL",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "medrxiv-en-cc-by",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.medrxiv.org/",
        "how": "uv run thorp gather medrxiv-en-cc-by --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "wikisource-en-all",
        "name": "Wikisource (English, all pages)",
        "holds": "the full English Wikisource namespace-0 dump (December 2026): public-domain works and the site's "
        "CC BY-SA 4.0 text, beyond the Portal:Australia category walk the `wikisource` source reads",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY-SA 4.0 (the site's text); the underlying works are public domain where their own page says so",
        "access": "Wikimedia pages-articles multistream dump shards, read with the Wikipedia dump reducer",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "wikisource-en-all",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://dumps.wikimedia.org/enwikisource/latest/",
        "how": "uv run thorp gather wikisource-en-all --set modern --allow-unsigned --path <the dump>",
    },
    {
        "key": "standard-ebooks",
        "name": "Standard Ebooks",
        "holds": "the Standard Ebooks catalogue: public-domain books, newly typeset and proofread; the ebook files "
        "are dedicated to the public domain (CC0 1.0); about 1,500 titles",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC0 1.0 (the ebook files); the underlying texts are in the United States public domain",
        "access": "github.com/standardebooks book repositories (one zip per book, src/epub/text/*.xhtml) and the "
        "org's API list",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "standard-ebooks",
        "unsigned": True,
        "tokens": None,
        "books": 1500,
        "url": "https://standardebooks.org/",
        "how": "uv run thorp gather standard-ebooks --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "us-federal-register",
        "name": "Federal Register (United States)",
        "holds": "the US Federal Register's documents: rules, proposed rules and notices, each document's raw "
        "text from the Federal Register API (newest first)",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "public domain (works of the United States Government, 17 U.S.C. §105)",
        "access": "federalregister.gov API v1 documents (100 a page, 5,000 pages) + each document's raw_text_url",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "us-federal-register",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.federalregister.gov/",
        "how": "uv run thorp gather us-federal-register --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "us-ecfr",
        "name": "Electronic Code of Federal Regulations",
        "holds": "the US Electronic Code of Federal Regulations, current as of eCFR's latest issue date, title by "
        "title from the eCFR versioner API",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "public domain (works of the United States Government, 17 U.S.C. §105)",
        "access": "ecfr.gov API: titles.json, then the full title XML for each title's up_to_date_as_of date",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "us-ecfr",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.ecfr.gov/",
        "how": "uv run thorp gather us-ecfr --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "oapen-en-cc-by",
        "name": "OAPEN books (English, CC BY 4.0)",
        "holds": "English OAPEN book records whose own licence is CC BY 4.0, full text from each book's "
        "text/plain bitstream, via the OAPEN OAI-PMH xoai metadata",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY 4.0 per book (the xoai rightsuri); NC, ND, SA and all-rights-reserved records are skipped",
        "access": "library.oapen.org OAI-PMH ListRecords metadataPrefix=xoai, then each book's text/plain bitstream",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "oapen-en-cc-by",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://library.oapen.org/",
        "how": "uv run thorp gather oapen-en-cc-by --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "epmc-oa-en-cc-by",
        "name": "Europe PMC open access (English, CC BY)",
        "holds": "English Europe PMC open-access articles whose own licence is `cc by`; full text from the "
        "Europe PMC REST fullTextXML endpoint",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY per article (the record's licence field); NC, ND and other licence families are not read",
        "access": "ebi.ac.uk/europepmc REST search (OPEN_ACCESS:y AND LANG:eng, cursorMark paging) then fullTextXML",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "epmc-oa-en-cc-by",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://europepmc.org/",
        "how": "uv run thorp gather epmc-oa-en-cc-by --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "uk-legislation-en",
        "name": "UK Public General Acts",
        "holds": "UK Public General Acts from the legislation.gov.uk Atom feed, each Act's CLML XML from the feed's "
        "own data.xml link",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "Open Government Licence v3.0 (legislation.gov.uk data reuse)",
        "access": "legislation.gov.uk/ukpga/data.feed (100 entries a page) + each entry's application/xml data.xml",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "uk-legislation-en",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.legislation.gov.uk/",
        "how": "uv run thorp gather uk-legislation-en --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "worldbank-okr-en",
        "name": "World Bank Open Knowledge Repository (English, CC BY 3.0 IGO)",
        "holds": "English World Bank Open Knowledge Repository reports and books whose licence is CC BY 3.0 IGO; "
        "text read from each item's ORIGINAL-bundle PDF text layer",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY 3.0 IGO (the item's dc.rights.uri); other licences are not read",
        "access": "openknowledge.worldbank.org DSpace 7 discover API: search objects, bundles, bitstreams, content",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "worldbank-okr-en",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://openknowledge.worldbank.org/",
        "how": "uv run thorp gather worldbank-okr-en --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "otl-en-cc-by",
        "name": "Open Textbook Library (English, CC BY)",
        "holds": "English Open Textbook Library textbooks under the plain Attribution licence, from the library's "
        "JSON API; the record's PDF/Online/eBook URLs are tried for the text",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY (the record's Attribution licence); NC, ND and SA records are not read",
        "access": "open.umn.edu/opentextbooks/textbooks.json?licenses[]=Attribution, page by page; formats URLs",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "otl-en-cc-by",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://open.umn.edu/opentextbooks",
        "how": "uv run thorp gather otl-en-cc-by --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "us-code-en",
        "name": "United States Code (current release point)",
        "holds": "the United States Code, all titles of the current release point from the Office of the Law "
        "Revision Counsel's xml_uscAll zip",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "public domain (works of the United States Government, 17 U.S.C. §105)",
        "access": "uscode.house.gov/download.html names the current release point; its xml_uscAll zip holds uscNN.xml",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "us-code-en",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://uscode.house.gov/",
        "how": "uv run thorp gather us-code-en --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "doaj-en-cc-by",
        "name": "DOAJ articles (English, CC BY journals)",
        "holds": "English articles from DOAJ journals whose licence list is exactly CC BY; the article's fulltext "
        "link is followed (PDF via pypdf, or an OJS page's citation_pdf_url/body text)",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY per journal (DOAJ journal licence); journals carrying NC, ND or SA are skipped",
        "access": "doaj.org API: journals filtered by bibjson.license.type.exact:\"CC BY\", articles by ISSN, "
        "then the article's fulltext link",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "doaj-en-cc-by",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://doaj.org/",
        "how": "uv run thorp gather doaj-en-cc-by --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "eu-regulations-en",
        "name": "EU Regulations (English)",
        "holds": "English EU Regulations: CELEX codes from the Cellar SPARQL REG resource-type, the text from "
        "EUR-Lex's English HTML page",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY 4.0 (EUR-Lex editorial content reuse)",
        "access": "publications.europa.eu/webapi/rdf/sparql (CDM CELEX list) + eur-lex.europa.eu legal-content "
        "HTML",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "eu-regulations-en",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://eur-lex.europa.eu/",
        "how": "uv run thorp gather eu-regulations-en --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "oecd-economic-outlook-en",
        "name": "OECD Economic Outlook (SDMX data)",
        "holds": "OECD Economic Outlook No 120 observations from the OECD SDMX API as CSV, startPeriod 2025; "
        "English labels and numeric values",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY 4.0 (OECD content from 1 July 2024)",
        "access": "sdmx.oecd.org public/rest/data OECD.ECO.MAD,DSD_EO@DF_EO,1.6, format=csvfile",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "oecd-economic-outlook-en",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.oecd.org/",
        "how": "uv run thorp gather oecd-economic-outlook-en --set modern --allow-unsigned --limit 1",
    },
    {
        "key": "abs-cpi-en",
        "name": "ABS Consumer Price Index (SDMX data)",
        "holds": "Australian Bureau of Statistics Consumer Price Index observations from the ABS SDMX API as "
        "CSV, startPeriod 2025",
        "after_rule": _ENGLISH_WEB_RULE,
        "licence": "CC BY 4.0 (Australian Bureau of Statistics)",
        "access": "data.api.abs.gov.au/rest/data/ABS,CPI,2.0.0/all?format=csvfile&startPeriod=2025",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "abs-cpi-en",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.abs.gov.au/",
        "how": "uv run thorp gather abs-cpi-en --set modern --allow-unsigned --limit 1",
    },
]


# Irish (Gaeilge) & Hiberno-English commercial-clean wing sources (21 December 2026)
_IRISH_RULE = (
    "the modern shelf: commercial-clean, EU AI Act-auditable Gaeilge and Hiberno-English corpora "
    "(HPLT 2.0 gle_Latn, FineWeb-2 gle_Latn, Vicipéid, Oireachtas Irish debates, Irish Statute Book, "
    "EU/OPUS CC-BY EN-GA parallel text, pre-1955 EU 70-yr pma public-domain literature, and first-party "
    "Apache-2.0 bilingual SFT); NC/ND/GPL/research-only sets and post-1955 authors are strictly excluded"
)


def _irish_catalog_entry(key: str) -> dict:
    from nothingup.corpus.sources import irish_sources as ir_mod

    s = ir_mod.SOURCES[key]
    return {
        "key": key,
        "name": s["name"],
        "holds": s["holds"],
        "after_rule": _IRISH_RULE,
        "licence": s["licence"],
        "access": (
            "on the drive: data/oireachtas (inverting oireachtas.irish()) + data/sources/irish/oireachtas-ga"
            if key == "irish-oireachtas-ga"
            else f"on the drive: data/sources/irish/{s['group']}"
        ),
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": s["url"],
        "wall": s["wall"],
        "how": f"uv run thorp gather {key} --set modern --allow-unsigned",
    }


SOURCES += [
    _irish_catalog_entry(k)
    for k in (
        "irish-hplt-ga",
        "irish-fineweb2-ga",
        "irish-wikipedia-ga",
        "irish-oireachtas-ga",
        "irish-statute-book",
        "irish-opus-parallel-ga-en",
        "irish-pd-literature",
        "irish-sft-bilingual-v1",
    )
]
ENGLISH_EXPANSION_KEYS = (
    "fineweb-full",
    "fineweb-edu-full",
    "dolma3-mix-6t",
    "biorxiv-en-cc-by",
    "medrxiv-en-cc-by",
    "wikisource-en-all",
    "standard-ebooks",
    "us-federal-register",
    "us-ecfr",
    "oapen-en-cc-by",
    "epmc-oa-en-cc-by",
    "uk-legislation-en",
    "worldbank-okr-en",
    "otl-en-cc-by",
    "us-code-en",
    "doaj-en-cc-by",
    "eu-regulations-en",
    "oecd-economic-outlook-en",
    "abs-cpi-en",
)


def get(key: str) -> dict:
    for s in SOURCES:
        if s["key"] == key:
            return s
    raise NotFound(f"no source {key!r}; the catalogue: {', '.join(s['key'] for s in SOURCES)}")


def admitted() -> list[dict]:
    return [s for s in SOURCES if s["status"] == "admitted"]


def fetchable() -> list[dict]:
    """The sources the pipeline can fetch now: admitted and with an adapter (or Gutenberg's list fetch)."""
    return [s for s in SOURCES if s["status"] == "admitted" and s.get("adapter")]


def walls() -> list[dict]:
    return [s for s in SOURCES if s["status"] in ("walled", "gated", "awaits S5 (unsigned work)")]
