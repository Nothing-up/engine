"""The tool-calling corpus as plain-text books (28 November 2026; Justin: "for the tool calling, turn the raw data
into text").

backend/scripts/tool_corpus_fetch.py brought the web's standards, the JavaScript docs and the browser tools' own
libraries onto the drive (data/sources/tool-corpus, manifest.json beside them), and tool_corpus_inventory.py
harvested arXiv's cs metadata (data/sources/arxiv-cs-meta). The report tool-corpus-inventory-2026-11-28 (metasystem.s4_reports) says
which of them policy `period` lets Nothing Up read. This adapter turns those raw files into books for
`thorp gather <key> --set modern`, so the intake gate judges them as it judges any book; nothing here writes the
register itself.

    key                    books                                              licence (each book's header names it)
    tool-whatwg            one a standard (24 of 27: see below)               CC BY 4.0
    tool-ecma262           the one specification                              Ecma's alternative copyright notice
    tool-w3c               one a standards-track report, Notes left out       W3C Software and Document License
    tool-mdn               a section of MDN in volumes of about 4M chars     prose CC BY-SA 2.5, code CC0
    tool-nodejs            the API docs in volumes                            MIT
    tool-react             react.dev                                          CC BY 4.0
    tool-v8                v8.dev's blog, features and docs, text only        prose CC BY 3.0, code BSD
    tool-typescript        the TypeScript handbook (en)                       CC BY 4.0
    tool-vue               the Vue docs                                       CC BY 4.0
    tool-svelte            the Svelte docs                                    MIT
    tool-ui-sdk            UI SDK docs and source at @ui-sdk/core@0.1.0-beta.16  Apache-2.0
    tool-shadcn            shadcn/ui docs and its new-york-v4 registry        MIT
    tool-eloquent-js       Eloquent JavaScript, 4th edition                   CC BY-NC 3.0, code MIT
    tool-arxiv-abstracts   arXiv cs abstracts by year and primary category,   CC0 (arXiv's metadata)
                           and the LLM and agent papers as a series of their own (`--collection llm` or `main`)

The second web docs (28 November; Justin's "Yes" to growing The web's workings with more open documentation),
fetched by tool_corpus_fetch.py web-docs and listed together in lists/tool-web-docs-v2.csv:

    tool-webdev            web.dev (archived repo, March 2024)               content CC BY 3.0, code Apache-2.0
    tool-chrome-dev        developer.chrome.com (archived repo, March 2024)  content CC BY-SA 4.0, code Apache-2.0
    tool-w3c-notes         W3C Notes, Draft Notes, Statements, Registries     W3C Software and Document License
                           whose own copyright paragraph names that licence (the Document License ones are held)
    tool-github-docs       GitHub Docs, rendered for docs.github.com (fpt)    content CC BY 4.0, code MIT
    tool-python-docs       the Python 3.15 documentation (Sphinx text)        PSF License Version 2
    tool-web-almanac       the HTTP Archive's Web Almanac, 2019-2025 (en)     Apache-2.0
    tool-deno              the Deno docs and Deno by Example                  MIT
    tool-bun               the Bun docs                                       MIT
    tool-vite              the Vite docs                                      MIT
    tool-astro             the Astro docs (en)                                MIT

Set aside the same day (Justin: "Bun, Astro, Deno and Vite and all associated technology like that whereby new
major versions are released almost yearly shouldn't have their docus included but rather they should be fetched via
the exa tool call"): tool-nodejs, tool-react, tool-typescript, tool-vue, tool-svelte, tool-shadcn, tool-deno,
tool-bun, tool-vite and tool-astro. Their adapters stay (a register row already gathered still resolves) but the
catalogue marks them "set aside" (catalog.FAST_MOVING), so the gather refuses them, and no list names them; their raw
downloads stay on the drive. Edith is to look such docs up live, with an Exa search among her tools.

The devices Edith is to run on (28 November; Justin: "Android Dev, ios dev, linux and edge devices. Particularly
devices Edith would be able to be deployed on"), fetched by tool_corpus_fetch.py devices and listed together in
lists/tool-devices-v1.csv. WebGPU, WGSL, WebAssembly 2.0 and WebNN are W3C reports tool-w3c already reads.

    tool-transformers-js   the Transformers.js docs                          Apache-2.0
    tool-litert            LiteRT's docs and the TensorFlow Lite guide       Apache-2.0
    tool-android           developer.android.com, the platform fundamentals  documentation Apache-2.0, content CC BY 2.5
    tool-swift             the Swift book and swift.org's docs               Apache-2.0 (the book with the RLE)
    tool-llama-cpp         llama.cpp's docs and READMEs, ggml's GGUF spec    MIT
    tool-mlx               the MLX docs (reStructuredText)                   MIT
    tool-coremltools       Core ML Tools' guides (MyST Markdown)             BSD-3-Clause
    tool-raspberry-pi      the Raspberry Pi documentation (AsciiDoc)         CC BY-SA 4.0
    tool-ubuntu-desktop    the Ubuntu Desktop docs (MyST Markdown)           CC BY-SA 4.0
    tool-linux-docs        the kernel's Documentation/ in English            GPL-2.0 (copyleft, allowed for the lab)
    tool-man-pages         man-pages, the pages whose SPDX line is permissive per page (MIT, BSD, 1-para ...)
    tool-arch-wiki         the Arch Wiki in English (arch-wiki-docs)         GFDL 1.3 or later
    tool-debian-handbook   the Debian Administrator's Handbook (Debian 11)   CC BY-SA 3.0 or GPL-2.0+

Refused: Apple's developer documentation (all rights reserved) and NVIDIA's Jetson docs (proprietary). Not fetched:
ONNX Runtime's docs (the repo answers 404 and onnxruntime.ai names no licence), Ubuntu Server's docs (no licence
named), Debian Reference (GPL-2+ only), and salsa.debian.org's git (robots.txt bars `*.git`).

Their site templates are rendered mechanically before the Markdown is read: GitHub Docs' Liquid (`{% data %}`
variables and reusables filled from data/, `{% ifversion %}` taken as docs.github.com's default version shows it),
web.dev's and Chrome's Nunjucks shortcodes (a `{% Partial %}` filled from _partials, images and embeds left out),
and the Web Almanac's figure macros (a figure's caption and description kept as text).

How text is made, mechanically and nowhere else (reStructuredText, AsciiDoc, DocC, MyST and man pages by their own
readers below, mandoc rendering the roff): HTML is reduced to its text with its headings (`#` marks), lists,
table rows and `<pre>` blocks kept as fenced code; Markdown keeps its headings and fenced code and loses its links'
targets, images, HTML and JSX tags, front matter and site macros (MDN's KumaScript, Eloquent JavaScript's index and
figure marks); a hard-wrapped paragraph is joined into one line. Source code is kept byte for byte under a
`// File:` line. No sentence is written here: the only words that are not the source's are each book's header,
which names the work, where it came from, its licence and that it was converted (CC BY asks for the change to be
indicated).

What is not converted, by the licences each document carries and not by choice here:
- W3C reports whose own copyright paragraph names the W3C Document License (`copyright-documents`), which grants no
  right to make derivatives except within software: 335 of the 721 standards-track reports, most of the older
  Recommendations. They are held for Justin with the no-derivatives works (inventory decision 2), as are the five
  that link no licence at all.
- Web Bluetooth and WebUSB, hosted by the WHATWG but published by W3C Community Groups under the Community
  Contributor License Agreement, not the WHATWG's CC BY; and WebNFC, which is a stub ("to be deployed").
- arXiv abstracts of papers their authors licensed CC BY-NC-ND (held with the no-derivatives works), even though
  arXiv's metadata is CC0.
- The RFCs, You Don't Know JS and arXiv full text are never read here (inventory decisions 1 to 3).

A book's id is its place in a fixed snapshot (the commits in manifest.json), so it does not move between gathers of
the same files. Lists for the Library: `python -m thorp.sources.tool_corpus lists` writes ships/lists/tool-*-v1.csv
from the register.
"""

from __future__ import annotations

import gzip
import html
import json
import re
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-11-28"
TARGET_CHARS = 4_000_000  # a volume, as the open corpora's (open_corpus.py)
SEP = "\n<eos>\n<bos>\n"  # between the documents of a volume, as the open corpora's
SPLIT_CHARS = 6_000_000  # a single document longer than this is cut at its headings into parts of ~TARGET_CHARS


def root() -> Path:
    return paths.data_dir() / "sources" / "tool-corpus"


def arxiv_dir() -> Path:
    return paths.data_dir() / "sources" / "arxiv-cs-meta"


def fetch_manifest() -> dict:
    p = root() / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------------------------------------ HTML to text

_BLOCK = {
    "p", "div", "section", "article", "aside", "main", "header", "footer", "figure", "figcaption", "blockquote",
    "dl", "dt", "dd", "table", "caption", "thead", "tbody", "tfoot", "hr", "address", "details", "summary",
    "form", "fieldset", "center",
    # ecmarkup's own blocks (ECMA-262)
    "emu-alg", "emu-note", "emu-grammar", "emu-production", "emu-table", "emu-figure", "emu-example",
    "emu-import", "emu-motivation", "emu-eqn", "emu-integration-plans",
}
_CLAUSES = {"emu-clause", "emu-annex", "emu-intro"}
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "head", "button", "select", "textarea", "iframe",
              "object", "canvas", "nav", "del", "map", "audio", "video"}  # fmt: skip
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track",
         "wbr"}  # fmt: skip
#: the reader's furniture in the specs: tables of contents, the term index, ecmarkup's menu and shortcuts
DROP_IDS = {"toc", "menu", "menu-toggle", "shortcuts-help", "index-defined-here", "index-defined-elsewhere"}
DROP_CLASSES = {"toc", "index", "self-link", "annotation", "dfn-panel", "head-links", "mdn-anno", "wpt-tests-block",
                "caniuse-status", "annotations"}
_ORDINAL = re.compile(r"^(st|nd|rd|th|e|er|re)$")
_WS = re.compile(r"[ \t\r\f\v\n ]+")


def _fence_lang(classes: list[str]) -> str:
    for c in classes:
        if c == "idl":
            return "webidl"
        m = re.match(r"(?:lang|language)-([\w+-]+)$", c)
        if m:
            return m.group(1)
    for c in classes:
        if c in ("html", "css", "js", "javascript", "json", "xml", "http", "abnf", "webidl", "css-railroad"):
            return c
    return ""


class _HTMLText(HTMLParser):
    """An HTML page's text as plain Markdown-ish text: headings marked with #, list items with - or 1., table rows
    with |, <pre> kept as fenced code, everything that is a reader's furniture or not text left out."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []  # (kind, text)
        self.buf: list[str] = []
        self.skip: list = []  # [tag, depth] while inside an element left out
        self.pre: list[str] | None = None
        self.pre_lang = ""
        self.pre_depth = 0
        self.lists: list[list] = []  # [tag, counter]
        self.prefix = ""
        self.kind = "p"
        self.heading = 0
        self.clause = 0
        self.row: int | None = None
        self.sup: list[int] = []

    # the inline buffer becomes one block
    def flush(self) -> None:
        raw = "".join(self.buf)
        self.buf = []
        lines = [_WS.sub(" ", ln).strip() for ln in raw.split("\x01")]
        text = "\n".join(ln for ln in lines if ln).replace("``", "")
        if not text.strip("` "):
            self.prefix = ""
            return
        if self.heading:
            self.blocks.append(("h", "#" * self.heading + " " + text.replace("\n", " ")))
        elif self.prefix:
            self.blocks.append(("li", self.prefix + text))
            self.prefix = ""
        elif self.row is not None:
            self.blocks.append(("row", text))
        elif self.lists:
            self.blocks.append(("li", "  " * len(self.lists) + text))
        else:
            self.blocks.append((self.kind, text))

    def handle_starttag(self, tag: str, attrs) -> None:
        if self.skip:
            if tag == self.skip[0]:
                self.skip[1] += 1
            elif tag == "body" and self.skip[0] == "head":  # </head> may be omitted (WHATWG's minified pages)
                self.skip = []
            return
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if tag in _SKIP_TAGS or a.get("id") in DROP_IDS or DROP_CLASSES.intersection(classes) or "hidden" in a:
            if tag not in _VOID:
                self.skip = [tag, 1]
            return
        if self.pre is not None:
            if tag == "pre":
                self.pre_depth += 1
            elif tag == "br":
                self.pre.append("\n")
            return
        if tag == "pre":
            self.flush()
            self.pre, self.pre_lang, self.pre_depth = [], _fence_lang(classes), 1
            return
        if tag in _CLAUSES:
            self.flush()
            self.clause += 1
        elif tag in _HEADINGS:
            self.flush()
            self.heading = min(6, self.clause + 1) if self.clause else int(tag[1])
        elif tag in ("ul", "ol"):
            self.flush()
            self.lists.append([tag, 0])
        elif tag == "li":
            self.flush()
            if self.lists:
                self.lists[-1][1] += 1
                kind, n = self.lists[-1]
                self.prefix = "  " * (len(self.lists) - 1) + (f"{n}. " if kind == "ol" else "- ")
            else:
                self.prefix = "- "
        elif tag == "tr":
            self.flush()
            self.row = 0
        elif tag in ("td", "th"):
            if self.row is not None:
                if self.row:
                    self.buf.append(" | ")
                self.row += 1
        elif tag == "br":
            self.buf.append("\x01")
        elif tag in ("code", "emu-t"):
            self.buf.append("`")
        elif tag == "sup":
            self.sup.append(len(self.buf))
        elif tag == "emu-rhs":
            self.flush()
            self.prefix = "    "
        elif tag in _BLOCK:
            self.flush()

    def handle_startendtag(self, tag: str, attrs) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.skip:
            if tag == self.skip[0]:
                self.skip[1] -= 1
                if not self.skip[1]:
                    self.skip = []
            return
        if self.pre is not None:
            if tag == "pre":
                self.pre_depth -= 1
                if self.pre_depth <= 0:
                    code = "".join(self.pre).strip("\n")
                    if code.strip():
                        self.blocks.append(("pre", f"```{self.pre_lang}\n{code.rstrip()}\n```"))
                    self.pre = None
            return
        if tag in _HEADINGS:
            self.flush()
            self.heading = 0
        elif tag in _CLAUSES:
            self.flush()
            self.clause = max(0, self.clause - 1)
        elif tag in ("ul", "ol"):
            self.flush()
            if self.lists:
                self.lists.pop()
        elif tag in ("code", "emu-t"):
            self.buf.append("`")
        elif tag == "sup" and self.sup:
            at = self.sup.pop()
            inner = "".join(self.buf[at:])
            if re.search(r"[0-9A-Za-z(+-]", inner) and not _ORDINAL.match(inner.strip()):
                self.buf[at:] = ["^" + inner.strip()]
        elif tag in ("tr", "table"):
            self.flush()
            self.row = None
        elif tag == "emu-rhs" or tag in _BLOCK or tag == "li":
            self.flush()

    def handle_data(self, data: str) -> None:
        if self.skip:
            return
        if self.pre is not None:
            self.pre.append(data)
        else:
            self.buf.append(data)

    def text(self) -> str:
        self.flush()
        out: list[str] = []
        prev = ""
        for kind, t in self.blocks:
            if out:
                out.append("\n" if kind == prev and kind in ("li", "row") else "\n\n")
            out.append(t)
            prev = kind
        return "".join(out).strip() + "\n"


def decode_html(data: bytes) -> str:
    """A saved page's bytes as text, in the charset its own <meta> names (UTF-8 when it names none)."""
    m = re.search(rb"""<meta[^>]+charset=["']?([A-Za-z0-9_-]+)""", data[:4096], re.I)
    enc = m.group(1).decode("ascii", "replace").lower() if m else "utf-8"
    try:
        return data.decode(enc, "replace")
    except LookupError:
        return data.decode("utf-8", "replace")


def html_text(page: str) -> str:
    p = _HTMLText()
    p.feed(page)
    p.close()
    return p.text()


# ------------------------------------------------------------------------------------------------ Markdown to text

_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_CODE_SPAN = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
_TAG = re.compile(r"</?[A-Za-z][\w.:-]*(?:\s(?:[^<>\"'{}]|\"[^\"]*\"|'[^']*'|\{(?:[^{}]|\{[^{}]*\})*\})*)?/?>")
_LINK = re.compile(r"(?<!!)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\((?:[^()\s]|\([^)]*\))*(?:\s+\"[^\"]*\")?\)")
_REFLINK = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])+)\]\[[^\]]*\]")
_IMAGE = re.compile(r"!\[[^\]]*\]\((?:[^()]|\([^)]*\))*\)|!\[[^\]]*\]\[[^\]]*\]")
_LINKDEF = re.compile(r"(?m)^ {0,3}\[[^\]]+\]:\s*\S+.*$")
_BLOCK_START = re.compile(r"^(#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>|:::|\$\$)")


def _front_matter(src: str) -> tuple[dict, str]:
    if not src.startswith("---\n"):
        return {}, src
    end = src.find("\n---", 4)
    if end < 0:
        return {}, src
    head, rest = src[4:end], src[end + 4 :].lstrip("-").lstrip("\n")
    try:
        import yaml

        meta = yaml.safe_load(head) or {}
        if not isinstance(meta, dict):
            meta = {}
    except Exception:  # noqa: BLE001 - a front matter YAML will not read: its title by line
        m = re.search(r"(?m)^title:\s*['\"]?(.*?)['\"]?\s*$", head)
        meta = {"title": m.group(1)} if m else {}
    return meta, rest


def _segments(src: str) -> list[tuple[bool, str]]:
    """The text cut into (is_code, chunk): fenced code blocks kept whole, with their fences."""
    out: list[tuple[bool, str]] = []
    lines = src.split("\n")
    prose: list[str] = []
    i = 0
    while i < len(lines):
        m = _FENCE.match(lines[i])
        if m:
            mark = m.group(2)
            j = i + 1
            while j < len(lines):
                c = lines[j].strip()
                if c.startswith(mark[0] * len(mark)) and not c.strip(mark[0]):
                    break
                j += 1
            if prose:
                out.append((False, "\n".join(prose)))
                prose = []
            out.append((True, "\n".join(lines[i : j + 1])))
            i = j + 1
            continue
        prose.append(lines[i])
        i += 1
    if prose:
        out.append((False, "\n".join(prose)))
    return out


def _fence_info(info: str) -> str:
    """A fence's info string as its language (and a file path, when one is named): `{lang: html, sandbox: x}` is
    html, `js-nolint` is js, `js src/App.js active` is `js src/App.js`."""
    info = info.strip()
    m = re.match(r"\{\s*lang:\s*([\w+-]+)", info)
    if m:
        return "" if m.group(1) == "null" else m.group(1)
    if info.startswith("{"):
        return ""
    parts = info.split()
    if not parts:
        return ""
    lang = re.sub(r"-nolint$", "", parts[0].split("{")[0])
    path = next((p for p in parts[1:] if "/" in p or re.search(r"\.\w{1,5}$", p)), "")
    return f"{lang} {path}".strip() if not path.startswith(("{", "[")) else lang


def _code(chunk: str) -> str:
    lines = chunk.split("\n")
    m = _FENCE.match(lines[0])
    indent = len(m.group(1)) if m else 0
    body = [ln[indent:] if ln[:indent].strip() == "" else ln for ln in lines[1:]]
    if body and body[-1].strip().strip("`~") == "":
        body = body[:-1]
    return "```" + _fence_info(m.group(3) if m else "") + "\n" + "\n".join(body).rstrip("\n") + "\n```"


# MDN's KumaScript: a cross-reference becomes its text, a badge its word, everything else (sidebars, live samples,
# the compatibility and specification tables, which MDN fills from data elsewhere) is left out
_KUMA = re.compile(r"\{\{\s*([A-Za-z][\w-]*)\s*(?:\((.*?)\))?\s*\}\}")
_KUMA_XREF = {"domxref", "cssxref", "jsxref", "glossary", "httpheader", "httpstatus", "httpmethod", "svgattr",
              "csp", "webextapiref", "htmlattrxref", "event", "domxref2", "permissionspolicy", "jsxref2"}  # fmt: skip
_KUMA_ELEMENT = {"htmlelement", "svgelement", "mathmlelement"}
_KUMA_BADGE = {"optional_inline": "(optional)", "readonlyinline": "(read-only)", "experimental_inline": "(experimental)",
               "deprecated_inline": "(deprecated)", "non-standard_inline": "(non-standard)",
               "securecontext_inline": "(secure context)"}  # fmt: skip
_ARG = re.compile(r"\"((?:[^\"\\]|\\.)*)\"|'((?:[^'\\]|\\.)*)'|([^,\s][^,]*)")


def _kuma_args(args: str) -> list[str]:
    return [(a or b or c).strip() for a, b, c in _ARG.findall(args or "")]


def kuma(text: str) -> str:
    def one(m: re.Match) -> str:
        name, args = m.group(1).lower(), _kuma_args(m.group(2) or "")
        if m.group(2) is None and m.group(0)[2:3].isspace():
            return m.group(0)  # `{{ name }}`: a template's variable (Django, Handlebars) in the text, not a macro
        if name in _KUMA_BADGE:
            return _KUMA_BADGE[name]
        if not args:
            return ""
        if name in _KUMA_ELEMENT:
            return f"`<{args[0]}>`"
        if name == "rfc":
            return f"RFC {args[0]}"
        if name in _KUMA_XREF:
            shown = args[1] if len(args) > 1 and args[1] and not args[1].isdigit() else args[0]
            shown = shown.replace("/", ".") if name in ("domxref", "jsxref") and shown == args[0] else shown
            return f"`{shown}`" if name in ("domxref", "jsxref", "cssxref", "httpheader", "svgattr", "webextapiref",
                                             "csp", "httpmethod") else shown  # fmt: skip
        return ""

    return _KUMA.sub(one, text)


def eloquent_blocks(src: str, chapters: dict[str, int]) -> str:
    """Eloquent JavaScript's own marks, on the whole chapter (its blocks may hold code): an epigraph keeps its words
    and their author, the printed book's blocks are kept and the interactive site's left out, hints are kept, and
    index, figure and id marks go. A link to another chapter takes that chapter's number."""

    def quote(m: re.Match) -> str:
        meta, body = m.group(1), m.group(2).strip()
        who = re.search(r'author:\s*"([^"]*)"', meta)
        title = re.search(r'title:\s*"([^"]*)"', meta)
        by = ", ".join(x.group(1) for x in (who, title) if x)
        return body + (f"\n\n— {by}" if by else "")

    src = re.sub(r"\{\{quote \{(.*?)\}\s*\n(.*?)\nquote\}\}", quote, src, flags=re.S)
    src = re.sub(r"\{\{if (\w+)\b(.*?)\bif\}\}", lambda m: m.group(2) if m.group(1) == "book" else "", src,
                 flags=re.S)  # fmt: skip
    src = re.sub(r"\{\{hint\b(.*?)\bhint\}\}", lambda m: m.group(1), src, flags=re.S)
    src = re.sub(r"(?m)^\{\{(?:index|indexsee|figure|id|meta|table)\b.*?\}\}\}?[ \t]*$\n?", "", src)
    src = re.sub(r"\{\{(?:index|indexsee|figure|id|meta|table)\b[^\n]*?\}\}\}?", "", src)

    def chapter(m: re.Match) -> str:
        n = chapters.get(m.group(2))
        return m.group(1).replace("?", str(n)) if n is not None else m.group(1)

    return re.sub(r"\[([^\]]*\?[^\]]*)\]\(([\w-]+)(?:#[^)]*)?\)", chapter, src)


def _prose(text: str, *, mdx: bool, mdn: bool, eloquent: bool) -> str:
    spans: list[str] = []

    def keep(m: re.Match) -> str:
        spans.append(m.group(0))
        return f"\x02{len(spans) - 1}\x03"

    t = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    t = re.sub(r"\{/\*.*?\*/\}", "", t, flags=re.S)
    if mdn:  # before the code spans are held, so the spans a macro writes (`<div>`) are held too
        t = kuma(t)
        # MDN's definition list: the term's line, then "- : " its meaning on the next; written as "term: meaning"
        t = re.sub(r"(?m)^([ \t]*- .*)\n[ \t]*- : ", r"\1: ", t)
        t = re.sub(r"(?m)^([ \t]*)- : ", r"\1", t)
    t = _CODE_SPAN.sub(keep, t)
    t = re.sub(r"(?is)<(script|style|svg)\b.*?</\1\s*>", "", t)
    if mdx:
        t = re.sub(r"(?ms)^import\s[^;]*?from\s+['\"][^'\"]+['\"];?[ \t]*$", "", t)
        t = re.sub(r"(?m)^import\s+['\"][^'\"]+['\"];?[ \t]*$", "", t)
        t = re.sub(r"(?ms)^export\s.*?(?=\n[ \t]*\n|\Z)", "", t)
    if eloquent:
        t = re.sub(r"\(\(\((.*?)\)\)\)", "", t, flags=re.S)
        t = re.sub(r"\(\((.*?)\)\)", r"\1", t, flags=re.S)
    t = _IMAGE.sub("", t)
    t = re.sub(r"<(https?://[^>\s]+)>", r"\1", t)
    t = _LINK.sub(r"\1", t)
    t = _REFLINK.sub(r"\1", t)
    t = _LINKDEF.sub("", t)
    t = re.sub(r"(?m)^(#{1,6}\s.*?)\s*\{#[^}]*\}\s*$", r"\1", t)
    t = re.sub(r"(?m)^(\s*>\s*)\[!(\w+)\]\s*$", lambda m: f"{m.group(1)}{m.group(2).capitalize()}:", t)
    t = re.sub(r"(?m)^[ \t]*:::+[ \t]*([\w-]+)?[ \t]*(.*)$",
               lambda m: "" if m.group(1) in (None, "code-group") else
               (m.group(2).strip().rstrip(":") or m.group(1).capitalize()) + ":", t)  # fmt: skip
    t = _TAG.sub("", t)
    t = html.unescape(t) if "&" in t else t
    t = re.sub(r"\x02(\d+)\x03", lambda m: spans[int(m.group(1))], t)
    return _unwrap(t)


def _unwrap(text: str) -> str:
    """A hard-wrapped paragraph or list item joined into one line; headings, list items, table rows and quotes kept
    line for line; runs of blank lines made one."""
    out: list[str] = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            if out and out[-1] != "":
                out.append("")
            continue
        prev = out[-1] if out else ""
        if prev and not _BLOCK_START.match(s) and not prev.lstrip().startswith(("#", "|", ">")) and \
                not line.startswith("    " * 2):  # fmt: skip
            out[-1] = prev.rstrip() + " " + s
        else:
            out.append(line.rstrip())
    return "\n".join(out).strip("\n")


def _drop_empty_sections(text: str) -> str:
    """A heading with nothing under it before the next heading of its level or above (MDN's specification and
    compatibility sections, which the site fills from data kept elsewhere) is left out."""
    lines = text.split("\n")
    keep = [True] * len(lines)
    in_code = False
    heads = []
    for i, ln in enumerate(lines):
        if ln.startswith("```"):
            in_code = not in_code
        if not in_code and re.match(r"#{1,6} ", ln):
            heads.append(i)
    for n, i in enumerate(heads):
        level = len(lines[i]) - len(lines[i].lstrip("#"))
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        nxt = lines[j] if j < len(lines) else ""
        if j >= len(lines) or (j in heads[n + 1 : n + 2] and len(nxt) - len(nxt.lstrip("#")) <= level):
            keep[i] = False
    return "\n".join(ln for ln, k in zip(lines, keep, strict=True) if k)


def md_text(src: str, *, mdx: bool = False, mdn: bool = False, eloquent: dict[str, int] | None = None) -> tuple[str, str]:
    """A Markdown (or MDX) page as (title, text): the text starts with the page's title as a `#` heading."""
    src = src.replace("\r\n", "\n")
    meta, body = _front_matter(src)
    if eloquent is not None:
        body = eloquent_blocks(body, eloquent)
    parts = []
    for is_code, chunk in _segments(body):
        parts.append(_code(chunk) if is_code else _prose(chunk, mdx=mdx, mdn=mdn, eloquent=eloquent is not None))
    text = _drop_empty_sections("\n\n".join(p.strip("\n") for p in parts if p.strip()))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    title = str(meta.get("title") or "").strip()
    first = re.match(r"#\s+(.+)", text)
    if not title and first:
        title = first.group(1).strip()
    if title and not (first and first.group(1).strip() == title):
        text = f"# {title}\n\n{text}"
    return title, text + "\n"


# ------------------------------------------------------------------------------------------------ volumes


def pack(pieces: list[str], target: int = TARGET_CHARS) -> list[list[str]]:
    """Pieces, in order, into volumes of about `target` characters (a piece is never cut)."""
    vols: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for p in pieces:
        if cur and size + len(p) > target:
            vols.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += len(p) + len(SEP)
    if cur:
        vols.append(cur)
    return vols


def split_long(text: str, target: int = TARGET_CHARS) -> list[str]:
    """One document longer than SPLIT_CHARS cut at its top headings into parts of about `target` (a part is a run of
    whole sections; a fenced block is never cut, since headings inside one are not read as headings)."""
    if len(text) <= SPLIT_CHARS:
        return [text]
    level = next((n for n in (2, 3, 4) if len(re.findall(rf"(?m)^{'#' * n} ", text)) >= 4), None)
    if level is None:
        return [text]
    sections, cur, in_code = [], [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("#" * level + " ") and cur:
            sections.append("\n".join(cur))
            cur = []
        cur.append(line)
    sections.append("\n".join(cur))
    parts, buf, size = [], [], 0
    for s in sections:
        if buf and size + len(s) > target:
            parts.append("\n".join(buf))
            buf, size = [], 0
        buf.append(s)
        size += len(s) + 1
    parts.append("\n".join(buf))
    return parts


def header(title: str, *, licence: str, licence_url: str, source: str, by: str, changes: str) -> str:
    lines = [title, f"Source: {source}", f"Licence: {licence}" + (f" ({licence_url})" if licence_url else "")]
    if by:
        lines.append(by)
    lines.append(f"Changes: {changes}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ the sources

CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/"
SOURCES: dict[str, dict] = {
    "tool-whatwg": {
        "prefix": "tc-whatwg-", "name": "WHATWG Living Standards", "authors": "WHATWG",
        "rights": "cc-by-4.0", "publisher": "WHATWG", "licence": "CC BY 4.0", "licence_url": CC_BY_4,
        "by": "Copyright © WHATWG (Apple, Google, Mozilla, Microsoft).",
    },
    "tool-ecma262": {
        "prefix": "tc-ecma262-", "name": "ECMA-262 (the JavaScript language)", "authors": "Ecma International TC39",
        "rights": "ecma-alternative-copyright", "publisher": "Ecma International (TC39)",
        "licence": "Ecma International's alternative copyright notice, which permits derivative works",
        "licence_url": "https://tc39.es/ecma262/#sec-copyright-and-software-license",
        "by": "This document includes material copied from or derived from ECMAScript® Language Specification "
              "(https://tc39.es/ecma262/). Copyright © Ecma International.",
    },
    "tool-w3c": {
        "prefix": "tc-w3c-", "name": "W3C technical reports (standards track)", "authors": "W3C",
        "rights": "w3c-software-and-document", "publisher": "W3C (World Wide Web Consortium)",
        "licence": "W3C Software and Document License", "licence_url": "https://www.w3.org/copyright/software-license-2023/",
        "by": "Copyright © World Wide Web Consortium; the report's own copyright paragraph follows its title.",
    },
    "tool-mdn": {
        "prefix": "tc-mdn-", "name": "MDN Web Docs (en-US)", "authors": "Mozilla Contributors",
        "rights": "cc-by-sa-2.5", "publisher": "Mozilla (MDN Web Docs)", "manifest": "MDN Web Docs (en-US)",
        "licence": "prose CC BY-SA 2.5, code samples CC0", "licence_url": "https://creativecommons.org/licenses/by-sa/2.5/",
        "by": "By Mozilla Contributors (https://developer.mozilla.org/en-US/docs/MDN/Community/Roles_teams).",
    },
    "tool-nodejs": {
        "prefix": "tc-nodejs-", "name": "Node.js API documentation", "authors": "Node.js contributors",
        "rights": "mit", "publisher": "OpenJS Foundation (Node.js)", "manifest": "Node.js API docs",
        "licence": "MIT", "licence_url": "https://github.com/nodejs/node/blob/main/LICENSE",
        "by": "Copyright Node.js contributors.",
    },
    "tool-react": {
        "prefix": "tc-react-", "name": "react.dev", "authors": "Meta Platforms and react.dev contributors",
        "rights": "cc-by-4.0", "publisher": "Meta Open Source (React)", "manifest": "react.dev",
        "licence": "CC BY 4.0", "licence_url": CC_BY_4, "by": "Copyright (c) Meta Platforms, Inc. and affiliates.",
    },
    "tool-v8": {
        "prefix": "tc-v8-", "name": "V8 blog, features and docs", "authors": "The V8 project authors",
        "rights": "cc-by-3.0", "publisher": "The V8 project (Google)", "manifest": "V8 blog and features",
        "licence": "prose CC BY 3.0, code samples BSD", "licence_url": "https://creativecommons.org/licenses/by/3.0/",
        "by": "By the V8 project authors; each post names its own.",
    },
    "tool-typescript": {
        "prefix": "tc-typescript-", "name": "TypeScript handbook (en)", "authors": "Microsoft and TypeScript contributors",
        "rights": "cc-by-4.0", "publisher": "Microsoft (TypeScript)", "manifest": "TypeScript handbook (en)",
        "licence": "CC BY 4.0", "licence_url": CC_BY_4, "by": "Copyright (c) Microsoft Corporation.",
    },
    "tool-vue": {
        "prefix": "tc-vue-", "name": "Vue docs", "authors": "Evan You and Vue contributors",
        "rights": "cc-by-4.0", "publisher": "Vue.js", "manifest": "Vue docs",
        "licence": "CC BY 4.0 (images excepted, and left out)", "licence_url": CC_BY_4,
        "by": "Copyright (c) Evan You and Vue contributors.",
    },
    "tool-svelte": {
        "prefix": "tc-svelte-", "name": "Svelte docs", "authors": "Svelte contributors",
        "rights": "mit", "publisher": "Svelte", "manifest": "Svelte docs",
        "licence": "MIT", "licence_url": "https://github.com/sveltejs/svelte/blob/main/LICENSE.md",
        "by": "Copyright (c) 2016-2026 Svelte Contributors.",
    },
    "tool-ui-sdk": {
        "prefix": "tc-ui-sdk-", "name": "UI SDK (docs and source, @ui-sdk/core@0.1.0-beta.16)",
        "authors": "Vercel and UI SDK contributors", "rights": "apache-2.0", "publisher": "Vercel Labs (UI SDK)",
        "licence": "Apache-2.0", "licence_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "by": "Copyright Vercel, Inc.",
    },
    "tool-shadcn": {
        "prefix": "tc-shadcn-", "name": "shadcn/ui (docs and new-york-v4 registry)", "authors": "shadcn",
        "rights": "mit", "publisher": "shadcn/ui", "licence": "MIT",
        "licence_url": "https://github.com/shadcn-ui/ui/blob/main/LICENSE.md", "by": "Copyright (c) 2023 shadcn.",
    },
    "tool-eloquent-js": {
        "prefix": "tc-eloquent-js-", "name": "Eloquent JavaScript, 4th edition", "authors": "Haverbeke, Marijn",
        "rights": "cc-by-nc-3.0", "publisher": "Marijn Haverbeke (eloquentjavascript.net)",
        "manifest": "Eloquent JavaScript",
        "licence": "CC BY-NC 3.0 (non-commercial; the code is MIT)",
        "licence_url": "https://creativecommons.org/licenses/by-nc/3.0/", "by": "By Marijn Haverbeke.",
    },
    "tool-arxiv-abstracts": {
        "prefix": "tc-arxiv-", "name": "arXiv cs abstracts", "authors": "arXiv authors (various)",
        "rights": "cc0-1.0", "publisher": "arXiv (Cornell University)",
        "licence": "CC0 1.0, arXiv's metadata, abstracts included",
        "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "by": "Each abstract is its paper's authors' own; papers licensed CC BY-NC-ND are left out.",
    },
    # the second web docs (28 November)
    "tool-webdev": {
        "prefix": "tc-webdev-", "name": "web.dev (archived repo)", "authors": "Google and web.dev contributors",
        "rights": "cc-by-3.0", "publisher": "Google (web.dev)", "manifest": "web.dev (archived repo)",
        "licence": "content CC BY 3.0, code samples Apache-2.0 (the repo's LICENSE)",
        "licence_url": "https://creativecommons.org/licenses/by/3.0/",
        "by": "By Google and the web.dev authors; each article names its own.",
    },
    "tool-chrome-dev": {
        "prefix": "tc-chromedev-", "name": "developer.chrome.com (archived repo)",
        "authors": "Google and Chrome for Developers contributors", "rights": "cc-by-sa-4.0",
        "publisher": "Google (Chrome for Developers)", "manifest": "developer.chrome.com (archived repo)",
        "licence": "content CC BY-SA 4.0, code samples Apache-2.0 (the repo's LICENSE)",
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "by": "By Google and the Chrome for Developers authors; each article names its own.",
    },
    "tool-w3c-notes": {
        "prefix": "tc-w3cnote-", "name": "W3C technical reports (Notes, Statements and Registries)", "authors": "W3C",
        "rights": "w3c-software-and-document", "publisher": "W3C (World Wide Web Consortium)",
        "licence": "W3C Software and Document License", "licence_url": "https://www.w3.org/copyright/software-license-2023/",
        "by": "Copyright © World Wide Web Consortium; the report's own copyright paragraph follows its title.",
    },
    "tool-github-docs": {
        "prefix": "tc-ghdocs-", "name": "GitHub Docs", "authors": "GitHub, Inc. and GitHub Docs contributors",
        "rights": "cc-by-4.0", "publisher": "GitHub (GitHub Docs)", "manifest": "GitHub Docs",
        "licence": "content CC BY 4.0, code MIT", "licence_url": CC_BY_4,
        "by": "Copyright (c) GitHub, Inc.",
    },
    "tool-python-docs": {
        "prefix": "tc-pydocs-", "name": "The Python documentation (3.15)", "authors": "Python Software Foundation",
        "rights": "psf-2.0", "publisher": "Python Software Foundation", "manifest": "Python documentation",
        "licence": "PSF License Version 2 (examples, recipes and code also Zero-Clause BSD)",
        "licence_url": "https://docs.python.org/3/license.html",
        "by": "Copyright © 2001 Python Software Foundation; All Rights Reserved.",
    },
    "tool-web-almanac": {
        "prefix": "tc-almanac-", "name": "The Web Almanac (HTTP Archive)", "authors": "HTTP Archive and Web Almanac authors",
        "rights": "apache-2.0", "publisher": "HTTP Archive (Web Almanac)", "manifest": "Web Almanac (en)",
        "licence": "Apache-2.0", "licence_url": "https://github.com/HTTPArchive/almanac.httparchive.org/blob/main/LICENSE",
        "by": "© Web Almanac (HTTP Archive); each chapter names its authors.",
    },
    "tool-deno": {
        "prefix": "tc-deno-", "name": "Deno docs", "authors": "The Deno authors",
        "rights": "mit", "publisher": "Deno Land", "manifest": "Deno docs",
        "licence": "MIT", "licence_url": "https://github.com/denoland/docs/blob/main/LICENSE",
        "by": "Copyright (c) 2018-2024 the Deno authors.",
    },
    "tool-bun": {
        "prefix": "tc-bun-", "name": "Bun docs", "authors": "Oven and Bun contributors",
        "rights": "mit", "publisher": "Oven (Bun)", "manifest": "Bun docs",
        "licence": "MIT", "licence_url": "https://github.com/oven-sh/bun/blob/main/LICENSE.md",
        "by": "Bun itself is MIT-licensed (the repo's LICENSE.md); by Oven and the Bun contributors.",
    },
    "tool-vite": {
        "prefix": "tc-vite-", "name": "Vite docs", "authors": "VoidZero and Vite contributors",
        "rights": "mit", "publisher": "Vite", "manifest": "Vite docs",
        "licence": "MIT", "licence_url": "https://github.com/vitejs/vite/blob/main/LICENSE",
        "by": "Copyright (c) 2019-present, VoidZero Inc. and Vite contributors.",
    },
    "tool-astro": {
        "prefix": "tc-astro-", "name": "Astro docs (en)", "authors": "withastro and Astro docs contributors",
        "rights": "mit", "publisher": "Astro", "manifest": "Astro docs (en)",
        "licence": "MIT", "licence_url": "https://github.com/withastro/docs/blob/main/LICENSE",
        "by": "Copyright (c) 2022 withastro.",
    },
    # the devices Edith is to run on (28 November): browser runtimes, Android, Apple's open tools, Linux and edge
    "tool-transformers-js": {
        "prefix": "tc-transformersjs-", "name": "Transformers.js docs", "authors": "Hugging Face and Transformers.js "
        "contributors", "rights": "apache-2.0", "publisher": "Hugging Face (Transformers.js)",
        "manifest": "transformers.js docs", "licence": "Apache-2.0",
        "licence_url": "https://github.com/huggingface/transformers.js/blob/main/LICENSE",
        "by": "Copyright Hugging Face, Inc. and the Transformers.js contributors.",
    },
    "tool-litert": {
        "prefix": "tc-litert-", "name": "LiteRT and TensorFlow Lite docs", "authors": "Google AI Edge and TensorFlow "
        "authors", "rights": "apache-2.0", "publisher": "Google AI Edge (LiteRT)", "manifest": "LiteRT docs",
        "licence": "Apache-2.0 (each repo's LICENSE)", "licence_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "by": "Copyright Google LLC and the TensorFlow and LiteRT authors.",
    },
    "tool-android": {
        "prefix": "tc-android-", "name": "Android developer docs (platform fundamentals)", "authors": "Google and the "
        "Android Open Source Project", "rights": "cc-by-2.5", "publisher": "Google (Android Developers)",
        "manifest": "Android developer docs",
        "licence": "documentation and code Apache-2.0, other content CC BY 2.5 (developer.android.com/license)",
        "licence_url": "https://developer.android.com/license",
        "by": "Portions of this page are reproduced from work created and shared by the Android Open Source Project "
              "and used according to terms described in the Creative Commons 2.5 Attribution License.",
    },
    "tool-swift": {
        "prefix": "tc-swift-", "name": "The Swift Programming Language and swift.org docs", "authors": "Apple Inc. and "
        "the Swift project authors", "rights": "apache-2.0", "publisher": "The Swift project (swift.org)",
        "manifest": "The Swift Programming Language",
        "licence": "Apache-2.0 with the Runtime Library Exception (swift-book); Apache-2.0 (swift-org-website)",
        "licence_url": "https://swift.org/LICENSE.txt",
        "by": "Copyright (c) 2014 - 2026 Apple Inc. and the Swift project authors.",
    },
    "tool-llama-cpp": {
        "prefix": "tc-llamacpp-", "name": "llama.cpp docs and the GGUF format", "authors": "The ggml authors",
        "rights": "mit", "publisher": "ggml.ai (ggml-org)", "manifest": "llama.cpp docs", "licence": "MIT",
        "licence_url": "https://github.com/ggml-org/llama.cpp/blob/master/LICENSE",
        "by": "Copyright (c) 2023-2026 The ggml authors.",
    },
    "tool-mlx": {
        "prefix": "tc-mlx-", "name": "MLX docs", "authors": "Apple Inc. and MLX contributors", "rights": "mit",
        "publisher": "ml-explore (MLX)", "manifest": "MLX docs", "licence": "MIT",
        "licence_url": "https://github.com/ml-explore/mlx/blob/main/LICENSE", "by": "Copyright © 2023 Apple Inc.",
    },
    "tool-coremltools": {
        "prefix": "tc-coremltools-", "name": "Core ML Tools guides", "authors": "Apple Inc. and coremltools "
        "contributors", "rights": "bsd-3-clause", "publisher": "Apple (coremltools, open source)",
        "manifest": "Core ML Tools guides", "licence": "BSD-3-Clause",
        "licence_url": "https://github.com/apple/coremltools/blob/main/LICENSE.txt",
        "by": "Copyright © 2020-2026, Apple Inc. All rights reserved (the BSD-3-Clause grant follows in LICENSE.txt).",
    },
    "tool-raspberry-pi": {
        "prefix": "tc-raspberrypi-", "name": "Raspberry Pi documentation", "authors": "Raspberry Pi Ltd",
        "rights": "cc-by-sa-4.0", "publisher": "Raspberry Pi Ltd", "manifest": "Raspberry Pi documentation",
        "licence": "CC BY-SA 4.0", "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "by": "Copyright © Raspberry Pi Ltd.",
    },
    "tool-ubuntu-desktop": {
        "prefix": "tc-ubuntudesktop-", "name": "Ubuntu Desktop documentation", "authors": "Canonical Ltd and "
        "contributors", "rights": "cc-by-sa-4.0", "publisher": "Canonical (Ubuntu)",
        "manifest": "Ubuntu Desktop documentation", "licence": "CC BY-SA 4.0",
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/", "by": "Copyright © Canonical Ltd.",
    },
    "tool-linux-docs": {
        "prefix": "tc-linuxdocs-", "name": "The Linux kernel's Documentation/", "authors": "The Linux kernel "
        "developers", "rights": "gpl-2.0", "publisher": "The Linux kernel (kernel.org)",
        "manifest": "Linux kernel Documentation",
        "licence": "GPL-2.0 (copyleft: the kernel's COPYING; a file's own SPDX line names any other)",
        "licence_url": "https://www.kernel.org/doc/html/latest/process/license-rules.html",
        "by": "By the Linux kernel developers; each file's own copyright lines are kept.",
    },
    "tool-man-pages": {
        "prefix": "tc-manpages-", "name": "The Linux man-pages project (permissive pages)", "authors": "The Linux "
        "man-pages project contributors", "rights": "permissive-per-page", "publisher": "The Linux man-pages project",
        "manifest": "Linux man-pages",
        "licence": "per page, each page's SPDX line (named above its text); only permissive ones are read",
        "licence_url": "https://www.kernel.org/doc/man-pages/licenses.html",
        "by": "By the Linux man-pages project's authors; each page's own copyright lines are kept in its source.",
    },
    "tool-arch-wiki": {
        "prefix": "tc-archwiki-", "name": "The Arch Wiki (English)", "authors": "ArchWiki contributors",
        "rights": "gfdl-1.3", "publisher": "Arch Linux (ArchWiki)", "manifest": "Arch Wiki (arch-wiki-docs)",
        "licence": "GNU FDL 1.3 or later", "licence_url": "https://www.gnu.org/licenses/fdl-1.3.html",
        "by": "By the ArchWiki contributors (https://wiki.archlinux.org/).",
    },
    "tool-debian-handbook": {
        "prefix": "tc-debianhandbook-", "name": "The Debian Administrator's Handbook", "authors": "Hertzog, Raphaël; "
        "Mas, Roland", "rights": "cc-by-sa-3.0", "publisher": "Debian (debian-handbook)",
        "manifest": "Debian Administrator's Handbook", "licence": "CC BY-SA 3.0 (or GPL-2.0+, at the reader's choice)",
        "licence_url": "https://creativecommons.org/licenses/by-sa/3.0/",
        "by": "Copyright © 2003-2022 Raphaël Hertzog, Roland Mas, Freexian SARL.",
    },
}

HTML_CHANGES = "converted from HTML to plain text by Nothing Up: markup, tables of contents, the term index and " \
               "images left out; no words changed"  # fmt: skip
MD_CHANGES = "converted from Markdown to plain text by Nothing Up: links' targets, images, HTML and site macros " \
             "left out, wrapped lines joined; no words changed"  # fmt: skip
CODE_CHANGES = "source files joined into one text by Nothing Up, each under a `// File:` line; no code changed"


def _book(key: str, ident: str, title: str, text: str, origin: str, year: int | None, extra: dict) -> BulkBook:
    s = SOURCES[key]
    return BulkBook(ident=safe_id(ident), title=title, authors=s["authors"], language="en", published=year,
                    origin=origin, text=text, extra=extra)  # fmt: skip


def _head(key: str, title: str, source: str, changes: str) -> str:
    s = SOURCES[key]
    return header(title, licence=s["licence"], licence_url=s["licence_url"], source=source, by=s["by"], changes=changes)


def _volumes(key: str, series: str, label: str, pieces: list[str], source: str, changes: str, year: int | None,
             extra: dict | None = None) -> list[BulkBook]:  # fmt: skip
    """A series of pieces packed into volumes, each with its header; one volume is titled without a number."""
    vols = pack(pieces)
    out = []
    for n, vol in enumerate(vols, 1):
        tail = f" · volume {n} of {len(vols)}" if len(vols) > 1 else ""
        title = f"{label}{tail} ({SNAPSHOT} snapshot)"
        text = SEP.join([_head(key, title, source, changes), *vol]) + "\n"
        out.append(_book(key, f"{series}-{n:03d}" if len(vols) > 1 else series, title, text, source, year,
                         {**(extra or {}), "pieces": len(vol)}))  # fmt: skip
    return out


def _repo_url(m: dict, sub: str = "") -> str:
    return f"https://github.com/{m['repo']}/tree/{m.get('commit') or m.get('ref')}/{sub}".rstrip("/")


# --- the specs


def whatwg_books() -> list[BulkBook]:
    folder = root() / "specs" / "whatwg"
    out = []
    for r in _jsonl(folder / "index.jsonl"):
        data = (folder / f"{r['key']}.html").read_bytes()
        if b"creativecommons.org/licenses/by/4.0" not in data:
            continue  # not the WHATWG's CC BY: Web Bluetooth and WebUSB (W3C Community CLA), the WebNFC stub
        title = f"WHATWG {r['title']} Living Standard"
        body = html_text(decode_html(data))
        full = f"{title} ({SNAPSHOT} snapshot)"
        for i, part in enumerate(split_long(body), 1):
            parts = len(split_long(body))
            t = full if parts == 1 else f"{title} · part {i} of {parts} ({SNAPSHOT} snapshot)"
            text = _head("tool-whatwg", t, r["url"], HTML_CHANGES) + "\n" + part
            out.append(_book("tool-whatwg", r["key"] if parts == 1 else f"{r['key']}-{i}", t, text, r["url"], 2026,
                             {"spec": r["key"]}))  # fmt: skip
    return out


def ecma262_books() -> list[BulkBook]:
    folder = root() / "specs" / "ecma262"
    data = (folder / "ecma-262.html").read_bytes()
    page = decode_html(data)
    m = re.search(r"<h1 class=title>(.*?)</h1>", page)
    name = re.sub(r"<[^>]+>", "", m.group(1)) if m else "ECMAScript Language Specification"
    title = f"ECMA-262: {html.unescape(name)} ({SNAPSHOT} snapshot)"
    body = html_text(page)
    text = _head("tool-ecma262", title, "https://tc39.es/ecma262/", HTML_CHANGES) + "\n" + body
    return [_book("tool-ecma262", "ecma-262", title, text, "https://tc39.es/ecma262/", 2026, {})]


W3C_TRACK = ("Standard", "Draft Standard", "Candidate Standard")
_W3C_DOC_LICENCE = re.compile(rb"Legal/copyright-documents|copyright/document-license")
_W3C_SD_LICENCE = re.compile(rb"copyright-software-and-document|copyright/software-license|Legal/2023/software-license")


def w3c_licence(data: bytes) -> str:
    """'in' when a report's own pages name the Software and Document License; 'document-license' when they name the
    W3C Document License, which grants no right to derivatives outside software; 'none' when they name neither."""
    if _W3C_DOC_LICENCE.search(data):
        return "document-license"
    return "in" if _W3C_SD_LICENCE.search(data) else "none"


def w3c_plan() -> tuple[list[dict], dict[str, int]]:
    """The standards-track reports this adapter reads, and a count of those it leaves out by why."""
    folder = root() / "specs" / "w3c"
    keep, out = [], {}
    for r in _jsonl(folder / "index.jsonl"):
        if r.get("maturity") not in W3C_TRACK:
            out[f"not standards track ({r.get('maturity') or 'none'})"] = out.get(
                f"not standards track ({r.get('maturity') or 'none'})", 0) + 1  # fmt: skip
            continue
        why = w3c_licence((folder / f"{r['key']}.html").read_bytes())
        if why != "in":
            out[f"licence: {why}"] = out.get(f"licence: {why}", 0) + 1
            continue
        keep.append(r)
    return keep, out


MIN_W3C_CHARS = 3000  # a multi-page report's cover alone (its chapters were not fetched)


W3C_STAGES = {"Standard": "W3C Recommendation", "Draft Standard": "W3C Draft",
              "Candidate Standard": "W3C Candidate Recommendation", "Note": "W3C Group Note",
              "Draft Note": "W3C Group Draft Note", "Draft Registry": "W3C Draft Registry",
              "Registry": "W3C Registry", "Statement": "W3C Statement"}  # fmt: skip


def w3c_notes_plan() -> tuple[list[dict], dict[str, int]]:
    """The reports off the standards track (Notes, Draft Notes, Statements, Registries) whose own pages name the
    Software and Document License, and a count of those left out by why (the Document License ones are held)."""
    folder = root() / "specs" / "w3c"
    keep, out = [], {}
    for r in _jsonl(folder / "index.jsonl"):
        if r.get("maturity") in W3C_TRACK or r.get("maturity") not in W3C_STAGES:
            continue
        why = w3c_licence((folder / f"{r['key']}.html").read_bytes())
        if why != "in":
            out[f"licence: {why}"] = out.get(f"licence: {why}", 0) + 1
            continue
        keep.append(r)
    return keep, out


def w3c_books() -> list[BulkBook]:
    return _w3c_report_books("tool-w3c", w3c_plan()[0])


def w3c_notes_books() -> list[BulkBook]:
    return _w3c_report_books("tool-w3c-notes", w3c_notes_plan()[0])


def _w3c_report_books(key: str, rows: list[dict]) -> list[BulkBook]:
    folder = root() / "specs" / "w3c"
    out = []
    for r in rows:
        body = html_text(decode_html((folder / f"{r['key']}.html").read_bytes()))
        if len(body) < MIN_W3C_CHARS:
            continue
        stage = W3C_STAGES[r["maturity"]]
        date = r.get("date") or ""
        year = int(date[:4]) if date[:4].isdigit() else None
        parts = split_long(body)
        for i, part in enumerate(parts, 1):
            num = f" · part {i} of {len(parts)}" if len(parts) > 1 else ""
            name = r["title"] if r["title"].startswith("W3C ") else f"W3C {r['title']}"
            title = f"{name}{num} ({stage}, {date})"
            text = _head(key, title, r["url"], HTML_CHANGES) + "\n" + part
            out.append(_book(key, r["key"] if len(parts) == 1 else f"{r['key']}-{i}", title, text, r["url"],
                             year, {"maturity": r["maturity"], "date": date}))  # fmt: skip
    return out


# --- the docs


def _docs_files(name: str, prefixes: list[str], pattern: str = r"\.(md|mdx|markdown)$") -> tuple[dict, Path, list[Path]]:
    m = fetch_manifest()[name]
    base = root() / m["path"]
    files = sorted(p for pre in prefixes for p in (base / pre).rglob("*") if p.is_file() and re.search(pattern, p.name))
    return m, base, files


def _md_pieces(files: list[Path], **kw) -> list[str]:
    out = []
    for p in files:
        _title, text = md_text(p.read_text(encoding="utf-8", errors="replace"), mdx=p.suffix == ".mdx", **kw)
        if len(text.strip()) > 40:
            out.append(text.rstrip("\n"))
    return out


MDN_LABELS = {"web": "Web", "api": "API", "javascript": "JavaScript", "css": "CSS", "http": "HTTP", "html": "HTML",
              "svg": "SVG", "webdriver": "WebDriver", "xml": "XML", "mathml": "MathML", "uri": "URI",
              "add-ons": "Add-ons", "learn_web_development": "Learn web development", "webassembly": "WebAssembly",
              "mdn": "About MDN", "mozilla": "Mozilla", "firefox": "Firefox", "glossary": "Glossary",
              "games": "Games", "related": "Related"}  # fmt: skip
MDN_MIN_SECTION = 1_000_000  # a smaller section is read with the others of its top folder
MDN_MIN_BOOK = 100_000  # a folder smaller than this (Mozilla's and Web's own index pages, Related) joins "other"


def mdn_books() -> list[BulkBook]:
    m, base, files = _docs_files("MDN Web Docs (en-US)", ["files/en-us"], r"\.md$")
    by: dict[str, list[Path]] = {}
    for p in files:
        parts = p.relative_to(base / "files/en-us").parts
        sec = "/".join(parts[:2]) if parts[0] in ("web", "mozilla") and len(parts) > 2 else parts[0]
        by.setdefault(sec, []).append(p)
    pieces = {sec: _md_pieces(ps, mdn=True) for sec, ps in sorted(by.items())}
    merged: dict[str, list[str]] = {}
    for sec, ps in pieces.items():
        top = sec.split("/")[0]
        key = sec if sum(map(len, ps)) >= MDN_MIN_SECTION or top not in ("web", "mozilla") else f"{top}/other"
        merged.setdefault(key, []).extend(ps)
    for sec in [s for s, ps in merged.items() if sum(map(len, ps)) < MDN_MIN_BOOK]:
        merged.setdefault("other", []).extend(merged.pop(sec))
    out = []
    for sec, ps in merged.items():
        label = "/".join(MDN_LABELS.get(x, x if x == "other" else x.replace("_", " ").capitalize())
                         for x in sec.split("/")) if sec != "other" else "other pages"  # fmt: skip
        out += _volumes("tool-mdn", sec.replace("/", "-").replace("_", "-"), f"MDN Web Docs (en-US) · {label}", ps,
                        _repo_url(m, "files/en-us"), MD_CHANGES, 2026, {"section": sec, "commit": m["commit"]})
    return out


def _docs_series(key: str, label: str, name: str, prefixes: list[str], series: str = "", **kw) -> list[BulkBook]:
    m, _base, files = _docs_files(name, prefixes)
    return _volumes(key, series or key.removeprefix("tool-"), label, _md_pieces(files, **kw),
                    _repo_url(m, prefixes[0] if len(prefixes) == 1 else ""), MD_CHANGES, 2026,
                    {"commit": m["commit"]})  # fmt: skip


def nodejs_books() -> list[BulkBook]:
    return _docs_series("tool-nodejs", "Node.js API documentation", "Node.js API docs", ["doc/api"], "api")


def react_books() -> list[BulkBook]:
    return _docs_series("tool-react", "react.dev: the React documentation", "react.dev", ["src/content"], "docs")


def v8_books() -> list[BulkBook]:
    return _docs_series("tool-v8", "V8: the blog, features and docs (v8.dev)", "V8 blog and features",
                        ["src/blog", "src/features", "src/docs"], "site")  # fmt: skip


def typescript_books() -> list[BulkBook]:
    return _docs_series("tool-typescript", "The TypeScript handbook and documentation (en)", "TypeScript handbook (en)",
                        ["packages/documentation/copy/en"], "handbook")  # fmt: skip


def vue_books() -> list[BulkBook]:
    return _docs_series("tool-vue", "The Vue documentation", "Vue docs", ["src"], "docs")


def svelte_books() -> list[BulkBook]:
    return _docs_series("tool-svelte", "The Svelte documentation", "Svelte docs", ["documentation/docs"], "docs")


def _code_pieces(base: Path, files: list[Path]) -> list[str]:
    out = []
    for p in files:
        code = p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").rstrip()
        if code:
            out.append(f"// File: {p.relative_to(base).as_posix()}\n{code}")
    return out


_CODE = r"\.(ts|tsx|js|jsx|mjs)$"
_TESTS = re.compile(r"(\.(test|spec)\.|__tests__/|/test/|\.d\.ts$)")
#: the UI SDK's docs are written once a framework; the frontend runs React, so the other four (the same pages for
#: Solid, Svelte, Vue and web components) are left out, as the inventory left out shadcn/ui's other bases
UI_SDK_DOCS = ["apps/docs/content/docs/agents", "apps/docs/content/docs/core", "apps/docs/content/docs/guides",
               "apps/docs/content/docs/react", "apps/docs/content/shared"]  # fmt: skip


def ui_sdk_books() -> list[BulkBook]:
    m, _b, files = _docs_files("UI SDK docs", UI_SDK_DOCS)
    out = _volumes("tool-ui-sdk", "docs", f"UI SDK documentation ({m['ref']}, React)", _md_pieces(files),
                   _repo_url(m, "apps/docs/content"), MD_CHANGES, 2026, {"commit": m["commit"]})
    for pkg in ("core", "react"):
        ms, base, files = _docs_files("UI SDK source (core, react)", [f"packages/{pkg}/src"], _CODE)
        files = [p for p in files if not _TESTS.search(p.relative_to(base).as_posix())]
        out += _volumes("tool-ui-sdk", f"source-{pkg}", f"UI SDK source: @ui-sdk/{pkg} ({ms['ref']})",
                        _code_pieces(base, files), _repo_url(ms, f"packages/{pkg}/src"), CODE_CHANGES, 2026,
                        {"commit": ms["commit"]})  # fmt: skip
    return out


def shadcn_books() -> list[BulkBook]:
    m, _b, files = _docs_files("shadcn/ui docs", ["apps/v4/content"])
    out = _volumes("tool-shadcn", "docs", "shadcn/ui documentation", _md_pieces(files),
                   _repo_url(m, "apps/v4/content"), MD_CHANGES, 2026, {"commit": m["commit"]})
    ms, base, files = _docs_files("shadcn/ui new-york-v4 components", ["apps/v4/registry/new-york-v4"], _CODE)
    files = [p for p in files if not _TESTS.search(p.relative_to(base).as_posix())]
    out += _volumes("tool-shadcn", "registry-new-york-v4", "shadcn/ui components: the new-york-v4 registry",
                    _code_pieces(base, files), _repo_url(ms, "apps/v4/registry/new-york-v4"), CODE_CHANGES, 2026,
                    {"commit": ms["commit"]})  # fmt: skip
    return out


def eloquent_books() -> list[BulkBook]:
    m = fetch_manifest()["Eloquent JavaScript"]
    base = root() / m["path"]
    files = sorted(base.glob("[0-9][0-9]_*.md"))
    chapters = {p.stem.split("_", 1)[1]: int(p.stem[:2]) for p in files}
    pieces = []
    for p in files:
        _t, text = md_text(p.read_text(encoding="utf-8"), eloquent=chapters)
        n = int(p.stem[:2])
        pieces.append((f"Chapter {n}\n\n" if n else "") + text.rstrip("\n"))
    title = f"Eloquent JavaScript, 4th edition, by Marijn Haverbeke ({SNAPSHOT} snapshot)"
    src = "https://eloquentjavascript.net/ (" + _repo_url(m) + ")"
    text = "\n\n".join([_head("tool-eloquent-js", title, src, MD_CHANGES), *pieces]) + "\n"
    return [_book("tool-eloquent-js", "4th-edition", title, text, "https://eloquentjavascript.net/", 2024,
                  {"commit": m["commit"], "chapters": len(pieces)})]  # fmt: skip


# --- the second web docs (28 November: Justin's "Yes" to growing The web's workings)

_TPL_TAG = re.compile(r"\{%-?\s*(.*?)\s*-?%\}", re.S)
_RAW = re.compile(r"\{%-?\s*raw\s*-?%\}(.*?)\{%-?\s*endraw\s*-?%\}", re.S)


def _hold_raw(src: str) -> tuple[str, list[str]]:
    """`{% raw %}` blocks set aside (their text is shown as written), to be put back by _put_raw."""
    held: list[str] = []

    def keep(m: re.Match) -> str:
        held.append(m.group(1))
        return f"\x04{len(held) - 1}\x05"

    return _RAW.sub(keep, src), held


def _put_raw(src: str, held: list[str]) -> str:
    return re.sub(r"\x04(\d+)\x05", lambda m: held[int(m.group(1))], src)


def _drop_blocks(src: str, names: tuple[str, ...]) -> str:
    """Paired template blocks left out with what they hold (innermost first): comments, loops, assignments."""
    alt = "|".join(names)
    pat = re.compile(rf"\{{%-?\s*({alt})\b(?:(?!\{{%-?\s*(?:{alt})\b).)*?\{{%-?\s*end\1\s*-?%\}}", re.S)
    for _ in range(20):
        src, n = pat.subn("", src)
        if not n:
            break
    return src


#: GitHub Docs' versions as docs.github.com shows a page by default (Free, Pro and Team: `fpt`); a feature flag
#: (data/features, not fetched) is read as on, as the default version mostly has it
_GH_OFF = {"ghes", "ghec", "ghae", "ghe", "enterprise-server", "enterprise-cloud"}


def gh_condition(cond: str) -> bool:
    toks = re.findall(r"[<>=!]=?|\(|\)|[^\s()<>=!]+", cond)
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in ("and", "or", "not", "(", ")"):
            out.append(t)
        elif i + 2 < len(toks) + 1 and i + 1 < len(toks) and toks[i + 1] in ("<", ">", "<=", ">=", "==", "!="):
            out.append("False")  # a GHES release comparison: not the default version
            i += 2
        else:
            out.append("False" if t.split("@")[0] in _GH_OFF else "True")
        i += 1
    expr = " ".join(out)
    if not re.fullmatch(r"(?:\s|True|False|and|or|not|\(|\))*", expr):
        return False
    try:
        return bool(eval(expr, {"__builtins__": {}}))  # noqa: S307 - only True, False, and, or, not and brackets
    except SyntaxError:
        return False


_IF = re.compile(r"\{%-?\s*(ifversion|if|unless)\s+(.*?)\s*-?%\}((?:(?!\{%-?\s*(?:ifversion|if|unless)\s).)*?)"
                 r"\{%-?\s*endif\s*-?%\}", re.S)  # fmt: skip
_BRANCH = re.compile(r"\{%-?\s*(elsif|else)\s*(.*?)\s*-?%\}", re.S)


def _gh_if(m: re.Match) -> str:
    kind, cond, body = m.group(1), m.group(2), m.group(3)
    branches, last, c = [], 0, cond
    for b in _BRANCH.finditer(body):
        branches.append((c, body[last : b.start()]))
        c = b.group(2) if b.group(1) == "elsif" else None
        last = b.end()
    branches.append((c, body[last:]))
    for n, (c, text) in enumerate(branches):
        if c is None:
            return text
        ok = gh_condition(c)
        if n == 0 and kind == "unless":
            ok = not ok
        if ok:
            return text
    return ""


class GitHubData:
    """GitHub Docs' data/: variables (YAML) and reusables (Markdown), read once."""

    def __init__(self, base: Path):
        import yaml

        self.base = base
        self.vars: dict = {}
        for p in sorted((base / "data" / "variables").glob("*.yml")):
            try:
                self.vars[p.stem] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001 - a file that will not read fills nothing
                self.vars[p.stem] = {}

    def titles(self) -> dict[str, str]:
        """Every page's path (and the paths it redirects from) to its title, for the site's `[AUTOTITLE](path)`
        links, which docs.github.com fills with the linked page's title."""
        if getattr(self, "_titles", None) is None:
            self._titles = {}
            for p in (self.base / "content").rglob("*.md"):
                meta, _ = _front_matter(p.read_text(encoding="utf-8", errors="replace"))
                title = _TPL_TAG.sub("", gh_liquid(str(meta.get("title") or ""), self, 5)).strip()
                if not title:
                    continue
                rel = "/" + p.relative_to(self.base / "content").with_suffix("").as_posix()
                rel = rel.removesuffix("/index") or "/"
                for path in [rel, *(meta.get("redirect_from") or [])]:
                    self._titles.setdefault(str(path).rstrip("/").lower(), title)
        return self._titles

    def autotitle(self, path: str) -> str:
        path = path.split("#")[0].split("?")[0].rstrip("/").lower()
        path = re.sub(r"^/(en/)?(enterprise-cloud@latest/|enterprise-server@[\w.]+/|free-pro-team@latest/)?", "/", path)
        return self.titles().get(path, "")

    def get(self, ref: str) -> str | None:
        parts = ref.split(".")
        if parts[0] == "variables":
            node = self.vars
            for k in parts[1:]:
                node = node.get(k) if isinstance(node, dict) else None
                if node is None:
                    return None
            return str(node).strip() if not isinstance(node, dict) else None
        if parts[0] == "reusables":
            p = self.base / "data" / "reusables" / ("/".join(parts[1:]) + ".md")
            return p.read_text(encoding="utf-8", errors="replace").strip("\n") if p.exists() else None
        return None


def gh_liquid(src: str, data: GitHubData, depth: int = 0) -> str:
    """GitHub Docs' Liquid rendered as docs.github.com renders it by default: data filled, versions chosen, the
    site's own tags (octicons, tabs, notes) dropped with their words kept."""
    src, raws = _hold_raw(src)
    src = _drop_blocks(src, ("comment", "for", "capture"))

    def fill(m: re.Match) -> str:
        got = data.get(m.group(1))
        return gh_liquid(got, data, depth + 1) if got is not None and depth < 6 else ""

    src = re.sub(r"\{%-?\s*data\s+([\w./-]+)\s*-?%\}", fill, src)
    for _ in range(40):
        src, n = _IF.subn(_gh_if, src)
        if not n:
            break
    src = _TPL_TAG.sub("", src)
    if depth == 0:
        src = re.sub(r"\[AUTOTITLE\]\(([^)\s]+)\)", lambda m: f"[{data.autotitle(m.group(1)) or 'AUTOTITLE'}]({m.group(1)})",
                     src)  # fmt: skip
    return _put_raw(src, raws)


def nunjucks(src: str, partials: Path | None = None, depth: int = 0) -> str:
    """web.dev's and developer.chrome.com's Nunjucks shortcodes: a Partial filled from _partials, every other tag
    (images, embeds, asides, columns) dropped with the words it holds kept."""
    src, raws = _hold_raw(src)
    src = re.sub(r"\{#.*?#\}", "", src, flags=re.S)
    src = _drop_blocks(src, ("set", "comment"))

    def partial(m: re.Match) -> str:
        if partials is None or depth > 2:
            return ""
        p = partials / m.group(1)
        if not p.exists():
            return ""
        _meta, body = _front_matter(p.read_text(encoding="utf-8", errors="replace"))
        return nunjucks(body, partials, depth + 1)

    src = re.sub(r"\{%-?\s*Partial\s+['\"]([^'\"]+)['\"].*?-?%\}", partial, src, flags=re.S)
    src = _TPL_TAG.sub("", src)
    return _put_raw(src, raws)


_JINJA_ARGS = re.compile(r"(\w+)\s*=\s*\"((?:[^\"\\]|\\.)*)\"")


def almanac_macros(src: str) -> str:
    """The Web Almanac's Jinja figure macros: a figure's caption and description kept as a paragraph."""

    def fig(m: re.Match) -> str:
        args = dict(_JINJA_ARGS.findall(m.group(2)))
        words = [args.get(k, "").replace('\\"', '"').strip() for k in ("caption", "description")]
        return "\n\n" + "\n\n".join(w for w in words if w) + "\n\n" if m.group(1) == "figure_markup" else words[0]

    src = re.sub(r"\{\{\s*(figure_markup|figure_link)\s*\((.*?)\)\s*\}\}", fig, src, flags=re.S)
    return re.sub(r"\{\{\s*\w+\s*\(.*?\)\s*\}\}", "", src, flags=re.S)


MIN_PAGE_CHARS = 200  # a landing page that is its title and a list of children only


def _rendered_pieces(files: list[Path], render, *, mdx: bool = False, lead: str = "") -> list[str]:
    """Each page rendered from its template, then read as Markdown; `lead` names a front-matter field (an intro or
    description) kept as the page's first paragraph."""
    out = []
    for p in files:
        src = render(p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n"))
        title, text = md_text(src, mdx=mdx or p.suffix == ".mdx")
        if lead:
            first = str(_front_matter(src)[0].get(lead) or "").strip()
            norm = " ".join(first.split())
            if first and norm[:120] not in " ".join(text[:3000].split()):  # a description that is not the opening
                _t, first = md_text(first)
                head, _, rest = text.partition("\n\n")
                text = f"{head}\n\n{first.strip()}\n\n{rest}" if head.startswith("# ") else f"{first.strip()}\n\n{text}"
        if len(text.strip()) - len(title) > MIN_PAGE_CHARS:
            out.append(text.rstrip("\n"))
    return out


def _grouped(key: str, series: str, label: str, groups: dict[str, list[str]], source: str, changes: str,
             year: int | None, extra: dict, min_group: int = MDN_MIN_SECTION) -> list[BulkBook]:  # fmt: skip
    """Groups of pieces (a site's sections) as volumes each; a group smaller than `min_group` joins 'other'."""
    merged: dict[str, list[str]] = {}
    for g, ps in groups.items():
        merged.setdefault(g if sum(map(len, ps)) >= min_group else "other", []).extend(ps)
    out = []
    for g, ps in merged.items():
        if not ps:
            continue
        name = "other sections" if g == "other" else g.replace("/", " / ").replace("-", " ").replace("_", " ")
        out += _volumes(key, f"{series}-{safe_id(g)}", f"{label} · {name}", ps, source, changes, year,
                        {**extra, "section": g})  # fmt: skip
    return out


def _by_section(base: Path, files: list[Path], depth: int = 1, deep: tuple[str, ...] = ()) -> dict[str, list[Path]]:
    """Files by their folder under `base`: the first `depth` folders, or two for a top folder named in `deep`."""
    by: dict[str, list[Path]] = {}
    for p in files:
        parts = p.relative_to(base).parts[:-1]
        n = 2 if parts and parts[0] in deep else depth
        by.setdefault("/".join(parts[:n]) or "top", []).append(p)
    return dict(sorted(by.items()))


WEBDEV_SKIP = {"authors", "tags", "404", "_partials", "meet-the-team"}


def _google_site(key: str, label: str, sub: str, deep: tuple[str, ...]) -> list[BulkBook]:
    m = fetch_manifest()[SOURCES[key]["manifest"]]
    base = root() / m["path"] / sub
    partials = base / "_partials"
    files = [p for p in sorted(base.rglob("*.md")) if not WEBDEV_SKIP.intersection(p.relative_to(base).parts)]
    groups = {g: _rendered_pieces(ps, lambda t: nunjucks(t, partials if partials.exists() else None),
                                  lead="description")
              for g, ps in _by_section(base, files, 1, deep).items()}  # fmt: skip
    changes = "rendered from its Nunjucks templates and converted from Markdown to plain text by Nothing Up: " \
              "images, embeds, links' targets and HTML left out, wrapped lines joined; no words changed"  # fmt: skip
    return _grouped(key, "site", label, groups, _repo_url(m, sub), changes, 2024, {"commit": m["commit"]})


def webdev_books() -> list[BulkBook]:
    return _google_site("tool-webdev", "web.dev (March 2024)", "src/site/content/en", ())


def chrome_dev_books() -> list[BulkBook]:
    return _google_site("tool-chrome-dev", "developer.chrome.com (March 2024)", "site/en", ("docs",))


def github_docs_books() -> list[BulkBook]:
    m = fetch_manifest()["GitHub Docs"]
    repo = root() / m["path"]
    base = repo / "content"
    data = GitHubData(repo)
    files = sorted(p for p in base.rglob("*.md") if p.name != "README.md")
    groups = {g: _rendered_pieces(ps, lambda t: gh_liquid(t, data), lead="intro")
              for g, ps in _by_section(base, files, 1).items()}  # fmt: skip
    changes = "rendered from its Liquid templates as docs.github.com shows the default (Free, Pro and Team) " \
              "version, data filled from data/, and converted from Markdown to plain text by Nothing Up: links' " \
              "targets, images and HTML left out, wrapped lines joined; no words changed"  # fmt: skip
    return _grouped("tool-github-docs", "docs", "GitHub Docs", groups, _repo_url(m, "content"), changes, 2026,
                    {"commit": m["commit"]})  # fmt: skip


_UNDERLINE = re.compile(r'^([*=\-~^"+#`.])\1{2,}$')
PY_SKIP = {"contents.txt", "whatsnew/changelog.txt"}  # the table of contents; the changelog's issue-number lines


def sphinx_text(text: str) -> str:
    """Sphinx's plain-text build with its underlined headings marked with #, by the order each underline first
    appears (as reStructuredText ranks them); everything else, indented code included, as written."""
    lines = text.replace("\r\n", "\n").split("\n")
    ranks: list[str] = []
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if ln.strip() and not ln.startswith(" ") and not _UNDERLINE.match(ln.strip()) and \
                _UNDERLINE.match(nxt) and abs(len(nxt) - len(ln.rstrip())) <= 2:  # fmt: skip
            ch = nxt[0]
            if ch not in ranks:
                ranks.append(ch)
            out.append("#" * min(6, ranks.index(ch) + 1) + " " + ln.strip())
            i += 2
            continue
        out.append(ln.rstrip())
        i += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def python_docs_books() -> list[BulkBook]:
    m = fetch_manifest()["Python documentation"]
    base = next((root() / m["path"]).glob("python-*-docs-text"))
    files = [p for p in sorted(base.rglob("*.txt")) if p.relative_to(base).as_posix() not in PY_SKIP]
    groups = {g: [sphinx_text(p.read_text(encoding="utf-8", errors="replace")).rstrip("\n") for p in ps]
              for g, ps in _by_section(base, files, 1).items()}  # fmt: skip
    version = base.name.split("-")[1]
    changes = "Sphinx's own plain-text build, its underlined headings marked with # by Nothing Up; no words changed"
    return _grouped("tool-python-docs", "docs", f"The Python {version} documentation", groups,
                    "https://docs.python.org/3/ (" + m["url"] + ")", changes, 2026, {})  # fmt: skip


def almanac_books() -> list[BulkBook]:
    m = fetch_manifest()["Web Almanac (en)"]
    base = root() / m["path"] / "src" / "content" / "en"
    out = []
    for year in sorted(d for d in base.iterdir() if d.is_dir() and d.name.isdigit()):
        pieces = []
        for p in sorted(year.glob("*.md")):
            src = p.read_text(encoding="utf-8", errors="replace")
            meta, _ = _front_matter(src)
            _t, text = md_text(almanac_macros(src))
            who = meta.get("authors") or []
            if who:
                head, _, rest = text.partition("\n\n")
                text = f"{head}\n\nAuthors: {', '.join(map(str, who))}\n\n{rest}"
            if len(text) > MIN_PAGE_CHARS:
                pieces.append(text.rstrip("\n"))
        out += _volumes("tool-web-almanac", year.name, f"The Web Almanac {year.name} (HTTP Archive)", pieces,
                        f"https://almanac.httparchive.org/en/{year.name}/ ({_repo_url(m, 'src/content/en/' + year.name)})",
                        MD_CHANGES, int(year.name), {"commit": m["commit"]})  # fmt: skip
    return out


def deno_books() -> list[BulkBook]:
    m = fetch_manifest()["Deno docs"]
    base = root() / m["path"]
    out = []
    for sec in ("runtime", "deploy", "examples", "sandbox", "subhosting"):
        files = sorted(p for p in (base / sec).rglob("*") if re.search(r"\.(md|mdx)$", p.name)
                       and "_components" not in p.parts)  # fmt: skip
        if sec == "examples":
            ps = _md_pieces(files)
            code = sorted((base / "examples" / "scripts").glob("*.ts"))
            out += _volumes("tool-deno", "examples", "Deno docs · tutorials and examples", ps, _repo_url(m, "examples"),
                            MD_CHANGES, 2026, {"commit": m["commit"]})  # fmt: skip
            out += _volumes("tool-deno", "by-example", "Deno by Example (the example scripts)",
                            _code_pieces(base, code), _repo_url(m, "examples/scripts"), CODE_CHANGES, 2026,
                            {"commit": m["commit"]})  # fmt: skip
            continue
        out += _volumes("tool-deno", sec, f"Deno docs · {sec}", _md_pieces(files), _repo_url(m, sec), MD_CHANGES,
                        2026, {"commit": m["commit"]})  # fmt: skip
    return [b for b in out if len(b.text) > 2000]


def bun_books() -> list[BulkBook]:
    m, _b, files = _docs_files("Bun docs", ["docs"], r"\.(md|mdx)$")
    files = [p for p in files if "snippets" not in p.parts and p.name != "README.md"]
    return _volumes("tool-bun", "docs", "The Bun documentation", _md_pieces(files), _repo_url(m, "docs"), MD_CHANGES,
                    2026, {"commit": m["commit"]})  # fmt: skip


def vite_books() -> list[BulkBook]:
    m, _b, files = _docs_files("Vite docs", ["docs"], r"\.md$")
    files = [p for p in files if ".vitepress" not in p.parts and "node_modules" not in p.parts]
    return _volumes("tool-vite", "docs", "The Vite documentation", _md_pieces(files), _repo_url(m, "docs"), MD_CHANGES,
                    2026, {"commit": m["commit"]})  # fmt: skip


def astro_books() -> list[BulkBook]:
    return _docs_series("tool-astro", "The Astro documentation (en)", "Astro docs (en)", ["src/content/docs/en"],
                        "docs")  # fmt: skip


# --- the devices (28 November): reStructuredText, AsciiDoc, man pages and saved HTML, read mechanically

_RST_HEAD = re.compile(r'^([=\-~^"`#*+.:\'_])\1{2,}\s*$')
_RST_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+([\w:-]+)::\s*(.*)$")
_RST_CODE = {"code-block", "code", "sourcecode", "highlight-code", "prompt"}
#: directives whose body is generated elsewhere or is not text (the API pages autodoc fills, images, the tree)
_RST_DROP = {"toctree", "image", "figure", "raw", "include", "literalinclude", "kernel-doc", "kernel-include",
             "kernel-abi", "kernel-feat", "automodule", "autoclass", "autofunction", "automethod", "autosummary",
             "autodata", "autoattribute", "currentmodule", "module", "contents", "index", "only", "tabularcolumns",
             "cssclass", "rst-class", "highlight", "default-role", "role", "graphviz", "uml", "math", "csv-table",
             "list-table", "sectionauthor", "meta", "c:namespace", "c:namespace-push", "c:namespace-pop",
             "include-file", "maintainers-include", "kfigure", "kernel-figure", "kernel-render"}  # fmt: skip
_RST_ROLE = re.compile(r":(?:[\w-]+:)?([\w-]+):`([^`]+)`")
_RST_CODE_ROLES = {"func", "meth", "class", "attr", "data", "obj", "mod", "exc", "const", "macro", "type",
                   "member", "var", "envvar", "file", "command", "program", "option", "samp", "code", "kbd",
                   "struct", "enum", "union", "expr", "texpr", "c", "cpp"}  # fmt: skip


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _block(lines: list[str], i: int, base: int) -> tuple[list[str], int]:
    """The lines indented past `base` from line i on (blank lines inside kept), and the index after them."""
    j = i
    while j < len(lines) and (not lines[j].strip() or _indent(lines[j].expandtabs(8)) > base):
        j += 1
    while j > i and not lines[j - 1].strip():
        j -= 1
    body = [ln.expandtabs(8) for ln in lines[i:j]]
    cut = min((_indent(ln) for ln in body if ln.strip()), default=0)
    return [ln[cut:] for ln in body], j


def _rst_inline(t: str) -> str:
    def role(m: re.Match) -> str:
        name, text = m.group(1), m.group(2)
        shown = re.sub(r"\s*<[^>]*>$", "", text).lstrip("~!") or text
        if name in ("ref", "doc", "term", "numref", "abbr", "pep", "rfc"):
            return f"RFC {shown}" if name == "rfc" else f"PEP {shown}" if name == "pep" else shown
        return f"`{shown}`" if name in _RST_CODE_ROLES else shown

    t = _RST_ROLE.sub(role, t)
    t = re.sub(r"``(.+?)``", r"`\1`", t)
    t = re.sub(r"`([^`<]+?)\s*<[^>]+>`__?", r"\1", t)
    t = re.sub(r"`([^`]+)`__?", r"\1", t)
    t = re.sub(r"\[#?\w*\]_", "", t)
    return t


def rst_text(src: str) -> str:
    """A reStructuredText page as Markdown-ish text: underlined (and overlined) headings marked with # by the order
    each underline first appears, literal blocks and code directives fenced, notes kept as text, and the
    directives whose body is generated elsewhere (autodoc, kernel-doc, the toctree, images) left out."""
    lines = src.replace("\r\n", "\n").replace("\t", "        ").split("\n")
    ranks: list[str] = []
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # an overlined heading: ====, title, ====
        if _RST_HEAD.match(s) and i + 2 < len(lines) and lines[i + 1].strip() and \
                _RST_HEAD.match(lines[i + 2].strip()) and lines[i + 2].strip()[0] == s[0]:  # fmt: skip
            key = "o" + s[0]
            ranks.append(key) if key not in ranks else None
            out += ["", "#" * min(6, ranks.index(key) + 1) + " " + _rst_inline(lines[i + 1].strip()), ""]
            i += 3
            continue
        if s and not _RST_HEAD.match(s) and _indent(ln) == 0 and _RST_HEAD.match(nxt.strip() or "x") and \
                len(nxt.strip()) >= min(len(s), 3):  # fmt: skip
            key = nxt.strip()[0]
            ranks.append(key) if key not in ranks else None
            out += ["", "#" * min(6, ranks.index(key) + 1) + " " + _rst_inline(s), ""]
            i += 2
            continue
        m = _RST_DIRECTIVE.match(ln)
        if m:
            base, name, arg = len(m.group(1)), m.group(2).lower(), m.group(3).strip()
            body, j = _block(lines, i + 1, base)
            while body and re.match(r"^:[\w -]+:", body[0]):  # the directive's options
                body = body[1:]
            body = body[1:] if body and not body[0].strip() else body
            pad = " " * base
            if name in _RST_CODE:
                out += ["", pad + "```" + (arg.split()[0] if arg else ""), *(pad + b for b in body), pad + "```", ""]
            elif name in _RST_DROP or name.startswith("auto"):
                pass
            elif name in ("note", "warning", "tip", "important", "caution", "attention", "hint", "danger", "error",
                          "seealso", "admonition", "deprecated", "versionadded", "versionchanged", "todo"):  # fmt: skip
                label = arg if name == "admonition" else name.capitalize() + (f" {arg}" if arg else "")
                out += ["", pad + label + ":", *(pad + _rst_inline(b) for b in body), ""]
            else:
                if arg and name not in ("_",):
                    out += ["", pad + _rst_inline(arg)]
                out += ["", *(pad + _rst_inline(b) for b in body), ""]
            i = j
            continue
        if s.startswith(".. "):  # a comment, a target, a substitution: left out with its indented lines
            _b, i = _block(lines, i + 1, _indent(ln))
            continue
        if s == "..":
            i += 1
            continue
        if s.endswith("::") and not s.startswith(".."):  # a paragraph that introduces a literal block
            lead = s[:-2].rstrip()
            out.append(" " * _indent(ln) + _rst_inline(lead + (":" if lead and not lead.endswith(":") else "")))
            k = i + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k < len(lines) and _indent(lines[k]) > _indent(ln):
                body, j = _block(lines, k, _indent(ln))
                pad = " " * _indent(ln)
                out += ["", pad + "```", *(pad + b for b in body), pad + "```", ""]
                i = j
                continue
            i += 1
            continue
        if _RST_HEAD.match(s) and len(s) > 3:  # a transition line
            i += 1
            continue
        out.append(_rst_inline(ln.rstrip()))
        i += 1
    md = "\n".join(out)
    parts = [chunk if code else _unwrap(chunk) for code, chunk in _segments(md)]
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(p.strip("\n") for p in parts if p.strip())).strip() + "\n"


_ADOC_ATTR = re.compile(r"^:([\w-]+):\s*(.*)$")
_ADOC_DELIM = {"----": "code", "....": "code", "====": "keep", "****": "keep", "____": "keep", "--": "keep",
               "++++": "drop", "////": "drop", "|===": "table"}  # fmt: skip


def _adoc_inline(t: str, attrs: dict[str, str]) -> str:
    t = re.sub(r"\{([\w-]+)\}", lambda m: attrs.get(m.group(1), m.group(0)), t)
    t = re.sub(r"(?:link:|xref:)([^\s\[]+)\[([^\]]*)\]", lambda m: m.group(2).split(",")[0].strip('"') or m.group(1), t)
    t = re.sub(r"\b(https?://[^\s\[]+)\[([^\]]*)\]", lambda m: m.group(2).split(",")[0].strip('"') or m.group(1), t)
    t = re.sub(r"<<([^,>]+),\s*([^>]+)>>", r"\2", t)
    t = re.sub(r"<<([^>]+)>>", lambda m: m.group(1).split("#")[-1].replace("_", " ").replace("-", " ").strip(), t)
    t = re.sub(r"(?:image|kbd|btn|menu|footnote|anchor):[^\s\[]*\[([^\]]*)\]", r"\1", t)
    t = re.sub(r"\[\[[^\]]*\]\]", "", t)
    t = re.sub(r"\+\+\+(.*?)\+\+\+", r"\1", t)
    return t


def adoc_text(src: str) -> str:
    """An AsciiDoc page as Markdown-ish text: `=` headings as #, listing and literal blocks fenced (with the
    language their [source] line names), tables as | rows, includes, images, attributes and passthrough HTML left
    out, attributes defined in the page filled in."""
    attrs: dict[str, str] = {}
    out: list[str] = []
    lang = ""
    lines = src.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()
        m = _ADOC_ATTR.match(s)
        if m:
            attrs[m.group(1)] = m.group(2)
            i += 1
            continue
        if s.startswith(("include::", "image::", "video::", "toc::", "ifdef::", "ifndef::", "endif::", "ifeval::")) \
                or (s.startswith("//") and not s.startswith("////")):  # fmt: skip
            i += 1
            continue
        if re.match(r"^\[.*\]$", s):
            src_m = re.match(r"^\[(?:source|listing)(?:,\s*([\w+#-]+))?.*\]$", s)
            lang = (src_m.group(1) or "") if src_m else lang
            i += 1
            continue
        if s in _ADOC_DELIM or (re.fullmatch(r"(-{4,}|\.{4,}|={4,}|\*{4,}|_{4,}|\+{4,}|/{4,})", s)):
            kind = _ADOC_DELIM.get(s) or _ADOC_DELIM.get(s[:4], "keep")
            j = i + 1
            while j < len(lines) and lines[j].strip() != s:
                j += 1
            body = lines[i + 1 : j]
            if kind == "code":
                out += ["", "```" + lang, *[b.rstrip() for b in body], "```", ""]
            elif kind == "table":
                row: list[str] = []
                for b in body:
                    if not b.strip():
                        if row:
                            out.append("| " + " | ".join(row) + " |")
                            row = []
                        continue
                    row += [_adoc_inline(c.strip(), attrs) for c in b.split("|")[1:]]
                if row:
                    out.append("| " + " | ".join(row) + " |")
                out.append("")
            elif kind == "keep":
                out.append(adoc_text("\n".join(f":{k}: {v}" for k, v in attrs.items()) + "\n" + "\n".join(body)))
            lang = ""
            i = j + 1
            continue
        h = re.match(r"^(={1,6})\s+(.+)$", s)
        if h:
            out += ["", "#" * len(h.group(1)) + " " + _adoc_inline(h.group(2), attrs), ""]
            i += 1
            continue
        if s == "+":  # a list continuation
            i += 1
            continue
        if re.match(r"^\.[A-Za-z0-9`*_]", s):  # a block's title: its words, as a line of their own
            out += ["", _adoc_inline(s[1:], attrs), ""]
            i += 1
            continue
        s2 = re.sub(r"^(\*+|\.+|-)\s+", lambda m: "  " * (len(m.group(1)) - 1) + ("- " if m.group(1)[0] != "." else "1. "),
                    ln)  # fmt: skip
        out.append(_adoc_inline(s2, attrs))
        i += 1
    md = "\n".join(out)
    parts = [chunk if code else _unwrap(chunk) for code, chunk in _segments(md)]
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(p.strip("\n") for p in parts if p.strip())).strip() + "\n"


#: man pages whose own SPDX line names a permissive licence (no share-alike): read; the copyleft ones are not
MAN_PERMISSIVE = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "BSD-4-Clause", "BSD-4-Clause-UC", "ISC",
                  "Linux-man-pages-1-para", "Spencer-94", "Spencer-86", "public-domain", "0BSD"}  # fmt: skip
#: share-alike or GPL pages (the Linux-man-pages-copyleft family asks a modified page to carry the same notice):
#: left out by Justin's "take the permissive ones"
MAN_COPYLEFT = re.compile(r"^(GPL|LGPL|Linux-man-pages-copyleft|FSFAP|GFDL)")
_SPDX = re.compile(r"SPDX-License-Identifier:\s*(.+)")


def man_licence(src: str) -> str:
    m = _SPDX.search(src[:4000])
    return m.group(1).strip() if m else ""


def man_permissive(spdx: str) -> bool:
    """Every licence in an SPDX expression permissive (an OR is permissive when one of its sides is)."""
    if not spdx:
        return False
    for alt in re.split(r"\s+OR\s+", spdx.strip("() ")):
        ids = [x.strip("() ") for x in re.split(r"\s+AND\s+", alt)]
        if all(x in MAN_PERMISSIVE and not MAN_COPYLEFT.match(x) for x in ids):
            return True
    return False


def man_text(path: Path) -> str:
    """A man page through mandoc's HTML output, read as any HTML page (the page's own NAME, SYNOPSIS ... sections
    as headings, its examples as fenced code), its title line first."""
    import subprocess

    r = subprocess.run(["mandoc", "-T", "html", "-O", "fragment", str(path)], capture_output=True, timeout=60)
    text = html_text(r.stdout.decode("utf-8", "replace"))
    return f"# {path.name}\n\n{text}"


def _between(page: str, start: str, ends: tuple[str, ...]) -> str:
    """The part of a saved page from the first `start` marker to the first of `ends` after it (the whole page when
    the marker is missing)."""
    a = page.find(start)
    if a < 0:
        return page
    b = min((x for x in (page.find(e, a) for e in ends) if x > 0), default=len(page))
    return page[a:b]


def _held_html(key: str, label: str, series: str, files: list[tuple[str, str]], source: str, start: str,
               ends: tuple[str, ...], year: int | None, extra: dict, min_group: int = MDN_MIN_SECTION) -> list[BulkBook]:
    """Saved HTML pages (group, path) as text, the article between `start` and `ends`, grouped into volumes."""
    groups: dict[str, list[str]] = {}
    for group, p in files:
        part = _between(decode_html(Path(p).read_bytes()), start, ends)
        part = re.sub(r'(?s)^<ul class="docnav top">.*?</ul>', "", part)  # the Debian book's Prev/Next bar
        text = re.sub(r"[ \t]*Stay organized with collections\s+Save and categorize content based on your "
                      r"preferences\.", "", html_text(part))  # Google's devsite bookmark button  # fmt: skip
        if len(text) > MIN_PAGE_CHARS:
            groups.setdefault(group, []).append(text.rstrip("\n"))
    return _grouped(key, series, label, dict(sorted(groups.items())), source, HTML_CHANGES, year, extra, min_group)


def transformers_js_books() -> list[BulkBook]:
    return _docs_series("tool-transformers-js", "Transformers.js documentation", "transformers.js docs",
                        ["packages/transformers/docs"], "docs")  # fmt: skip


def litert_books() -> list[BulkBook]:
    m, base, files = _docs_files("LiteRT docs", ["docs"], r"\.md$")
    root_md = sorted(p for p in base.glob("*.md") if p.name not in ("CODE_OF_CONDUCT.md", "SECURITY.md"))
    out = _volumes("tool-litert", "litert", "LiteRT documentation (google-ai-edge/LiteRT)", _md_pieces(root_md + files),
                   _repo_url(m, "docs"), MD_CHANGES, 2026, {"commit": m["commit"]})  # fmt: skip
    mt, base, files = _docs_files("TensorFlow Lite guide (g3doc)", ["tensorflow/lite/g3doc"], r"\.md$")
    files = [p for p in files if "api_docs" not in p.relative_to(base).parts]
    out += _volumes("tool-litert", "tflite-guide", "TensorFlow Lite guide (tensorflow/lite/g3doc)", _md_pieces(files),
                    _repo_url(mt, "tensorflow/lite/g3doc"), MD_CHANGES, 2026, {"commit": mt["commit"]})  # fmt: skip
    return out


def _docc(src: str) -> str:
    """DocC's own marks before the Markdown is read: `<doc:Page#anchor>` as the page's words, ``Symbol`` as code,
    @-directives' lines left out."""
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)  # the book's hidden test listings

    def prose(t: str) -> str:
        t = re.sub(r"<doc:([\w-]+)(?:#([\w-]+))?>", lambda m: re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.group(2) or
                   m.group(1)).replace("-", " "), t)  # fmt: skip
        t = re.sub(r"(?<!`)``([^`\n]+)``(?!`)", r"`\1`", t)
        return re.sub(r"(?m)^\s*@\w+(\s*\{[^}\n]*\}|\([^)\n]*\))?\s*\{?\s*$|^\s*\}\s*$", "", t)

    return "\n".join(chunk if code else prose(chunk) for code, chunk in _segments(src))


def swift_books() -> list[BulkBook]:
    m, base, files = _docs_files("The Swift Programming Language", ["TSPL.docc"], r"\.md$")
    pieces = []
    for p in files:
        _t, text = md_text(_docc(p.read_text(encoding="utf-8", errors="replace")))
        if len(text.strip()) > 40:
            pieces.append(text.rstrip("\n"))
    out = _volumes("tool-swift", "tspl", "The Swift Programming Language (swift-book)", pieces,
                   _repo_url(m, "TSPL.docc"), MD_CHANGES, 2026, {"commit": m["commit"]})  # fmt: skip
    out += _docs_series("tool-swift", "swift.org documentation", "swift.org documentation", ["documentation"],
                        "swift-org")  # fmt: skip
    return out


def llama_cpp_books() -> list[BulkBook]:
    m, base, files = _docs_files("llama.cpp docs", ["docs", "tools"], r"\.md$")
    files = sorted(set(files) | ({base / "README.md"} if (base / "README.md").exists() else set()))
    out = _volumes("tool-llama-cpp", "llama-cpp", "llama.cpp documentation (docs, tools and README)",
                   _md_pieces(files), _repo_url(m), MD_CHANGES, 2026, {"commit": m["commit"]})  # fmt: skip
    out += _docs_series("tool-llama-cpp", "ggml documentation: the GGUF file format", "ggml docs (GGUF)", ["docs"],
                        "ggml-gguf")  # fmt: skip
    return out


def _rst_pieces(files: list[Path]) -> list[str]:
    out = []
    for p in files:
        text = rst_text(p.read_text(encoding="utf-8", errors="replace"))
        if len(text.strip()) > MIN_PAGE_CHARS:
            out.append(text.rstrip("\n"))
    return out


def mlx_books() -> list[BulkBook]:
    m, base, files = _docs_files("MLX docs", ["docs/src"], r"\.(rst|md)$")
    files = [p for p in files if "_autosummary" not in p.parts and "_templates" not in p.parts]
    pieces = _rst_pieces([p for p in files if p.suffix == ".rst"]) + _md_pieces([p for p in files if p.suffix == ".md"])
    return _volumes("tool-mlx", "docs", "MLX documentation (ml-explore/mlx)", pieces, _repo_url(m, "docs/src"),
                    "converted from reStructuredText and Markdown to plain text by Nothing Up: directives filled from "
                    "the source (the API reference), images and links' targets left out; no words changed", 2026,
                    {"commit": m["commit"]})  # fmt: skip


def coremltools_books() -> list[BulkBook]:
    m, _b, files = _docs_files("Core ML Tools guides", ["docs-guides/source"], r"\.md$")
    return _volumes("tool-coremltools", "guides", "Core ML Tools guides (apple/coremltools)", _myst_pieces(files),
                    _repo_url(m, "docs-guides/source"), MD_CHANGES, 2026, {"commit": m["commit"]})  # fmt: skip


def raspberry_pi_books() -> list[BulkBook]:
    m = fetch_manifest()["Raspberry Pi documentation"]
    base = root() / m["path"] / "documentation" / "asciidoc"
    files = sorted(base.rglob("*.adoc"))
    groups: dict[str, list[str]] = {}
    for g, ps in _by_section(base, files, 1).items():
        for p in ps:
            text = adoc_text(p.read_text(encoding="utf-8", errors="replace"))
            if len(text) > MIN_PAGE_CHARS:
                groups.setdefault(g, []).append(text.rstrip("\n"))
    changes = "converted from AsciiDoc to plain text by Nothing Up: includes, images, attributes and links' targets " \
              "left out, wrapped lines joined; no words changed"  # fmt: skip
    return _grouped("tool-raspberry-pi", "docs", "Raspberry Pi documentation", groups,
                    _repo_url(m, "documentation/asciidoc"), changes, 2026, {"commit": m["commit"]}, 300_000)


def myst(src: str) -> str:
    """MyST's own marks before the Markdown is read: a ```{directive} block's `:option:` lines left out (a
    toctree's or an image's whole block too), `{role}`text`` as `text`, `(label)=` targets left out."""
    out = []
    for code, chunk in _segments(src):
        if code:
            lines = chunk.split("\n")
            d = re.match(r"^\s*(`{3,}|~{3,})\{([\w-]+)\}", lines[0])
            if d:
                if d.group(2) in ("toctree", "image", "figure", "include", "raw", "only"):
                    continue
                body = lines[1:]
                while body and re.match(r"^\s*:[\w-]+:", body[0]):
                    body = body[1:]
                lang = {"terminal": "console", "code-block": "", "code": ""}.get(d.group(2))
                if lang is None:  # a note, a tip, a tab: its text, read as prose
                    out.append("\n".join(body[:-1]))
                    continue
                chunk = "\n".join([d.group(1) + lang, *body])
            out.append(chunk)
        else:
            t = re.sub(r"\{[\w:-]+\}`([^`]*)`", lambda m: f"`{re.sub(r'\s*<[^>]*>$', '', m.group(1))}`", chunk)
            out.append(re.sub(r"(?m)^\([\w-]+\)=\s*$", "", t))
    return "\n".join(out)


def _myst_pieces(files: list[Path]) -> list[str]:
    out = []
    for p in files:
        _t, text = md_text(myst(p.read_text(encoding="utf-8", errors="replace")))
        if len(text.strip()) > MIN_PAGE_CHARS:
            out.append(text.rstrip("\n"))
    return out


def ubuntu_desktop_books() -> list[BulkBook]:
    m, base, files = _docs_files("Ubuntu Desktop documentation", ["docs"], r"\.(md|rst)$")
    files = [p for p in files if not {"_static", "_templates", "reuse", ".sphinx"}.intersection(p.parts)]
    pieces = _myst_pieces([p for p in files if p.suffix == ".md"]) + _rst_pieces([p for p in files if p.suffix == ".rst"])
    return _volumes("tool-ubuntu-desktop", "docs", "Ubuntu Desktop documentation", pieces, _repo_url(m, "docs"),
                    MD_CHANGES, 2026, {"commit": m["commit"]})  # fmt: skip


#: the kernel's Documentation/: English only, and not the generated or machine-read parts (the ABI files, the
#: devicetree bindings' schemas, Sphinx's own extensions)
LINUX_SKIP = {"translations", "output", "sphinx", "sphinx-static", "sphinx-includes", "ABI", "devicetree", "netlink"}


def linux_docs_books() -> list[BulkBook]:
    m = fetch_manifest()["Linux kernel Documentation"]
    base = root() / m["path"] / "Documentation"
    files = [p for p in sorted(base.rglob("*")) if p.is_file() and p.suffix in (".rst", ".txt")
             and not LINUX_SKIP.intersection(p.relative_to(base).parts)]  # fmt: skip
    groups: dict[str, list[str]] = {}
    for g, ps in _by_section(base, files, 1).items():
        for p in ps:
            raw = p.read_text(encoding="utf-8", errors="replace")
            text = rst_text(raw) if p.suffix == ".rst" else raw.strip() + "\n"
            if len(text) > MIN_PAGE_CHARS:
                rel = p.relative_to(base).as_posix()
                groups.setdefault(g, []).append(f"// File: Documentation/{rel}\n{text.rstrip()}")
    changes = "converted from reStructuredText to plain text by Nothing Up (plain .txt files as written): " \
              "kernel-doc and other directives filled from the source, images and the toctree left out; no words " \
              "changed"  # fmt: skip
    return _grouped("tool-linux-docs", "doc", "The Linux kernel's Documentation", groups,
                    _repo_url(m, "Documentation"), changes, 2026, {"commit": m["commit"]})  # fmt: skip


def man_pages_plan() -> tuple[list[tuple[str, Path, str]], dict[str, int]]:
    """Every page of the man-pages tarball: (section, path, SPDX) for the permissive ones, and the others counted
    by their licence. A page that is only a `.so` link to another is left out."""
    m = fetch_manifest()["Linux man-pages"]
    base = next((root() / m["path"]).glob("man-pages-*"))
    keep, held = [], {}
    for p in sorted(base.glob("man/man*/*")):
        if not p.is_file():
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        if src.lstrip().startswith(".so ") or len(src) < 300:
            continue
        spdx = man_licence(src)
        if man_permissive(spdx):
            keep.append((p.parent.name, p, spdx))
        else:
            held[spdx or "none"] = held.get(spdx or "none", 0) + 1
    return keep, held


MAN_SECTIONS = {"man1": "1 user commands", "man2": "2 system calls", "man3": "3 library functions",
                "man3const": "3 library constants", "man3head": "3 headers", "man3type": "3 types",
                "man4": "4 devices", "man5": "5 file formats", "man7": "7 overviews", "man8": "8 administration"}


def man_pages_books() -> list[BulkBook]:
    m = fetch_manifest()["Linux man-pages"]
    keep, _held = man_pages_plan()
    version = next((root() / m["path"]).glob("man-pages-*")).name.removeprefix("man-pages-")
    groups: dict[str, list[str]] = {}
    for sec, p, spdx in keep:
        text = man_text(p)
        if len(text) > MIN_PAGE_CHARS:
            groups.setdefault(MAN_SECTIONS.get(sec, sec), []).append(f"Licence of this page: {spdx}\n\n{text.rstrip()}")
    changes = "rendered from roff by mandoc's HTML output and converted to plain text by Nothing Up; only the " \
              "pages whose own SPDX line names a permissive licence; no words changed"  # fmt: skip
    return _grouped("tool-man-pages", "man", f"The Linux man-pages project ({version})", groups, m["url"], changes,
                    2026, {"version": version}, 200_000)


def arch_wiki_books() -> list[BulkBook]:
    m = fetch_manifest()["Arch Wiki (arch-wiki-docs)"]
    base = root() / m["path"] / "usr" / "share" / "doc" / "arch-wiki" / "html" / "en"
    files = []
    for p in sorted(base.rglob("*.html")):
        name = p.stem
        if name.startswith(("Category:", "Help:", "ArchWiki:", "Talk:", "User:", "Template:")) or \
                re.fullmatch(r"[0-9a-f]{32}", name):  # the other languages' main pages, kept under a hash  # fmt: skip
            continue
        files.append(("articles", str(p)))
    return _held_html("tool-arch-wiki", "The Arch Wiki (English, arch-wiki-docs " + m["url"].split("-")[-2] + ")",
                      "wiki", files, "https://wiki.archlinux.org/ (" + m["url"] + ")",
                      '<main id="content"', ('<div class="printfooter"', "</main>"), 2026, {},
                      1_500_000)  # fmt: skip


def debian_handbook_books() -> list[BulkBook]:
    m = fetch_manifest()["Debian Administrator's Handbook"]
    base = root() / m["path"] / "usr" / "share" / "doc" / "debian-handbook" / "html" / "en-US"
    order, seen, page = [], set(), "index.html"  # the book's reading order: each page's own Next link
    while page and page not in seen and (base / page).exists():
        seen.add(page)
        if page not in ("index.html", "ix01.html"):
            order.append(page)
        nxt = re.search(r'accesskey="n" href="([^"#]+)"', (base / page).read_text(encoding="utf-8", errors="replace"))
        page = nxt.group(1) if nxt else ""
    files = [("en-US", str(base / p)) for p in order]
    return _held_html("tool-debian-handbook", "The Debian Administrator's Handbook (Debian 11)", "handbook", files,
                      "https://debian-handbook.info/ (" + m["url"] + ")", '<ul class="docnav top">',
                      ('<ul class="docnav">', "</body>"), 2022, {})  # fmt: skip


ANDROID_SECTIONS = (("ndk", "NDK"), ("ai", "on-device AI"), ("topic/architecture", "app architecture"),
                    ("topic/performance", "performance and battery"), ("guide/components", "app fundamentals"),
                    ("guide/platform", "app fundamentals"), ("privacy-and-security", "permissions and privacy"),
                    ("guide/topics/permissions", "permissions and privacy"),
                    ("training/permissions", "permissions and privacy"), ("develop/background-work", "background work"),
                    ("guide/background", "background work"))  # fmt: skip


def android_books() -> list[BulkBook]:
    m = fetch_manifest()["Android developer docs"]
    folder = root() / m["path"]
    files = []
    for r in _jsonl(folder / "index.jsonl"):
        if r.get("error") or "/images/" in r["url"] or re.search(r"\.(pdf|png|jpe?g|gif|svg|zip|mp4)$", r["url"]):
            continue  # the site's cheat-sheet PDFs and images are listed in its sitemap too: not pages
        path = r["url"].removeprefix("https://developer.android.com/")
        group = next((g for pre, g in ANDROID_SECTIONS if path.startswith(pre)), "other")
        files.append((group, str(folder / f"{r['key']}.html")))
    return _held_html("tool-android", "Android developer docs (the platform's fundamentals)", "dev", files,
                      "https://developer.android.com/", '<h1 class="devsite-page-title',
                      ('<devsite-content-footer', '<div class="devsite-content-footer', "</article>"), 2026, {},
                      150_000)  # fmt: skip


# --- arXiv

# The inventory's own classifiers (backend/scripts/tool_corpus_inventory.py; tests/corpus/test_tool_corpus.py checks they
# are the same), with AGENT added here: a paper names a language model, or is about agents' tools.
LLM_CATS = {"cs.CL", "cs.LG", "cs.AI", "cs.IR", "cs.SE", "cs.HC", "cs.CR", "cs.CV", "cs.MA", "cs.NE", "cs.CY", "cs.DC"}
STRICT = re.compile(
    r"\b(large language models?|LLMs?|GPT-?[2-5]\w*|ChatGPT|instruction[- ]tun\w+|in-context learning|"
    r"chain[- ]of[- ]thought|RLHF|retrieval[- ]augmented generation|small language models?|SLMs?)\b", re.I)
BROAD = re.compile(r"\b(language models?|foundation models?|BERT|transformer-based language)\b", re.I)
AGENT = re.compile(r"\bagent(s|ic)?\b", re.I)
TOOLS = re.compile(r"\b(tool[- ](use|using|calling|learning|augmented)|function[- ]calling|API calls?|web agents?|"
                   r"browser agents?|computer[- ]use|GUI agents?)\b", re.I)
ARXIV_FIRST_YEAR = 2020  # Decision 3 (29 Nov): LLM era only, papers created since 1 January 2020
ARXIV_MIN_GROUP = 1_000_000  # a category's year smaller than this is read with the year's other small categories


def llm_or_agent(categories: str, title: str, abstract: str) -> bool:
    """The inventory's LLM papers, strict and broad (a language model named outright or by another name), and the
    papers on tool use by agents, in a category where LLM work is filed."""
    if not LLM_CATS & set(categories.split()):
        return False
    text = f"{title} {abstract}"
    return bool(STRICT.search(text) or BROAD.search(text) or (TOOLS.search(text) and AGENT.search(text)))


def arxiv_records() -> list[dict]:
    """Every record of the harvest once (its latest version), in id order, created since ARXIV_FIRST_YEAR (Decision 3)
    and less the CC BY-NC-ND papers (Decision 2)."""
    recs: dict[str, dict] = {}
    for p in sorted(arxiv_dir().glob("part-*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                recs[r["id"]] = r
    return [
        r for _, r in sorted(recs.items())
        if "/by-nc-nd/" not in (r.get("license") or "")
        and (r.get("created") or "")[:4].isdigit()
        and int((r.get("created") or "")[:4]) >= ARXIV_FIRST_YEAR
    ]


def _arxiv_piece(r: dict) -> str:
    return f"## {r['title']}\narXiv:{r['id']} · {r['categories']} · {r['created']}\n\n{r['abstract'].strip()}"


def arxiv_plan(records: list[dict]) -> dict[tuple[str, str, str], list[dict]]:
    """(series, bucket, group) -> records: series 'llm' (by year) or 'main' (by year and primary category)."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in records:
        y = r["created"][:4]
        bucket = y if y.isdigit() and int(y) >= ARXIV_FIRST_YEAR else f"before-{ARXIV_FIRST_YEAR}"
        if llm_or_agent(r["categories"], r["title"], r["abstract"]):
            groups.setdefault(("llm", bucket, ""), []).append(r)
            continue
        prim = (r["categories"].split() or ["other"])[0]
        groups.setdefault(("main", bucket, prim if prim.startswith("cs.") else "other"), []).append(r)
    merged: dict[tuple[str, str, str], list[dict]] = {}
    for (series, bucket, group), rs in groups.items():
        if series == "main" and group != "other" and sum(len(x["abstract"]) for x in rs) < ARXIV_MIN_GROUP:
            group = "cs-small"
        merged.setdefault((series, bucket, group), []).extend(rs)
    for rs in merged.values():
        rs.sort(key=lambda x: x["id"])
    return dict(sorted(merged.items()))


def arxiv_books(collection: str = "") -> Iterator[BulkBook]:
    plan = arxiv_plan(arxiv_records())
    for (series, bucket, group), rs in plan.items():
        if collection and collection != series:
            continue
        when = bucket.replace("before-", "before ")
        if series == "llm":
            label, ident = f"arXiv abstracts: LLM and agent papers · {when}", f"llm-{bucket}"
        else:
            name = {"other": "cross-listed from other archives", "cs-small": "cs, the smaller categories"}.get(group, group)
            label, ident = f"arXiv cs abstracts · {when} · {name}", f"cs-{bucket}-{group.replace('.', '-').lower()}"
        year = int(bucket) if bucket.isdigit() else ARXIV_FIRST_YEAR - 1
        src = "https://arxiv.org/ (OAI-PMH, metadataPrefix=arXiv, set cs)"
        yield from _volumes("tool-arxiv-abstracts", ident, label, [_arxiv_piece(r) for r in rs], src,
                            "abstracts as harvested from arXiv's OAI-PMH feed, one a document with its title, id, "
                            "categories and date; no words changed", year,
                            {"series": series, "bucket": bucket, "group": group, "papers": len(rs)})  # fmt: skip


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------ the adapters

BUILDERS = {
    "tool-whatwg": whatwg_books, "tool-ecma262": ecma262_books, "tool-w3c": w3c_books, "tool-mdn": mdn_books,
    "tool-nodejs": nodejs_books, "tool-react": react_books, "tool-v8": v8_books, "tool-typescript": typescript_books,
    "tool-vue": vue_books, "tool-svelte": svelte_books, "tool-ui-sdk": ui_sdk_books, "tool-shadcn": shadcn_books,
    "tool-eloquent-js": eloquent_books,
    "tool-webdev": webdev_books, "tool-chrome-dev": chrome_dev_books, "tool-w3c-notes": w3c_notes_books,
    "tool-github-docs": github_docs_books, "tool-python-docs": python_docs_books, "tool-web-almanac": almanac_books,
    "tool-deno": deno_books, "tool-bun": bun_books, "tool-vite": vite_books, "tool-astro": astro_books,
    "tool-transformers-js": transformers_js_books, "tool-litert": litert_books, "tool-android": android_books,
    "tool-swift": swift_books, "tool-llama-cpp": llama_cpp_books, "tool-mlx": mlx_books,
    "tool-coremltools": coremltools_books, "tool-raspberry-pi": raspberry_pi_books,
    "tool-ubuntu-desktop": ubuntu_desktop_books, "tool-linux-docs": linux_docs_books,
    "tool-man-pages": man_pages_books, "tool-arch-wiki": arch_wiki_books, "tool-debian-handbook": debian_handbook_books,
}  # fmt: skip


class ToolCorpus:
    unsigned = False

    def __init__(self, key: str):
        self.key, self.prefix, self.name = key, SOURCES[key]["prefix"], SOURCES[key]["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, collection: str = "", **_) -> Iterator[BulkBook]:
        it = arxiv_books(collection) if self.key == "tool-arxiv-abstracts" else iter(BUILDERS[self.key]())
        seen = 0
        for i, b in enumerate(it):
            if i < offset:
                continue
            yield b
            seen += 1
            if limit is not None and seen >= limit:
                return


for _key in SOURCES:
    register_bulk(ToolCorpus(_key))
del _key


# ------------------------------------------------------------------------------------------------ the lists

#: the lists the Library's Tool calling wing draws (ships/lists/<name>), and the sources each holds
LISTS = {
    "lists/tool-web-standards-v1.csv": ["tool-whatwg", "tool-ecma262", "tool-w3c"],
    "lists/tool-docs-mdn-v1.csv": ["tool-mdn"],
    # Node.js, React, TypeScript, Vue, Svelte and shadcn/ui set aside (28 November: catalog.FAST_MOVING)
    "lists/tool-docs-js-v1.csv": ["tool-v8", "tool-eloquent-js"],
    "lists/tool-ui-sdk-v1.csv": ["tool-ui-sdk"],
    "lists/tool-arxiv-abstracts-v1.csv": ["tool-arxiv-abstracts:main"],
    "lists/tool-arxiv-llm-v1.csv": ["tool-arxiv-abstracts:llm"],
    # the second web docs (28 November), one list for The web's workings
    # (Deno, Bun, Vite and Astro set aside, 28 November: catalog.FAST_MOVING)
    "lists/tool-web-docs-v2.csv": ["tool-webdev", "tool-chrome-dev", "tool-w3c-notes", "tool-github-docs",
                                   "tool-python-docs", "tool-web-almanac"],
    # the devices Edith is to run on (28 November), one list for The web's workings
    "lists/tool-devices-v1.csv": ["tool-transformers-js", "tool-litert", "tool-android", "tool-swift",
                                  "tool-llama-cpp", "tool-mlx", "tool-coremltools", "tool-raspberry-pi",
                                  "tool-ubuntu-desktop", "tool-linux-docs", "tool-man-pages", "tool-arch-wiki",
                                  "tool-debian-handbook"],
}


def write_lists(log=print, only: str = "", planned: bool = False) -> dict[str, int]:
    """Each list from the register: one row a book, `local:<book id>`, in id order. A list is written only when the
    register holds books for it. `only` names one list; `planned` writes it from the adapters' own books (the ids a
    gather will register) before the gather has run, for the gather's own list to be rewritten from the register
    when it is done."""
    from nothingup.corpus import manifest

    out = {}
    if planned:
        for name, keys in LISTS.items():
            if only and name != only:
                continue
            rows = [(b.title, b.authors, f"{SOURCES[k]['prefix']}{safe_id(b.ident)}") for k in keys if ":" not in k
                    for b in ToolCorpus(k).books()]  # fmt: skip
            _write_list(name, sorted(rows, key=lambda r: r[2]))
            out[name] = len(rows)
            log(f"{name}: {len(rows)} books (planned)")
        return out
    books = [b for b in manifest.all_books() if b.source in SOURCES]
    for name, keys in LISTS.items():
        if only and name != only:
            continue
        rows = []
        for k in keys:
            src, _, series = k.partition(":")
            pre = SOURCES[src]["prefix"] + (f"{'llm' if series == 'llm' else 'cs'}-" if series else "")
            rows += [b for b in books if b.source == src and b.id.startswith(pre)]
        if not rows:
            continue
        _write_list(name, [(b.title, b.author, b.id) for b in sorted(rows, key=lambda x: x.id)])
        out[name] = len(rows)
        log(f"{name}: {len(rows)} books")
    return out


def _write_list(name: str, rows: list[tuple[str, str, str]]) -> None:
    import csv

    path = paths.resolve(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["title", "author", "language", "family", "text"])
        for title, author, ident in rows:
            w.writerow([title, author, "en", "Germanic", f"local:{ident}"])


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="the tool-calling corpus: lists from the register, or a dry count")
    ap.add_argument("what", choices=["lists", "count"])
    ap.add_argument("--source", default="")
    ap.add_argument("--only", default="", help="lists: just this one (e.g. lists/tool-web-docs-v2.csv)")
    ap.add_argument("--planned", action="store_true", help="lists: from the adapters' books, before a gather")
    a = ap.parse_args(argv)
    if a.what == "lists":
        write_lists(only=a.only, planned=a.planned)
        return 0
    for key in [a.source] if a.source else SOURCES:
        n = chars = 0
        for b in ToolCorpus(key).books():
            n += 1
            chars += len(b.text)
        print(f"{key}: {n} books, {chars:,} chars, ~{int(chars * 0.25):,} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
