"""HTML, Markdown, reStructuredText, AsciiDoc, and man-page text extractors for `tool_corpus`."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path

TARGET_CHARS = 4_000_000  # a volume, as the open corpora's (open_corpus.py)
SEP = "\n<eos>\n<bos>\n"  # between the documents of a volume, as the open corpora's
SPLIT_CHARS = 6_000_000  # a single document longer than this is cut at its headings into parts of ~TARGET_CHARS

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


