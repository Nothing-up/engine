"""A small, deterministic HTML-to-text reader for the affiliate sites' book files."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser

_SKIP = {"script", "style", "head", "title", "nav", "footer", "noscript"}
_BLOCK = {
    "p", "div", "br", "li", "tr", "td", "th", "dt", "dd", "pre", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "blockquote", "header",
}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_stack: list[str] = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        # Recover if hand-coded HTML left <head>/<title> unclosed before <body>
        if t == "body" and self.skip_stack:
            self.skip_stack.clear()
        if t in _SKIP:
            self.skip_stack.append(t)
        elif t in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in _SKIP and t in self.skip_stack:
            while self.skip_stack:
                if self.skip_stack.pop() == t:
                    break
        elif t in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_stack:
            self.parts.append(data)


_BODY_START = re.compile(r"<body\b", re.I)


def html_to_text(source: str) -> str:
    raw = source or ""
    # Hand-coded HTML sometimes leaves <head> or <title> (an RCDATA tag) unclosed before <body>;
    # start parsing at <body> when present so an unclosed <title> cannot swallow the entire book.
    m = _BODY_START.search(raw)
    if m:
        raw = raw[m.start() :]
    p = _Text()
    p.feed(raw)
    p.close()
    text = "".join(p.parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
