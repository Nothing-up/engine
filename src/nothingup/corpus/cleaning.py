"""Cleaning: composable text-laundering pipelines for Nothing Up corpora.

Every cleaning version is an ordered tuple of pure `str -> str` stages in `PIPELINE`, so new
versions extend the chain without duplicating earlier rules:

- **raw**: identity (legacy voyages before cleaning).
- **unwrap-v1**: joins Gutenberg hard-wrapped prose into single-line paragraphs while keeping
  verse, lists, tables, headings, and intentional short-line breaks intact.
- **unwrap-v2**: `unwrap-v1` + typographic normalisation (curly quotes -> straight, `--`/`---`
  -> em dash, `_italics_` -> `*italics*`, collapsed internal spaces).
- **marks-v1** (`CURRENT`): `unwrap-v2` + canonical control tokens (`<bos>` ... `<eos>`, and
  `<question>` / `<answer>` / `<end>` on structured catechisms).
"""

from __future__ import annotations

import re
from collections.abc import Callable

Transform = Callable[[str], str]

_PARA = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")
_WORD_HYPHEN = re.compile(r"[A-Za-z]-$")
_CURLY = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})
_DASH = re.compile(r"(?<=\S)-{2,3}(?=\S)|(?<=\s)-{2,3}(?=\s)")
_ITALIC = re.compile(r"(?<![\w_])_([^_\n]{1,80}?)_(?![\w_])")
_SPACES = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")
_Q = re.compile(r"(?m)^\s*(?:Q(?:uestion)?\.?|·)\s+")
_A = re.compile(r"(?m)^\s*(?:A(?:nswer)?\.?|·)\s+")


# ---------------------------------------------------------------- Composable Transform Stages


def _width(lines: list[str]) -> int:
    lens = sorted(len(ln) for ln in lines if ln.strip())
    if not lens:
        return 0
    return lens[min(len(lens) - 1, int(0.9 * len(lens)))]


def _unwrap_paragraph(lines: list[str], width: int) -> str:
    body = [ln.rstrip() for ln in lines]
    full = [ln for ln in body if len(ln) >= 0.6 * width]
    if width < 40 or len(body) < 2 or len(full) < 0.5 * (len(body) - 1):
        return "\n".join(body)
    starts = [ln.lstrip()[:1] for ln in body[1:] if ln.strip()]
    if starts and sum(s.islower() for s in starts) < 0.3 * len(starts):
        return "\n".join(body)
    out = body[0]
    for prev, ln in zip(body, body[1:], strict=False):
        nxt = ln.lstrip()
        if ln.strip() and _WORD_HYPHEN.search(prev) and nxt[:1].islower():
            out += nxt
        elif len(prev) >= 0.6 * width and ln.strip():
            out += " " + nxt
        else:
            out += "\n" + ln
    return out


def stage_unwrap_lines(text: str) -> str:
    """Join hard-wrapped prose paragraphs while preserving verse, headings, lists, and tables."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    width = _width(text.split("\n"))
    paras = _PARA.split(text.strip("\n"))
    return "\n\n".join(_unwrap_paragraph(p.split("\n"), width) for p in paras if p.strip()) + "\n"


def stage_normalise_typography(text: str) -> str:
    """Normalise curly quotes, multi-hyphen dashes, `_italics_`, and internal runs of spaces."""
    t = text.translate(_CURLY)
    t = _DASH.sub("\u2014", t)
    t = _ITALIC.sub(r"*\1*", t)
    return _SPACES.sub(" ", t)


def is_catechism(text: str) -> bool:
    """Whether a text's turns are literally marked: at least three Q lines and three A lines."""
    return len(_Q.findall(text)) >= 3 and len(_A.findall(text)) >= 3


def stage_wrap_control_tokens(text: str) -> str:
    """Wrap documents in `<bos>` ... `<eos>` and mark structured catechism turns."""
    t = text
    if is_catechism(t):
        out: list[str] = []
        for line in t.split("\n"):
            if _Q.match(line):
                out.append("<question> " + _Q.sub("", line, count=1).strip())
            elif _A.match(line):
                out.append("<answer> " + _A.sub("", line, count=1).strip())
            else:
                out.append(line)
        t = "\n".join(out).replace("\n<question>", "\n<end>\n<question>")
    return "<bos>\n" + t.strip("\n") + "\n<eos>"


# ---------------------------------------------------------------- Pipeline Registry

PIPELINE: dict[str, tuple[Transform, ...]] = {
    "raw": (),
    "unwrap-v1": (stage_unwrap_lines,),
    "unwrap-v2": (stage_unwrap_lines, stage_normalise_typography),
    "marks-v1": (stage_unwrap_lines, stage_normalise_typography, stage_wrap_control_tokens),
}

VERSIONS: tuple[str, ...] = tuple(PIPELINE.keys())
DEFAULT = "raw"  # legacy specs that omit data.clean
CURRENT = "marks-v1"  # canonical single standard for all new voyages
CURRENT_FOR_VOYAGES: tuple[str, ...] = ("marks-v1", "unwrap-v2")


def version_of(spec: dict) -> str:
    """Return the cleaning version a spec reads (`data.clean`, defaulting to `raw` for legacy specs)."""
    v = (spec.get("data") or {}).get("clean") or DEFAULT
    if v not in PIPELINE:
        raise ValueError(f"unknown cleaning version {v!r}; known: {', '.join(VERSIONS)}")
    return v


def clean(text: str, version: str = DEFAULT) -> str:
    """Apply the named cleaning pipeline to `text`."""
    stages = PIPELINE.get(version)
    if stages is None:
        raise ValueError(f"unknown cleaning version {version!r}")
    out = text
    for stage in stages:
        out = stage(out)
    return out


# Convenience aliases preserving existing direct-call imports
def unwrap_v1(text: str) -> str:
    return clean(text, "unwrap-v1")


def unwrap_v2(text: str) -> str:
    return clean(text, "unwrap-v2")


def marks_v1(text: str) -> str:
    return clean(text, "marks-v1")


def breaks(text: str) -> dict:
    """Measure line-break density (words per break and intra-paragraph break share) for audits."""
    words = len(text.split())
    nl = text.count("\n")
    inside = len(re.findall(r"[^\n]\n(?=[^\n])", text))
    return {
        "words": words,
        "breaks": nl,
        "words_per_break": words / nl if nl else float("inf"),
        "inside_share": inside / nl if nl else 0.0,
    }
