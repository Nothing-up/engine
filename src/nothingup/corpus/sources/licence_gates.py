"""Strict allowlist licence gates and SPDX expression parsing for corpus adapters.

Centralizes commercial vs non-commercial/copyleft/ND licence checks so individual
adapters never fall back to fragile denylists or naive string splitting.
"""

from __future__ import annotations

import re

# Disallowed markers: NC, ND, copyleft (including versioned GPLv3/AGPLv3/LGPLv2.1),
# proprietary / all-rights-reserved, and known restricted sources.
DISALLOWED_COMMERCIAL_RE = re.compile(
    r"(?i)"
    r"(?:\bby[\s_-]*nc\b|\bnc[\s_-]*sa\b|\bnc[\s_-]*nd\b|\bnon[\s-]*commercial\b"
    r"|\bby[\s_-]*nd\b|\bno[\s-]*derivatives?\b|\bnoderivs?\b"
    r"|\ba?gpl(?:v?\d+(?:\.\d+)?)?\b|\blgpl(?:v?\d+(?:\.\d+)?)?\b"
    r"|\bgfdl\b|\bgnu\s+free\s+documentation\b"
    r"|\bstatpearls\b|\ball\s+rights\s+reserved\b|\bproprietary\b"
    r"|\bnonexclusive[\s-]*distrib\b|\barxiv\.org/licenses/nonexclusive)"
)

SHARE_ALIKE_RE = re.compile(r"(?i)(?:\bby[\s_-]*sa\b|\bshare[\s-]*alike\b)")

# Positive commercial-eligible allowlist (must ALSO pass DISALLOWED_COMMERCIAL_RE check).
ALLOWED_COMMERCIAL_RE = re.compile(
    r"(?i)"
    r"(?:\bcc[\s_-]*by(?:[\s_-]*sa)?\b|creativecommons\.org/licenses/by(?:-sa)?/"
    r"|\bcc0\b|creativecommons\.org/publicdomain/(?:zero|mark)/"
    r"|\bpublic[\s_-]*domain\b|\bpd[\s-]*us[\s-]*gov\b|\b17\s*u\.?s\.?c\.?\s*§?\s*105\b"
    r"|\bmit\b|\bapache[\s_-]*2(?:\.0)?\b|\bbsd(?:[\s_-]*[023][\s_-]*clause)?\b"
    r"|\bisc\b|\b0bsd\b|\bunlicense\b|\bwtfpl\b|\bzlib\b|\bpython[\s_-]*2\.0\b|\bpsf[\s_-]*2\.0\b"
    r"|\bodc[\s_-]*by\b|\bogl(?:[\s_-]*v?3(?:\.0)?)?\b|\bopen\s+government\s+licen[cs]e\b)"
)

# arXiv licence URI / string patterns
_ARXIV_ND_RE = re.compile(r"(?i)(?:/by-nd\b|/by-nc-nd\b|\bby[\s_-]*nd\b|\bby[\s_-]*nc[\s_-]*nd\b|no[\s-]*derivatives?)")
_ARXIV_NONEXCL_RE = re.compile(r"(?i)nonexclusive[\s-]*distrib")


def classify_arxiv_licence(lic: str) -> str | None:
    """Classify an arXiv paper licence URI/label strictly.

    Returns one of: ``'cc0'``, ``'cc-by'``, ``'cc-by-sa'``, ``'cc-by-nc'``,
    ``'cc-by-nc-sa'``, or ``None`` if arXiv-only (nonexclusive-distrib), ND,
    or unrecognized.
    """
    s = (lic or "").strip().lower()
    if not s or _ARXIV_NONEXCL_RE.search(s) or _ARXIV_ND_RE.search(s):
        return None
    if "publicdomain/zero" in s or "publicdomain/mark" in s or re.search(r"\bcc0\b", s):
        return "cc0"
    if re.search(r"(?:/by-nc-sa\b|\bby[\s_-]*nc[\s_-]*sa\b)", s):
        return "cc-by-nc-sa"
    if re.search(r"(?:/by-nc\b|\bby[\s_-]*nc\b)", s):
        return "cc-by-nc"
    if re.search(r"(?:/by-sa\b|\bby[\s_-]*sa\b)", s):
        return "cc-by-sa"
    if re.search(r"(?:/by/\d|\b(?:cc[\s_-]*)?by\b)", s):
        return "cc-by"
    return None


def is_commercial_licence_allowed(lic: str, *, allow_sa: bool = True) -> bool:
    """Strict allowlist check for commercial-eligible licences."""
    s = (lic or "").strip()
    if not s:
        return False
    if DISALLOWED_COMMERCIAL_RE.search(s):
        return False
    if not allow_sa and SHARE_ALIKE_RE.search(s):
        return False
    return bool(ALLOWED_COMMERCIAL_RE.search(s))


# ---------------------------------------------------------------- SPDX boolean expression parser

_SPDX_TOKEN_RE = re.compile(r"\(|\)|\bAND\b|\bOR\b|\bWITH\b|[A-Za-z0-9.+_-]+")


def spdx_is_permissive(
    expr: str,
    allowed: set[str] | frozenset[str],
    copyleft_re: re.Pattern[str] | None = None,
) -> bool:
    """Evaluate an SPDX license expression honoring parentheses and AND > OR precedence.

    - ``A AND B`` is permissive iff BOTH A and B are permissive.
    - ``A OR B`` is permissive iff AT LEAST ONE of A or B is permissive.
    - ``A WITH Exc`` is treated as the base license ``A`` (must be in ``allowed``).
    - Malformed / empty expressions fail closed (return ``False``).
    """
    cleaned = re.sub(r"/\*.*?\*/", "", expr or "").strip()
    cleaned = re.sub(r"\s*(?:#|//).*$", "", cleaned).strip()
    if not cleaned:
        return False
    tokens = _SPDX_TOKEN_RE.findall(cleaned)
    if not tokens:
        return False
    pos = 0

    def parse_or() -> bool:
        nonlocal pos
        val = parse_and()
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        nonlocal pos
        val = parse_atom()
        while pos < len(tokens) and tokens[pos] == "AND":
            pos += 1
            rhs = parse_atom()
            val = val and rhs
        return val

    def parse_atom() -> bool:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("unexpected end of SPDX expression")
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_or()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("unclosed '(' in SPDX expression")
            pos += 1
            return val
        if tok in (")", "AND", "OR", "WITH"):
            raise ValueError(f"unexpected token {tok!r}")
        pos += 1
        # Consume optional `WITH <exception>`
        if pos < len(tokens) and tokens[pos] == "WITH":
            pos += 1
            if pos >= len(tokens) or tokens[pos] in ("(", ")", "AND", "OR", "WITH"):
                raise ValueError("missing exception after WITH")
            pos += 1
        if copyleft_re is not None and copyleft_re.match(tok):
            return False
        return tok in allowed

    try:
        result = parse_or()
    except ValueError:
        return False
    return result if pos == len(tokens) else False
