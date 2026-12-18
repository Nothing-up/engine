"""Commercial-clean Model Context Protocol (MCP) specifications, docs, extensions, SDKs & discussions.

Reads raw repositories and GitHub discussion/issue dumps fetched by `scripts/mcp_fetch.py` under
`data/sources/mcp/`, verifies every repository's `LICENSE` file for commercial-permissive terms
(Apache-2.0, MIT, BSD, ISC, CC BY 4.0, CC0), applies `plain_knowledge.scrub` (8-word benchmark-question
decontamination), attaches per-volume provenance and licence headers, and yields ~4M-char `BulkBook`
volumes separated by `\\n<eos>\\n<bos>\\n` for `thorp gather <key> --set modern --allow-unsigned`.

All five sources are **100% commercial-allowed** (`wall == ""`):
  - `tool-mcp-spec`        (apache-2.0)          — MCP versioned specs, TypeScript/JSON schemas, examples & SEPs
  - `tool-mcp-docs`        (cc-by-4.0)           — MCP documentation, guides, concepts, tutorials & blog
  - `tool-mcp-extensions`  (apache-2.0)          — Official MCP extensions (ext-apps, ext-skills, ext-auth,
                                                   ext-events, ext-tasks, ext-server-card, experimental-ext-*),
                                                   MCP Registry, Conformance suite, MCP Bundles (mcpb) & WGs
  - `tool-mcp-sdks`        (permissive-per-file) — Official MCP SDKs (TS, Python, Go, Rust, C#, Java, Kotlin,
                                                   Swift, Ruby, PHP), reference servers, Inspector & quickstarts
  - `for-mcp-discussions`  (permissive-per-file) — GitHub Discussions, SEP proposals & substantive architecture
                                                   issue/PR threads on verified Apache-2.0/MIT MCP repos
                                                   (Apache-2.0 §1/§5 & GitHub ToS §D.6 inbound=outbound;
                                                   bots & posts marked "Not a Contribution" strictly excluded)

Explicit commercial exclusions:
  - `jsonrpc.org/specification` is NOT ingested: its copyright notice forbids modifying the specification
    document itself (No-Derivatives), matching Nothing Up's exclusion of IETF RFCs and W3C Document License.
  - Repositories in `github.com/modelcontextprotocol` without an explicit permissive `LICENSE` file
    (e.g. `progressive-disclosure-wg`, `example-remote-client`, `access`, `dns`, `.github`) are excluded.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-15"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"


def mcp_root() -> Path:
    return paths.data_dir() / "sources" / "mcp"


# Official repositories grouped by Library source. Every repo's LICENSE file is verified at fetch AND pack time.
SPEC_REPO = "modelcontextprotocol/modelcontextprotocol"

EXTENSION_REPOS: tuple[str, ...] = (
    "modelcontextprotocol/ext-apps",
    "modelcontextprotocol/registry",
    "modelcontextprotocol/conformance",
    "modelcontextprotocol/mcpb",
    "modelcontextprotocol/ext-skills",
    "modelcontextprotocol/ext-auth",
    "modelcontextprotocol/ext-events",
    "modelcontextprotocol/ext-tasks",
    "modelcontextprotocol/ext-server-card",
    "modelcontextprotocol/experimental-ext-file-uploads",
    "modelcontextprotocol/experimental-ext-interceptors",
    "modelcontextprotocol/experimental-ext-variants",
    "modelcontextprotocol/experimental-ext-filesystems",
    "modelcontextprotocol/experimental-ext-tool-annotations",
    "modelcontextprotocol/transports-wg",
    "modelcontextprotocol/core-primitives-wg",
    "modelcontextprotocol/governance-wg",
    "modelcontextprotocol/agents-ig",
    "modelcontextprotocol/financial-services-interest-group",
)

SDK_REPOS: tuple[str, ...] = (
    "modelcontextprotocol/typescript-sdk",
    "modelcontextprotocol/python-sdk",
    "modelcontextprotocol/servers",
    "modelcontextprotocol/inspector",
    "modelcontextprotocol/quickstart-resources",
    "modelcontextprotocol/go-sdk",
    "modelcontextprotocol/rust-sdk",
    "modelcontextprotocol/csharp-sdk",
    "modelcontextprotocol/java-sdk",
    "modelcontextprotocol/kotlin-sdk",
    "modelcontextprotocol/swift-sdk",
    "modelcontextprotocol/ruby-sdk",
    "modelcontextprotocol/php-sdk",
    "modelcontextprotocol/example-remote-server",
)

DISCUSSION_REPOS: tuple[str, ...] = (
    "modelcontextprotocol/modelcontextprotocol",
    "modelcontextprotocol/ext-apps",
    "modelcontextprotocol/registry",
    "modelcontextprotocol/conformance",
    "modelcontextprotocol/mcpb",
    "modelcontextprotocol/ext-skills",
    "modelcontextprotocol/ext-auth",
    "modelcontextprotocol/ext-events",
    "modelcontextprotocol/ext-tasks",
    "modelcontextprotocol/ext-server-card",
    "modelcontextprotocol/experimental-ext-interceptors",
    "modelcontextprotocol/transports-wg",
    "modelcontextprotocol/core-primitives-wg",
    "modelcontextprotocol/governance-wg",
    "modelcontextprotocol/agents-ig",
    "modelcontextprotocol/financial-services-interest-group",
    "modelcontextprotocol/python-sdk",
    "modelcontextprotocol/typescript-sdk",
    "modelcontextprotocol/go-sdk",
    "modelcontextprotocol/rust-sdk",
    "modelcontextprotocol/csharp-sdk",
    "modelcontextprotocol/java-sdk",
    "modelcontextprotocol/ruby-sdk",
)

SOURCES: dict[str, dict[str, Any]] = {
    "tool-mcp-spec": {
        "group": "spec",
        "wing": "skills",
        "prefix": "mcp-spec-",
        "name": "Model Context Protocol · Specifications, Schemas & SEPs",
        "authors": "Model Context Protocol contributors",
        "rights": "apache-2.0",
        "licence": "Apache-2.0 / MIT (modelcontextprotocol/modelcontextprotocol specs, schemas & SEPs)",
        "url": "https://github.com/modelcontextprotocol/modelcontextprotocol",
        "holds": (
            "Official versioned MCP specifications (draft and releases), canonical TypeScript and JSON Schema "
            "definitions, validated schema examples, and formal Specification Enhancement Proposals (SEPs)"
        ),
        "wall": "",
    },
    "tool-mcp-docs": {
        "group": "docs",
        "wing": "skills",
        "prefix": "mcp-docs-",
        "name": "Model Context Protocol · Documentation, Guides & Blog",
        "authors": "Model Context Protocol contributors",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (modelcontextprotocol/modelcontextprotocol documentation and blog)",
        "url": "https://modelcontextprotocol.io/",
        "holds": (
            "Official MCP architecture explainers, concepts, security & authorization guides, "
            "client/server tutorials, governance documentation, and MCP blog posts"
        ),
        "wall": "",
    },
    "tool-mcp-extensions": {
        "group": "extensions",
        "wing": "skills",
        "prefix": "mcp-ext-",
        "name": "Model Context Protocol · Official Extensions, Registry & Working Groups",
        "authors": "Model Context Protocol contributors",
        "rights": "apache-2.0",
        "licence": "Apache-2.0 / MIT (verified per repo LICENSE; unlicensed/NC/ND repos excluded)",
        "url": "https://github.com/modelcontextprotocol",
        "holds": (
            "Official MCP Apps (ext-apps), MCP Registry specs & OpenAPI schemas, Conformance test specs, "
            "MCP Bundles (mcpb), auth/events/tasks/skills/server-card extensions, and Working Group specs"
        ),
        "wall": "",
    },
    "tool-mcp-sdks": {
        "group": "sdks",
        "wing": "skills",
        "prefix": "mcp-sdk-",
        "name": "Model Context Protocol · Official SDKs, Reference Servers & Inspector",
        "authors": "Model Context Protocol contributors",
        "rights": "permissive-per-file",
        "licence": "MIT / Apache-2.0 (verified per repo LICENSE across official MCP SDKs and reference servers)",
        "url": "https://github.com/modelcontextprotocol",
        "holds": (
            "Official MCP SDKs (TypeScript, Python, Go, Rust, C#, Java, Kotlin, Swift, Ruby, PHP), "
            "reference servers, MCP Inspector, and official quickstart implementations"
        ),
        "wall": "",
    },
    "for-mcp-discussions": {
        "group": "discussions",
        "wing": "skills",
        "prefix": "mcp-disc-",
        "name": "Model Context Protocol · Standard Discussions, SEPs & Design Threads",
        "authors": "Model Context Protocol contributors",
        "rights": "permissive-per-file",
        "licence": (
            "Apache-2.0 / MIT (contributions to official modelcontextprotocol/* repos under Apache-2.0 §1/§5 "
            "and GitHub ToS §D.6; posts marked 'Not a Contribution' excluded)"
        ),
        "url": "https://github.com/modelcontextprotocol/modelcontextprotocol/discussions",
        "holds": (
            "Multi-turn GitHub Discussions, SEP review debates, and protocol design issues/PR threads across "
            "modelcontextprotocol/modelcontextprotocol, ext-apps, registry, working groups, and official SDKs"
        ),
        "wall": "",
    },
}

COMMERCIAL_SOURCES: tuple[str, ...] = tuple(k for k, v in SOURCES.items() if not v["wall"])


# ------------------------------------------------------------------------------------------------ Licence Gate

_DISALLOWED_LIC_RE = re.compile(
    r"\b(?:non\s*-?\s*commercial|by[\s_-]*nc|no\s*-?\s*deriv|by[\s_-]*nd|"
    r"by[\s_-]*sa|share\s*-?\s*alike|"
    r"gnu\s+general\s+public\s+license|gnu\s+affero|agpl(?:v?\d+(?:\.\d+)?)?|gpl(?:v?\d+(?:\.\d+)?)?|lgpl(?:v?\d+(?:\.\d+)?)?|"
    r"gfdl|gnu\s+free\s+documentation|mpl(?:[\s-]?\d)?|epl(?:[\s-]?\d)?|"
    r"commons\s+clause|server\s+side\s+public\s+license|sspl|"
    r"business\s+source\s+license|bsl\s+1\.1|elastic\s+license|"
    r"proprietary|noassertion|all\s+rights\s+reserved)\b",
    re.I,
)
_ALLOWED_SHORT_TAG_RE = re.compile(
    r"^(?:apache[-_ ]?2(?:\.0)?|mit|bsd(?:[-_ ]?[023][-_ ]?clause)?|isc|0bsd|cc0(?:[-_ ]?1\.0)?|cc[-_ ]?by(?:[-_ ]?4\.0)?)(?:\+(?:apache[-_ ]?2(?:\.0)?|mit|bsd(?:[-_ ]?[023][-_ ]?clause)?|isc|cc0(?:[-_ ]?1\.0)?|cc[-_ ]?by(?:[-_ ]?4\.0)?))*$",
    re.I,
)
_APACHE_RE = re.compile(r"apache\s+license\s*,?\s*version\s+2\.0|apache-2\.0|apache\s+license\s*\n\s*version\s+2\.0", re.I)
_MIT_RE = re.compile(r"permission\s+is\s+hereby\s+granted,\s*free\s+of\s+charge|\bmit\s+license\b", re.I)
_BSD_RE = re.compile(r"redistribution\s+and\s+use\s+in\s+source\s+and\s+binary\s+forms", re.I)
_ISC_RE = re.compile(r"\bisc\s+license\b|permission\s+to\s+use,\s*copy,\s*modify,\s*and(?:/or)?\s*distribute\s+this\s+software", re.I)
_CCBY_RE = re.compile(r"creativecommons\.org/licenses/by/4\.0|\bcc[\s-]?by[\s-]?4\.0\b|creative\s+commons\s+attribution\s+4\.0", re.I)
_CC0_RE = re.compile(r"creativecommons\.org/publicdomain/zero|\bcc0\b", re.I)


def classify_license_text(text: str) -> str | None:
    """Return canonical commercial-permissive licence tag for a LICENSE file, or None if ineligible."""
    if not text or len(text.strip()) < 20:
        return None
    if _DISALLOWED_LIC_RE.search(text):
        return None
    has_apache = bool(_APACHE_RE.search(text))
    has_mit = bool(_MIT_RE.search(text))
    has_ccby = bool(_CCBY_RE.search(text))
    if has_apache and has_mit and has_ccby:
        return "apache-2.0+mit+cc-by-4.0"
    if has_apache and has_mit:
        return "apache-2.0+mit"
    if has_apache:
        return "apache-2.0"
    if has_mit:
        return "mit"
    if _BSD_RE.search(text):
        return "bsd"
    if _ISC_RE.search(text):
        return "isc"
    if _CC0_RE.search(text):
        return "cc0-1.0"
    if has_ccby:
        return "cc-by-4.0"
    return None


def verify_commercial_repo_license(repo_dir: Path) -> str | None:
    """Inspect a cloned repository's root LICENSE file and return its commercial licence tag or None."""
    if not repo_dir.is_dir():
        return None
    candidates = ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-APACHE", "LICENSE-MIT", "COPYING")
    combined: list[str] = []
    for name in candidates:
        p = repo_dir / name
        if p.is_file():
            try:
                combined.append(p.read_text(encoding="utf-8", errors="replace")[:40_000])
            except OSError:
                continue
    if not combined:
        return None
    return classify_license_text("\n\n".join(combined))


# ------------------------------------------------------------------------------------------------ Packing

def _header(key: str, vol_title: str) -> str:
    s = SOURCES[key]
    return (
        f"# {vol_title}\n"
        f"Source: {s['name']} ({s['url']})\n"
        f"Licence: {s['licence']}\n"
        f"Converted to plain text by Nothing Up ({SNAPSHOT}), benchmark-decontaminated."
    )


def _pack_volumes(key: str, pieces: Iterable[str], *, published: int = 2026) -> Iterator[BulkBook]:
    s = SOURCES[key]
    buf: list[str] = []
    size = dropped_total = vol_n = 0

    def flush() -> BulkBook:
        nonlocal buf, size, dropped_total, vol_n
        vol_n += 1
        title = f"{s['name']} · volume {vol_n}"
        book = BulkBook(
            ident=safe_id(f"{vol_n:04d}"),
            title=title,
            authors=s["authors"],
            language="en",
            published=published,
            origin=s["url"],
            text=SEP.join([_header(key, title), *buf]) + "\n",
            extra={
                "pieces": len(buf),
                "left_out_for_evals": dropped_total,
                "group": s["group"],
                "wall": s["wall"],
            },
        )
        buf, size, dropped_total = [], 0, 0
        return book

    for raw_piece in pieces:
        cleaned, dropped = pk.scrub(raw_piece, min_chars=200)
        dropped_total += dropped
        if not cleaned:
            continue
        if len(cleaned) > TARGET_CHARS:
            paras = cleaned.split("\n\n")
            chunk: list[str] = []
            csize = 0
            for p in paras:
                if chunk and csize + len(p) > TARGET_CHARS // 2:
                    sub = "\n\n".join(chunk)
                    if buf and size + len(sub) > TARGET_CHARS:
                        yield flush()
                    buf.append(sub)
                    size += len(sub) + len(SEP)
                    chunk, csize = [], 0
                chunk.append(p)
                csize += len(p) + 2
            if chunk:
                sub = "\n\n".join(chunk)
                if buf and size + len(sub) > TARGET_CHARS:
                    yield flush()
                buf.append(sub)
                size += len(sub) + len(SEP)
            continue
        if buf and size + len(cleaned) > TARGET_CHARS:
            yield flush()
        buf.append(cleaned)
        size += len(cleaned) + len(SEP)
    if buf:
        yield flush()


# ------------------------------------------------------------------------------------------------ Markdown / MDX & Code Cleaning

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_MDX_IMPORT_RE = re.compile(r"^\s*(?:import|export\s+const|export\s+default)\s+.*$", re.M)
_MDX_CALLOUT_OPEN_RE = re.compile(
    r"<(Note|Tip|Info|Warning|Check|Accordion|Tab|Step|Card)\b([^>]*)>",
    re.I,
)
_MDX_TAG_RE = re.compile(r"</?(?:Note|Tip|Info|Warning|Check|Accordion|AccordionGroup|Tab|Tabs|Step|Steps|Card|CardGroup|Frame|CodeGroup|Tooltip|ParamField|ResponseField|Expandable|div|span|details|summary|p|br|img|figure|figcaption|a)\b[^>]*>", re.I)
_TITLE_ATTR_RE = re.compile(r'\btitle=["\']([^"\']+)["\']', re.I)
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def _extract_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip().lower()] = v.strip().strip("\"'")
    return meta, raw[m.end() :]


def clean_mdx(raw: str) -> tuple[str, str]:
    """Strip Mintlify/MDX JSX chrome while preserving headings, prose, tables and fenced code blocks.

    Returns `(title_from_frontmatter, cleaned_markdown)`.
    """
    meta, body = _extract_frontmatter(raw)
    title = meta.get("title", "")
    desc = meta.get("description", "")

    # Protect fenced code blocks from JSX tag stripping
    fences: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        fences.append(m.group(0))
        return f"\x00FENCE{len(fences) - 1}\x00"

    body = re.sub(r"```.*?```", _stash, body, flags=re.S)
    body = _HTML_COMMENT_RE.sub("", body)
    body = _MDX_IMPORT_RE.sub("", body)

    def _callout_open(m: re.Match[str]) -> str:
        tag = m.group(1)
        attrs = m.group(2)
        tm = _TITLE_ATTR_RE.search(attrs)
        if tm:
            return f"\n\n### {tm.group(1).strip()}\n\n"
        if tag.lower() in ("note", "tip", "info", "warning"):
            return f"\n\n**{tag}:** "
        return "\n\n"

    body = _MDX_CALLOUT_OPEN_RE.sub(_callout_open, body)
    body = _MDX_TAG_RE.sub("", body)

    for idx, block in enumerate(fences):
        body = body.replace(f"\x00FENCE{idx}\x00", block)

    body = _BLANK_LINES_RE.sub("\n\n", body).strip()
    if desc and desc.lower() not in body[:400].lower():
        body = f"{desc}\n\n{body}" if body else desc
    return title, body


_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".github",
        "node_modules",
        "dist",
        "build",
        "target",
        "vendor",
        "__pycache__",
        ".venv",
        "venv",
        ".next",
        ".turbo",
        "coverage",
        "bin",
        "obj",
        "artifacts",
        "assets",
        "images",
        "img",
        "static",
        "fonts",
        "__snapshots__",
        "snapshots",
        "testdata",
        "fixtures",
    }
)

_SKIP_FILE_NAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "cargo.lock",
        "uv.lock",
        "poetry.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "bun.lock",
        "bun.lockb",
        "tsconfig.tsbuildinfo",
    }
)

_DOC_EXTS: frozenset[str] = frozenset({".md", ".mdx", ".rst", ".txt"})
_SCHEMA_EXTS: frozenset[str] = frozenset({".json", ".yaml", ".yml", ".ts"})
_CODE_EXTS: frozenset[str] = frozenset(
    {".ts", ".tsx", ".js", ".mjs", ".py", ".go", ".rs", ".cs", ".java", ".kt", ".swift", ".rb", ".php"}
)


def _should_skip_rel(rel: Path, *, skip_tests: bool = True) -> bool:
    parts_lower = [p.lower() for p in rel.parts]
    if any(p in _SKIP_DIR_NAMES for p in parts_lower[:-1]):
        return True
    name_lower = rel.name.lower()
    if name_lower in _SKIP_FILE_NAMES or name_lower.endswith((".min.js", ".min.css", ".map", ".d.ts.map", ".lock")):
        return True
    if skip_tests:
        if any(p in ("test", "tests", "__tests__", "specs_test") for p in parts_lower[:-1]):
            return True
        if any(
            name_lower.endswith(sfx)
            for sfx in (".test.ts", ".spec.ts", ".test.js", "_test.go", "_test.py", "tests.cs", "test.java", "test.kt")
        ) or name_lower.startswith("test_"):
            return True
    return False


def _content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _format_doc_piece(repo: str, rel: str, raw: str, *, lic_tag: str) -> str | None:
    title, body = clean_mdx(raw)
    if len(body) < 120:
        return None
    heading = f"== {title} ==" if title else f"== {repo}: {rel} =="
    return f"{heading}\nRepository: {repo} · File: {rel} · Licence: {lic_tag}\n\n{body}"


def _format_code_piece(repo: str, rel: str, raw: str, *, lic_tag: str) -> str | None:
    text = raw.strip()
    if len(text) < 120:
        return None
    # Skip minified single-line files
    lines = text.splitlines()
    if lines and (len(text) / max(len(lines), 1)) > 400:
        return None
    return f"// File: {repo}/{rel}\n// Licence: {lic_tag}\n\n{text}"


# ------------------------------------------------------------------------------------------------ 1. Spec & Docs

def _spec_repo_dir() -> Path:
    return mcp_root() / "repos" / "modelcontextprotocol"


def _iter_spec_pieces(repo_dir: Path) -> Iterator[str]:
    lic = verify_commercial_repo_license(repo_dir)
    if lic is None:
        return
    seen_hashes: set[str] = set()

    # 1. Specification pages: draft & newest releases first so deduplication prefers latest version
    spec_root = repo_dir / "docs" / "specification"
    if spec_root.is_dir():
        versions = sorted(spec_root.iterdir(), key=lambda p: (0 if p.name == "draft" else 1, p.name), reverse=False)
        # Put draft first, then descending release dates (e.g. 2025-11-25 before 2025-06-18 before 2024-11-05)
        draft = [p for p in versions if p.name == "draft"]
        others = sorted([p for p in versions if p.name != "draft"], key=lambda p: p.name, reverse=True)
        for vpath in [*draft, *others]:
            files = [vpath] if vpath.is_file() else sorted(vpath.rglob("*"))
            for fp in files:
                if not fp.is_file() or fp.suffix.lower() not in _DOC_EXTS:
                    continue
                rel = fp.relative_to(repo_dir)
                if _should_skip_rel(rel, skip_tests=False) or fp.stat().st_size > 1_500_000:
                    continue
                raw = fp.read_text(encoding="utf-8", errors="replace")
                piece = _format_doc_piece(SPEC_REPO, rel.as_posix(), raw, lic_tag="Apache-2.0 / MIT")
                if not piece:
                    continue
                h = _content_hash(clean_mdx(raw)[1])
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                yield piece

    # 2. SEPs (Specification Enhancement Proposals): seps/ and docs/seps/
    for sep_dir_rel in ("seps", "docs/seps"):
        sep_dir = repo_dir / sep_dir_rel
        if not sep_dir.is_dir():
            continue
        for fp in sorted(sep_dir.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in _DOC_EXTS:
                continue
            rel = fp.relative_to(repo_dir)
            if _should_skip_rel(rel, skip_tests=False) or fp.stat().st_size > 1_000_000:
                continue
            raw = fp.read_text(encoding="utf-8", errors="replace")
            piece = _format_doc_piece(SPEC_REPO, rel.as_posix(), raw, lic_tag="Apache-2.0 / MIT")
            if not piece:
                continue
            h = _content_hash(clean_mdx(raw)[1])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            yield piece

    # 3. Canonical TypeScript & JSON Schema definitions + validated examples (draft & newest first)
    schema_root = repo_dir / "schema"
    if schema_root.is_dir():
        versions = list(schema_root.iterdir())
        draft = [p for p in versions if p.name == "draft"]
        others = sorted([p for p in versions if p.name != "draft"], key=lambda p: p.name, reverse=True)
        for vpath in [*draft, *others]:
            files = [vpath] if vpath.is_file() else sorted(vpath.rglob("*"))
            for fp in files:
                if not fp.is_file() or fp.suffix.lower() not in _SCHEMA_EXTS:
                    continue
                rel = fp.relative_to(repo_dir)
                if _should_skip_rel(rel, skip_tests=True) or fp.stat().st_size > 1_500_000:
                    continue
                raw = fp.read_text(encoding="utf-8", errors="replace")
                h = _content_hash(raw)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                piece = _format_code_piece(SPEC_REPO, rel.as_posix(), raw, lic_tag="Apache-2.0 / MIT")
                if piece:
                    yield piece


def _iter_docs_pieces(repo_dir: Path) -> Iterator[str]:
    lic = verify_commercial_repo_license(repo_dir)
    if lic is None:
        return
    seen_hashes: set[str] = set()
    # Top-level README / CONTRIBUTING / SECURITY / GOVERNANCE docs
    for top_name in ("README.md", "CONTRIBUTING.md", "GOVERNANCE.md", "SECURITY.md"):
        fp = repo_dir / top_name
        if fp.is_file():
            raw = fp.read_text(encoding="utf-8", errors="replace")
            piece = _format_doc_piece(SPEC_REPO, top_name, raw, lic_tag="CC BY 4.0")
            if piece:
                seen_hashes.add(_content_hash(clean_mdx(raw)[1]))
                yield piece

    # docs/ (excluding docs/specification and docs/seps which belong to tool-mcp-spec) + blog/
    for sub in ("docs", "blog"):
        base = repo_dir / sub
        if not base.is_dir():
            continue
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in _DOC_EXTS:
                continue
            rel = fp.relative_to(repo_dir)
            rel_posix = rel.as_posix()
            if rel_posix.startswith(("docs/specification/", "docs/seps/")):
                continue
            if _should_skip_rel(rel, skip_tests=False) or fp.stat().st_size > 1_000_000:
                continue
            raw = fp.read_text(encoding="utf-8", errors="replace")
            piece = _format_doc_piece(SPEC_REPO, rel_posix, raw, lic_tag="CC BY 4.0")
            if not piece:
                continue
            h = _content_hash(clean_mdx(raw)[1])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            yield piece


# ------------------------------------------------------------------------------------------------ 2. Extensions & SDKs

def _iter_repo_collection(repos: tuple[str, ...], *, max_code_bytes: int = 200_000, include_tests: bool = False) -> Iterator[str]:
    repos_root = mcp_root() / "repos"
    seen_hashes: set[str] = set()
    for full_name in repos:
        short = full_name.split("/")[-1]
        repo_dir = repos_root / short
        lic = verify_commercial_repo_license(repo_dir)
        if lic is None:
            continue
        # First pass: docs & schemas (highest signal)
        doc_files: list[Path] = []
        code_files: list[Path] = []
        for fp in sorted(repo_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(repo_dir)
            if _should_skip_rel(rel, skip_tests=not include_tests):
                continue
            ext = fp.suffix.lower()
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz == 0:
                continue
            if ext in _DOC_EXTS and sz <= 1_000_000:
                doc_files.append(fp)
            elif ext in (".json", ".yaml", ".yml") and sz <= 300_000:
                # Keep OpenAPI / schema / manifest specs, skip generic config noise
                lower_posix = rel.as_posix().lower()
                if any(tok in lower_posix for tok in ("schema", "openapi", "spec", "manifest", "protocol", "example")):
                    code_files.append(fp)
            elif ext in _CODE_EXTS and sz <= max_code_bytes:
                code_files.append(fp)

        for fp in doc_files:
            rel_posix = fp.relative_to(repo_dir).as_posix()
            raw = fp.read_text(encoding="utf-8", errors="replace")
            piece = _format_doc_piece(full_name, rel_posix, raw, lic_tag=lic)
            if not piece:
                continue
            h = _content_hash(clean_mdx(raw)[1])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            yield piece

        for fp in code_files:
            rel_posix = fp.relative_to(repo_dir).as_posix()
            raw = fp.read_text(encoding="utf-8", errors="replace")
            piece = _format_code_piece(full_name, rel_posix, raw, lic_tag=lic)
            if not piece:
                continue
            h = _content_hash(raw)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            yield piece


# ------------------------------------------------------------------------------------------------ 3. GitHub Discussions & SEP Threads

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_NOT_A_CONTRIBUTION_RE = re.compile(r"\bnot\s+a\s+contribution\b", re.I)
_BOT_AUTHORS: frozenset[str] = frozenset(
    {
        "dependabot",
        "dependabot[bot]",
        "github-actions",
        "github-actions[bot]",
        "codecov",
        "codecov[bot]",
        "mergify",
        "mergify[bot]",
        "vercel",
        "vercel[bot]",
        "changeset-bot",
        "changeset-bot[bot]",
        "linux-foundation-easycla",
        "easycla",
        "cla-bot",
        "allcontributors",
        "renovate",
        "renovate[bot]",
        "coderabbitai",
        "coderabbitai[bot]",
        "greptile-apps",
        "greptile-apps[bot]",
        "claude",
        "claude[bot]",
        "copilot",
        "copilot[bot]",
        "gemini-code-assist",
        "gemini-code-assist[bot]",
        "cursor",
        "cursor[bot]",
        "linear",
        "linear[bot]",
        "mintlify",
        "mintlify[bot]",
        "netlify",
        "netlify[bot]",
        "stale",
        "stale[bot]",
        "ghost",
    }
)
_TRIVIAL_COMMENT_RE = re.compile(
    r"^(?:\+1|lgtm|bump|thanks!?|thank\s+you!?|agreed\.?|same\s+here\.?|following\.?|watching\.?|cc\s+@[\w-]+)\s*$",
    re.I,
)


def is_bot_login(login: str) -> bool:
    low = (login or "").strip().lower()
    if not low:
        return True
    return low in _BOT_AUTHORS or low.endswith("[bot]") or low.endswith("-bot")


def clean_github_body(body: str) -> str:
    """Clean a GitHub Markdown comment/post body: strip HTML comments, redact emails, drop raw diffs."""
    if not body:
        return ""
    txt = _HTML_COMMENT_RE.sub("", body)
    # Strip raw unified diff blocks inside fenced ```diff blocks
    txt = re.sub(r"```diff\b.*?```", "", txt, flags=re.S | re.I)
    txt = _EMAIL_RE.sub("[redacted-email]", txt)
    txt = txt.replace("\r\n", "\n")
    txt = _BLANK_LINES_RE.sub("\n\n", txt).strip()
    return txt


def format_github_thread(rec: dict[str, Any], *, min_chars: int = 250) -> str | None:
    """Format a GitHub Discussion, Issue, or SEP PR record into a clean multi-turn thread.

    Enforces Apache-2.0 §1 ("Not a Contribution" exclusion), bot filtering, PII scrubbing,
    and substantive length checks.
    """
    repo = str(rec.get("repo") or "").strip()
    kind = str(rec.get("kind") or "discussion").strip().lower()
    number = rec.get("number")
    title = str(rec.get("title") or "").strip()
    author = str(rec.get("author") or "").strip()
    created = str(rec.get("created_at") or "")[:10]
    category = str(rec.get("category") or "").strip()
    labels = [str(x).strip() for x in (rec.get("labels") or []) if str(x).strip()]
    lic_tag = str(rec.get("repo_license") or "").strip()
    if not lic_tag:
        lic_tag = "unverified"

    if not title or is_bot_login(author):
        return None
    if _NOT_A_CONTRIBUTION_RE.search(str(rec.get("body") or "")):
        return None

    op_body = clean_github_body(str(rec.get("body") or ""))
    if len(op_body) < 80:
        return None

    turns: list[str] = [f"### Opening ({kind.upper()}) — @{author} ({created})\n\n{op_body}"]
    turn_n = 0
    for c in rec.get("comments") or []:
        c_author = str(c.get("author") or "").strip()
        if is_bot_login(c_author):
            continue
        raw_c = str(c.get("body") or "")
        if _NOT_A_CONTRIBUTION_RE.search(raw_c):
            continue
        c_body = clean_github_body(raw_c)
        if len(c_body) < 40 or _TRIVIAL_COMMENT_RE.match(c_body):
            continue
        turn_n += 1
        c_date = str(c.get("created_at") or "")[:10]
        flags: list[str] = []
        if c.get("is_answer"):
            flags.append("Accepted Answer")
        if c.get("reply_to"):
            flags.append(f"reply to @{c['reply_to']}")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        turns.append(f"### Turn {turn_n} — @{c_author} ({c_date}){flag_str}\n\n{c_body}")

    # Require either at least one substantive reply OR a rich standalone SEP/specification proposal (>= 500 chars)
    is_sep_or_rfc = bool(
        re.search(r"\bsep[\s-]?\d+|\brfc\b|proposal|specification", title + " " + " ".join(labels) + " " + category, re.I)
    )
    if turn_n == 0 and not (is_sep_or_rfc and len(op_body) >= 500):
        return None

    kind_label = {"discussion": "Discussion", "issue": "Issue", "pr": "PR"}.get(kind, kind.title())
    num_str = f" #{number}" if number is not None else ""
    meta_parts = [f"Repository: {repo}", f"Licence: {lic_tag}"]
    if category:
        meta_parts.append(f"Category: {category}")
    if labels:
        meta_parts.append(f"Labels: {', '.join(labels[:8])}")
    if rec.get("url"):
        meta_parts.append(f"URL: {rec['url']}")

    full = f"== [{kind_label}{num_str}] {title} ==\n" + " · ".join(meta_parts) + "\n\n" + "\n\n".join(turns)
    if len(full) < min_chars:
        return None
    return full


def _iter_discussion_pieces(disc_dir: Path) -> Iterator[str]:
    if not disc_dir.is_dir():
        return
    seen_ids: set[str] = set()
    for jp in sorted(disc_dir.rglob("*.jsonl")):
        with jp.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Verify repo licence recorded on the thread is strictly commercial-permissive (allowlist)
                lic_tag = str(rec.get("repo_license") or "").strip()
                if not lic_tag or _DISALLOWED_LIC_RE.search(lic_tag):
                    continue
                if not (_ALLOWED_SHORT_TAG_RE.match(lic_tag) or classify_license_text(lic_tag)):
                    continue
                uid = f"{rec.get('repo')}:{rec.get('kind')}:{rec.get('number')}"
                if uid in seen_ids:
                    continue
                seen_ids.add(uid)
                formatted = format_github_thread(rec)
                if formatted is not None:
                    yield formatted


# ------------------------------------------------------------------------------------------------ Dispatch & Registration

def _pieces_for_key(key: str) -> Iterator[str]:
    if key == "tool-mcp-spec":
        return _iter_spec_pieces(_spec_repo_dir())
    if key == "tool-mcp-docs":
        return _iter_docs_pieces(_spec_repo_dir())
    if key == "tool-mcp-extensions":
        return _iter_repo_collection(EXTENSION_REPOS, max_code_bytes=200_000, include_tests=False)
    if key == "tool-mcp-sdks":
        return _iter_repo_collection(SDK_REPOS, max_code_bytes=180_000, include_tests=False)
    if key == "for-mcp-discussions":
        return _iter_discussion_pieces(mcp_root() / "discussions")
    return iter(())


class McpCorpusSource:
    unsigned = True

    def __init__(self, key: str, meta: dict[str, Any]):
        self.key = key
        self.meta = meta
        self.prefix = meta["prefix"]
        self.name = meta["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_: Any) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        seen = 0
        for idx, book in enumerate(_pack_volumes(self.key, _pieces_for_key(self.key)), 1):
            if idx <= offset:
                continue
            yield book
            seen += 1
            if limit is not None and seen >= limit:
                return


for _k, _m in SOURCES.items():
    register_bulk(McpCorpusSource(_k, _m))
del _k, _m


# ------------------------------------------------------------------------------------------------ CLI Summary

def count(keys: Iterable[str] | None = None, log=print) -> dict[str, dict[str, Any]]:
    """Count volumes, documents (pieces), characters, and estimated tokens for each MCP source."""
    out: dict[str, dict[str, Any]] = {}
    for key in (keys or SOURCES):
        vols = chars = pieces = dropped = 0
        for b in _pack_volumes(key, _pieces_for_key(key)):
            vols += 1
            chars += len(b.text)
            pieces += int(b.extra.get("pieces") or 0)
            dropped += int(b.extra.get("left_out_for_evals") or 0)
        s = SOURCES[key]
        out[key] = {
            "volumes": vols,
            "documents": pieces,
            "chars": chars,
            "est_tokens": int(chars * 0.25),
            "left_out_for_evals": dropped,
            "rights": s["rights"],
            "tier": "commercial",
        }
        log(
            f"{key:24s} | commercial | rights={s['rights']:19s} | "
            f"vols={vols:4d} | docs={pieces:7,d} | chars={chars:12,d} | ~tok={int(chars * 0.25):11,d} | eval_drop={dropped:,d}"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Commercial Model Context Protocol (MCP) corpus summary")
    ap.add_argument("what", choices=["count", "list"])
    ap.add_argument("--source", default="", help="Single source key (default: all)")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    if args.what == "list":
        for k, s in SOURCES.items():
            print(f"{k:24s}  COMMERCIAL  wing={s['wing']:8s}  rights={s['rights']}")
        return 0
    selected = [args.source] if args.source else list(SOURCES)
    res = count(selected, log=(lambda *_: None) if args.as_json else print)
    if args.as_json:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
