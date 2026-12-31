"""Micro-SWE: zero-Docker localized patch-fix benchmark (60 original tasks: 40 Python + 20 JS).

Measures the real-world software engineering loop that small-to-medium local models perform:
reading a multi-function/multi-class module, an issue report, and a failing traceback,
localizing the defect, and emitting a surgical patch that passes both the public regression
test and hidden anti-regression tests inside `coding_suite`'s OS-sandboxed runner.

All 60 tasks are original, self-contained, and verified against a strict 3-lock contract:
1. `buggy_code + public_test + hidden_tests` MUST FAIL.
2. `apply_model_patch(buggy_code, reference_patch) + public_test + hidden_tests` MUST PASS.
3. Context buckets reflect real prompt lengths: `>= 24` tasks in `short_<=2k` (<= 1,800 est. tokens)
   and `>= 24` tasks in `long_>2k` (>= 2,100 and < 6,000 est. tokens).
"""

from __future__ import annotations

import ast
import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from nothingup.eval.benchmarks import coding_suite, common
from nothingup.eval.benchmarks.adapters import batch_generate_chat, strip_ship_thought

CATEGORIES: tuple[str, ...] = (
    "boundary_slicing",
    "state_aliasing",
    "parsing_serialization",
    "ordering_concurrency",
    "numeric_finance",
    "path_security",
    "tree_config",
    "protocol_http",
    "cli_validation",
    "data_pipeline",
)

CONTEXT_BUCKETS: tuple[str, ...] = ("short_<=2k", "long_>2k")


@dataclass(frozen=True)
class MicroSWETask:
    """Single self-contained localized patch-fix task."""

    id: str
    language: str  # "python" | "javascript"
    category: str
    context_bucket: str  # "short_<=2k" | "long_>2k"
    filename: str
    issue_title: str
    bug_report: str
    failing_traceback: str
    buggy_code: str
    reference_patch: str
    public_test: str
    hidden_tests: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "language": self.language,
            "category": self.category,
            "context_bucket": self.context_bucket,
            "filename": self.filename,
            "issue_title": self.issue_title,
            "bug_report": self.bug_report,
            "failing_traceback": self.failing_traceback,
            "buggy_code": self.buggy_code,
            "reference_patch": self.reference_patch,
            "public_test": self.public_test,
            "hidden_tests": self.hidden_tests,
        }


# ---------------------------------------------------------------------------
# Thought stripping & 3-format patch applier
# ---------------------------------------------------------------------------

_MATCHED_THINK_RE = re.compile(r"<think>.*?</think>|<thinking>.*?</thinking>", re.DOTALL | re.IGNORECASE)
_STRAY_CLOSE_RE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)
_PATCH_SIGNAL_RE = re.compile(r"(<{5,}\s*SEARCH|@@\s*-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s*@@|```)", re.IGNORECASE)
_SR_BLOCK_RE = re.compile(
    r"<{5,}\s*SEARCH[^\n]*\r?\n(.*?)\r?\n={5,}[^\n]*\r?\n(.*?)(?:\r?\n)?[ \t]*>{5,}\s*REPLACE[^\n]*",
    re.DOTALL,
)
_SR_EMPTY_SEARCH_RE = re.compile(
    r"<{5,}\s*SEARCH[^\n]*\r?\n(.*?)\r?\n={5,}[^\n]*\r?\n>{5,}\s*REPLACE[^\n]*",
    re.DOTALL,
)
_HUNK_HEADER_RE = re.compile(r"^@@\s*-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s*@@")
_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def _strip_thought(raw: str) -> str:
    """Strip `<think>...</think>` reasoning while guarding against stray `</think>` tags."""
    s = (raw or "").replace("\r\n", "\n")
    # First remove well-formed <think>...</think> and <thinking>...</thinking> blocks.
    s = _MATCHED_THINK_RE.sub("", s)
    # Guard against an unopened/stray closing tag (before or after the patch).
    m = _STRAY_CLOSE_RE.search(s)
    if m is not None:
        before = s[: m.start()]
        after = s[m.end() :]
        if _PATCH_SIGNAL_RE.search(after):
            s = after
        elif _PATCH_SIGNAL_RE.search(before):
            s = before
        else:
            return strip_ship_thought(s)
    if "<answer>" in s:
        s = s.split("<answer>", 1)[1]
    for tag in ("</answer>", "<end>", "<eos>", "<question>"):
        if tag in s:
            s = s.split(tag, 1)[0]
    return s.strip()


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _replace_stripped_lines(source: str, search: str, replace: str) -> str | None:
    """Replace the first contiguous block matching `search` modulo leading/trailing whitespace."""
    src_lines = source.split("\n")
    s_lines = search.split("\n")
    if not s_lines:
        return None
    s_stripped = [ln.strip() for ln in s_lines]
    m = len(s_stripped)
    for i in range(len(src_lines) - m + 1):
        window = src_lines[i : i + m]
        if [ln.strip() for ln in window] == s_stripped:
            # Align replacement indentation to matched source block if first non-empty lines differ.
            src_ind = next((_leading_ws(ln) for ln in window if ln.strip()), "")
            pat_ind = next((_leading_ws(ln) for ln in s_lines if ln.strip()), "")
            r_lines = replace.split("\n") if replace != "" else []
            adjusted: list[str] = []
            for rln in r_lines:
                if not rln.strip():
                    adjusted.append("")
                elif pat_ind and rln.startswith(pat_ind):
                    adjusted.append(src_ind + rln[len(pat_ind) :])
                elif not pat_ind and src_ind:
                    adjusted.append(src_ind + rln)
                else:
                    adjusted.append(rln)
            new_lines = src_lines[:i] + adjusted + src_lines[i + m :]
            return "\n".join(new_lines)
    return None


def _apply_search_replace(source: str, text: str) -> str | None:
    blocks = [(m.group(1), m.group(2)) for m in _SR_BLOCK_RE.finditer(text)]
    if not blocks:
        # Fallback for empty replacement section with no blank line between ==== and >>>>.
        blocks = [(m.group(1), "") for m in _SR_EMPTY_SEARCH_RE.finditer(text)]
    if not blocks:
        return None
    cur = source.replace("\r\n", "\n")
    for raw_search, raw_replace in blocks:
        search = raw_search.replace("\r\n", "\n")
        replace = raw_replace.replace("\r\n", "\n")
        if search == "":
            return None
        if search in cur:
            cur = cur.replace(search, replace, 1)
            continue
        fallback = _replace_stripped_lines(cur, search, replace)
        if fallback is None:
            return None
        cur = fallback
    return cur


def _extract_diff_text(text: str) -> str | None:
    fenced_diffs = [
        m.group(2)
        for m in _FENCE_RE.finditer(text)
        if m.group(1).lower() in ("diff", "patch", "udiff")
        and _HUNK_HEADER_RE.search("\n".join(ln for ln in m.group(2).splitlines() if ln.startswith("@@")))
    ]
    if fenced_diffs:
        return fenced_diffs[0]
    if any(_HUNK_HEADER_RE.match(ln) for ln in text.splitlines()):
        return text
    return None


def _apply_unified_diff(source: str, text: str) -> str | None:
    diff_text = _extract_diff_text(text)
    if diff_text is None:
        return None
    raw_lines = diff_text.replace("\r\n", "\n").split("\n")
    hunks: list[tuple[int, list[str], list[str]]] = []
    i = 0
    while i < len(raw_lines):
        m = _HUNK_HEADER_RE.match(raw_lines[i])
        if not m:
            i += 1
            continue
        old_start = max(0, int(m.group(1)) - 1)
        i += 1
        old_lines: list[str] = []
        new_lines: list[str] = []
        while i < len(raw_lines):
            ln = raw_lines[i]
            if _HUNK_HEADER_RE.match(ln) or ln.startswith(("diff --git ", "--- ", "+++ ", "index ")):
                break
            if ln.startswith("\\"):
                i += 1
                continue
            if ln.startswith(" "):
                old_lines.append(ln[1:])
                new_lines.append(ln[1:])
            elif ln.startswith("-"):
                old_lines.append(ln[1:])
            elif ln.startswith("+"):
                new_lines.append(ln[1:])
            elif ln == "":
                # Trailing empty line at end of diff text stops hunk parsing.
                break
            else:
                break
            i += 1
        hunks.append((old_start, old_lines, new_lines))
    if not hunks:
        return None

    cur_lines = source.replace("\r\n", "\n").split("\n")
    offset = 0
    for old_start, old_lines, new_lines in hunks:
        m_len = len(old_lines)
        target_idx = max(0, min(len(cur_lines) - m_len, old_start + offset))
        matched_at: int | None = None
        if m_len == 0:
            matched_at = max(0, min(len(cur_lines), old_start + offset))
        else:
            # First search near reported hunk line, then whole file (exact, then stripped).
            candidates: list[int] = []
            for delta in range(0, len(cur_lines) + 1):
                for pos in (target_idx - delta, target_idx + delta):
                    if 0 <= pos <= len(cur_lines) - m_len and pos not in candidates:
                        candidates.append(pos)
            for pos in candidates:
                if cur_lines[pos : pos + m_len] == old_lines:
                    matched_at = pos
                    break
            if matched_at is None:
                old_stripped = [ln.strip() for ln in old_lines]
                for pos in candidates:
                    if [ln.strip() for ln in cur_lines[pos : pos + m_len]] == old_stripped:
                        matched_at = pos
                        break
        if matched_at is None:
            return None
        cur_lines = cur_lines[:matched_at] + new_lines + cur_lines[matched_at + m_len :]
        offset += len(new_lines) - m_len
    return "\n".join(cur_lines)


def _splice_python_symbols(source: str, block: str) -> str | None:
    try:
        src_tree = ast.parse(source)
        blk_tree = ast.parse(block)
    except SyntaxError:
        return None
    if not blk_tree.body:
        return None
    if not all(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in blk_tree.body):
        return None

    blk_lines = block.replace("\r\n", "\n").split("\n")
    src_lines = source.replace("\r\n", "\n").split("\n")
    top_level_map: dict[str, ast.stmt] = {}
    all_nodes_by_name: dict[str, list[ast.stmt]] = defaultdict(list)
    for node in src_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_level_map[node.name] = node
    for node in ast.walk(src_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            all_nodes_by_name[node.name].append(node)

    replacements: list[tuple[int, int, list[str]]] = []
    for sym in blk_tree.body:
        assert isinstance(sym, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        target = top_level_map.get(sym.name)
        if target is None:
            matches = all_nodes_by_name.get(sym.name, [])
            if len(matches) != 1:
                return None
            target = matches[0]
        start_src = (
            min(d.lineno for d in getattr(target, "decorator_list", []))
            if getattr(target, "decorator_list", [])
            else target.lineno
        ) - 1
        end_src = target.end_lineno
        if end_src is None:
            return None
        start_blk = (
            min(d.lineno for d in getattr(sym, "decorator_list", []))
            if getattr(sym, "decorator_list", [])
            else sym.lineno
        ) - 1
        end_blk = sym.end_lineno
        if end_blk is None:
            return None
        snippet = blk_lines[start_blk:end_blk]
        # Re-indent snippet if splicing a method inside a class.
        src_ind = _leading_ws(src_lines[start_src])
        blk_ind = _leading_ws(snippet[0]) if snippet else ""
        if src_ind != blk_ind:
            adjusted: list[str] = []
            for ln in snippet:
                if not ln.strip():
                    adjusted.append("")
                elif blk_ind and ln.startswith(blk_ind):
                    adjusted.append(src_ind + ln[len(blk_ind) :])
                else:
                    adjusted.append(src_ind + ln)
            snippet = adjusted
        replacements.append((start_src, end_src, snippet))

    # Apply bottom-up so earlier line numbers stay valid.
    replacements.sort(key=lambda r: r[0], reverse=True)
    for start_src, end_src, snippet in replacements:
        src_lines = src_lines[:start_src] + snippet + src_lines[end_src:]
    return "\n".join(src_lines)


def _find_js_block_end(lines: list[str], start_idx: int) -> int | None:
    """Return inclusive line index closing the first `{...}` block starting at or after `start_idx`."""
    depth = 0
    saw_open = False
    in_single = False
    in_double = False
    in_template = False
    in_block_comment = False
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        j = 0
        n = len(line)
        while j < n:
            ch = line[j]
            nxt = line[j + 1] if j + 1 < n else ""
            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    j += 2
                    continue
                j += 1
                continue
            if in_single:
                if ch == "\\":
                    j += 2
                    continue
                if ch == "'":
                    in_single = False
                j += 1
                continue
            if in_double:
                if ch == "\\":
                    j += 2
                    continue
                if ch == '"':
                    in_double = False
                j += 1
                continue
            if in_template:
                if ch == "\\":
                    j += 2
                    continue
                if ch == "`":
                    in_template = False
                j += 1
                continue
            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                j += 2
                continue
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "`":
                in_template = True
            elif ch == "{":
                depth += 1
                saw_open = True
            elif ch == "}":
                depth -= 1
                if saw_open and depth == 0:
                    return idx
            j += 1
    return None


_JS_DEF_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\s+(\w+)|class\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=)"
)


def _splice_js_symbol(source: str, block: str) -> str | None:
    blk_lines = block.replace("\r\n", "\n").strip("\n").split("\n")
    first_nonempty = next((ln for ln in blk_lines if ln.strip()), "")
    m = _JS_DEF_RE.match(first_nonempty.strip())
    if not m:
        return None
    name = m.group(1) or m.group(2) or m.group(3)
    if not name:
        return None

    src_lines = source.replace("\r\n", "\n").split("\n")
    sym_re = re.compile(
        rf"^(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\s+{re.escape(name)}\b|class\s+{re.escape(name)}\b|(?:const|let|var)\s+{re.escape(name)}\s*=)"
    )
    matches = [i for i, ln in enumerate(src_lines) if sym_re.match(ln.lstrip()) and len(_leading_ws(ln)) == 0]
    if not matches:
        matches = [i for i, ln in enumerate(src_lines) if sym_re.match(ln.lstrip())]
    if len(matches) != 1:
        return None
    start_idx = matches[0]
    end_idx = _find_js_block_end(src_lines, start_idx)
    if end_idx is None:
        return None
    return "\n".join(src_lines[:start_idx] + blk_lines + src_lines[end_idx + 1 :])


def _apply_fenced_code(source: str, text: str, language: str) -> tuple[str | None, str]:
    candidates: list[tuple[int, str]] = []
    for m in _FENCE_RE.finditer(text):
        lang = m.group(1).strip().lower()
        body = m.group(2).replace("\r\n", "\n").rstrip()
        if not body.strip() or lang in ("diff", "patch", "udiff", "text", "txt", "output"):
            continue
        if language == "python" and lang in ("", "python", "py", "python3"):
            score = 2 if lang in ("python", "py", "python3") else 1
            candidates.append((score * 100000 + len(body), body))
        elif language == "javascript" and lang in ("", "js", "javascript", "mjs", "cjs", "ts"):
            score = 2 if lang in ("js", "javascript", "mjs", "cjs") else 1
            candidates.append((score * 100000 + len(body), body))
        elif lang == "":
            candidates.append((len(body), body))
    if not candidates:
        return None, "none"

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    block = candidates[0][1]
    src_lines = source.replace("\r\n", "\n").split("\n")
    blk_lines = block.split("\n")

    if language == "python":
        try:
            src_tree = ast.parse(source)
            blk_tree = ast.parse(block)
            blk_defs = [
                n for n in blk_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            src_defs = [
                n for n in src_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
        except SyntaxError:
            blk_defs = []
            src_defs = []
        if len(blk_defs) >= 2 and len(blk_defs) >= max(2, int(len(src_defs) * 0.5)):
            return block, "full_file"
        if len(blk_lines) >= max(8, int(len(src_lines) * 0.6)):
            return block, "full_file"
        spliced = _splice_python_symbols(source, block)
        if spliced is not None:
            return spliced, "symbol_splice"
        return block, "full_file"

    # JavaScript
    js_top_defs = sum(1 for ln in blk_lines if _JS_DEF_RE.match(ln))
    if js_top_defs >= 2 or len(blk_lines) >= max(8, int(len(src_lines) * 0.6)):
        return block, "full_file"
    spliced_js = _splice_js_symbol(source, block)
    if spliced_js is not None:
        return spliced_js, "symbol_splice"
    return block, "full_file"


def apply_model_patch(source: str, completion: str, language: str = "python") -> tuple[str | None, str]:
    """Extract and apply a model patch in SEARCH/REPLACE, unified diff, or fenced-code format.

    Returns `(patched_code, patch_format)` where `patch_format` is one of:
    `"search_replace"`, `"unified_diff"`, `"full_file"`, `"symbol_splice"`, `"none"`.
    """
    cleaned = _strip_thought(completion)
    if not cleaned:
        return None, "none"

    if "SEARCH" in cleaned and "REPLACE" in cleaned and "<<<<<" in cleaned:
        patched = _apply_search_replace(source, cleaned)
        if patched is not None:
            return patched, "search_replace"

    if "@@" in cleaned and _HUNK_HEADER_RE.search("\n".join(ln for ln in cleaned.splitlines() if ln.startswith("@@"))):
        patched = _apply_unified_diff(source, cleaned)
        if patched is not None:
            return patched, "unified_diff"

    if "```" in cleaned:
        patched, fmt = _apply_fenced_code(source, cleaned, language)
        if patched is not None:
            return patched, fmt

    return None, "none"


# ---------------------------------------------------------------------------
# Prompting, loading, and sandboxed evaluation
# ---------------------------------------------------------------------------


def micro_swe_prompt(item: dict[str, Any]) -> str:
    """Build the neutral localized-patch prompt for a `Micro-SWE` task."""
    lang_tag = "python" if item["language"] == "python" else "javascript"
    return (
        f"You are fixing a bug in `{item['filename']}`.\n\n"
        f"### Issue: {item['issue_title']}\n"
        f"{item['bug_report'].strip()}\n\n"
        f"### Failing Test / Traceback\n"
        f"```\n{item['failing_traceback'].strip()}\n```\n\n"
        f"### Source File (`{item['filename']}`)\n"
        f"```{lang_tag}\n{item['buggy_code'].rstrip()}\n```\n\n"
        "Provide a minimal patch fixing the bug using a SEARCH/REPLACE block:\n"
        "<<<<<<< SEARCH\n"
        "<exact lines from the file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "(A unified diff or fenced fixed code block is also accepted.)"
    )


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def _build_test_script(item: dict[str, Any], code: str) -> str:
    return f"{code.rstrip()}\n\n{item['public_test'].rstrip()}\n\n{item['hidden_tests'].rstrip()}\n"


def run_task_code(item: dict[str, Any], code: str, *, timeout: float = 10.0) -> tuple[bool, str]:
    src = _build_test_script(item, code)
    if item["language"] == "python":
        return coding_suite.run_python(src, timeout=timeout)
    return coding_suite.run_node(src, timeout=timeout)


def _stratified_sample(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(rows):
        return rows
    # Deterministic interleaving across (context_bucket, language) strata so small pilots stay balanced.
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["context_bucket"], r["language"])].append(r)
    ordered_keys = sorted(groups.keys())
    interleaved: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for k in ordered_keys:
            if idx < len(groups[k]):
                interleaved.append(groups[k][idx])
                added = True
        if not added:
            break
        idx += 1
    _ = seed  # deterministic stratified order across pilots
    return interleaved[:limit]


def load_micro_swe(
    limit: int | None = None,
    *,
    seed: int = 42,
    language: str | None = None,
) -> list[dict[str, Any]]:
    """Return Micro-SWE tasks filtered by leak scan and optional language / stratified limit."""
    gone = coding_suite.leaked_ids("micro-swe")
    rows = [t.to_dict() for t in MICRO_SWE_TASKS if t.id not in gone]
    if language is not None:
        rows = [r for r in rows if r["language"] == language]
    if limit is not None and limit > 0:
        rows = _stratified_sample(rows, limit, seed=seed)
    return rows


def eval_micro_swe(
    adapter: Any,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int = 512,
    timeout: float = 10.0,
    batch_size: int = 4,
    return_items: bool = False,
) -> dict[str, Any]:
    """Evaluate `adapter` on `Micro-SWE` items using OS-sandboxed Python/Node execution."""
    node_available = shutil.which("node") is not None
    runnable: list[dict[str, Any]] = []
    skipped_no_node = 0
    for it in items:
        if it["language"] == "javascript" and not node_available:
            skipped_no_node += 1
            continue
        runnable.append(it)

    prompts = [micro_swe_prompt(it) for it in runnable]
    gens = batch_generate_chat(adapter, prompts, max_new_tokens, batch_size=batch_size)

    ok = 0
    applied = 0
    lang_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    bucket_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    cat_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    fmt_counts: Counter[str] = Counter()
    item_rows: list[dict[str, Any]] = []

    for it, gen in zip(runnable, gens, strict=True):
        patched, fmt = apply_model_patch(it["buggy_code"], gen, language=it["language"])
        fmt_counts[fmt] += 1
        passed = False
        if patched is not None:
            applied += 1
            passed = bool(run_task_code(it, patched, timeout=timeout)[0])
        if passed:
            ok += 1
        lang_counts[it["language"]][1] += 1
        bucket_counts[it["context_bucket"]][1] += 1
        cat_counts[it["category"]][1] += 1
        if passed:
            lang_counts[it["language"]][0] += 1
            bucket_counts[it["context_bucket"]][0] += 1
            cat_counts[it["category"]][0] += 1
        if return_items:
            item_rows.append(
                {
                    "id": it["id"],
                    "ok": passed,
                    "pred": fmt,
                    "gold": it["category"],
                    "language": it["language"],
                    "context_bucket": it["context_bucket"],
                    "patch_applied": patched is not None,
                }
            )

    n = len(runnable)
    score = common.proportion_score(ok, n)
    out: dict[str, Any] = {
        "value": score["value"],
        "pass@1": score["value"],
        "se": score["se"],
        "n": n,
        "of": len(MICRO_SWE_TASKS),
        "passed": ok,
        "patch_apply_rate": (applied / n) if n else 0.0,
        "skipped_no_node": skipped_no_node,
        "by_language": {k: (v[0] / v[1] if v[1] else 0.0) for k, v in sorted(lang_counts.items())},
        "by_context_bucket": {k: (v[0] / v[1] if v[1] else 0.0) for k, v in sorted(bucket_counts.items())},
        "by_category": {k: (v[0] / v[1] if v[1] else 0.0) for k, v in sorted(cat_counts.items())},
        "format_counts": dict(sorted(fmt_counts.items())),
    }
    if not math.isfinite(out["se"]):
        out["se"] = 0.0
    if return_items:
        out["items"] = item_rows
    return out


# ---------------------------------------------------------------------------
# 60 Verified Original Tasks (40 Python + 20 JavaScript)
# ---------------------------------------------------------------------------

MICRO_SWE_TASKS: tuple[MicroSWETask, ...] = (
    # ==================== 1. boundary_slicing ====================
    MicroSWETask(
        id="micro-swe/py/001-pagination-slice",
        language="python",
        category="boundary_slicing",
        context_bucket="short_<=2k",
        filename="src/api/pagination.py",
        issue_title="has_next stays True on exact last page boundary",
        bug_report=(
            "When total item count is an exact multiple of `page_size`, requesting the final page "
            "incorrectly reports `has_next=True` and sets `next_page` past the end of the dataset."
        ),
        failing_traceback=(
            "AssertionError: assert PageResult(items=[4, 5], page=3, page_size=2, total=6, total_pages=3, has_next=True, has_prev=True).has_next is False"
        ),
        buggy_code='''\
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Generic, Sequence, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class PageResult(Generic[T]):
    """Normalized page envelope returned by REST list endpoints."""

    items: list[T]
    page: int
    page_size: int
    total: int
    total_pages: int
    has_next: bool
    has_prev: bool

    @property
    def next_page(self) -> int | None:
        return self.page + 1 if self.has_next else None

    @property
    def prev_page(self) -> int | None:
        return self.page - 1 if self.has_prev else None


def normalize_page_params(page: int, page_size: int, max_size: int = 100) -> tuple[int, int]:
    """Clamp pagination parameters to safe positive ranges."""
    clean_page = max(1, int(page))
    clean_size = min(max(1, int(page_size)), max_size)
    return clean_page, clean_size


def paginate(items: Sequence[T], page: int = 1, page_size: int = 20) -> PageResult[T]:
    """Slice a sequence into a 1-indexed `PageResult`."""
    page, page_size = normalize_page_params(page, page_size)
    total = len(items)
    total_pages = math.ceil(total / page_size) if total > 0 else 0
    start = (page - 1) * page_size
    end = start + page_size
    sliced = list(items[start:end])
    has_prev = page > 1 and total > 0
    has_next = end <= total
    return PageResult(
        items=sliced,
        page=page,
        page_size=page_size,
        total=total,
        total_pages=total_pages,
        has_next=has_next,
        has_prev=has_prev,
    )


def iter_pages(items: Sequence[T], page_size: int = 20):
    """Yield successive `PageResult` envelopes until exhausted."""
    page = 1
    while True:
        res = paginate(items, page=page, page_size=page_size)
        if not res.items:
            break
        yield res
        if not res.has_next:
            break
        page += 1
''',
        reference_patch='''\
<<<<<<< SEARCH
    has_next = end <= total
=======
    has_next = end < total
>>>>>>> REPLACE''',
        public_test='''\
res = paginate([0, 1, 2, 3, 4, 5], page=3, page_size=2)
assert res.items == [4, 5]
assert res.has_next is False
assert res.next_page is None
''',
        hidden_tests='''\
assert paginate([0, 1, 2, 3, 4, 5], page=1, page_size=2).has_next is True
assert paginate([0, 1, 2, 3, 4, 5], page=2, page_size=2).has_next is True
assert paginate([0, 1, 2, 3, 4], page=3, page_size=2).items == [4]
assert paginate([0, 1, 2, 3, 4], page=3, page_size=2).has_next is False
assert paginate([], page=1, page_size=10).has_next is False
assert paginate([], page=1, page_size=10).has_prev is False
assert paginate([1, 2], page=1, page_size=2).has_next is False
assert paginate([1, 2], page=1, page_size=2).total_pages == 1
assert [p.items for p in iter_pages([1, 2, 3, 4], page_size=2)] == [[1, 2], [3, 4]]
assert normalize_page_params(0, 500) == (1, 100)
''',
    ),
    MicroSWETask(
        id="micro-swe/py/002-log-window-tail",
        language="python",
        category="boundary_slicing",
        context_bucket="short_<=2k",
        filename="src/observability/log_window.py",
        issue_title="tail(0) returns all buffered lines instead of empty list",
        bug_report=(
            "`LogWindow.tail(0)` returns the entire buffer because Python evaluates `buf[-0:]` as `buf[0:]`. "
            "Negative limits should also return an empty list."
        ),
        failing_traceback=(
            "AssertionError: expected [] for tail(0), got ['boot', 'ready', 'req']"
        ),
        buggy_code='''\
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class LogRecord:
    seq: int
    level: str
    message: str


class LogWindow:
    """Bounded in-memory log buffer supporting tail, range, and level filtering."""

    def __init__(self, max_lines: int = 1000) -> None:
        if max_lines <= 0:
            raise ValueError("max_lines must be positive")
        self._max_lines = max_lines
        self._records: deque[LogRecord] = deque(maxlen=max_lines)
        self._next_seq = 1

    def append(self, message: str, level: str = "INFO") -> LogRecord:
        rec = LogRecord(seq=self._next_seq, level=level.upper(), message=message)
        self._next_seq += 1
        self._records.append(rec)
        return rec

    def extend(self, messages: Iterable[str], level: str = "INFO") -> list[LogRecord]:
        return [self.append(msg, level=level) for msg in messages]

    def tail(self, limit: int) -> list[str]:
        """Return up to the last `limit` log messages in chronological order."""
        items = list(self._records)
        return [rec.message for rec in items[-limit:]]

    def filter_level(self, level: str) -> list[LogRecord]:
        target = level.upper()
        return [rec for rec in self._records if rec.level == target]

    def since(self, seq: int) -> list[LogRecord]:
        return [rec for rec in self._records if rec.seq > seq]

    def __len__(self) -> int:
        return len(self._records)
''',
        reference_patch='''\
<<<<<<< SEARCH
    def tail(self, limit: int) -> list[str]:
        """Return up to the last `limit` log messages in chronological order."""
        items = list(self._records)
        return [rec.message for rec in items[-limit:]]
=======
    def tail(self, limit: int) -> list[str]:
        """Return up to the last `limit` log messages in chronological order."""
        if limit <= 0:
            return []
        items = list(self._records)
        return [rec.message for rec in items[-limit:]]
>>>>>>> REPLACE''',
        public_test='''\
win = LogWindow(max_lines=5)
win.extend(["boot", "ready", "req"])
assert win.tail(0) == [], f"expected [] for tail(0), got {win.tail(0)}"
''',
        hidden_tests='''\
win = LogWindow(max_lines=5)
win.extend(["a", "b", "c", "d"])
assert win.tail(-2) == []
assert win.tail(1) == ["d"]
assert win.tail(2) == ["c", "d"]
assert win.tail(10) == ["a", "b", "c", "d"]
err = win.append("boom", level="error")
assert [r.message for r in win.filter_level("ERROR")] == ["boom"]
assert [r.seq for r in win.since(3)] == [4, err.seq]
assert len(win) == 5
''',
    ),
    MicroSWETask(
        id="micro-swe/py/003-chunk-overlap-merge",
        language="python",
        category="boundary_slicing",
        context_bucket="long_>2k",
        filename="src/nlp/chunker.py",
        issue_title="sliding_chunks duplicates trailing window when end aligns exactly",
        bug_report=(
            "In `DocumentChunker.sliding_chunks`, once a window reaches the end of the token stream "
            "(`end == len(tokens)`), the loop advances by `stride` and emits an extra redundant tail "
            "chunk that is completely contained inside the previous chunk."
        ),
        failing_traceback=(
            "AssertionError: expected [['t0','t1','t2','t3'], ['t2','t3','t4','t5']], "
            "got [['t0','t1','t2','t3'], ['t2','t3','t4','t5'], ['t4','t5']]"
        ),
        buggy_code='''\
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

_TOKEN_RE = re.compile(r"\\S+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\\s+")


@dataclass(frozen=True)
class ChunkMetadata:
    """Provenance and token statistics attached to each emitted chunk."""

    doc_id: str
    chunk_index: int
    start_token: int
    end_token: int
    overlap_tokens: int
    digest: str
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def token_count(self) -> int:
        return self.end_token - self.start_token


@dataclass(frozen=True)
class TextChunk:
    text: str
    tokens: list[str]
    metadata: ChunkMetadata


def tokenize_whitespace(text: str) -> list[str]:
    """Split text into non-empty whitespace-delimited tokens."""
    return _TOKEN_RE.findall(text or "")


def compute_chunk_digest(doc_id: str, start: int, end: int, tokens: Sequence[str]) -> str:
    """Return a deterministic short SHA-256 fingerprint for deduplication."""
    h = hashlib.sha256()
    h.update(f"{doc_id}:{start}:{end}:".encode("utf-8"))
    h.update(" ".join(tokens).encode("utf-8"))
    return h.hexdigest()[:16]


def estimate_reading_seconds(token_count: int, wpm: int = 220) -> float:
    """Estimate human reading time in seconds for a chunk of tokens."""
    if token_count <= 0 or wpm <= 0:
        return 0.0
    return (token_count / float(wpm)) * 60.0


def normalize_paragraphs(text: str) -> list[str]:
    """Normalize line endings and return non-empty paragraphs."""
    cleaned = (text or "").replace("\\r\\n", "\\n").replace("\\r", "\\n")
    blocks = re.split(r"\\n\\s*\\n", cleaned)
    return [re.sub(r"\\s+", " ", blk).strip() for blk in blocks if blk.strip()]


def split_sentences(text: str) -> list[str]:
    """Lightweight sentence splitter for paragraph-aware fallback chunking."""
    stripped = (text or "").strip()
    if not stripped:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]


class ChunkFilter:
    """Configurable post-filter removing boilerplate or overly short chunks."""

    def __init__(self, min_tokens: int = 1, blocked_prefixes: Iterable[str] = ()) -> None:
        self.min_tokens = max(0, int(min_tokens))
        self.blocked_prefixes = tuple(p.lower() for p in blocked_prefixes)

    def accepts(self, chunk: TextChunk) -> bool:
        if chunk.metadata.token_count < self.min_tokens:
            return False
        low = chunk.text.lower().lstrip()
        return not any(low.startswith(pref) for pref in self.blocked_prefixes)

    def apply(self, chunks: Sequence[TextChunk]) -> list[TextChunk]:
        return [c for c in chunks if self.accepts(c)]


class DocumentChunker:
    """Produces deterministic overlapping token windows for retrieval indexing."""

    def __init__(self, chunk_size: int = 256, overlap: int = 32) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        self.stride = self.chunk_size - self.overlap

    def sliding_chunks(self, tokens: Sequence[str]) -> list[list[str]]:
        """Return overlapping windows covering `tokens` without redundant tail subsets."""
        tok_list = list(tokens)
        n = len(tok_list)
        if n == 0:
            return []
        windows: list[list[str]] = []
        start = 0
        while start < n:
            end = min(start + self.chunk_size, n)
            windows.append(tok_list[start:end])
            start += self.stride
        return windows

    def chunk_document(
        self,
        doc_id: str,
        text: str,
        *,
        tags: Sequence[str] = (),
        min_tokens: int = 1,
    ) -> list[TextChunk]:
        """Tokenize `text`, build overlapping `TextChunk` records, and filter tiny fragments."""
        tokens = tokenize_whitespace(text)
        windows = self.sliding_chunks(tokens)
        results: list[TextChunk] = []
        start = 0
        for idx, win in enumerate(windows):
            end = start + len(win)
            overlap_used = 0 if idx == 0 else self.overlap
            meta = ChunkMetadata(
                doc_id=doc_id,
                chunk_index=idx,
                start_token=start,
                end_token=end,
                overlap_tokens=overlap_used,
                digest=compute_chunk_digest(doc_id, start, end, win),
                tags=tuple(tags),
            )
            results.append(TextChunk(text=" ".join(win), tokens=win, metadata=meta))
            start += self.stride
        if min_tokens > 1:
            return ChunkFilter(min_tokens=min_tokens).apply(results)
        return results

    def chunk_paragraphs(self, doc_id: str, text: str) -> list[TextChunk]:
        """Chunk each paragraph independently while preserving global chunk numbering."""
        out: list[TextChunk] = []
        for para_idx, para in enumerate(normalize_paragraphs(text)):
            para_chunks = self.chunk_document(
                f"{doc_id}#p{para_idx}",
                para,
                tags=(f"paragraph:{para_idx}",),
            )
            out.extend(para_chunks)
        return out

    def merge_short_windows(self, windows: Sequence[list[str]], min_len: int) -> list[list[str]]:
        """Merge consecutive windows if the trailing window falls below `min_len`."""
        merged = [list(w) for w in windows if w]
        if len(merged) >= 2 and len(merged[-1]) < min_len:
            tail = merged.pop()
            merged[-1].extend(tail)
        return merged

    def describe_layout(self, token_count: int) -> dict[str, int]:
        """Summarize expected chunk geometry for a document of `token_count` tokens."""
        if token_count <= 0:
            return {"tokens": 0, "chunks": 0, "stride": self.stride, "overlap": self.overlap}
        dummy = [f"t{i}" for i in range(token_count)]
        chunks = self.sliding_chunks(dummy)
        return {
            "tokens": token_count,
            "chunks": len(chunks),
            "stride": self.stride,
            "overlap": self.overlap,
        }


def build_index_manifest(docs: Sequence[tuple[str, str]], chunk_size: int = 128, overlap: int = 16) -> dict[str, object]:
    """Build a compact summary manifest across a batch of `(doc_id, text)` tuples."""
    chunker = DocumentChunker(chunk_size=chunk_size, overlap=overlap)
    total_chunks = 0
    total_tokens = 0
    per_doc: dict[str, int] = {}
    for doc_id, body in docs:
        chunks = chunker.chunk_document(doc_id, body)
        per_doc[doc_id] = len(chunks)
        total_chunks += len(chunks)
        total_tokens += len(tokenize_whitespace(body))
    return {
        "doc_count": len(docs),
        "total_tokens": total_tokens,
        "total_chunks": total_chunks,
        "per_doc_chunks": per_doc,
    }


def verify_chunk_coverage(tokens: Sequence[str], windows: Sequence[Sequence[str]]) -> bool:
    """Return True if every token in `tokens` appears in at least one window in order."""
    if not tokens:
        return len(windows) == 0
    flat_seen: list[str] = []
    for win in windows:
        for tok in win:
            if not flat_seen or flat_seen[-1] != tok:
                flat_seen.append(tok)
    dedup_orig: list[str] = []
    for tok in tokens:
        if not dedup_orig or dedup_orig[-1] != tok:
            dedup_orig.append(tok)
    it = iter(flat_seen)
    return all(tok in it for tok in dedup_orig)
''',
        reference_patch='''\
<<<<<<< SEARCH
        while start < n:
            end = min(start + self.chunk_size, n)
            windows.append(tok_list[start:end])
            start += self.stride
        return windows
=======
        while start < n:
            end = min(start + self.chunk_size, n)
            windows.append(tok_list[start:end])
            if end == n:
                break
            start += self.stride
        return windows
>>>>>>> REPLACE''',
        public_test='''\
chunker = DocumentChunker(chunk_size=4, overlap=2)
got = chunker.sliding_chunks(["t0", "t1", "t2", "t3", "t4", "t5"])
assert got == [["t0", "t1", "t2", "t3"], ["t2", "t3", "t4", "t5"]], f"got {got}"
''',
        hidden_tests='''\
c1 = DocumentChunker(chunk_size=4, overlap=2)
assert c1.sliding_chunks([]) == []
assert c1.sliding_chunks(["a", "b"]) == [["a", "b"]]
assert c1.sliding_chunks(["a", "b", "c", "d"]) == [["a", "b", "c", "d"]]
assert c1.sliding_chunks(["0", "1", "2", "3", "4"]) == [["0", "1", "2", "3"], ["2", "3", "4"]]
c2 = DocumentChunker(chunk_size=3, overlap=0)
assert c2.sliding_chunks(["a", "b", "c", "d", "e"]) == [["a", "b", "c"], ["d", "e"]]
docs = c1.chunk_document("d1", "one two three four five six")
assert len(docs) == 2
assert docs[0].metadata.start_token == 0 and docs[0].metadata.end_token == 4
assert docs[1].metadata.start_token == 2 and docs[1].metadata.end_token == 6
assert verify_chunk_coverage(["one", "two", "three", "four", "five", "six"], [d.tokens for d in docs])
assert build_index_manifest([("d1", "a b c d e f")], chunk_size=4, overlap=2)["total_chunks"] == 2
''',
    ),
    MicroSWETask(
        id="micro-swe/py/004-range-coalesce",
        language="python",
        category="boundary_slicing",
        context_bucket="long_>2k",
        filename="src/storage/byte_ranges.py",
        issue_title="Adjacent HTTP byte ranges are not coalesced",
        bug_report=(
            "Inclusive byte range coalescing merges overlapping ranges like `(0, 10)` and `(8, 15)`, "
            "but leaves immediately adjacent ranges `(0, 9)` and `(10, 19)` unmerged, causing redundant "
            "storage read syscalls."
        ),
        failing_traceback=(
            "AssertionError: assert coalesce_ranges([(0, 9), (10, 19)]) == [(0, 19)]"
        ),
        buggy_code='''\
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

_RANGE_HEADER_RE = re.compile(r"^bytes=(.+)$")
_RANGE_PART_RE = re.compile(r"^(\\d*)-(\\d*)$")


class RangeError(ValueError):
    """Raised when an HTTP Range specification cannot be satisfied or parsed."""


@dataclass(frozen=True)
class ByteRange:
    """Inclusive byte range `[start, end]` within an object of known size."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise RangeError(f"Invalid byte range: {self.start}-{self.end}")

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def as_tuple(self) -> tuple[int, int]:
        return (self.start, self.end)

    def to_header(self, total_size: int) -> str:
        return f"bytes {self.start}-{self.end}/{total_size}"

    def contains(self, offset: int) -> bool:
        return self.start <= offset <= self.end

    def overlaps(self, other: ByteRange) -> bool:
        return not (self.end < other.start or other.end < self.start)

    def adjacent(self, other: ByteRange) -> bool:
        return self.end + 1 == other.start or other.end + 1 == self.start


def parse_range_header(header: str, total_size: int) -> list[tuple[int, int]]:
    """Parse an RFC 9110 `Range: bytes=...` header against `total_size`."""
    if total_size < 0:
        raise RangeError("total_size must be non-negative")
    match = _RANGE_HEADER_RE.match((header or "").strip())
    if not match:
        raise RangeError(f"Malformed Range header: {header!r}")
    if total_size == 0:
        raise RangeError("Cannot satisfy range on empty resource")
    ranges: list[tuple[int, int]] = []
    for raw_part in match.group(1).split(","):
        part = raw_part.strip()
        pm = _RANGE_PART_RE.match(part)
        if not pm:
            raise RangeError(f"Malformed byte range spec: {part!r}")
        raw_start, raw_end = pm.groups()
        if raw_start == "" and raw_end == "":
            raise RangeError("Empty byte range spec")
        if raw_start == "":
            suffix = int(raw_end)
            if suffix <= 0:
                raise RangeError("Suffix length must be positive")
            start = max(0, total_size - suffix)
            end = total_size - 1
        elif raw_end == "":
            start = int(raw_start)
            end = total_size - 1
        else:
            start = int(raw_start)
            end = min(int(raw_end), total_size - 1)
        if start >= total_size or start > end:
            raise RangeError(f"Unsatisfiable byte range: {part!r}")
        ranges.append((start, end))
    return ranges


def coalesce_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge overlapping OR immediately adjacent inclusive byte ranges."""
    normalized = sorted((int(s), int(e)) for s, e in ranges)
    if not normalized:
        return []
    merged: list[list[int]] = [[normalized[0][0], normalized[0][1]]]
    for start, end in normalized[1:]:
        prev = merged[-1]
        if start <= prev[1]:
            if end > prev[1]:
                prev[1] = end
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def subtract_ranges(
    base: tuple[int, int],
    holes: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return the remaining sub-ranges of `base` after removing coalesced `holes`."""
    cur_start, cur_end = base
    if cur_start > cur_end:
        return []
    remaining: list[tuple[int, int]] = []
    for h_start, h_end in coalesce_ranges(holes):
        if h_end < cur_start:
            continue
        if h_start > cur_end:
            break
        if h_start > cur_start:
            remaining.append((cur_start, h_start - 1))
        cur_start = max(cur_start, h_end + 1)
        if cur_start > cur_end:
            break
    if cur_start <= cur_end:
        remaining.append((cur_start, cur_end))
    return remaining


def total_bytes(ranges: Iterable[tuple[int, int]]) -> int:
    """Return total unique byte count covered by `ranges`."""
    return sum(end - start + 1 for start, end in coalesce_ranges(ranges))


def split_into_blocks(byte_range: tuple[int, int], block_size: int) -> list[tuple[int, int]]:
    """Partition an inclusive range into fixed-size read blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    start, end = byte_range
    if start > end:
        return []
    out: list[tuple[int, int]] = []
    cursor = start
    while cursor <= end:
        blk_end = min(cursor + block_size - 1, end)
        out.append((cursor, blk_end))
        cursor = blk_end + 1
    return out


class ReadPlan:
    """Coalesced multi-range fetch plan optimizing object-store GET calls."""

    def __init__(self, total_size: int, max_gap: int = 0) -> None:
        self.total_size = total_size
        self.max_gap = max(0, int(max_gap))
        self._requested: list[tuple[int, int]] = []

    def add(self, start: int, end: int) -> None:
        if start < 0 or end >= self.total_size or start > end:
            raise RangeError(f"Out-of-bounds range: {start}-{end} for size {self.total_size}")
        self._requested.append((start, end))

    def add_header(self, header: str) -> None:
        for s, e in parse_range_header(header, self.total_size):
            self._requested.append((s, e))

    def ranges(self) -> list[tuple[int, int]]:
        merged = coalesce_ranges(self._requested)
        if self.max_gap == 0 or len(merged) <= 1:
            return merged
        bridged: list[list[int]] = [[merged[0][0], merged[0][1]]]
        for start, end in merged[1:]:
            if start <= bridged[-1][1] + self.max_gap + 1:
                bridged[-1][1] = max(bridged[-1][1], end)
            else:
                bridged.append([start, end])
        return [(s, e) for s, e in bridged]

    def waste_bytes(self) -> int:
        return total_bytes(self.ranges()) - total_bytes(self._requested)
''',
        reference_patch='''\
<<<<<<< SEARCH
        if start <= prev[1]:
            if end > prev[1]:
                prev[1] = end
=======
        if start <= prev[1] + 1:
            if end > prev[1]:
                prev[1] = end
>>>>>>> REPLACE''',
        public_test='''\
assert coalesce_ranges([(0, 9), (10, 19)]) == [(0, 19)]
''',
        hidden_tests='''\
assert coalesce_ranges([]) == []
assert coalesce_ranges([(10, 19), (0, 9), (20, 20)]) == [(0, 20)]
assert coalesce_ranges([(0, 5), (7, 10)]) == [(0, 5), (7, 10)]
assert coalesce_ranges([(0, 10), (3, 7), (11, 14)]) == [(0, 14)]
assert total_bytes([(0, 9), (10, 19), (5, 12)]) == 20
assert subtract_ranges((0, 10), [(2, 4), (5, 6)]) == [(0, 1), (7, 10)]
plan = ReadPlan(100)
plan.add_header("bytes=0-9, 10-19, 50-59")
assert plan.ranges() == [(0, 19), (50, 59)]
assert plan.waste_bytes() == 0
''',
    ),
    MicroSWETask(
        id="micro-swe/js/041-buffer-frame-slice",
        language="javascript",
        category="boundary_slicing",
        context_bucket="short_<=2k",
        filename="src/net/frame_reader.js",
        issue_title="FrameReader stalls when exact frame length is buffered",
        bug_report=(
            "`FrameReader.popFrame()` checks `this.buffer.length > need` instead of `>= need`, "
            "leaving complete frames stuck in the buffer until another byte arrives."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected frame 'ping' when exact 6 bytes buffered, got null"
        ),
        buggy_code='''\
"use strict";

class FrameReader {
  constructor() {
    this.chunks = [];
    this.buffered = 0;
  }

  push(chunk) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    if (buf.length === 0) return;
    this.chunks.push(buf);
    this.buffered += buf.length;
  }

  _materialize() {
    if (this.chunks.length === 0) return Buffer.alloc(0);
    if (this.chunks.length === 1) return this.chunks[0];
    const combined = Buffer.concat(this.chunks, this.buffered);
    this.chunks = [combined];
    return combined;
  }

  peekLength() {
    if (this.buffered < 2) return null;
    const buf = this._materialize();
    return buf.readUInt16BE(0);
  }

  popFrame() {
    const bodyLen = this.peekLength();
    if (bodyLen === null) return null;
    const totalNeeded = 2 + bodyLen;
    if (this.buffered <= totalNeeded) return null;
    const buf = this._materialize();
    const payload = Buffer.from(buf.subarray(2, totalNeeded));
    const rest = Buffer.from(buf.subarray(totalNeeded));
    this.chunks = rest.length > 0 ? [rest] : [];
    this.buffered = rest.length;
    return payload;
  }

  drainAll() {
    const frames = [];
    while (true) {
      const f = this.popFrame();
      if (f === null) break;
      frames.push(f);
    }
    return frames;
  }
}

function encodeFrame(payload) {
  const body = Buffer.isBuffer(payload) ? payload : Buffer.from(String(payload));
  const header = Buffer.alloc(2);
  header.writeUInt16BE(body.length, 0);
  return Buffer.concat([header, body]);
}

module.exports = { FrameReader, encodeFrame };
''',
        reference_patch='''\
<<<<<<< SEARCH
    if (this.buffered <= totalNeeded) return null;
=======
    if (this.buffered < totalNeeded) return null;
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const reader = new FrameReader();
reader.push(encodeFrame("ping"));
const f = reader.popFrame();
assert.ok(f !== null, "Expected frame 'ping' when exact 6 bytes buffered, got null");
assert.equal(f.toString("utf8"), "ping");
''',
        hidden_tests='''\
const r2 = new FrameReader();
const f1 = encodeFrame("hello");
const f2 = encodeFrame("");
const f3 = encodeFrame("world!");
r2.push(f1.subarray(0, 3));
assert.equal(r2.popFrame(), null);
r2.push(f1.subarray(3));
assert.equal(r2.popFrame().toString("utf8"), "hello");
assert.equal(r2.buffered, 0);
r2.push(Buffer.concat([f2, f3]));
const all = r2.drainAll().map((b) => b.toString("utf8"));
assert.deepEqual(all, ["", "world!"]);
assert.equal(r2.buffered, 0);
assert.equal(r2.peekLength(), null);
''',
    ),
    MicroSWETask(
        id="micro-swe/js/042-calendar-week-window",
        language="javascript",
        category="boundary_slicing",
        context_bucket="long_>2k",
        filename="src/scheduling/week_window.js",
        issue_title="filterEventsInWindow drops events starting at exact window start",
        bug_report=(
            "Half-open window filtering `[windowStart, windowEnd)` should include events starting "
            "at `windowStart` and exclude events starting at `windowEnd`. Currently it uses strict "
            "`>` for the start bound, dropping midnight boundary events."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected event 'standup' starting at exact windowStart to be included"
        ),
        buggy_code='''\
"use strict";

const MS_PER_MINUTE = 60 * 1000;
const MS_PER_HOUR = 60 * MS_PER_MINUTE;
const MS_PER_DAY = 24 * MS_PER_HOUR;

function toEpochMs(value) {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  const parsed = Date.parse(value);
  if (Number.isNaN(parsed)) {
    throw new TypeError(`Invalid timestamp: ${value}`);
  }
  return parsed;
}

function startOfUtcDay(ts) {
  const d = new Date(toEpochMs(ts));
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
}

function endOfUtcDay(ts) {
  return startOfUtcDay(ts) + MS_PER_DAY;
}

function startOfUtcWeek(ts) {
  const dayStart = startOfUtcDay(ts);
  const dow = new Date(dayStart).getUTCDay();
  const mondayOffset = dow === 0 ? -6 : 1 - dow;
  return dayStart + mondayOffset * MS_PER_DAY;
}

function formatUtcIso(ms) {
  return new Date(ms).toISOString();
}

function eventDurationMinutes(event) {
  const s = toEpochMs(event.start);
  const e = toEpochMs(event.end);
  return Math.max(0, Math.round((e - s) / MS_PER_MINUTE));
}

function normalizeEvent(raw) {
  const startMs = toEpochMs(raw.start !== undefined ? raw.start : raw.startMs);
  const rawEnd = raw.end !== undefined ? raw.end : raw.endMs;
  const endMs = rawEnd !== undefined ? toEpochMs(rawEnd) : startMs;
  if (endMs < startMs) {
    throw new RangeError(`Event ${raw.id || raw.title} ends before it starts`);
  }
  return {
    id: raw.id || "",
    title: raw.title || "Untitled",
    calendar: raw.calendar || "default",
    startMs,
    endMs,
    allDay: Boolean(raw.allDay),
    attendees: Array.isArray(raw.attendees) ? [...raw.attendees] : [],
  };
}

function sortEventsChronologically(events) {
  return [...events].sort((a, b) => {
    if (a.startMs !== b.startMs) return a.startMs - b.startMs;
    if (a.endMs !== b.endMs) return a.endMs - b.endMs;
    return a.title.localeCompare(b.title);
  });
}

function filterEventsInWindow(events, windowStart, windowEnd) {
  const startMs = toEpochMs(windowStart);
  const endMs = toEpochMs(windowEnd);
  if (endMs <= startMs) return [];
  const normalized = events.map(normalizeEvent);
  return sortEventsChronologically(
    normalized.filter((ev) => ev.startMs > startMs && ev.startMs < endMs)
  );
}

function detectConflicts(events) {
  const sorted = sortEventsChronologically(events.map(normalizeEvent));
  const pairs = [];
  for (let i = 0; i < sorted.length; i += 1) {
    for (let j = i + 1; j < sorted.length; j += 1) {
      if (sorted[j].startMs >= sorted[i].endMs) break;
      pairs.push([sorted[i].id, sorted[j].id]);
    }
  }
  return pairs;
}

function bucketEventsByDay(events, windowStart, days = 7) {
  const base = startOfUtcDay(windowStart);
  const buckets = new Map();
  for (let d = 0; d < days; d += 1) {
    const key = new Date(base + d * MS_PER_DAY).toISOString().slice(0, 10);
    buckets.set(key, []);
  }
  const windowed = filterEventsInWindow(events, base, base + days * MS_PER_DAY);
  for (const ev of windowed) {
    const key = new Date(startOfUtcDay(ev.startMs)).toISOString().slice(0, 10);
    if (buckets.has(key)) buckets.get(key).push(ev);
  }
  return buckets;
}

function findNextFreeSlot(events, windowStart, windowEnd, neededMinutes) {
  const startMs = toEpochMs(windowStart);
  const endMs = toEpochMs(windowEnd);
  const neededMs = neededMinutes * MS_PER_MINUTE;
  const busy = sortEventsChronologically(events.map(normalizeEvent));
  let cursor = startMs;
  for (const ev of busy) {
    if (ev.endMs <= cursor) continue;
    if (ev.startMs - cursor >= neededMs) {
      return { startMs: cursor, endMs: cursor + neededMs };
    }
    if (ev.endMs > cursor) cursor = ev.endMs;
    if (cursor >= endMs) break;
  }
  if (endMs - cursor >= neededMs) {
    return { startMs: cursor, endMs: cursor + neededMs };
  }
  return null;
}

function summarizeWeek(events, anyTsInWeek) {
  const weekStart = startOfUtcWeek(anyTsInWeek);
  const weekEnd = weekStart + 7 * MS_PER_DAY;
  const items = filterEventsInWindow(events, weekStart, weekEnd);
  const totalMinutes = items.reduce(
    (sum, ev) => sum + Math.round((ev.endMs - ev.startMs) / MS_PER_MINUTE),
    0
  );
  const byCalendar = {};
  for (const ev of items) {
    byCalendar[ev.calendar] = (byCalendar[ev.calendar] || 0) + 1;
  }
  return {
    weekStart: formatUtcIso(weekStart),
    weekEnd: formatUtcIso(weekEnd),
    count: items.length,
    totalMinutes,
    byCalendar,
    conflicts: detectConflicts(items),
  };
}

class CalendarView {
  constructor(events = []) {
    this.events = events.map(normalizeEvent);
  }

  addEvent(raw) {
    const ev = normalizeEvent(raw);
    this.events.push(ev);
    return ev;
  }

  removeById(id) {
    const before = this.events.length;
    this.events = this.events.filter((ev) => ev.id !== id);
    return before - this.events.length;
  }

  forDay(ts) {
    const start = startOfUtcDay(ts);
    return filterEventsInWindow(
      this.events.map((e) => ({ ...e, start: e.startMs, end: e.endMs })),
      start,
      start + MS_PER_DAY
    );
  }

  forWeek(ts) {
    const start = startOfUtcWeek(ts);
    return filterEventsInWindow(
      this.events.map((e) => ({ ...e, start: e.startMs, end: e.endMs })),
      start,
      start + 7 * MS_PER_DAY
    );
  }

  freeSlot(ts, minutes) {
    const start = startOfUtcDay(ts);
    return findNextFreeSlot(
      this.events.map((e) => ({ ...e, start: e.startMs, end: e.endMs })),
      start,
      start + MS_PER_DAY,
      minutes
    );
  }
}

function mergeCalendars(calendars) {
  const combined = [];
  const seen = new Set();
  for (const cal of calendars) {
    for (const raw of cal) {
      const ev = normalizeEvent(raw);
      const key = ev.id || `${ev.title}:${ev.startMs}:${ev.endMs}`;
      if (seen.has(key)) continue;
      seen.add(key);
      combined.push(ev);
    }
  }
  return sortEventsChronologically(combined);
}

function totalMeetingHours(events) {
  const totalMin = events.reduce((acc, ev) => acc + eventDurationMinutes(ev), 0);
  return Math.round((totalMin / 60) * 100) / 100;
}

module.exports = {
  MS_PER_DAY,
  MS_PER_HOUR,
  MS_PER_MINUTE,
  CalendarView,
  bucketEventsByDay,
  detectConflicts,
  endOfUtcDay,
  filterEventsInWindow,
  findNextFreeSlot,
  formatUtcIso,
  mergeCalendars,
  normalizeEvent,
  sortEventsChronologically,
  startOfUtcDay,
  startOfUtcWeek,
  summarizeWeek,
  toEpochMs,
  totalMeetingHours,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
    normalized.filter((ev) => ev.startMs > startMs && ev.startMs < endMs)
=======
    normalized.filter((ev) => ev.startMs >= startMs && ev.startMs < endMs)
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const events = [
  { id: "e1", title: "standup", start: "2026-01-05T00:00:00Z", end: "2026-01-05T00:30:00Z" },
  { id: "e2", title: "nextweek", start: "2026-01-12T00:00:00Z", end: "2026-01-12T01:00:00Z" },
];
const got = filterEventsInWindow(events, "2026-01-05T00:00:00Z", "2026-01-12T00:00:00Z");
assert.deepEqual(got.map((e) => e.id), ["e1"], "Expected event 'standup' starting at exact windowStart to be included");
''',
        hidden_tests='''\
const evs = [
  { id: "a", title: "midnight", start: "2026-01-05T00:00:00Z", end: "2026-01-05T01:00:00Z", calendar: "work" },
  { id: "b", title: "overlap", start: "2026-01-05T00:30:00Z", end: "2026-01-05T01:30:00Z", calendar: "work" },
  { id: "c", title: "later", start: "2026-01-06T09:00:00Z", end: "2026-01-06T10:00:00Z", calendar: "team" },
  { id: "d", title: "exactEnd", start: "2026-01-12T00:00:00Z", end: "2026-01-12T00:30:00Z", calendar: "work" },
];
const summary = summarizeWeek(evs, "2026-01-07T12:00:00Z");
assert.equal(summary.count, 3);
assert.deepEqual(summary.conflicts, [["a", "b"]]);
const buckets = bucketEventsByDay(evs, "2026-01-05T00:00:00Z", 7);
assert.equal(buckets.get("2026-01-05").length, 2);
assert.equal(buckets.get("2026-01-06").length, 1);
assert.deepEqual(filterEventsInWindow(evs, "2026-01-05T00:00:00Z", "2026-01-05T00:00:00Z"), []);
const cal = new CalendarView(evs);
assert.deepEqual(cal.forDay("2026-01-05T15:00:00Z").map((e) => e.id), ["a", "b"]);
''',
    ),
    # ==================== 2. state_aliasing ====================
    MicroSWETask(
        id="micro-swe/py/005-config-default-list",
        language="python",
        category="state_aliasing",
        context_bucket="short_<=2k",
        filename="src/config/profile.py",
        issue_title="ServiceProfile shares default tags/hosts lists across instances",
        bug_report=(
            "Calling `add_tag` or `allow_host` on one `ServiceProfile` instance leaks entries into "
            "every other instance constructed without explicit `tags`/`allowed_hosts` arguments."
        ),
        failing_traceback=(
            "AssertionError: assert api.tags == ['public'] -> got ['public', 'internal']"
        ),
        buggy_code='''\
from __future__ import annotations


class ServiceProfile:
    """Runtime configuration profile for a microservice instance."""

    def __init__(
        self,
        name: str,
        tags: list[str] = [],
        allowed_hosts: list[str] = [],
        timeout_s: float = 10.0,
    ) -> None:
        self.name = name
        self.tags = tags
        self.allowed_hosts = allowed_hosts
        self.timeout_s = float(timeout_s)

    def add_tag(self, tag: str) -> None:
        cleaned = tag.strip().lower()
        if cleaned and cleaned not in self.tags:
            self.tags.append(cleaned)

    def allow_host(self, host: str) -> None:
        cleaned = host.strip().lower()
        if cleaned and cleaned not in self.allowed_hosts:
            self.allowed_hosts.append(cleaned)

    def is_host_allowed(self, host: str) -> bool:
        return host.strip().lower() in self.allowed_hosts

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "tags": list(self.tags),
            "allowed_hosts": list(self.allowed_hosts),
            "timeout_s": self.timeout_s,
        }


def clone_profile(profile: ServiceProfile, new_name: str) -> ServiceProfile:
    """Create an independent copy of an existing profile."""
    return ServiceProfile(
        name=new_name,
        tags=list(profile.tags),
        allowed_hosts=list(profile.allowed_hosts),
        timeout_s=profile.timeout_s,
    )
''',
        reference_patch='''\
<<<<<<< SEARCH
    def __init__(
        self,
        name: str,
        tags: list[str] = [],
        allowed_hosts: list[str] = [],
        timeout_s: float = 10.0,
    ) -> None:
        self.name = name
        self.tags = tags
        self.allowed_hosts = allowed_hosts
        self.timeout_s = float(timeout_s)
=======
    def __init__(
        self,
        name: str,
        tags: list[str] | None = None,
        allowed_hosts: list[str] | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.name = name
        self.tags = list(tags) if tags is not None else []
        self.allowed_hosts = list(allowed_hosts) if allowed_hosts is not None else []
        self.timeout_s = float(timeout_s)
>>>>>>> REPLACE''',
        public_test='''\
api = ServiceProfile("api")
admin = ServiceProfile("admin")
api.add_tag("public")
admin.add_tag("internal")
assert api.tags == ["public"], f"got {api.tags}"
assert admin.tags == ["internal"], f"got {admin.tags}"
''',
        hidden_tests='''\
s1 = ServiceProfile("s1")
s2 = ServiceProfile("s2")
s1.allow_host("api.local")
assert s1.is_host_allowed("API.LOCAL") is True
assert s2.is_host_allowed("api.local") is False
assert s2.allowed_hosts == []
ext = ["v1"]
s3 = ServiceProfile("s3", tags=ext)
ext.append("mutated")
assert s3.tags == ["v1"]
c = clone_profile(s1, "s1-copy")
c.allow_host("backup.local")
assert s1.is_host_allowed("backup.local") is False
''',
    ),
    MicroSWETask(
        id="micro-swe/py/006-undo-stack-snapshot",
        language="python",
        category="state_aliasing",
        context_bucket="short_<=2k",
        filename="src/editor/history.py",
        issue_title="UndoStack restores mutated state instead of saved snapshot",
        bug_report=(
            "`UndoStack.push` saves a direct reference to the mutable document dict. "
            "Subsequent in-place mutations corrupt prior snapshots so `undo()` returns the latest state."
        ),
        failing_traceback=(
            "AssertionError: assert stack.undo() == {'blocks': ['hello']} -> got {'blocks': ['hello', 'world']}"
        ),
        buggy_code='''\
from __future__ import annotations

import copy
from typing import Any


class UndoStack:
    """Bounded undo/redo snapshot manager for structured JSON-like documents."""

    def __init__(self, max_depth: int = 50) -> None:
        if max_depth <= 0:
            raise ValueError("max_depth must be positive")
        self._max_depth = max_depth
        self._past: list[dict[str, Any]] = []
        self._future: list[dict[str, Any]] = []

    def push(self, state: dict[str, Any]) -> None:
        """Record a snapshot and clear the redo history."""
        self._past.append(state)
        if len(self._past) > self._max_depth:
            self._past.pop(0)
        self._future.clear()

    def can_undo(self) -> bool:
        return len(self._past) > 1

    def can_redo(self) -> bool:
        return len(self._future) > 0

    def undo(self) -> dict[str, Any] | None:
        if not self.can_undo():
            return None
        current = self._past.pop()
        self._future.append(current)
        return copy.deepcopy(self._past[-1])

    def redo(self) -> dict[str, Any] | None:
        if not self.can_redo():
            return None
        restored = self._future.pop()
        self._past.append(restored)
        return copy.deepcopy(restored)

    def depth(self) -> int:
        return len(self._past)
''',
        reference_patch='''\
<<<<<<< SEARCH
    def push(self, state: dict[str, Any]) -> None:
        """Record a snapshot and clear the redo history."""
        self._past.append(state)
=======
    def push(self, state: dict[str, Any]) -> None:
        """Record a snapshot and clear the redo history."""
        self._past.append(copy.deepcopy(state))
>>>>>>> REPLACE''',
        public_test='''\
stack = UndoStack()
doc = {"blocks": ["hello"]}
stack.push(doc)
doc["blocks"].append("world")
stack.push(doc)
assert stack.undo() == {"blocks": ["hello"]}
''',
        hidden_tests='''\
stack = UndoStack(max_depth=3)
doc = {"meta": {"rev": 1}, "items": [1]}
stack.push(doc)
doc["meta"]["rev"] = 2
doc["items"].append(2)
stack.push(doc)
prev = stack.undo()
assert prev == {"meta": {"rev": 1}, "items": [1]}
prev["items"].append(999)
assert stack.redo() == {"meta": {"rev": 2}, "items": [1, 2]}
assert stack.undo() == {"meta": {"rev": 1}, "items": [1]}
assert stack.can_undo() is False
assert stack.undo() is None
stack.push({"v": 3})
assert stack.can_redo() is False
stack.push({"v": 4})
stack.push({"v": 5})
assert stack.depth() == 3
''',
    ),
    MicroSWETask(
        id="micro-swe/py/007-cache-entry-evict",
        language="python",
        category="state_aliasing",
        context_bucket="long_>2k",
        filename="src/cache/ttl_store.py",
        issue_title="Caller mutation of cached value poisons subsequent TTLStore hits",
        bug_report=(
            "`TTLStore.get()` returns the internal stored object directly (and `set()` stores it "
            "without copying). When a caller appends to a cached list or mutates a dict, every later "
            "cache hit sees the corrupted payload."
        ),
        failing_traceback=(
            "AssertionError: assert store.get('perms') == ['read'] -> got ['read', 'admin']"
        ),
        buggy_code='''\
from __future__ import annotations

import copy
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class CacheStats:
    """Counters tracking TTLStore hit/miss/eviction behavior."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    sets: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def snapshot(self) -> dict[str, float]:
        return {
            "hits": float(self.hits),
            "misses": float(self.misses),
            "evictions": float(self.evictions),
            "expirations": float(self.expirations),
            "sets": float(self.sets),
            "hit_rate": self.hit_rate,
        }


@dataclass
class _Entry:
    value: Any
    expires_at: float
    created_at: float
    access_count: int = 0

    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at


class NamespaceKeyBuilder:
    """Constructs normalized cache keys scoped by tenant and namespace."""

    def __init__(self, namespace: str, sep: str = ":") -> None:
        if not namespace or sep in namespace:
            raise ValueError(f"Invalid namespace: {namespace!r}")
        self.namespace = namespace
        self.sep = sep

    def build(self, *parts: object) -> str:
        clean = [str(p).strip() for p in parts if str(p).strip() != ""]
        return self.sep.join([self.namespace, *clean])

    def prefix(self) -> str:
        return f"{self.namespace}{self.sep}"


class TTLStore:
    """Bounded LRU+TTL in-memory cache safe for structured Python values."""

    def __init__(
        self,
        default_ttl_s: float = 60.0,
        max_size: int = 256,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if default_ttl_s <= 0:
            raise ValueError("default_ttl_s must be positive")
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._default_ttl = float(default_ttl_s)
        self._max_size = int(max_size)
        self._clock = clock or time.monotonic
        self._data: OrderedDict[str, _Entry] = OrderedDict()
        self.stats = CacheStats()

    def _evict_expired(self, now: float) -> int:
        expired_keys = [k for k, entry in self._data.items() if entry.is_expired(now)]
        for key in expired_keys:
            del self._data[key]
        self.stats.expirations += len(expired_keys)
        return len(expired_keys)

    def set(self, key: str, value: Any, ttl_s: float | None = None) -> None:
        """Store `value` under `key`, isolating it from caller mutations."""
        now = self._clock()
        ttl = self._default_ttl if ttl_s is None else float(ttl_s)
        if ttl <= 0:
            self._data.pop(key, None)
            return
        if key in self._data:
            del self._data[key]
        elif len(self._data) >= self._max_size:
            self._evict_expired(now)
            if len(self._data) >= self._max_size:
                self._data.popitem(last=False)
                self.stats.evictions += 1
        self._data[key] = _Entry(value=value, expires_at=now + ttl, created_at=now)
        self.stats.sets += 1

    def get(self, key: str, default: Any = None) -> Any:
        """Return cached payload for `key`, or `default` if absent/expired."""
        entry = self._data.get(key)
        if entry is None:
            self.stats.misses += 1
            return default
        now = self._clock()
        if entry.is_expired(now):
            del self._data[key]
            self.stats.expirations += 1
            self.stats.misses += 1
            return default
        entry.access_count += 1
        self._data.move_to_end(key)
        self.stats.hits += 1
        return entry.value

    def get_or_load(self, key: str, loader: Callable[[], Any], ttl_s: float | None = None) -> Any:
        """Return cached value or invoke `loader()` on miss and populate the cache."""
        sentinel = object()
        existing = self.get(key, default=sentinel)
        if existing is not sentinel:
            return existing
        loaded = loader()
        self.set(key, loaded, ttl_s=ttl_s)
        return self.get(key)

    def delete(self, key: str) -> bool:
        return self._data.pop(key, None) is not None

    def delete_prefix(self, prefix: str) -> int:
        keys = [k for k in self._data if k.startswith(prefix)]
        for k in keys:
            del self._data[k]
        return len(keys)

    def peek_ttl(self, key: str) -> float | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        remaining = entry.expires_at - self._clock()
        return remaining if remaining > 0 else None

    def keys(self) -> list[str]:
        now = self._clock()
        self._evict_expired(now)
        return list(self._data.keys())

    def clear(self) -> None:
        self._data.clear()

    def __contains__(self, key: str) -> bool:
        return self.peek_ttl(key) is not None

    def __len__(self) -> int:
        now = self._clock()
        self._evict_expired(now)
        return len(self._data)


class TieredCache:
    """Two-level cache pairing a small fast L1 `TTLStore` with a larger L2 `TTLStore`."""

    def __init__(self, l1: TTLStore, l2: TTLStore) -> None:
        self.l1 = l1
        self.l2 = l2

    def get(self, key: str, default: Any = None) -> Any:
        sentinel = object()
        val = self.l1.get(key, default=sentinel)
        if val is not sentinel:
            return val
        val = self.l2.get(key, default=sentinel)
        if val is not sentinel:
            self.l1.set(key, val)
            return val
        return default

    def set(self, key: str, value: Any, ttl_s: float | None = None) -> None:
        self.l1.set(key, value, ttl_s=ttl_s)
        self.l2.set(key, value, ttl_s=ttl_s)

    def invalidate(self, key: str) -> None:
        self.l1.delete(key)
        self.l2.delete(key)
''',
        reference_patch='''\
<<<<<<< SEARCH
        self._data[key] = _Entry(value=value, expires_at=now + ttl, created_at=now)
        self.stats.sets += 1

    def get(self, key: str, default: Any = None) -> Any:
        """Return cached payload for `key`, or `default` if absent/expired."""
        entry = self._data.get(key)
        if entry is None:
            self.stats.misses += 1
            return default
        now = self._clock()
        if entry.is_expired(now):
            del self._data[key]
            self.stats.expirations += 1
            self.stats.misses += 1
            return default
        entry.access_count += 1
        self._data.move_to_end(key)
        self.stats.hits += 1
        return entry.value
=======
        self._data[key] = _Entry(value=copy.deepcopy(value), expires_at=now + ttl, created_at=now)
        self.stats.sets += 1

    def get(self, key: str, default: Any = None) -> Any:
        """Return cached payload for `key`, or `default` if absent/expired."""
        entry = self._data.get(key)
        if entry is None:
            self.stats.misses += 1
            return default
        now = self._clock()
        if entry.is_expired(now):
            del self._data[key]
            self.stats.expirations += 1
            self.stats.misses += 1
            return default
        entry.access_count += 1
        self._data.move_to_end(key)
        self.stats.hits += 1
        return copy.deepcopy(entry.value)
>>>>>>> REPLACE''',
        public_test='''\
store = TTLStore(default_ttl_s=60.0)
store.set("perms", ["read"])
got = store.get("perms")
got.append("admin")
assert store.get("perms") == ["read"], f"got {store.get('perms')}"
''',
        hidden_tests='''\
now = [100.0]
store = TTLStore(default_ttl_s=10.0, max_size=2, clock=lambda: now[0])
src = {"roles": ["viewer"], "meta": {"ok": True}}
store.set("u1", src)
src["roles"].append("owner")
assert store.get("u1") == {"roles": ["viewer"], "meta": {"ok": True}}
store.get("u1")["meta"]["ok"] = False
assert store.get("u1")["meta"]["ok"] is True
store.set("u2", [1, 2])
store.get("u1")
store.set("u3", [3])
assert "u2" not in store and "u1" in store and "u3" in store
now[0] += 11.0
assert store.get("u1") is None
assert store.stats.expirations >= 1
kb = NamespaceKeyBuilder("tenant")
assert kb.build("42", "perms") == "tenant:42:perms"
''',
    ),
    MicroSWETask(
        id="micro-swe/py/008-retry-headers-mutate",
        language="python",
        category="state_aliasing",
        context_bucket="long_>2k",
        filename="src/http/retry_client.py",
        issue_title="RetryClient leaks per-attempt headers into caller base_headers dict",
        bug_report=(
            "When `RetryClient.send()` attaches `X-Attempt` and `X-Idempotency-Key` headers, it "
            "assigns `headers = self.base_headers` without copying. This mutates the caller's "
            "headers dict across subsequent requests."
        ),
        failing_traceback=(
            "AssertionError: assert 'X-Attempt' not in base_headers"
        ),
        buggy_code='''\
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff configuration for transient HTTP errors."""

    max_attempts: int = 3
    base_delay_s: float = 0.25
    max_delay_s: float = 8.0
    jitter: float = 0.0
    retry_statuses: tuple[int, ...] = (429, 500, 502, 503, 504)

    def should_retry(self, status: int, attempt: int) -> bool:
        return attempt < self.max_attempts and status in self.retry_statuses

    def delay_for(self, attempt: int) -> float:
        raw = min(self.max_delay_s, self.base_delay_s * (2 ** max(0, attempt - 1)))
        if self.jitter <= 0:
            return raw
        spread = raw * self.jitter
        return max(0.0, raw + random.uniform(-spread, spread))


@dataclass(frozen=True)
class HttpRequest:
    method: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    body: str | None = None


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: str
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class AttemptRecord:
    attempt: int
    status: int
    delay_s: float
    idempotency_key: str | None


class CircuitBreaker:
    """Simple consecutive-failure circuit breaker protecting upstream services."""

    def __init__(self, failure_threshold: int = 5) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.consecutive_failures = 0
        self.is_open = False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.is_open = False

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.is_open = True

    def allow_request(self) -> bool:
        return not self.is_open

    def reset(self) -> None:
        self.consecutive_failures = 0
        self.is_open = False


def derive_idempotency_key(method: str, url: str, body: str | None) -> str:
    """Derive a deterministic idempotency key from request method, URL, and payload."""
    h = hashlib.sha256()
    h.update(f"{method.upper()}|{url}|".encode("utf-8"))
    if body:
        h.update(body.encode("utf-8"))
    return h.hexdigest()[:24]


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return a copy of headers with sensitive authentication values redacted."""
    secret_names = {"authorization", "proxy-authorization", "x-api-key", "cookie"}
    out: dict[str, str] = {}
    for k, v in headers.items():
        out[k] = "***REDACTED***" if k.lower() in secret_names else v
    return out


class RetryClient:
    """HTTP request executor with retry policies, telemetry, and idempotency keys."""

    def __init__(
        self,
        transport: Callable[[HttpRequest], HttpResponse],
        *,
        base_headers: dict[str, str] | None = None,
        policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._transport = transport
        self.base_headers = base_headers if base_headers is not None else {}
        self.policy = policy or RetryPolicy()
        self._sleep = sleep_fn or (lambda _s: None)
        self.breaker = breaker or CircuitBreaker()
        self.history: list[AttemptRecord] = []

    def _build_attempt_headers(
        self,
        extra_headers: dict[str, str] | None,
        attempt: int,
        idem_key: str | None,
    ) -> dict[str, str]:
        headers = self.base_headers
        if extra_headers:
            headers.update(extra_headers)
        headers["X-Attempt"] = str(attempt)
        if idem_key is not None:
            headers["X-Idempotency-Key"] = idem_key
        return headers

    def send(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: str | None = None,
        idempotent: bool = True,
    ) -> HttpResponse:
        if not self.breaker.allow_request():
            raise RuntimeError("Circuit breaker is open")
        idem_key = derive_idempotency_key(method, url, body) if idempotent else None
        last_resp: HttpResponse | None = None
        for attempt in range(1, self.policy.max_attempts + 1):
            req_headers = self._build_attempt_headers(headers, attempt, idem_key)
            req = HttpRequest(method=method.upper(), url=url, headers=req_headers, body=body)
            resp = self._transport(req)
            last_resp = resp
            will_retry = self.policy.should_retry(resp.status, attempt)
            delay = self.policy.delay_for(attempt) if will_retry else 0.0
            self.history.append(
                AttemptRecord(
                    attempt=attempt,
                    status=resp.status,
                    delay_s=delay,
                    idempotency_key=idem_key,
                )
            )
            if not will_retry:
                if resp.status < 500:
                    self.breaker.record_success()
                else:
                    self.breaker.record_failure()
                return resp
            self._sleep(delay)
        assert last_resp is not None
        self.breaker.record_failure()
        return last_resp

    def get(self, url: str, headers: dict[str, str] | None = None) -> HttpResponse:
        return self.send("GET", url, headers=headers, idempotent=True)

    def post(
        self,
        url: str,
        body: str,
        headers: dict[str, str] | None = None,
        *,
        idempotent: bool = False,
    ) -> HttpResponse:
        return self.send("POST", url, headers=headers, body=body, idempotent=idempotent)

    def total_attempts(self) -> int:
        return len(self.history)

    def total_sleep_seconds(self) -> float:
        return sum(rec.delay_s for rec in self.history)

    def clear_history(self) -> None:
        self.history.clear()
''',
        reference_patch='''\
<<<<<<< SEARCH
        headers = self.base_headers
        if extra_headers:
            headers.update(extra_headers)
=======
        headers = dict(self.base_headers)
        if extra_headers:
            headers.update(extra_headers)
>>>>>>> REPLACE''',
        public_test='''\
seen = []
def transport(req):
    seen.append(dict(req.headers))
    return HttpResponse(200, "ok")

base_headers = {"Authorization": "Bearer tok"}
client = RetryClient(transport, base_headers=base_headers)
client.get("https://example.test/a")
assert "X-Attempt" not in base_headers
assert "X-Idempotency-Key" not in base_headers
''',
        hidden_tests='''\
seen = []
statuses = iter([503, 200, 200])
sleeps = []
def transport(req):
    seen.append(dict(req.headers))
    return HttpResponse(next(statuses), "body")

base = {"User-Agent": "agent/1"}
client = RetryClient(transport, base_headers=base, sleep_fn=sleeps.append)
r1 = client.post("https://api.test/orders", "{}", headers={"X-Custom": "1"}, idempotent=True)
assert r1.status == 200
assert len(seen) == 2
assert seen[0]["X-Attempt"] == "1" and seen[1]["X-Attempt"] == "2"
assert seen[0]["X-Idempotency-Key"] == seen[1]["X-Idempotency-Key"]
assert "X-Custom" not in base
assert "X-Attempt" not in base
r2 = client.post("https://api.test/events", "{}", idempotent=False)
assert r2.status == 200
assert "X-Custom" not in seen[2]
assert "X-Idempotency-Key" not in seen[2]
assert sleeps == [0.25]
assert redact_headers({"Authorization": "secret", "X-Ok": "1"}) == {"Authorization": "***REDACTED***", "X-Ok": "1"}
''',
    ),
    MicroSWETask(
        id="micro-swe/js/043-state-draft-merge",
        language="javascript",
        category="state_aliasing",
        context_bucket="short_<=2k",
        filename="src/state/store.js",
        issue_title="Draft tag update mutates committed FilterStore state",
        bug_report=(
            "`FilterStore.cloneState()` performs only a shallow object spread `{ ...state }`, "
            "leaving `filters.tags` aliased to the committed array."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Committed tags mutated from ['bug'] to ['bug', 'urgent']"
        ),
        buggy_code='''\
"use strict";

class FilterStore {
  constructor(initial = {}) {
    this.state = {
      query: initial.query || "",
      page: initial.page || 1,
      filters: {
        tags: Array.isArray(initial.filters && initial.filters.tags)
          ? [...initial.filters.tags]
          : [],
        owner: (initial.filters && initial.filters.owner) || null,
      },
    };
  }

  getSnapshot() {
    return { ...this.state };
  }

  setQuery(query) {
    this.state.query = String(query);
    this.state.page = 1;
  }

  addTag(tag) {
    const clean = String(tag).trim().toLowerCase();
    if (clean && !this.state.filters.tags.includes(clean)) {
      this.state.filters.tags.push(clean);
    }
  }

  removeTag(tag) {
    const clean = String(tag).trim().toLowerCase();
    this.state.filters.tags = this.state.filters.tags.filter((t) => t !== clean);
  }

  applyDraft(draft) {
    this.state = {
      query: draft.query,
      page: draft.page,
      filters: {
        tags: [...draft.filters.tags],
        owner: draft.filters.owner,
      },
    };
  }
}

module.exports = { FilterStore };
''',
        reference_patch='''\
<<<<<<< SEARCH
  getSnapshot() {
    return { ...this.state };
  }
=======
  getSnapshot() {
    return {
      query: this.state.query,
      page: this.state.page,
      filters: {
        tags: [...this.state.filters.tags],
        owner: this.state.filters.owner,
      },
    };
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const store = new FilterStore({ filters: { tags: ["bug"] } });
const draft = store.getSnapshot();
draft.filters.tags.push("urgent");
assert.deepEqual(store.state.filters.tags, ["bug"]);
''',
        hidden_tests='''\
const s = new FilterStore({ query: "api", page: 2, filters: { tags: ["v1"], owner: "ada" } });
const snap = s.getSnapshot();
snap.filters.owner = "bob";
snap.filters.tags.push("draft-only");
assert.equal(s.state.filters.owner, "ada");
assert.deepEqual(s.state.filters.tags, ["v1"]);
s.addTag("P1");
assert.deepEqual(s.state.filters.tags, ["v1", "p1"]);
s.removeTag("v1");
assert.deepEqual(s.state.filters.tags, ["p1"]);
s.applyDraft(snap);
assert.equal(s.state.filters.owner, "bob");
assert.deepEqual(s.state.filters.tags, ["v1", "draft-only"]);
''',
    ),
    MicroSWETask(
        id="micro-swe/js/044-event-bus-unsubscribe",
        language="javascript",
        category="state_aliasing",
        context_bucket="long_>2k",
        filename="src/events/emitter.js",
        issue_title="once() listener causes the immediately following listener to be skipped",
        bug_report=(
            "`EventBus.emit()` iterates directly over the live listener array while `once` wrappers "
            "splice themselves out mid-loop. That shifts subsequent indices left and silently skips "
            "the next registered handler."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected ['first', 'second', 'third'], got ['first', 'third']"
        ),
        buggy_code='''\
"use strict";

class Subscription {
  constructor(dispose) {
    this._dispose = dispose;
    this.closed = false;
  }

  unsubscribe() {
    if (this.closed) return;
    this.closed = true;
    this._dispose();
  }
}

class EventMetrics {
  constructor() {
    this.emitted = new Map();
    this.errors = [];
  }

  recordEmit(eventName, listenerCount) {
    const prev = this.emitted.get(eventName) || { calls: 0, deliveries: 0 };
    prev.calls += 1;
    prev.deliveries += listenerCount;
    this.emitted.set(eventName, prev);
  }

  recordError(eventName, err) {
    this.errors.push({ eventName, message: err instanceof Error ? err.message : String(err) });
  }

  summary() {
    const out = {};
    for (const [k, v] of this.emitted.entries()) {
      out[k] = { ...v };
    }
    return { events: out, errorCount: this.errors.length };
  }

  reset() {
    this.emitted.clear();
    this.errors = [];
  }
}

function matchesWildcard(pattern, eventName) {
  if (pattern === "*") return true;
  if (pattern === eventName) return true;
  if (pattern.endsWith(".*")) {
    const prefix = pattern.slice(0, -1);
    return eventName.startsWith(prefix);
  }
  return false;
}

class EventBus {
  constructor(options = {}) {
    this._listeners = new Map();
    this._wildcardListeners = [];
    this._maxListeners = options.maxListeners || 50;
    this._isolateErrors = Boolean(options.isolateErrors);
    this.metrics = new EventMetrics();
  }

  _bucket(eventName) {
    if (!this._listeners.has(eventName)) {
      this._listeners.set(eventName, []);
    }
    return this._listeners.get(eventName);
  }

  on(eventName, fn) {
    if (typeof fn !== "function") {
      throw new TypeError("Listener must be a function");
    }
    const list = this._bucket(eventName);
    if (list.length >= this._maxListeners) {
      throw new RangeError(`Max listeners (${this._maxListeners}) exceeded for ${eventName}`);
    }
    list.push(fn);
    return new Subscription(() => this.off(eventName, fn));
  }

  once(eventName, fn) {
    if (typeof fn !== "function") {
      throw new TypeError("Listener must be a function");
    }
    const wrapper = (...args) => {
      this.off(eventName, wrapper);
      return fn(...args);
    };
    wrapper._original = fn;
    return this.on(eventName, wrapper);
  }

  off(eventName, fn) {
    const list = this._listeners.get(eventName);
    if (!list) return false;
    const idx = list.findIndex((item) => item === fn || item._original === fn);
    if (idx === -1) return false;
    list.splice(idx, 1);
    if (list.length === 0) {
      this._listeners.delete(eventName);
    }
    return true;
  }

  onPattern(pattern, fn) {
    if (typeof fn !== "function") {
      throw new TypeError("Pattern listener must be a function");
    }
    const entry = { pattern, fn };
    this._wildcardListeners.push(entry);
    return new Subscription(() => {
      const idx = this._wildcardListeners.indexOf(entry);
      if (idx !== -1) this._wildcardListeners.splice(idx, 1);
    });
  }

  emit(eventName, ...args) {
    const list = this._listeners.get(eventName) || [];
    let called = 0;
    for (let i = 0; i < list.length; i += 1) {
      const fn = list[i];
      called += 1;
      try {
        fn(...args);
      } catch (err) {
        this.metrics.recordError(eventName, err);
        if (!this._isolateErrors) throw err;
      }
    }
    const wildSnapshot = [...this._wildcardListeners];
    for (const entry of wildSnapshot) {
      if (!matchesWildcard(entry.pattern, eventName)) continue;
      called += 1;
      try {
        entry.fn(eventName, ...args);
      } catch (err) {
        this.metrics.recordError(eventName, err);
        if (!this._isolateErrors) throw err;
      }
    }
    this.metrics.recordEmit(eventName, called);
    return called;
  }

  listenerCount(eventName) {
    const list = this._listeners.get(eventName);
    return list ? list.length : 0;
  }

  eventNames() {
    return Array.from(this._listeners.keys());
  }

  removeAllListeners(eventName) {
    if (eventName === undefined) {
      this._listeners.clear();
      this._wildcardListeners = [];
    } else {
      this._listeners.delete(eventName);
    }
  }

  pipeTo(otherBus, events) {
    const subs = [];
    for (const ev of events) {
      subs.push(this.on(ev, (...args) => otherBus.emit(ev, ...args)));
    }
    return new Subscription(() => {
      for (const s of subs) s.unsubscribe();
    });
  }
}

function createScopedBus(parent, prefix) {
  const cleanPrefix = prefix.endsWith(".") ? prefix : `${prefix}.`;
  return {
    emit(name, ...args) {
      return parent.emit(`${cleanPrefix}${name}`, ...args);
    },
    on(name, fn) {
      return parent.on(`${cleanPrefix}${name}`, fn);
    },
    once(name, fn) {
      return parent.once(`${cleanPrefix}${name}`, fn);
    },
    off(name, fn) {
      return parent.off(`${cleanPrefix}${name}`, fn);
    },
  };
}

function waitForEvent(bus, eventName, predicate = null) {
  return new Promise((resolve) => {
    const sub = bus.on(eventName, (...args) => {
      if (!predicate || predicate(...args)) {
        sub.unsubscribe();
        resolve(args);
      }
    });
  });
}

module.exports = {
  EventBus,
  EventMetrics,
  Subscription,
  createScopedBus,
  matchesWildcard,
  waitForEvent,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
  emit(eventName, ...args) {
    const list = this._listeners.get(eventName) || [];
    let called = 0;
    for (let i = 0; i < list.length; i += 1) {
      const fn = list[i];
=======
  emit(eventName, ...args) {
    const list = [...(this._listeners.get(eventName) || [])];
    let called = 0;
    for (let i = 0; i < list.length; i += 1) {
      const fn = list[i];
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const bus = new EventBus();
const seen = [];
bus.once("tick", () => seen.push("first"));
bus.on("tick", () => seen.push("second"));
bus.on("tick", () => seen.push("third"));
bus.emit("tick");
assert.deepEqual(seen, ["first", "second", "third"]);
''',
        hidden_tests='''\
const bus2 = new EventBus({ isolateErrors: true });
const log = [];
bus2.once("job", () => log.push("a"));
bus2.once("job", () => log.push("b"));
bus2.on("job", () => log.push("c"));
bus2.onPattern("job.*", (ev) => log.push(`p:${ev}`));
bus2.onPattern("*", (ev) => log.push(`w:${ev}`));
bus2.emit("job");
assert.deepEqual(log, ["a", "b", "c", "w:job"]);
log.length = 0;
bus2.emit("job");
assert.deepEqual(log, ["c", "w:job"]);
assert.equal(bus2.listenerCount("job"), 1);
const scoped = createScopedBus(bus2, "auth");
const hits = [];
scoped.on("login", (u) => hits.push(u));
scoped.emit("login", "ada");
assert.deepEqual(hits, ["ada"]);
assert.equal(matchesWildcard("auth.*", "auth.login"), true);
assert.equal(matchesWildcard("auth.*", "billing.charge"), false);
''',
    ),
)

# ==================== 3. parsing_serialization ====================
_TASKS_F3_F4: tuple[MicroSWETask, ...] = (
    MicroSWETask(
        id="micro-swe/py/009-env-quoted-value",
        language="python",
        category="parsing_serialization",
        context_bucket="short_<=2k",
        filename="src/config/dotenv_parser.py",
        issue_title="dotenv parser truncates double-quoted values containing '#'",
        bug_report=(
            "Inline comment stripping runs naively with `value.split('#', 1)[0]`, corrupting "
            "double- or single-quoted values such as URL fragments or passwords containing `#`."
        ),
        failing_traceback=(
            "AssertionError: assert parse_dotenv('API_URL=\"https://x.test/a#b\"')['API_URL'] == 'https://x.test/a#b' "
            "(got 'https://x.test/a')"
        ),
        buggy_code=r'''\
from __future__ import annotations

import os
from typing import Mapping


def _strip_inline_comment(raw: str) -> str:
    return raw.split("#", 1)[0].strip()


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        inner = value[1:-1]
        if value[0] == '"':
            return inner.replace('\\n', '\n').replace('\\"', '"')
        return inner
    return value


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines from a `.env` file into a dictionary."""
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        cleaned = _strip_inline_comment(raw_val.strip())
        result[key] = _unquote(cleaned)
    return result


def apply_dotenv(text: str, target: dict[str, str] | None = None, *, override: bool = False) -> dict[str, str]:
    """Load `.env` entries into `target` (defaults to `os.environ`)."""
    env = target if target is not None else os.environ
    parsed = parse_dotenv(text)
    for k, v in parsed.items():
        if override or k not in env:
            env[k] = v
    return parsed


def format_dotenv(values: Mapping[str, str]) -> str:
    lines: list[str] = []
    for k, v in values.items():
        if any(ch in v for ch in (" ", "#", '"', "\n")):
            escaped = v.replace('"', '\\"').replace("\n", "\\n")
            lines.append(f'{k}="{escaped}"')
        else:
            lines.append(f"{k}={v}")
    return "\n".join(lines)
''',
        reference_patch=r'''\
<<<<<<< SEARCH
def _strip_inline_comment(raw: str) -> str:
    return raw.split("#", 1)[0].strip()
=======
def _strip_inline_comment(raw: str) -> str:
    quote: str | None = None
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and quote == '"':
            escaped = True
            continue
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch == "#":
            return raw[:idx].strip()
    return raw.strip()
>>>>>>> REPLACE''',
        public_test='''\
parsed = parse_dotenv('API_URL="https://x.test/a#b"')
assert parsed["API_URL"] == "https://x.test/a#b", f"got {parsed}"
''',
        hidden_tests='''\
sample = """
# top comment
PORT=8080 # web port
export SECRET='p#ss!word' # inline note
EMPTY=
QUOTED_WITH_COMMENT="hello # world" # trailing
"""
out = parse_dotenv(sample)
assert out == {
    "PORT": "8080",
    "SECRET": "p#ss!word",
    "EMPTY": "",
    "QUOTED_WITH_COMMENT": "hello # world",
}, out
env = {"PORT": "9000"}
apply_dotenv("PORT=8080\\nNEW=ok", env, override=False)
assert env == {"PORT": "9000", "NEW": "ok"}
assert parse_dotenv(format_dotenv({"K": "a # b"})) == {"K": "a # b"}
''',
    ),
    MicroSWETask(
        id="micro-swe/py/010-csv-escaped-quotes",
        language="python",
        category="parsing_serialization",
        context_bucket="short_<=2k",
        filename="src/io/csv_stream.py",
        issue_title="RFC-4180 field parser fails to unescape doubled quotes",
        bug_report=(
            "`parse_csv_line` handles commas inside quoted fields, but closes the quote early "
            "when it encounters an escaped double-quote pair `\"\"` inside a quoted field."
        ),
        failing_traceback=(
            "AssertionError: assert parse_csv_line('\"He said \"\"hi\"\"\",42') == ['He said \"hi\"', '42']"
        ),
        buggy_code='''\
from __future__ import annotations


def parse_csv_line(line: str, delimiter: str = ",") -> list[str]:
    """Parse a single RFC-4180 CSV line into unescaped field strings."""
    fields: list[str] = []
    buf: list[str] = []
    in_quotes = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_quotes:
            if ch == '"':
                in_quotes = False
            else:
                buf.append(ch)
        else:
            if ch == '"' and not buf:
                in_quotes = True
            elif ch == delimiter:
                fields.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        i += 1
    fields.append("".join(buf))
    return fields


def parse_csv_rows(text: str, delimiter: str = ",") -> list[list[str]]:
    return [parse_csv_line(ln, delimiter=delimiter) for ln in text.splitlines() if ln.strip()]


def parse_csv_dicts(text: str, delimiter: str = ",") -> list[dict[str, str]]:
    rows = parse_csv_rows(text, delimiter=delimiter)
    if not rows:
        return []
    header = rows[0]
    return [{header[j]: (row[j] if j < len(row) else "") for j in range(len(header))} for row in rows[1:]]


def encode_csv_field(value: str, delimiter: str = ",") -> str:
    if delimiter in value or '"' in value or "\\n" in value:
        return '"' + value.replace('"', '""') + '"'
    return value
''',
        reference_patch='''\
<<<<<<< SEARCH
        if in_quotes:
            if ch == '"':
                in_quotes = False
            else:
                buf.append(ch)
=======
        if in_quotes:
            if ch == '"':
                if i + 1 < n and line[i + 1] == '"':
                    buf.append('"')
                    i += 1
                else:
                    in_quotes = False
            else:
                buf.append(ch)
>>>>>>> REPLACE''',
        public_test='''\
got = parse_csv_line('"He said ""hi""",42')
assert got == ['He said "hi"', '42'], f"got {got}"
''',
        hidden_tests='''\
assert parse_csv_line('a,b,c') == ['a', 'b', 'c']
assert parse_csv_line('"a,b","c""d",e') == ['a,b', 'c"d', 'e']
assert parse_csv_line('"",x') == ['', 'x']
assert parse_csv_line('""""') == ['"']
dicts = parse_csv_dicts('name,note\\n"Ada","""genius"", dev"')
assert dicts == [{"name": "Ada", "note": '"genius", dev'}]
assert encode_csv_field('x"y') == '"x""y"'
''',
    ),
    MicroSWETask(
        id="micro-swe/py/011-query-multi-value",
        language="python",
        category="parsing_serialization",
        context_bucket="long_>2k",
        filename="src/http/query_codec.py",
        issue_title="decode_query overwrites repeated keys instead of preserving lists",
        bug_report=(
            "`QueryCodec.decode_multi` is documented to preserve repeated query keys as lists "
            "(e.g. `tag=a&tag=b` -> `{'tag': ['a', 'b']}`), but it stores only the last value, "
            "dropping earlier values."
        ),
        failing_traceback=(
            "AssertionError: assert decode_multi('tag=a&tag=b&sort=asc') == {'tag': ['a', 'b'], 'sort': ['asc']}"
        ),
        buggy_code='''\
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence
from urllib.parse import quote_plus, unquote_plus


class QuerySyntaxError(ValueError):
    """Raised when a query string violates strict decoding rules."""


@dataclass(frozen=True)
class QueryParamSpec:
    """Schema constraint for a single URL query parameter."""

    name: str
    required: bool = False
    allow_multiple: bool = True
    allowed_values: frozenset[str] = field(default_factory=frozenset)
    max_length: int = 1024

    def validate(self, values: Sequence[str]) -> list[str]:
        if not values:
            if self.required:
                raise QuerySyntaxError(f"Missing required parameter: {self.name}")
            return []
        if not self.allow_multiple and len(values) > 1:
            raise QuerySyntaxError(f"Parameter {self.name!r} does not accept multiple values")
        out: list[str] = []
        for v in values:
            if len(v) > self.max_length:
                raise QuerySyntaxError(f"Parameter {self.name!r} exceeds max length {self.max_length}")
            if self.allowed_values and v not in self.allowed_values:
                raise QuerySyntaxError(f"Invalid value {v!r} for parameter {self.name!r}")
            out.append(v)
        return out


def strip_leading_question_mark(raw: str) -> str:
    """Remove a leading `?` and any trailing `#fragment` from a raw query string."""
    s = (raw or "").strip()
    if s.startswith("?"):
        s = s[1:]
    if "#" in s:
        s = s.split("#", 1)[0]
    return s


def normalize_key(key: str, *, case_insensitive: bool = False) -> str:
    return key.lower() if case_insensitive else key


def encode_pair(key: str, value: object, *, space_as_plus: bool = True) -> str:
    """Encode a single `(key, value)` pair for application/x-www-form-urlencoded."""
    enc_k = quote_plus(str(key)) if space_as_plus else quote_plus(str(key)).replace("+", "%20")
    enc_v = quote_plus(str(value)) if space_as_plus else quote_plus(str(value)).replace("+", "%20")
    return f"{enc_k}={enc_v}"


def encode_query(
    params: Mapping[str, object] | Iterable[tuple[str, object]],
    *,
    sort_keys: bool = False,
    skip_none: bool = True,
) -> str:
    """Encode a mapping (supporting list/tuple values) or pair list into a query string."""
    pairs: list[tuple[str, str]] = []
    items = params.items() if isinstance(params, Mapping) else params
    for key, val in items:
        if val is None and skip_none:
            continue
        if isinstance(val, (list, tuple)):
            for elem in val:
                if elem is None and skip_none:
                    continue
                pairs.append((str(key), str(elem)))
        else:
            pairs.append((str(key), str(val)))
    if sort_keys:
        pairs.sort(key=lambda kv: (kv[0], kv[1]))
    return "&".join(encode_pair(k, v) for k, v in pairs)


def decode_multi(
    raw_query: str,
    *,
    keep_blank: bool = False,
    case_insensitive: bool = False,
) -> dict[str, list[str]]:
    """Decode a URL query string into `{key: [values...]}` preserving order."""
    cleaned = strip_leading_question_mark(raw_query)
    if not cleaned:
        return {}
    result: dict[str, list[str]] = {}
    for segment in cleaned.split("&"):
        if not segment:
            continue
        if "=" in segment:
            raw_k, raw_v = segment.split("=", 1)
        else:
            raw_k, raw_v = segment, ""
        key = normalize_key(unquote_plus(raw_k), case_insensitive=case_insensitive)
        val = unquote_plus(raw_v)
        if not val and not keep_blank:
            continue
        result[key] = [val]
    return result


def decode_single(raw_query: str, *, keep_blank: bool = False) -> dict[str, str]:
    """Decode a query string returning the first value seen for each key."""
    multi = decode_multi(raw_query, keep_blank=keep_blank)
    return {k: vals[0] for k, vals in multi.items() if vals}


def merge_query_params(url: str, updates: Mapping[str, object]) -> str:
    """Append or replace query parameters on `url` while preserving fragment order."""
    fragment = ""
    base = url
    if "#" in base:
        base, fragment = base.split("#", 1)
        fragment = f"#{fragment}"
    existing_query = ""
    if "?" in base:
        base, existing_query = base.split("?", 1)
    merged = decode_multi(existing_query, keep_blank=True)
    for k, v in updates.items():
        if v is None:
            merged.pop(k, None)
        elif isinstance(v, (list, tuple)):
            merged[k] = [str(item) for item in v]
        else:
            merged[k] = [str(v)]
    encoded = encode_query(merged, sort_keys=True)
    return f"{base}?{encoded}{fragment}" if encoded else f"{base}{fragment}"


def filter_query_keys(raw_query: str, allowlist: Iterable[str]) -> str:
    """Keep only parameters whose names are in `allowlist`."""
    allowed = set(allowlist)
    decoded = decode_multi(raw_query, keep_blank=True)
    kept = {k: v for k, v in decoded.items() if k in allowed}
    return encode_query(kept, sort_keys=True)


def canonicalize_query(raw_query: str) -> str:
    """Normalize parameter ordering and percent-encoding for cache keys."""
    decoded = decode_multi(raw_query, keep_blank=True)
    for k in decoded:
        decoded[k] = sorted(decoded[k])
    return encode_query(decoded, sort_keys=True)


def parse_typed_int(multi: Mapping[str, Sequence[str]], key: str, default: int = 0) -> int:
    vals = multi.get(key)
    if not vals:
        return default
    try:
        return int(vals[0])
    except ValueError as exc:
        raise QuerySyntaxError(f"Expected integer for {key!r}, got {vals[0]!r}") from exc


def parse_typed_bool(multi: Mapping[str, Sequence[str]], key: str, default: bool = False) -> bool:
    vals = multi.get(key)
    if not vals:
        return default
    low = vals[0].strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise QuerySyntaxError(f"Expected boolean for {key!r}, got {vals[0]!r}")


class QueryValidator:
    """Validates decoded query dictionaries against declared `QueryParamSpec` rules."""

    def __init__(self, specs: Sequence[QueryParamSpec], *, reject_unknown: bool = False) -> None:
        self._specs = {s.name: s for s in specs}
        self._reject_unknown = reject_unknown

    def validate(self, raw_query: str) -> dict[str, list[str]]:
        decoded = decode_multi(raw_query, keep_blank=True)
        if self._reject_unknown:
            unknown = sorted(set(decoded.keys()) - set(self._specs.keys()))
            if unknown:
                raise QuerySyntaxError(f"Unknown query parameters: {', '.join(unknown)}")
        validated: dict[str, list[str]] = {}
        for name, spec in self._specs.items():
            vals = spec.validate(decoded.get(name, []))
            if vals:
                validated[name] = vals
        return validated

    def validate_dict(self, params: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
        return self.validate(encode_query(params))


def split_comma_values(multi: Mapping[str, Sequence[str]], key: str) -> list[str]:
    """Expand both repeated keys (`tag=a&tag=b`) and comma-joined values (`tag=a,b`)."""
    out: list[str] = []
    for raw in multi.get(key, []):
        for piece in raw.split(","):
            clean = piece.strip()
            if clean:
                out.append(clean)
    return out


def compute_query_fingerprint(raw_query: str, *, ignore_keys: Iterable[str] = ("utm_source", "utm_medium")) -> str:
    """Build a canonical query string ignoring tracking keys."""
    ignored = set(ignore_keys)
    decoded = decode_multi(raw_query, keep_blank=False)
    filtered = {k: sorted(v) for k, v in decoded.items() if k not in ignored}
    return encode_query(filtered, sort_keys=True)


def extract_query_from_url(url: str) -> str:
    """Extract the raw query portion (without `?` or `#fragment`) from a full URL."""
    if "?" not in url:
        return ""
    return strip_leading_question_mark(url.split("?", 1)[1])


def remove_query_keys(raw_query: str, keys_to_drop: Iterable[str]) -> str:
    """Drop all occurrences of `keys_to_drop` from a query string."""
    drop = set(keys_to_drop)
    decoded = decode_multi(raw_query, keep_blank=True)
    kept = {k: v for k, v in decoded.items() if k not in drop}
    return encode_query(kept, sort_keys=True)


def rename_query_key(raw_query: str, old_key: str, new_key: str) -> str:
    """Rename a parameter key while keeping all of its values intact."""
    decoded = decode_multi(raw_query, keep_blank=True)
    if old_key in decoded:
        existing = decoded.get(new_key, [])
        decoded[new_key] = [*existing, *decoded.pop(old_key)]
    return encode_query(decoded, sort_keys=True)


def count_query_values(raw_query: str) -> int:
    """Count total key-value entries across all decoded parameters."""
    return sum(len(v) for v in decode_multi(raw_query, keep_blank=True).values())


def has_duplicate_keys(raw_query: str) -> bool:
    """Return True if any parameter key appears more than once in `raw_query`."""
    return any(len(v) > 1 for v in decode_multi(raw_query, keep_blank=True).values())
''',
        reference_patch='''\
<<<<<<< SEARCH
        if not val and not keep_blank:
            continue
        result[key] = [val]
    return result
=======
        if not val and not keep_blank:
            continue
        result.setdefault(key, []).append(val)
    return result
>>>>>>> REPLACE''',
        public_test='''\
got = decode_multi("tag=a&tag=b&sort=asc")
assert got == {"tag": ["a", "b"], "sort": ["asc"]}, f"got {got}"
''',
        hidden_tests='''\
assert decode_multi("?q=hello+world&tag=x&tag=y#frag") == {"q": ["hello world"], "tag": ["x", "y"]}
assert decode_multi("flag=&k=v", keep_blank=False) == {"k": ["v"]}
assert decode_multi("flag=&k=v", keep_blank=True) == {"flag": [""], "k": ["v"]}
assert has_duplicate_keys("a=1&a=2") is True
assert count_query_values("a=1&a=2&b=3") == 3
assert split_comma_values(decode_multi("tag=a,b&tag=c"), "tag") == ["a", "b", "c"]
assert canonicalize_query("b=2&a=z&a=x") == "a=x&a=z&b=2"
assert decode_single("k=first&k=second") == {"k": "first"}
v = QueryValidator([QueryParamSpec("tag", required=True), QueryParamSpec("limit", allow_multiple=False)])
assert v.validate("tag=1&tag=2&limit=10") == {"tag": ["1", "2"], "limit": ["10"]}
''',
    ),
    MicroSWETask(
        id="micro-swe/py/012-ini-bool-coercion",
        language="python",
        category="parsing_serialization",
        context_bucket="long_>2k",
        filename="src/config/ini_loader.py",
        issue_title="IniConfig.get_bool treats 'false' and '0' as True",
        bug_report=(
            "`IniConfig.get_bool()` calls Python's `bool(raw)` on non-empty strings, so "
            "`enabled = false`, `debug = 0`, and `cache = off` all evaluate to `True`."
        ),
        failing_traceback=(
            "AssertionError: assert cfg.get_bool('server', 'debug') is False (got True)"
        ),
        buggy_code='''\
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off", "n", "f"})


class IniConfigError(ValueError):
    """Raised when an INI document or typed accessor is invalid."""


@dataclass
class IniSection:
    """In-memory representation of a single INI section with key preservation."""

    name: str
    values: dict[str, str] = field(default_factory=dict)

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.values.get(key.lower(), default)

    def set(self, key: str, value: object) -> None:
        self.values[key.lower()] = str(value)

    def remove(self, key: str) -> bool:
        return self.values.pop(key.lower(), None) is not None

    def keys(self) -> list[str]:
        return list(self.values.keys())

    def as_dict(self) -> dict[str, str]:
        return dict(self.values)


def _strip_ini_comment(line: str) -> str:
    in_quote: str | None = None
    for idx, ch in enumerate(line):
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch in (";", "#"):
            return line[:idx].strip()
    return line.strip()


def _unquote_ini(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1]
    return s


def parse_ini_text(text: str) -> dict[str, dict[str, str]]:
    """Parse INI formatted text into nested lowercase-section/lowercase-key dicts."""
    sections: dict[str, dict[str, str]] = {}
    current = "default"
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = _strip_ini_comment(raw.strip())
        if not stripped:
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            sec_name = stripped[1:-1].strip().lower()
            if not sec_name:
                raise IniConfigError(f"Empty section header at line {lineno}")
            current = sec_name
            sections.setdefault(current, {})
            continue
        sep = "=" if "=" in stripped else (":" if ":" in stripped else None)
        if sep is None:
            raise IniConfigError(f"Malformed entry at line {lineno}: {raw!r}")
        key, val = stripped.split(sep, 1)
        clean_key = key.strip().lower()
        if not clean_key:
            raise IniConfigError(f"Empty key at line {lineno}")
        sections.setdefault(current, {})[clean_key] = _unquote_ini(val)
    return sections


def dump_ini_text(sections: Mapping[str, Mapping[str, object]]) -> str:
    """Serialize nested section mappings back to canonical INI text."""
    blocks: list[str] = []
    for sec_name, kv in sections.items():
        lines = [f"[{sec_name}]"]
        for k, v in kv.items():
            lines.append(f"{k} = {v}")
        blocks.append("\\n".join(lines))
    return "\\n\\n".join(blocks)


class IniConfig:
    """Typed reader and mutator for INI configuration files."""

    def __init__(self, sections: Mapping[str, Mapping[str, str]] | None = None) -> None:
        self._sections: dict[str, IniSection] = {}
        if sections:
            for name, kv in sections.items():
                sec = IniSection(name=name.lower())
                for k, v in kv.items():
                    sec.set(k, v)
                self._sections[sec.name] = sec

    @classmethod
    def from_text(cls, text: str) -> IniConfig:
        return cls(parse_ini_text(text))

    def sections(self) -> list[str]:
        return list(self._sections.keys())

    def has_section(self, section: str) -> bool:
        return section.lower() in self._sections

    def has_option(self, section: str, option: str) -> bool:
        sec = self._sections.get(section.lower())
        return sec is not None and option.lower() in sec.values

    def get(self, section: str, option: str, default: str | None = None) -> str | None:
        sec = self._sections.get(section.lower())
        if sec is None:
            return default
        return sec.get(option, default)

    def set(self, section: str, option: str, value: object) -> None:
        name = section.lower()
        sec = self._sections.setdefault(name, IniSection(name=name))
        sec.set(option, value)

    def get_int(self, section: str, option: str, default: int | None = None) -> int:
        raw = self.get(section, option)
        if raw is None:
            if default is not None:
                return default
            raise IniConfigError(f"Missing [{section}] {option}")
        try:
            return int(raw.strip())
        except ValueError as exc:
            raise IniConfigError(f"Invalid int for [{section}] {option}: {raw!r}") from exc

    def get_float(self, section: str, option: str, default: float | None = None) -> float:
        raw = self.get(section, option)
        if raw is None:
            if default is not None:
                return default
            raise IniConfigError(f"Missing [{section}] {option}")
        try:
            return float(raw.strip())
        except ValueError as exc:
            raise IniConfigError(f"Invalid float for [{section}] {option}: {raw!r}") from exc

    def get_bool(self, section: str, option: str, default: bool | None = None) -> bool:
        """Parse a boolean setting accepting standard true/false/yes/no/on/off/1/0 tokens."""
        raw = self.get(section, option)
        if raw is None:
            if default is not None:
                return default
            raise IniConfigError(f"Missing [{section}] {option}")
        return bool(raw.strip())

    def get_list(self, section: str, option: str, sep: str = ",", default: list[str] | None = None) -> list[str]:
        raw = self.get(section, option)
        if raw is None:
            return list(default) if default is not None else []
        return [item.strip() for item in raw.split(sep) if item.strip()]

    def get_section_dict(self, section: str) -> dict[str, str]:
        sec = self._sections.get(section.lower())
        return sec.as_dict() if sec is not None else {}

    def merge(self, other: IniConfig) -> None:
        for name, sec in other._sections.items():
            target = self._sections.setdefault(name, IniSection(name=name))
            for k, v in sec.values.items():
                target.values[k] = v

    def require_keys(self, section: str, keys: Iterable[str]) -> None:
        missing = [k for k in keys if not self.has_option(section, k)]
        if missing:
            raise IniConfigError(f"Missing required keys in [{section}]: {', '.join(missing)}")

    def to_dict(self) -> dict[str, dict[str, str]]:
        return {name: sec.as_dict() for name, sec in self._sections.items()}

    def dumps(self) -> str:
        return dump_ini_text(self.to_dict())

    def interpolate(self, section: str, option: str, fallback: Mapping[str, str] | None = None) -> str:
        raw = self.get(section, option)
        if raw is None:
            raise IniConfigError(f"Missing [{section}] {option}")
        merged = dict(fallback or {})
        merged.update(self.get_section_dict(section))
        try:
            return raw.format_map(merged)
        except KeyError as exc:
            raise IniConfigError(f"Unknown placeholder {exc} in [{section}] {option}") from exc

    def clone(self) -> IniConfig:
        return IniConfig(self.to_dict())

    def diff(self, other: IniConfig) -> dict[str, dict[str, tuple[str | None, str | None]]]:
        changes: dict[str, dict[str, tuple[str | None, str | None]]] = {}
        all_secs = set(self._sections.keys()) | set(other._sections.keys())
        for sec in sorted(all_secs):
            left = self.get_section_dict(sec)
            right = other.get_section_dict(sec)
            all_keys = set(left.keys()) | set(right.keys())
            sec_diff: dict[str, tuple[str | None, str | None]] = {}
            for k in sorted(all_keys):
                if left.get(k) != right.get(k):
                    sec_diff[k] = (left.get(k), right.get(k))
            if sec_diff:
                changes[sec] = sec_diff
        return changes

    def validate_ports(self, section: str, options: Iterable[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for opt in options:
            port = self.get_int(section, opt)
            if not (1 <= port <= 65535):
                raise IniConfigError(f"Port out of range for [{section}] {opt}: {port}")
            out[opt] = port
        return out

    def export_env_prefix(self, section: str, prefix: str) -> dict[str, str]:
        sec = self.get_section_dict(section)
        clean_pref = prefix.upper().rstrip("_")
        return {f"{clean_pref}_{k.upper()}": v for k, v in sec.items()}

    def flatten(self) -> dict[str, str]:
        flat: dict[str, str] = {}
        for sec_name, sec in self._sections.items():
            for k, v in sec.values.items():
                flat[f"{sec_name}.{k}"] = v
        return flat

    def filter_section(self, section: str, allowed_keys: Iterable[str]) -> dict[str, str]:
        allow = {k.lower() for k in allowed_keys}
        return {k: v for k, v in self.get_section_dict(section).items() if k in allow}
''',
        reference_patch='''\
<<<<<<< SEARCH
        return bool(raw.strip())
=======
        token = raw.strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
        raise IniConfigError(f"Invalid boolean for [{section}] {option}: {raw!r}")
>>>>>>> REPLACE''',
        public_test='''\
cfg = IniConfig.from_text("[server]\\ndebug = false\\nenabled = true\\n")
assert cfg.get_bool("server", "debug") is False
assert cfg.get_bool("server", "enabled") is True
''',
        hidden_tests='''\
cfg = IniConfig.from_text("""
[flags]
a = 0
b = off
c = NO
d = 1
e = yes
f = ON
g = maybe
[net]
port = 8080
hosts = a.local, b.local
""")
assert cfg.get_bool("flags", "a") is False
assert cfg.get_bool("flags", "b") is False
assert cfg.get_bool("flags", "c") is False
assert cfg.get_bool("flags", "d") is True
assert cfg.get_bool("flags", "e") is True
assert cfg.get_bool("flags", "f") is True
assert cfg.get_bool("flags", "missing", default=False) is False
try:
    cfg.get_bool("flags", "g")
    assert False, "expected IniConfigError for 'maybe'"
except IniConfigError:
    pass
assert cfg.get_int("net", "port") == 8080
assert cfg.get_list("net", "hosts") == ["a.local", "b.local"]
assert cfg.flatten()["net.port"] == "8080"
''',
    ),
    MicroSWETask(
        id="micro-swe/js/045-json-reviver-date",
        language="javascript",
        category="parsing_serialization",
        context_bucket="short_<=2k",
        filename="src/codec/envelope.js",
        issue_title="JSON date reviver converts plain year strings and drops Z-only guard",
        bug_report=(
            "`reviveDates` matches `/^\\d{4}/` which mistakenly turns invoice codes like `'2026-INV'` "
            "and plain years `'2025'` into `Date` objects instead of matching strict ISO-8601 UTC timestamps."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected string '2026-INV', got Date object"
        ),
        buggy_code='''\
"use strict";

const ISO_DATE_RE = /^\\d{4}/;

function reviveDates(_key, value) {
  if (typeof value === "string" && ISO_DATE_RE.test(value)) {
    const ms = Date.parse(value);
    if (!Number.isNaN(ms)) {
      return new Date(ms);
    }
  }
  return value;
}

function encodeEnvelope(type, payload, createdAt = new Date()) {
  return JSON.stringify({
    type,
    createdAt: createdAt instanceof Date ? createdAt.toISOString() : createdAt,
    payload,
  });
}

function decodeEnvelope(raw) {
  const parsed = JSON.parse(raw, reviveDates);
  if (!parsed || typeof parsed !== "object" || !parsed.type) {
    throw new TypeError("Invalid envelope payload");
  }
  return parsed;
}

function isIsoUtcTimestamp(value) {
  return typeof value === "string" && /^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?Z$/.test(value);
}

module.exports = {
  decodeEnvelope,
  encodeEnvelope,
  isIsoUtcTimestamp,
  reviveDates,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
const ISO_DATE_RE = /^\\d{4}/;
=======
const ISO_DATE_RE = /^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?(?:Z|[+-]\\d{2}:\\d{2})$/;
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const raw = JSON.stringify({ type: "invoice", createdAt: "2026-01-02T03:04:05.000Z", payload: { code: "2026-INV" } });
const env = decodeEnvelope(raw);
assert.equal(typeof env.payload.code, "string");
assert.equal(env.payload.code, "2026-INV");
assert.ok(env.createdAt instanceof Date);
''',
        hidden_tests='''\
const raw2 = encodeEnvelope("order", {
  year: "2025",
  id: "2026-04-01",
  created: "2026-05-06T07:08:09Z",
  offset: "2026-05-06T09:08:09+02:00",
  bad: "2026-99-99T00:00:00Z",
}, new Date("2026-05-06T07:08:09.123Z"));
const env2 = decodeEnvelope(raw2);
assert.equal(env2.payload.year, "2025");
assert.equal(env2.payload.id, "2026-04-01");
assert.ok(env2.payload.created instanceof Date);
assert.ok(env2.payload.offset instanceof Date);
assert.equal(env2.payload.created.getTime(), env2.payload.offset.getTime());
assert.equal(env2.payload.bad, "2026-99-99T00:00:00Z");
assert.equal(isIsoUtcTimestamp("2026-05-06T07:08:09Z"), true);
assert.equal(isIsoUtcTimestamp("2026"), false);
''',
    ),
    MicroSWETask(
        id="micro-swe/js/046-cookie-header-parse",
        language="javascript",
        category="parsing_serialization",
        context_bucket="long_>2k",
        filename="src/http/cookies.js",
        issue_title="parseCookieHeader truncates base64 values containing '=' padding",
        bug_report=(
            "`parseCookieHeader()` splits each cookie pair with `pair.split('=')`, losing everything "
            "after the second `=` in signed session tokens and base64-encoded values."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected 'YWJjZA==', got 'YWJjZA'"
        ),
        buggy_code='''\
"use strict";

const TOKEN_RE = /^[!#$%&'*+\\-.^_`|~0-9A-Za-z]+$/;
const SAFE_VALUE_RE = /^[\\x21\\x23-\\x2B\\x2D-\\x3A\\x3C-\\x5B\\x5D-\\x7E]*$/;

function assertValidCookieName(name) {
  if (typeof name !== "string" || !TOKEN_RE.test(name)) {
    throw new TypeError(`Invalid cookie name: ${name}`);
  }
}

function safeDecodeComponent(value) {
  if (!value.includes("%")) return value;
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

function stripOptionalQuotes(value) {
  if (value.length >= 2 && value.startsWith('"') && value.endsWith('"')) {
    return value.slice(1, -1);
  }
  return value;
}

function parseCookieHeader(header, options = {}) {
  const { decode = true, keepFirst = true } = options;
  const result = Object.create(null);
  if (typeof header !== "string" || header.trim() === "") {
    return result;
  }
  const parts = header.split(";");
  for (const part of parts) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const [rawName, rawVal] = trimmed.split("=");
    if (rawVal === undefined) continue;
    const name = rawName.trim();
    if (!name) continue;
    if (keepFirst && Object.prototype.hasOwnProperty.call(result, name)) {
      continue;
    }
    const unquoted = stripOptionalQuotes(rawVal.trim());
    result[name] = decode ? safeDecodeComponent(unquoted) : unquoted;
  }
  return result;
}

function serializeCookie(name, value, options = {}) {
  assertValidCookieName(name);
  const encoder = options.encode === false ? (v) => String(v) : encodeURIComponent;
  const encodedVal = encoder(value);
  if (options.encode === false && !SAFE_VALUE_RE.test(encodedVal)) {
    throw new TypeError(`Unsafe cookie value for ${name}`);
  }
  const segments = [`${name}=${encodedVal}`];
  if (options.maxAge !== undefined) {
    if (!Number.isFinite(options.maxAge)) {
      throw new TypeError("maxAge must be finite");
    }
    segments.push(`Max-Age=${Math.floor(options.maxAge)}`);
  }
  if (options.domain) {
    segments.push(`Domain=${options.domain}`);
  }
  if (options.path) {
    segments.push(`Path=${options.path}`);
  }
  if (options.expires instanceof Date) {
    segments.push(`Expires=${options.expires.toUTCString()}`);
  }
  if (options.httpOnly) {
    segments.push("HttpOnly");
  }
  if (options.secure) {
    segments.push("Secure");
  }
  if (options.sameSite) {
    const normalized = String(options.sameSite).toLowerCase();
    const map = { strict: "Strict", lax: "Lax", none: "None" };
    if (!map[normalized]) {
      throw new TypeError(`Invalid SameSite value: ${options.sameSite}`);
    }
    segments.push(`SameSite=${map[normalized]}`);
  }
  return segments.join("; ");
}

function parseSetCookieHeader(line) {
  if (typeof line !== "string" || !line.trim()) {
    throw new TypeError("Set-Cookie header must be a non-empty string");
  }
  const parts = line.split(";").map((s) => s.trim()).filter(Boolean);
  const first = parts.shift();
  const eq = first.indexOf("=");
  if (eq === -1) {
    throw new TypeError(`Malformed Set-Cookie pair: ${first}`);
  }
  const name = first.slice(0, eq).trim();
  const value = safeDecodeComponent(stripOptionalQuotes(first.slice(eq + 1).trim()));
  const attrs = {};
  for (const attr of parts) {
    const idx = attr.indexOf("=");
    if (idx === -1) {
      attrs[attr.toLowerCase()] = true;
    } else {
      const k = attr.slice(0, idx).trim().toLowerCase();
      const v = attr.slice(idx + 1).trim();
      attrs[k] = v;
    }
  }
  return { name, value, attrs };
}

class CookieJar {
  constructor(initialHeader = "") {
    this._cookies = new Map();
    if (initialHeader) {
      this.loadHeader(initialHeader);
    }
  }

  loadHeader(header) {
    const parsed = parseCookieHeader(header);
    for (const [k, v] of Object.entries(parsed)) {
      this._cookies.set(k, v);
    }
  }

  get(name, fallback = null) {
    return this._cookies.has(name) ? this._cookies.get(name) : fallback;
  }

  set(name, value) {
    assertValidCookieName(name);
    this._cookies.set(name, String(value));
  }

  delete(name) {
    return this._cookies.delete(name);
  }

  has(name) {
    return this._cookies.has(name);
  }

  names() {
    return Array.from(this._cookies.keys()).sort();
  }

  toHeader() {
    return Array.from(this._cookies.entries())
      .map(([k, v]) => `${k}=${encodeURIComponent(v)}`)
      .join("; ");
  }

  toJSON() {
    const out = {};
    for (const [k, v] of this._cookies.entries()) {
      out[k] = v;
    }
    return out;
  }

  clear() {
    this._cookies.clear();
  }

  applySetCookie(headerLine) {
    const parsed = parseSetCookieHeader(headerLine);
    if (parsed.attrs["max-age"] !== undefined && Number(parsed.attrs["max-age"]) <= 0) {
      this._cookies.delete(parsed.name);
      return null;
    }
    this._cookies.set(parsed.name, parsed.value);
    return parsed;
  }
}

function getCookie(header, name) {
  const cookies = parseCookieHeader(header);
  return Object.prototype.hasOwnProperty.call(cookies, name) ? cookies[name] : null;
}

function buildExpiredCookie(name, options = {}) {
  return serializeCookie(name, "", {
    ...options,
    maxAge: 0,
    expires: new Date(0),
    path: options.path || "/",
  });
}

function filterCookiesByPrefix(header, prefix) {
  const parsed = parseCookieHeader(header);
  const out = Object.create(null);
  for (const [k, v] of Object.entries(parsed)) {
    if (k.startsWith(prefix)) {
      out[k] = v;
    }
  }
  return out;
}

function countCookies(header) {
  return Object.keys(parseCookieHeader(header)).length;
}

function redactCookieHeader(header, sensitiveNames = ["session", "token", "auth"]) {
  const parsed = parseCookieHeader(header, { decode: false });
  const deny = new Set(sensitiveNames.map((n) => n.toLowerCase()));
  return Object.entries(parsed)
    .map(([k, v]) => `${k}=${deny.has(k.toLowerCase()) ? "REDACTED" : v}`)
    .join("; ");
}

module.exports = {
  CookieJar,
  buildExpiredCookie,
  countCookies,
  filterCookiesByPrefix,
  getCookie,
  parseCookieHeader,
  parseSetCookieHeader,
  redactCookieHeader,
  safeDecodeComponent,
  serializeCookie,
  stripOptionalQuotes,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
    const [rawName, rawVal] = trimmed.split("=");
    if (rawVal === undefined) continue;
    const name = rawName.trim();
=======
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx === -1) continue;
    const rawName = trimmed.slice(0, eqIdx);
    const rawVal = trimmed.slice(eqIdx + 1);
    const name = rawName.trim();
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const got = parseCookieHeader("session=YWJjZA==; theme=dark");
assert.equal(got.session, "YWJjZA==");
assert.equal(got.theme, "dark");
''',
        hidden_tests='''\
const parsed = parseCookieHeader('tok=a=b=c==; dup=first; dup=second; q="x=y"; malformed');
assert.equal(parsed.tok, "a=b=c==");
assert.equal(parsed.dup, "first");
assert.equal(parsed.q, "x=y");
assert.equal("malformed" in parsed, false);
const setC = serializeCookie("sid", "abc+def==", { httpOnly: true, sameSite: "lax", path: "/" });
assert.ok(setC.includes("HttpOnly") && setC.includes("SameSite=Lax"));
const jar = new CookieJar("a=1; b=Zm9v==");
assert.equal(jar.get("b"), "Zm9v==");
assert.equal(getCookie("session=xyz==; ok=1", "session"), "xyz==");
assert.equal(redactCookieHeader("session=secret==; theme=light"), "session=REDACTED; theme=light");
''',
    ),
    # ==================== 4. ordering_concurrency ====================
    MicroSWETask(
        id="micro-swe/py/013-priority-queue-fifo",
        language="python",
        category="ordering_concurrency",
        context_bucket="short_<=2k",
        filename="src/jobs/priority_queue.py",
        issue_title="JobQueue crashes on equal-priority dicts and breaks FIFO tie order",
        bug_report=(
            "`JobQueue.push()` inserts `(priority, payload)` directly into `heapq`. When two jobs "
            "share the same priority, Python tries to compare `payload` objects, raising `TypeError` "
            "for dicts or violating FIFO ordering."
        ),
        failing_traceback=(
            "TypeError: '<' not supported between instances of 'dict' and 'dict'"
        ),
        buggy_code='''\
from __future__ import annotations

import heapq
from typing import Any


class JobQueue:
    """Min-priority job queue with FIFO ordering for equal priorities."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, Any]] = []
        self._seq = 0

    def push(self, priority: int, job: Any) -> int:
        """Enqueue `job` with integer `priority` (lower runs first)."""
        self._seq += 1
        heapq.heappush(self._heap, (int(priority), job))
        return self._seq

    def pop(self) -> Any:
        if not self._heap:
            raise IndexError("pop from empty JobQueue")
        return heapq.heappop(self._heap)[1]

    def peek(self) -> Any:
        if not self._heap:
            raise IndexError("peek from empty JobQueue")
        return self._heap[0][1]

    def drain(self) -> list[Any]:
        out: list[Any] = []
        while self._heap:
            out.append(self.pop())
        return out

    def __len__(self) -> int:
        return len(self._heap)
''',
        reference_patch='''\
<<<<<<< SEARCH
    def __init__(self) -> None:
        self._heap: list[tuple[int, Any]] = []
        self._seq = 0

    def push(self, priority: int, job: Any) -> int:
        """Enqueue `job` with integer `priority` (lower runs first)."""
        self._seq += 1
        heapq.heappush(self._heap, (int(priority), job))
        return self._seq

    def pop(self) -> Any:
        if not self._heap:
            raise IndexError("pop from empty JobQueue")
        return heapq.heappop(self._heap)[1]

    def peek(self) -> Any:
        if not self._heap:
            raise IndexError("peek from empty JobQueue")
        return self._heap[0][1]
=======
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, Any]] = []
        self._seq = 0

    def push(self, priority: int, job: Any) -> int:
        """Enqueue `job` with integer `priority` (lower runs first)."""
        self._seq += 1
        heapq.heappush(self._heap, (int(priority), self._seq, job))
        return self._seq

    def pop(self) -> Any:
        if not self._heap:
            raise IndexError("pop from empty JobQueue")
        return heapq.heappop(self._heap)[2]

    def peek(self) -> Any:
        if not self._heap:
            raise IndexError("peek from empty JobQueue")
        return self._heap[0][2]
>>>>>>> REPLACE''',
        public_test='''\
q = JobQueue()
q.push(1, {"id": "first"})
q.push(1, {"id": "second"})
assert q.pop() == {"id": "first"}
assert q.pop() == {"id": "second"}
''',
        hidden_tests='''\
q = JobQueue()
q.push(5, "low-1")
q.push(1, "high-1")
q.push(5, "low-2")
q.push(1, "high-2")
q.push(3, "mid")
assert q.peek() == "high-1"
assert q.drain() == ["high-1", "high-2", "mid", "low-1", "low-2"]
assert len(q) == 0
try:
    q.pop()
    assert False
except IndexError:
    pass
''',
    ),
    MicroSWETask(
        id="micro-swe/py/014-semver-prerelease-sort",
        language="python",
        category="ordering_concurrency",
        context_bucket="short_<=2k",
        filename="src/pkg/semver.py",
        issue_title="Prerelease version sorts after final release instead of before",
        bug_report=(
            "According to SemVer 2.0.0, `1.0.0-alpha` has lower precedence than `1.0.0`. "
            "The sort key puts an empty prerelease tuple before a non-empty one, inverting release ordering."
        ),
        failing_traceback=(
            "AssertionError: assert parse_semver('1.0.0-alpha') < parse_semver('1.0.0')"
        ),
        buggy_code='''\
from __future__ import annotations

import re
from dataclasses import dataclass

_SEMVER_RE = re.compile(
    r"^v?(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?(?:\\+([0-9A-Za-z.-]+))?$"
)


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: str = ""

    def _sort_key(self) -> tuple[object, ...]:
        is_release = 0 if not self.prerelease else 1
        pre_key = tuple((0, x) if isinstance(x, int) else (1, x) for x in self.prerelease)
        return (self.major, self.minor, self.patch, is_release, pre_key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._sort_key() == other._sort_key()

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            base += "-" + ".".join(str(p) for p in self.prerelease)
        if self.build:
            base += f"+{self.build}"
        return base


def parse_semver(raw: str) -> SemVer:
    m = _SEMVER_RE.match(raw.strip())
    if not m:
        raise ValueError(f"Invalid semver: {raw!r}")
    maj, mn, pt, pre_raw, build = m.groups()
    pre: tuple[int | str, ...] = ()
    if pre_raw:
        pre = tuple(int(p) if p.isdigit() else p for p in pre_raw.split("."))
    return SemVer(int(maj), int(mn), int(pt), pre, build or "")


def latest_version(versions: list[str]) -> str:
    return str(max(parse_semver(v) for v in versions))
''',
        reference_patch='''\
<<<<<<< SEARCH
        is_release = 0 if not self.prerelease else 1
=======
        is_release = 1 if not self.prerelease else 0
>>>>>>> REPLACE''',
        public_test='''\
assert parse_semver("1.0.0-alpha") < parse_semver("1.0.0")
''',
        hidden_tests='''\
versions = ["1.0.0", "1.0.0-rc.1", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0-alpha", "0.9.9"]
ordered = [str(v) for v in sorted(parse_semver(x) for x in versions)]
assert ordered == ["0.9.9", "1.0.0-alpha", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0-rc.1", "1.0.0"], ordered
assert parse_semver("1.0.0+build1") == parse_semver("1.0.0+build2")
assert latest_version(["2.0.0-beta.1", "1.9.9", "2.0.0"]) == "2.0.0"
assert str(parse_semver("v1.2.3-rc.1+abc")) == "1.2.3-rc.1+abc"
''',
    ),
    MicroSWETask(
        id="micro-swe/py/015-debounce-seq-guard",
        language="python",
        category="ordering_concurrency",
        context_bucket="long_>2k",
        filename="src/sync/latest_wins.py",
        issue_title="Stale out-of-order async response overwrites newer local state",
        bug_report=(
            "`LatestWinsApplier.apply_response(seq, payload)` tracks `last_seq` to discard stale "
            "responses arriving out of order, but uses `seq < self.last_seq` without updating "
            "`self.last_seq = seq` (and allows duplicate `seq == self.last_seq` overwrites)."
        ),
        failing_traceback=(
            "AssertionError: assert applier.apply_response(3, {'v': 'stale'}) is False (got True)"
        ),
        buggy_code='''\
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class SyncEvent:
    """Audit entry recording an accepted or rejected state update."""

    key: str
    seq: int
    accepted: bool
    reason: str
    payload_preview: str = ""


@dataclass
class KeySlot:
    """Tracks committed state and sequence watermark for one logical entity."""

    key: str
    last_seq: int = 0
    value: Any = None
    accepted_count: int = 0
    dropped_count: int = 0
    history: list[tuple[int, Any]] = field(default_factory=list)

    def snapshot(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "last_seq": self.last_seq,
            "value": copy.deepcopy(self.value),
            "accepted_count": self.accepted_count,
            "dropped_count": self.dropped_count,
        }


class SequenceGenerator:
    """Monotonic per-channel sequence issuer for outbound sync requests."""

    def __init__(self, start: int = 0) -> None:
        self._counters: dict[str, int] = {}
        self._start = int(start)

    def next_seq(self, channel: str = "default") -> int:
        val = self._counters.get(channel, self._start) + 1
        self._counters[channel] = val
        return val

    def current(self, channel: str = "default") -> int:
        return self._counters.get(channel, self._start)

    def reset(self, channel: str | None = None) -> None:
        if channel is None:
            self._counters.clear()
        else:
            self._counters.pop(channel, None)


def _preview(payload: Any, limit: int = 40) -> str:
    text = repr(payload)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class LatestWinsApplier:
    """Applies responses to keyed state slots while dropping stale/duplicate seq numbers."""

    def __init__(
        self,
        *,
        max_history_per_key: int = 16,
        on_event: Callable[[SyncEvent], None] | None = None,
    ) -> None:
        self._slots: dict[str, KeySlot] = {}
        self._max_history = max(0, int(max_history_per_key))
        self._on_event = on_event
        self.events: list[SyncEvent] = []

    def _emit(self, event: SyncEvent) -> None:
        self.events.append(event)
        if self._on_event is not None:
            self._on_event(event)

    def _get_or_create(self, key: str) -> KeySlot:
        slot = self._slots.get(key)
        if slot is None:
            slot = KeySlot(key=key)
            self._slots[key] = slot
        return slot

    def apply_response(self, seq: int, payload: Any, key: str = "default") -> bool:
        """Accept `payload` only when `seq` is strictly newer than the slot's watermark."""
        seq_int = int(seq)
        slot = self._get_or_create(key)
        if seq_int < slot.last_seq:
            slot.dropped_count += 1
            self._emit(SyncEvent(key=key, seq=seq_int, accepted=False, reason="stale", payload_preview=_preview(payload)))
            return False
        slot.value = copy.deepcopy(payload)
        slot.accepted_count += 1
        if self._max_history > 0:
            slot.history.append((seq_int, copy.deepcopy(payload)))
            if len(slot.history) > self._max_history:
                slot.history.pop(0)
        self._emit(SyncEvent(key=key, seq=seq_int, accepted=True, reason="applied", payload_preview=_preview(payload)))
        return True

    def apply_batch(self, items: list[tuple[str, int, Any]]) -> dict[str, int]:
        """Apply a list of `(key, seq, payload)` updates and return accepted/dropped counts."""
        accepted = 0
        dropped = 0
        for key, seq, payload in items:
            if self.apply_response(seq, payload, key=key):
                accepted += 1
            else:
                dropped += 1
        return {"accepted": accepted, "dropped": dropped}

    def get_value(self, key: str = "default", default: Any = None) -> Any:
        slot = self._slots.get(key)
        if slot is None or slot.accepted_count == 0:
            return default
        return copy.deepcopy(slot.value)

    def get_seq(self, key: str = "default") -> int:
        slot = self._slots.get(key)
        return slot.last_seq if slot is not None else 0

    def keys(self) -> list[str]:
        return sorted(self._slots.keys())

    def drop_ratio(self, key: str = "default") -> float:
        slot = self._slots.get(key)
        if slot is None:
            return 0.0
        total = slot.accepted_count + slot.dropped_count
        return (slot.dropped_count / total) if total > 0 else 0.0

    def slot_snapshot(self, key: str = "default") -> dict[str, Any] | None:
        slot = self._slots.get(key)
        return slot.snapshot() if slot is not None else None

    def all_snapshots(self) -> dict[str, dict[str, Any]]:
        return {k: slot.snapshot() for k, slot in sorted(self._slots.items())}

    def history_for(self, key: str = "default") -> list[tuple[int, Any]]:
        slot = self._slots.get(key)
        if slot is None:
            return []
        return [(s, copy.deepcopy(v)) for s, v in slot.history]

    def clear_key(self, key: str) -> bool:
        return self._slots.pop(key, None) is not None

    def stats(self) -> dict[str, int]:
        accepted = sum(s.accepted_count for s in self._slots.values())
        dropped = sum(s.dropped_count for s in self._slots.values())
        return {
            "keys": len(self._slots),
            "accepted": accepted,
            "dropped": dropped,
            "events": len(self.events),
        }

    def reset_events(self) -> None:
        self.events.clear()


class DebouncedSyncChannel:
    """Pairs a `SequenceGenerator` with a `LatestWinsApplier` for request/response sync."""

    def __init__(self, applier: LatestWinsApplier | None = None) -> None:
        self.seq_gen = SequenceGenerator()
        self.applier = applier or LatestWinsApplier()
        self._inflight: dict[str, list[int]] = {}

    def begin_request(self, key: str = "default") -> int:
        seq = self.seq_gen.next_seq(key)
        self._inflight.setdefault(key, []).append(seq)
        return seq

    def complete_request(self, key: str, seq: int, payload: Any) -> bool:
        pending = self._inflight.get(key)
        if pending and seq in pending:
            pending.remove(seq)
        return self.applier.apply_response(seq, payload, key=key)

    def inflight_count(self, key: str | None = None) -> int:
        if key is None:
            return sum(len(v) for v in self._inflight.values())
        return len(self._inflight.get(key, []))

    def has_inflight(self, key: str = "default") -> bool:
        return bool(self._inflight.get(key))

    def current_state(self, key: str = "default") -> Any:
        return self.applier.get_value(key)


def reconcile_out_of_order(updates: list[tuple[int, Any]]) -> Any:
    """Helper returning the payload carrying the strictly highest sequence number."""
    applier = LatestWinsApplier()
    for seq, payload in updates:
        applier.apply_response(seq, payload)
    return applier.get_value()


def filter_monotonic(seq_values: list[int]) -> list[int]:
    """Return the strictly increasing subsequence of sequence numbers observed."""
    kept: list[int] = []
    watermark = 0
    for s in seq_values:
        if s > watermark:
            kept.append(s)
            watermark = s
    return kept


def compute_gap_count(seqs: list[int]) -> int:
    """Count missing sequence integers between the min and max observed values."""
    if len(seqs) <= 1:
        return 0
    uniq = sorted(set(seqs))
    return (uniq[-1] - uniq[0] + 1) - len(uniq)
''',
        reference_patch='''\
<<<<<<< SEARCH
        if seq_int < slot.last_seq:
            slot.dropped_count += 1
            self._emit(SyncEvent(key=key, seq=seq_int, accepted=False, reason="stale", payload_preview=_preview(payload)))
            return False
        slot.value = copy.deepcopy(payload)
        slot.accepted_count += 1
=======
        if seq_int <= slot.last_seq:
            slot.dropped_count += 1
            self._emit(SyncEvent(key=key, seq=seq_int, accepted=False, reason="stale", payload_preview=_preview(payload)))
            return False
        slot.last_seq = seq_int
        slot.value = copy.deepcopy(payload)
        slot.accepted_count += 1
>>>>>>> REPLACE''',
        public_test='''\
applier = LatestWinsApplier()
assert applier.apply_response(5, {"v": "fresh"}) is True
assert applier.apply_response(3, {"v": "stale"}) is False
assert applier.get_value() == {"v": "fresh"}
''',
        hidden_tests='''\
ap = LatestWinsApplier()
assert ap.apply_response(1, "a", key="doc") is True
assert ap.apply_response(4, "d", key="doc") is True
assert ap.apply_response(4, "dup", key="doc") is False
assert ap.apply_response(2, "b", key="doc") is False
assert ap.get_seq("doc") == 4
assert ap.get_value("doc") == "d"
assert ap.apply_response(5, "e", key="doc") is True
assert ap.apply_response(1, "other", key="other") is True
assert ap.stats() == {"keys": 2, "accepted": 4, "dropped": 2, "events": 6}
assert reconcile_out_of_order([(10, "ten"), (2, "two"), (10, "dup"), (7, "seven")]) == "ten"
ch = DebouncedSyncChannel()
s1 = ch.begin_request("k")
s2 = ch.begin_request("k")
assert ch.complete_request("k", s2, "new") is True
assert ch.complete_request("k", s1, "old") is False
assert ch.current_state("k") == "new"
''',
    ),
    MicroSWETask(
        id="micro-swe/py/016-topo-sort-cycle",
        language="python",
        category="ordering_concurrency",
        context_bucket="long_>2k",
        filename="src/build/dag_scheduler.py",
        issue_title="topological_order silently drops cyclic nodes instead of raising CycleError",
        bug_report=(
            "Kahn's algorithm in `topological_order()` returns a partial execution plan when the "
            "dependency graph contains a cycle instead of raising `CycleError`."
        ),
        failing_traceback=(
            "AssertionError: expected CycleError for cyclic graph {'a': ['b'], 'b': ['a']}, got []"
        ),
        buggy_code='''\
from __future__ import annotations

import heapq
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence


class CycleError(ValueError):
    """Raised when a dependency graph contains at least one cycle."""


class UnknownDependencyError(KeyError):
    """Raised when a task declares a dependency that is not registered."""


@dataclass(frozen=True)
class BuildTask:
    """Metadata describing a scheduled build or pipeline task."""

    name: str
    deps: tuple[str, ...] = ()
    cost_ms: int = 100
    tags: tuple[str, ...] = field(default_factory=tuple)


def normalize_graph(deps_map: Mapping[str, Iterable[str]], *, strict: bool = True) -> dict[str, list[str]]:
    """Return a clean copy of `deps_map` with deduplicated sorted dependency lists."""
    graph: dict[str, list[str]] = {}
    for node, deps in deps_map.items():
        clean_deps = sorted({str(d) for d in deps})
        graph[str(node)] = clean_deps
    if strict:
        for node, deps in graph.items():
            for dep in deps:
                if dep not in graph:
                    raise UnknownDependencyError(f"Task {node!r} depends on unknown task {dep!r}")
    else:
        for deps in list(graph.values()):
            for dep in deps:
                graph.setdefault(dep, [])
    return graph


def reverse_graph(graph: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Build mapping from dependency -> list of dependent downstream tasks."""
    rev: dict[str, list[str]] = {node: [] for node in graph}
    for node, deps in graph.items():
        for dep in deps:
            rev.setdefault(dep, []).append(node)
    for node in rev:
        rev[node].sort()
    return rev


def topological_order(deps_map: Mapping[str, Iterable[str]]) -> list[str]:
    """Return a deterministic lexicographical topological order, raising `CycleError` on cycles."""
    graph = normalize_graph(deps_map, strict=False)
    indegree: dict[str, int] = {node: 0 for node in graph}
    dependents: dict[str, list[str]] = defaultdict(list)
    for node, deps in graph.items():
        for dep in deps:
            dependents[dep].append(node)
            indegree[node] += 1

    ready = [node for node, deg in indegree.items() if deg == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        current = heapq.heappop(ready)
        order.append(current)
        for nxt in dependents.get(current, ()):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    return order


def find_roots(deps_map: Mapping[str, Iterable[str]]) -> list[str]:
    """Return tasks with no declared dependencies."""
    graph = normalize_graph(deps_map, strict=False)
    return sorted(node for node, deps in graph.items() if not deps)


def find_leaves(deps_map: Mapping[str, Iterable[str]]) -> list[str]:
    """Return terminal tasks that no other task depends upon."""
    rev = reverse_graph(normalize_graph(deps_map, strict=False))
    return sorted(node for node, kids in rev.items() if not kids)


def execution_waves(deps_map: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Partition tasks into parallelizable waves respecting all dependencies."""
    graph = normalize_graph(deps_map, strict=False)
    # Validate acyclicity first.
    topological_order(graph)
    remaining = {k: set(v) for k, v in graph.items()}
    waves: list[list[str]] = []
    while remaining:
        wave = sorted(k for k, deps in remaining.items() if not deps)
        if not wave:
            raise CycleError("Cycle detected while constructing execution waves")
        waves.append(wave)
        for done in wave:
            del remaining[done]
        done_set = set(wave)
        for deps in remaining.values():
            deps.difference_update(done_set)
    return waves


def transitive_dependencies(deps_map: Mapping[str, Iterable[str]], target: str) -> set[str]:
    """Collect all direct and indirect upstream dependencies required by `target`."""
    graph = normalize_graph(deps_map, strict=False)
    if target not in graph:
        raise UnknownDependencyError(f"Unknown task: {target!r}")
    seen: set[str] = set()
    q: deque[str] = deque(graph[target])
    while q:
        node = q.popleft()
        if node in seen:
            continue
        seen.add(node)
        for dep in graph.get(node, ()):
            if dep not in seen:
                q.append(dep)
    return seen


def affected_downstream(deps_map: Mapping[str, Iterable[str]], changed: Iterable[str]) -> set[str]:
    """Return all tasks invalidated when `changed` nodes are modified."""
    rev = reverse_graph(normalize_graph(deps_map, strict=False))
    visited: set[str] = set()
    q: deque[str] = deque(str(c) for c in changed)
    while q:
        node = q.popleft()
        if node in visited:
            continue
        visited.add(node)
        for nxt in rev.get(node, ()):
            if nxt not in visited:
                q.append(nxt)
    return visited


def estimate_critical_path(tasks: Sequence[BuildTask]) -> tuple[int, list[str]]:
    """Compute the longest-duration dependency chain across `tasks`."""
    by_name = {t.name: t for t in tasks}
    deps_map = {t.name: t.deps for t in tasks}
    order = topological_order(deps_map)
    dist: dict[str, int] = {}
    prev: dict[str, str | None] = {}
    for name in order:
        best_cost = 0
        best_prev: str | None = None
        for dep in by_name[name].deps:
            cand = dist[dep]
            if cand > best_cost:
                best_cost = cand
                best_prev = dep
        dist[name] = best_cost + by_name[name].cost_ms
        prev[name] = best_prev
    if not dist:
        return 0, []
    end = max(dist, key=lambda k: dist[k])
    path: list[str] = []
    cur: str | None = end
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return dist[end], path


class DagScheduler:
    """High-level registry and planner for build tasks."""

    def __init__(self) -> None:
        self._tasks: dict[str, BuildTask] = {}

    def register(self, name: str, deps: Iterable[str] = (), cost_ms: int = 100, tags: Iterable[str] = ()) -> None:
        self._tasks[name] = BuildTask(
            name=name,
            deps=tuple(sorted(set(deps))),
            cost_ms=int(cost_ms),
            tags=tuple(tags),
        )

    def deps_map(self) -> dict[str, list[str]]:
        return {name: list(t.deps) for name, t in self._tasks.items()}

    def plan(self) -> list[str]:
        return topological_order(self.deps_map())

    def waves(self) -> list[list[str]]:
        return execution_waves(self.deps_map())

    def critical_path(self) -> tuple[int, list[str]]:
        return estimate_critical_path(list(self._tasks.values()))

    def subgraph_for(self, target: str) -> dict[str, list[str]]:
        g = normalize_graph(self.deps_map(), strict=False)
        needed = transitive_dependencies(g, target) | {target}
        return {k: [d for d in g[k] if d in needed] for k in sorted(needed)}

    def tasks_with_tag(self, tag: str) -> list[str]:
        return sorted(name for name, t in self._tasks.items() if tag in t.tags)

    def total_cost_ms(self) -> int:
        return sum(t.cost_ms for t in self._tasks.values())
''',
        reference_patch='''\
<<<<<<< SEARCH
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    return order
=======
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != len(graph):
        stuck = sorted(node for node in graph if node not in order)
        raise CycleError(f"Cycle detected involving: {', '.join(stuck)}")
    return order
>>>>>>> REPLACE''',
        public_test='''\
try:
    got = topological_order({"a": ["b"], "b": ["a"]})
    assert False, f"expected CycleError, got {got}"
except CycleError:
    pass
''',
        hidden_tests='''\
assert topological_order({"compile": ["gen"], "test": ["compile"], "gen": []}) == ["gen", "compile", "test"]
assert topological_order({"a": [], "b": [], "c": ["a", "b"]}) == ["a", "b", "c"]
try:
    topological_order({"root": [], "x": ["root", "y"], "y": ["x"]})
    assert False, "expected CycleError on partial cycle"
except CycleError:
    pass
try:
    topological_order({"self": ["self"]})
    assert False, "expected CycleError on self-loop"
except CycleError:
    pass
assert execution_waves({"a": [], "b": [], "c": ["a"], "d": ["b", "c"]}) == [["a", "b"], ["c"], ["d"]]
sched = DagScheduler()
sched.register("fetch", cost_ms=50)
sched.register("build", deps=["fetch"], cost_ms=200)
sched.register("lint", deps=["fetch"], cost_ms=80)
assert sched.critical_path() == (250, ["fetch", "build"])
''',
    ),
    MicroSWETask(
        id="micro-swe/js/047-lru-touch-order",
        language="javascript",
        category="ordering_concurrency",
        context_bucket="short_<=2k",
        filename="src/cache/lru.js",
        issue_title="LRUCache.get() does not refresh key recency",
        bug_report=(
            "`LRUCache.get(key)` reads from the internal `Map` without deleting and re-inserting "
            "the entry, so hot frequently-read keys are evicted first like FIFO."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected hot key 'a' to stay cached after inserting 'c'"
        ),
        buggy_code='''\
"use strict";

class LRUCache {
  constructor(capacity) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new RangeError("capacity must be a positive integer");
    }
    this.capacity = capacity;
    this._map = new Map();
  }

  get(key) {
    if (!this._map.has(key)) return undefined;
    return this._map.get(key);
  }

  set(key, value) {
    if (this._map.has(key)) {
      this._map.delete(key);
    } else if (this._map.size >= this.capacity) {
      const oldestKey = this._map.keys().next().value;
      this._map.delete(oldestKey);
    }
    this._map.set(key, value);
  }

  has(key) {
    return this._map.has(key);
  }

  delete(key) {
    return this._map.delete(key);
  }

  keys() {
    return Array.from(this._map.keys());
  }

  get size() {
    return this._map.size;
  }
}

module.exports = { LRUCache };
''',
        reference_patch='''\
<<<<<<< SEARCH
  get(key) {
    if (!this._map.has(key)) return undefined;
    return this._map.get(key);
  }
=======
  get(key) {
    if (!this._map.has(key)) return undefined;
    const value = this._map.get(key);
    this._map.delete(key);
    this._map.set(key, value);
    return value;
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const cache = new LRUCache(2);
cache.set("a", 1);
cache.set("b", 2);
assert.equal(cache.get("a"), 1);
cache.set("c", 3);
assert.equal(cache.has("a"), true, "Expected hot key 'a' to stay cached after inserting 'c'");
assert.equal(cache.has("b"), false);
''',
        hidden_tests='''\
const c = new LRUCache(3);
c.set("x", 10);
c.set("y", 20);
c.set("z", 30);
assert.equal(c.get("x"), 10);
assert.deepEqual(c.keys(), ["y", "z", "x"]);
c.set("w", 40);
assert.equal(c.has("y"), false);
assert.equal(c.get("missing"), undefined);
c.set("z", 300);
assert.deepEqual(c.keys(), ["x", "w", "z"]);
assert.equal(c.get("z"), 300);
assert.equal(c.delete("w"), true);
assert.equal(c.size, 2);
''',
    ),
    MicroSWETask(
        id="micro-swe/js/048-task-pool-order",
        language="javascript",
        category="ordering_concurrency",
        context_bucket="long_>2k",
        filename="src/async/batch_map.js",
        issue_title="mapWithConcurrency returns results in completion order instead of input order",
        bug_report=(
            "`mapWithConcurrency(items, concurrency, worker)` pushes each resolved value onto "
            "`results` as soon as it finishes, scrambling order when fast items complete before slower earlier ones."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected ['slow', 'fast'], got ['fast', 'slow']"
        ),
        buggy_code='''\
"use strict";

function delay(ms, value) {
  return new Promise((resolve) => setTimeout(() => resolve(value), ms));
}

function normalizeConcurrency(concurrency) {
  const n = Number(concurrency);
  if (!Number.isInteger(n) || n <= 0) {
    throw new RangeError("concurrency must be a positive integer");
  }
  return n;
}

function chunkArray(items, size) {
  if (!Number.isInteger(size) || size <= 0) {
    throw new RangeError("chunk size must be a positive integer");
  }
  const chunks = [];
  for (let i = 0; i < items.length; i += size) {
    chunks.push(items.slice(i, i + size));
  }
  return chunks;
}

async function mapWithConcurrency(items, concurrency, worker) {
  const limit = normalizeConcurrency(concurrency);
  if (typeof worker !== "function") {
    throw new TypeError("worker must be a function");
  }
  if (!items.length) return [];
  const results = [];
  let nextIndex = 0;

  async function runner() {
    while (true) {
      const idx = nextIndex;
      nextIndex += 1;
      if (idx >= items.length) break;
      const value = await worker(items[idx], idx);
      results.push(value);
    }
  }

  const workerCount = Math.min(limit, items.length);
  const runners = [];
  for (let w = 0; w < workerCount; w += 1) {
    runners.push(runner());
  }
  await Promise.all(runners);
  return results;
}

async function mapSettledWithConcurrency(items, concurrency, worker) {
  return mapWithConcurrency(items, concurrency, async (item, idx) => {
    try {
      const value = await worker(item, idx);
      return { status: "fulfilled", value };
    } catch (reason) {
      return { status: "rejected", reason };
    }
  });
}

async function filterWithConcurrency(items, concurrency, predicate) {
  const flags = await mapWithConcurrency(items, concurrency, predicate);
  return items.filter((_item, idx) => Boolean(flags[idx]));
}

async function retryAsync(fn, options = {}) {
  const retries = options.retries !== undefined ? options.retries : 2;
  const backoffMs = options.backoffMs !== undefined ? options.backoffMs : 0;
  let lastError;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      return await fn(attempt);
    } catch (err) {
      lastError = err;
      if (attempt < retries && backoffMs > 0) {
        await delay(backoffMs * (attempt + 1));
      }
    }
  }
  throw lastError;
}

class Semaphore {
  constructor(permits) {
    this._permits = normalizeConcurrency(permits);
    this._queue = [];
  }

  acquire() {
    if (this._permits > 0) {
      this._permits -= 1;
      return Promise.resolve();
    }
    return new Promise((resolve) => this._queue.push(resolve));
  }

  release() {
    if (this._queue.length > 0) {
      const next = this._queue.shift();
      next();
    } else {
      this._permits += 1;
    }
  }

  async use(fn) {
    await this.acquire();
    try {
      return await fn();
    } finally {
      this.release();
    }
  }
}

class BatchProcessor {
  constructor(concurrency = 4, options = {}) {
    this.concurrency = normalizeConcurrency(concurrency);
    this.retries = options.retries || 0;
    this.stats = { submitted: 0, succeeded: 0, failed: 0 };
  }

  async run(items, worker) {
    this.stats.submitted += items.length;
    const out = await mapWithConcurrency(items, this.concurrency, async (item, idx) => {
      try {
        const res = await retryAsync(() => worker(item, idx), { retries: this.retries });
        this.stats.succeeded += 1;
        return res;
      } catch (err) {
        this.stats.failed += 1;
        throw err;
      }
    });
    return out;
  }

  async runInBatches(items, batchSize, worker) {
    const batches = chunkArray(items, batchSize);
    const collected = [];
    for (const batch of batches) {
      const part = await this.run(batch, worker);
      collected.push(...part);
    }
    return collected;
  }

  resetStats() {
    this.stats = { submitted: 0, succeeded: 0, failed: 0 };
  }
}

async function runSequential(items, worker) {
  return mapWithConcurrency(items, 1, worker);
}

async function raceWithTimeout(promise, timeoutMs, message = "Operation timed out") {
  let timer;
  const timeout = new Promise((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error(message)), timeoutMs);
  });
  try {
    return await Promise.race([promise, timeout]);
  } finally {
    clearTimeout(timer);
  }
}

module.exports = {
  BatchProcessor,
  Semaphore,
  chunkArray,
  delay,
  filterWithConcurrency,
  mapSettledWithConcurrency,
  mapWithConcurrency,
  normalizeConcurrency,
  raceWithTimeout,
  retryAsync,
  runSequential,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
  const results = [];
  let nextIndex = 0;

  async function runner() {
    while (true) {
      const idx = nextIndex;
      nextIndex += 1;
      if (idx >= items.length) break;
      const value = await worker(items[idx], idx);
      results.push(value);
    }
  }
=======
  const results = new Array(items.length);
  let nextIndex = 0;

  async function runner() {
    while (true) {
      const idx = nextIndex;
      nextIndex += 1;
      if (idx >= items.length) break;
      results[idx] = await worker(items[idx], idx);
    }
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
(async () => {
  const input = [
    { label: "slow", ms: 40 },
    { label: "fast", ms: 5 },
  ];
  const got = await mapWithConcurrency(input, 2, (it) => delay(it.ms, it.label));
  assert.deepEqual(got, ["slow", "fast"]);
})();
''',
        hidden_tests='''\
(async () => {
  const arr = [30, 5, 20, 1, 15];
  const out = await mapWithConcurrency(arr, 3, (ms, idx) => delay(ms, `${idx}:${ms}`));
  assert.deepEqual(out, ["0:30", "1:5", "2:20", "3:1", "4:15"]);
  const filtered = await filterWithConcurrency([1, 2, 3, 4], 2, (n) => delay(n % 2 === 0 ? 1 : 15, n % 2 === 0));
  assert.deepEqual(filtered, [2, 4]);
  const settled = await mapSettledWithConcurrency([1, 2], 2, async (n) => {
    if (n === 2) throw new Error("boom");
    return n * 10;
  });
  assert.equal(settled[0].status, "fulfilled");
  assert.equal(settled[0].value, 10);
  assert.equal(settled[1].status, "rejected");
  assert.deepEqual(await mapWithConcurrency([], 2, () => 1), []);
})();
''',
    ),
)

# ==================== 5. numeric_finance ====================
_TASKS_F5_F6: tuple[MicroSWETask, ...] = (
    MicroSWETask(
        id="micro-swe/py/017-prorate-cents-remainder",
        language="python",
        category="numeric_finance",
        context_bucket="short_<=2k",
        filename="src/billing/prorate.py",
        issue_title="split_cents loses remainder pennies when dividing evenly",
        bug_report=(
            "`split_cents(total_cents, parts)` truncates each share with integer division `//` "
            "and drops the remainder, so the returned shares do not sum back to `total_cents`."
        ),
        failing_traceback=(
            "AssertionError: assert split_cents(100, 3) == [34, 33, 33] (got [33, 33, 33])"
        ),
        buggy_code='''\
from __future__ import annotations


def split_cents(total_cents: int, parts: int) -> list[int]:
    """Split `total_cents` into `parts` shares whose sum equals `total_cents`.

    Remainder pennies are distributed +1 cent to the earliest shares (or -1 for negative totals).
    """
    if parts <= 0:
        raise ValueError("parts must be positive")
    total = int(total_cents)
    base = total // parts
    return [base] * parts


def prorate_by_weights(total_cents: int, weights: list[float]) -> list[int]:
    if not weights:
        return []
    total_w = sum(weights)
    if total_w <= 0:
        raise ValueError("weights must sum to a positive number")
    exact = [(total_cents * w) / total_w for w in weights]
    floored = [int(x) for x in exact]
    rem = int(total_cents) - sum(floored)
    order = sorted(range(len(weights)), key=lambda i: (exact[i] - floored[i]), reverse=True)
    for idx in order[: abs(rem)]:
        floored[idx] += 1 if rem > 0 else -1
    return floored


def format_usd(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    dollars, rem = divmod(abs(int(cents)), 100)
    return f"{sign}${dollars}.{rem:02d}"
''',
        reference_patch='''\
<<<<<<< SEARCH
    base = total // parts
    return [base] * parts
=======
    sign = -1 if total < 0 else 1
    base, rem = divmod(abs(total), parts)
    return [sign * (base + (1 if i < rem else 0)) for i in range(parts)]
>>>>>>> REPLACE''',
        public_test='''\
got = split_cents(100, 3)
assert got == [34, 33, 33], f"got {got}"
assert sum(got) == 100
''',
        hidden_tests='''\
assert split_cents(10, 4) == [3, 3, 2, 2]
assert sum(split_cents(1001, 7)) == 1001
assert split_cents(0, 3) == [0, 0, 0]
assert split_cents(-100, 3) == [-34, -33, -33]
assert sum(split_cents(-10, 4)) == -10
assert prorate_by_weights(100, [1, 1, 1]) == [34, 33, 33]
assert format_usd(-105) == "-$1.05"
try:
    split_cents(10, 0)
    assert False
except ValueError:
    pass
''',
    ),
    MicroSWETask(
        id="micro-swe/py/018-currency-tax-round",
        language="python",
        category="numeric_finance",
        context_bucket="short_<=2k",
        filename="src/billing/tax.py",
        issue_title="compute_tax_cents suffers float rounding drift on half-cent boundaries",
        bug_report=(
            "`compute_tax_cents` computes tax using binary `float` multiplication and `round()`, "
            "which rounds half-to-even and suffers IEEE-754 representation drift instead of using "
            "`Decimal` with `ROUND_HALF_UP`."
        ),
        failing_traceback=(
            "AssertionError: assert compute_tax_cents(1005, '0.10') == 101 (got 100)"
        ),
        buggy_code='''\
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP


@dataclass(frozen=True)
class LineTotal:
    subtotal_cents: int
    tax_cents: int

    @property
    def grand_total_cents(self) -> int:
        return self.subtotal_cents + self.tax_cents


def compute_tax_cents(subtotal_cents: int, rate: str | Decimal | float) -> int:
    """Compute tax in integer cents using decimal ROUND_HALF_UP rounding."""
    tax = float(subtotal_cents) * float(rate)
    return int(round(tax))


def price_line_item(unit_cents: int, quantity: int, tax_rate: str | Decimal) -> LineTotal:
    if quantity < 0:
        raise ValueError("quantity must be non-negative")
    subtotal = int(unit_cents) * int(quantity)
    tax = compute_tax_cents(subtotal, tax_rate)
    return LineTotal(subtotal_cents=subtotal, tax_cents=tax)


def invoice_totals(lines: list[tuple[int, int]], tax_rate: str | Decimal) -> LineTotal:
    subtotal = sum(int(u) * int(q) for u, q in lines)
    return LineTotal(subtotal_cents=subtotal, tax_cents=compute_tax_cents(subtotal, tax_rate))
''',
        reference_patch='''\
<<<<<<< SEARCH
    tax = float(subtotal_cents) * float(rate)
    return int(round(tax))
=======
    dec_sub = Decimal(int(subtotal_cents))
    dec_rate = rate if isinstance(rate, Decimal) else Decimal(str(rate))
    raw = dec_sub * dec_rate
    return int(raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
>>>>>>> REPLACE''',
        public_test='''\
assert compute_tax_cents(1005, "0.10") == 101
''',
        hidden_tests='''\
assert compute_tax_cents(250, "0.10") == 25
assert compute_tax_cents(105, "0.10") == 11
assert compute_tax_cents(100, "0.075") == 8
assert compute_tax_cents(1000, Decimal("0.0825")) == 83
assert compute_tax_cents(0, "0.15") == 0
lt = price_line_item(1005, 1, "0.10")
assert lt.grand_total_cents == 1106
inv = invoice_totals([(500, 2), (5, 1)], "0.10")
assert inv.subtotal_cents == 1005 and inv.tax_cents == 101
''',
    ),
    MicroSWETask(
        id="micro-swe/py/019-ema-warmup-bias",
        language="python",
        category="numeric_finance",
        context_bucket="long_>2k",
        filename="src/metrics/ewma.py",
        issue_title="EWMA initializes state to 0.0 causing huge warmup underestimate",
        bug_report=(
            "`ExponentialMovingAverage` initializes `_value = 0.0` instead of seeding with the "
            "first observed sample, so after feeding a constant stream `[100.0, 100.0]`, the EMA "
            "reports `~36.0` instead of `100.0`."
        ),
        failing_traceback=(
            "AssertionError: expected first EWMA sample 100.0, got 20.0"
        ),
        buggy_code='''\
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class SummaryStats:
    """Compact summary statistics over a window of numeric observations."""

    count: int
    mean: float
    min_val: float
    max_val: float
    stddev: float


def compute_percent_change(previous: float, current: float) -> float | None:
    """Return relative percentage change, or None when `previous == 0`."""
    if previous == 0:
        return None
    return ((current - previous) / abs(previous)) * 100.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def summarize_samples(values: Sequence[float]) -> SummaryStats:
    """Compute basic descriptive statistics (population stddev) over `values`."""
    if not values:
        raise ValueError("Cannot summarize empty sample sequence")
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    return SummaryStats(
        count=n,
        mean=mean,
        min_val=min(values),
        max_val=max(values),
        stddev=math.sqrt(var),
    )


def alpha_from_span(span: float) -> float:
    """Convert a pandas-style span (>= 1) into smoothing factor alpha."""
    if span < 1.0:
        raise ValueError("span must be >= 1.0")
    return 2.0 / (span + 1.0)


def alpha_from_half_life(half_life: float) -> float:
    """Convert a positive half-life into smoothing factor alpha."""
    if half_life <= 0.0:
        raise ValueError("half_life must be positive")
    return 1.0 - math.exp(-math.log(2.0) / half_life)


class ExponentialMovingAverage:
    """Online exponentially weighted moving average seeded by the first observation."""

    def __init__(self, alpha: float = 0.2) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self._value: float = 0.0
        self._count: int = 0
        self._min: float | None = None
        self._max: float | None = None

    @classmethod
    def from_span(cls, span: float) -> ExponentialMovingAverage:
        return cls(alpha=alpha_from_span(span))

    def update(self, sample: float) -> float:
        """Ingest one finite sample and return the updated smoothed value."""
        x = float(sample)
        if not math.isfinite(x):
            raise ValueError(f"sample must be finite, got {sample!r}")
        self._count += 1
        self._min = x if self._min is None else min(self._min, x)
        self._max = x if self._max is None else max(self._max, x)
        self._value = self.alpha * x + (1.0 - self.alpha) * self._value
        return self._value

    def update_many(self, samples: Iterable[float]) -> list[float]:
        return [self.update(s) for s in samples]

    @property
    def value(self) -> float | None:
        return self._value if self._count > 0 else None

    @property
    def count(self) -> int:
        return self._count

    @property
    def min_seen(self) -> float | None:
        return self._min

    @property
    def max_seen(self) -> float | None:
        return self._max

    def reset(self) -> None:
        self._value = 0.0
        self._count = 0
        self._min = None
        self._max = None


class RollingZScore:
    """Online Welford variance estimator emitting z-scores for incoming samples."""

    def __init__(self, min_samples: int = 2) -> None:
        self.min_samples = max(2, int(min_samples))
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> float | None:
        x = float(value)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2
        if self.n < self.min_samples:
            return None
        variance = self.m2 / (self.n - 1)
        if variance <= 0.0:
            return 0.0
        return (x - self.mean) / math.sqrt(variance)

    @property
    def stddev(self) -> float:
        if self.n < 2:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / (self.n - 1)))

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0


class MetricTracker:
    """Named registry tracking multiple EWMA series alongside raw summary bounds."""

    def __init__(self, default_alpha: float = 0.2) -> None:
        self.default_alpha = float(default_alpha)
        self._series: dict[str, ExponentialMovingAverage] = {}

    def record(self, metric_name: str, value: float, *, alpha: float | None = None) -> float:
        if metric_name not in self._series:
            self._series[metric_name] = ExponentialMovingAverage(
                alpha=self.default_alpha if alpha is None else alpha
            )
        return self._series[metric_name].update(value)

    def current(self, metric_name: str) -> float | None:
        ema = self._series.get(metric_name)
        return ema.value if ema is not None else None

    def snapshot(self) -> dict[str, dict[str, float | int | None]]:
        return {
            name: {
                "value": ema.value,
                "count": ema.count,
                "min": ema.min_seen,
                "max": ema.max_seen,
            }
            for name, ema in sorted(self._series.items())
        }

    def names(self) -> list[str]:
        return sorted(self._series.keys())

    def drop(self, metric_name: str) -> bool:
        return self._series.pop(metric_name, None) is not None


def detect_spikes(values: Sequence[float], *, alpha: float = 0.2, ratio_threshold: float = 2.0) -> list[int]:
    """Return indices where a value exceeds `ratio_threshold` times the preceding EWMA."""
    ema = ExponentialMovingAverage(alpha=alpha)
    spikes: list[int] = []
    for idx, val in enumerate(values):
        prev = ema.value
        if prev is not None and prev > 0 and val >= prev * ratio_threshold:
            spikes.append(idx)
        ema.update(val)
    return spikes


def smooth_series(values: Sequence[float], alpha: float = 0.3) -> list[float]:
    ema = ExponentialMovingAverage(alpha=alpha)
    return ema.update_many(values)


def weighted_average(pairs: Sequence[tuple[float, float]]) -> float:
    total_w = sum(w for _v, w in pairs)
    if total_w <= 0:
        raise ValueError("Total weight must be positive")
    return sum(v * w for v, w in pairs) / total_w


def moving_median(values: Sequence[float], window: int) -> list[float]:
    if window <= 0:
        raise ValueError("window must be positive")
    out: list[float] = []
    for i in range(len(values)):
        sub = sorted(values[max(0, i - window + 1) : i + 1])
        mid = len(sub) // 2
        if len(sub) % 2 == 1:
            out.append(float(sub[mid]))
        else:
            out.append((sub[mid - 1] + sub[mid]) / 2.0)
    return out
''',
        reference_patch='''\
<<<<<<< SEARCH
        self._count += 1
        self._min = x if self._min is None else min(self._min, x)
        self._max = x if self._max is None else max(self._max, x)
        self._value = self.alpha * x + (1.0 - self.alpha) * self._value
        return self._value
=======
        self._count += 1
        self._min = x if self._min is None else min(self._min, x)
        self._max = x if self._max is None else max(self._max, x)
        if self._count == 1:
            self._value = x
        else:
            self._value = self.alpha * x + (1.0 - self.alpha) * self._value
        return self._value
>>>>>>> REPLACE''',
        public_test='''\
ema = ExponentialMovingAverage(alpha=0.2)
first = ema.update(100.0)
assert first == 100.0, f"expected first EWMA sample 100.0, got {first}"
''',
        hidden_tests='''\
ema = ExponentialMovingAverage(alpha=0.25)
assert ema.value is None
assert ema.update(100.0) == 100.0
assert ema.update(100.0) == 100.0
assert ema.update(140.0) == 110.0
assert ema.min_seen == 100.0 and ema.max_seen == 140.0
ema.reset()
assert ema.value is None
assert ema.update(50.0) == 50.0
assert detect_spikes([10.0, 10.0, 10.0, 25.0], alpha=0.2, ratio_threshold=2.0) == [3]
assert smooth_series([42.0, 42.0, 42.0], alpha=0.3) == [42.0, 42.0, 42.0]
assert compute_percent_change(0.0, 5.0) is None
''',
    ),
    MicroSWETask(
        id="micro-swe/py/020-discount-stack-cap",
        language="python",
        category="numeric_finance",
        context_bucket="long_>2k",
        filename="src/billing/promotions.py",
        issue_title="apply_coupons returns negative total and ignores percentage-first order",
        bug_report=(
            "The checkout coupon engine is specified to apply percentage discounts *first* and "
            "fixed-amount discounts *second*, clamping the final payable total to `>= 0`. "
            "Currently it subtracts fixed coupons first and allows negative totals."
        ),
        failing_traceback=(
            "AssertionError: assert apply_coupons(1000, [fixed(1500)]) == 0 (got -500)"
        ),
        buggy_code='''\
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import Iterable, Sequence


class PromotionError(ValueError):
    """Raised when a coupon or bundle configuration is invalid."""


@dataclass(frozen=True)
class Coupon:
    """Represents a percentage or fixed-cent discount coupon."""

    code: str
    kind: str  # "percent" | "fixed"
    amount: int  # percent (0..100) for "percent", cents (>= 0) for "fixed"
    min_subtotal_cents: int = 0
    stackable: bool = True
    max_discount_cents: int | None = None
    allowed_categories: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.kind not in ("percent", "fixed"):
            raise PromotionError(f"Unsupported coupon kind: {self.kind!r}")
        if self.amount < 0:
            raise PromotionError(f"Coupon amount must be non-negative: {self.amount}")
        if self.kind == "percent" and self.amount > 100:
            raise PromotionError(f"Percent coupon exceeds 100: {self.amount}")

    def eligible(self, subtotal_cents: int, category: str | None = None) -> bool:
        if subtotal_cents < self.min_subtotal_cents:
            return False
        if self.allowed_categories and (category is None or category not in self.allowed_categories):
            return False
        return True


@dataclass(frozen=True)
class DiscountLine:
    code: str
    kind: str
    deducted_cents: int


@dataclass(frozen=True)
class CheckoutPricing:
    original_cents: int
    total_discount_cents: int
    final_cents: int
    applied: tuple[DiscountLine, ...]
    skipped: tuple[str, ...]


def _round_percent_cents(base_cents: int, percent: int) -> int:
    val = (Decimal(int(base_cents)) * Decimal(int(percent))) / Decimal(100)
    return int(val.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def select_applicable_coupons(
    subtotal_cents: int,
    coupons: Sequence[Coupon],
    *,
    category: str | None = None,
) -> tuple[list[Coupon], list[str]]:
    """Filter eligible coupons and honor non-stackable precedence."""
    eligible: list[Coupon] = []
    skipped: list[str] = []
    seen_codes: set[str] = set()
    for c in coupons:
        norm = c.code.upper()
        if norm in seen_codes:
            skipped.append(c.code)
            continue
        if not c.eligible(subtotal_cents, category=category):
            skipped.append(c.code)
            continue
        seen_codes.add(norm)
        eligible.append(c)

    non_stack = [c for c in eligible if not c.stackable]
    if non_stack:
        winner = non_stack[0]
        for other in eligible:
            if other is not winner:
                skipped.append(other.code)
        return [winner], skipped
    return eligible, skipped


def apply_coupons(
    subtotal_cents: int,
    coupons: Sequence[Coupon],
    *,
    category: str | None = None,
) -> int:
    """Apply eligible coupons (percentage first, then fixed) and clamp final total to >= 0."""
    return price_checkout(subtotal_cents, coupons, category=category).final_cents


def price_checkout(
    subtotal_cents: int,
    coupons: Sequence[Coupon],
    *,
    category: str | None = None,
) -> CheckoutPricing:
    """Compute detailed discount breakdown applying percentage coupons before fixed coupons."""
    base = max(0, int(subtotal_cents))
    active, skipped = select_applicable_coupons(base, coupons, category=category)
    ordered = sorted(active, key=lambda c: (0 if c.kind == "fixed" else 1, c.code))

    remaining = base
    applied: list[DiscountLine] = []
    for coupon in ordered:
        if coupon.kind == "percent":
            deduct = _round_percent_cents(remaining, coupon.amount)
            if coupon.max_discount_cents is not None:
                deduct = min(deduct, coupon.max_discount_cents)
        else:
            deduct = coupon.amount
        remaining -= deduct
        applied.append(DiscountLine(code=coupon.code, kind=coupon.kind, deducted_cents=deduct))

    return CheckoutPricing(
        original_cents=base,
        total_discount_cents=base - remaining,
        final_cents=remaining,
        applied=tuple(applied),
        skipped=tuple(skipped),
    )


def summarize_savings_pct(pricing: CheckoutPricing) -> float:
    if pricing.original_cents <= 0:
        return 0.0
    return round((pricing.total_discount_cents / pricing.original_cents) * 100.0, 2)


def find_best_single_coupon(subtotal_cents: int, coupons: Iterable[Coupon]) -> Coupon | None:
    best_coupon: Coupon | None = None
    best_final = max(0, int(subtotal_cents))
    for c in coupons:
        priced = price_checkout(subtotal_cents, [c])
        if priced.final_cents < best_final:
            best_final = priced.final_cents
            best_coupon = c
    return best_coupon


class CouponCatalog:
    """Registry managing lookup, expiry state, and validation of promo codes."""

    def __init__(self) -> None:
        self._coupons: dict[str, Coupon] = {}
        self._disabled: set[str] = set()

    def register(self, coupon: Coupon) -> None:
        self._coupons[coupon.code.upper()] = coupon

    def disable(self, code: str) -> None:
        self._disabled.add(code.upper())

    def enable(self, code: str) -> None:
        self._disabled.discard(code.upper())

    def resolve(self, codes: Sequence[str]) -> list[Coupon]:
        out: list[Coupon] = []
        for code in codes:
            key = code.upper()
            if key in self._disabled:
                continue
            coupon = self._coupons.get(key)
            if coupon is not None:
                out.append(coupon)
        return out

    def price_codes(self, subtotal_cents: int, codes: Sequence[str], *, category: str | None = None) -> CheckoutPricing:
        return price_checkout(subtotal_cents, self.resolve(codes), category=category)

    def active_codes(self) -> list[str]:
        return sorted(code for code in self._coupons if code not in self._disabled)
''',
        reference_patch='''\
<<<<<<< SEARCH
    ordered = sorted(active, key=lambda c: (0 if c.kind == "fixed" else 1, c.code))

    remaining = base
    applied: list[DiscountLine] = []
    for coupon in ordered:
        if coupon.kind == "percent":
            deduct = _round_percent_cents(remaining, coupon.amount)
            if coupon.max_discount_cents is not None:
                deduct = min(deduct, coupon.max_discount_cents)
        else:
            deduct = coupon.amount
        remaining -= deduct
        applied.append(DiscountLine(code=coupon.code, kind=coupon.kind, deducted_cents=deduct))
=======
    ordered = sorted(active, key=lambda c: (0 if c.kind == "percent" else 1, c.code))

    remaining = base
    applied: list[DiscountLine] = []
    for coupon in ordered:
        if coupon.kind == "percent":
            deduct = _round_percent_cents(remaining, coupon.amount)
            if coupon.max_discount_cents is not None:
                deduct = min(deduct, coupon.max_discount_cents)
        else:
            deduct = coupon.amount
        deduct = min(remaining, deduct)
        remaining -= deduct
        applied.append(DiscountLine(code=coupon.code, kind=coupon.kind, deducted_cents=deduct))
>>>>>>> REPLACE''',
        public_test='''\
assert apply_coupons(1000, [Coupon("BIG", "fixed", 1500)]) == 0
''',
        hidden_tests='''\
c_pct = Coupon("PCT10", "percent", 10)
c_fix = Coupon("FIX200", "fixed", 200)
# Percentage first: 1000 * 0.90 = 900, then -200 = 700
assert apply_coupons(1000, [c_fix, c_pct]) == 700
priced = price_checkout(1000, [Coupon("OVER", "fixed", 1500)])
assert priced.final_cents == 0
assert priced.total_discount_cents == 1000
assert priced.applied[0].deducted_cents == 1000
assert summarize_savings_pct(priced) == 100.0
c_cap = Coupon("CAP", "percent", 50, max_discount_cents=300)
assert apply_coupons(1000, [c_cap]) == 700
cat = CouponCatalog()
cat.register(c_pct)
cat.register(c_fix)
assert cat.price_codes(1000, ["FIX200", "PCT10"]).final_cents == 700
cat.disable("PCT10")
assert cat.price_codes(1000, ["FIX200", "PCT10"]).final_cents == 800
''',
    ),
    MicroSWETask(
        id="micro-swe/js/049-ledger-balance-cents",
        language="javascript",
        category="numeric_finance",
        context_bucket="short_<=2k",
        filename="src/finance/ledger.js",
        issue_title="Ledger falsely rejects exact 0.30 debit after 0.10 + 0.20 deposits",
        bug_report=(
            "`Ledger` sums floating-point dollar amounts directly, so `0.1 + 0.2 - 0.3` produces "
            "`-2.77e-17` or fails the `balance >= amount` overdraft check."
        ),
        failing_traceback=(
            "RangeError: Insufficient funds (balance=0.30000000000000004, debit=0.3)"
        ),
        buggy_code='''\
"use strict";

class Ledger {
  constructor(openingDollars = 0) {
    this._balance = Number(openingDollars);
    this._entries = [];
  }

  deposit(amountDollars, memo = "") {
    if (amountDollars <= 0) {
      throw new RangeError("Deposit must be positive");
    }
    this._balance += amountDollars;
    this._entries.push({ kind: "deposit", amount: amountDollars, memo });
    return this.balance();
  }

  withdraw(amountDollars, memo = "") {
    if (amountDollars <= 0) {
      throw new RangeError("Withdrawal must be positive");
    }
    const next = this._balance - amountDollars;
    if (next < 0) {
      throw new RangeError(`Insufficient funds (balance=${this._balance}, debit=${amountDollars})`);
    }
    this._balance = next;
    this._entries.push({ kind: "withdraw", amount: amountDollars, memo });
    return this.balance();
  }

  canAfford(amountDollars) {
    return this._balance >= amountDollars;
  }

  balance() {
    return this._balance;
  }

  statement() {
    return this._entries.map((e) => ({ ...e }));
  }
}

module.exports = { Ledger };
''',
        reference_patch='''\
<<<<<<< SEARCH
class Ledger {
  constructor(openingDollars = 0) {
    this._balance = Number(openingDollars);
    this._entries = [];
  }

  deposit(amountDollars, memo = "") {
    if (amountDollars <= 0) {
      throw new RangeError("Deposit must be positive");
    }
    this._balance += amountDollars;
    this._entries.push({ kind: "deposit", amount: amountDollars, memo });
    return this.balance();
  }

  withdraw(amountDollars, memo = "") {
    if (amountDollars <= 0) {
      throw new RangeError("Withdrawal must be positive");
    }
    const next = this._balance - amountDollars;
    if (next < 0) {
      throw new RangeError(`Insufficient funds (balance=${this._balance}, debit=${amountDollars})`);
    }
    this._balance = next;
    this._entries.push({ kind: "withdraw", amount: amountDollars, memo });
    return this.balance();
  }

  canAfford(amountDollars) {
    return this._balance >= amountDollars;
  }

  balance() {
    return this._balance;
  }
=======
function toCents(dollars) {
  return Math.round(Number(dollars) * 100);
}

class Ledger {
  constructor(openingDollars = 0) {
    this._balanceCents = toCents(openingDollars);
    this._entries = [];
  }

  deposit(amountDollars, memo = "") {
    const cents = toCents(amountDollars);
    if (cents <= 0) {
      throw new RangeError("Deposit must be positive");
    }
    this._balanceCents += cents;
    this._entries.push({ kind: "deposit", amount: cents / 100, memo });
    return this.balance();
  }

  withdraw(amountDollars, memo = "") {
    const cents = toCents(amountDollars);
    if (cents <= 0) {
      throw new RangeError("Withdrawal must be positive");
    }
    if (this._balanceCents - cents < 0) {
      throw new RangeError(`Insufficient funds (balance=${this.balance()}, debit=${amountDollars})`);
    }
    this._balanceCents -= cents;
    this._entries.push({ kind: "withdraw", amount: cents / 100, memo });
    return this.balance();
  }

  canAfford(amountDollars) {
    return this._balanceCents >= toCents(amountDollars);
  }

  balance() {
    return this._balanceCents / 100;
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const ledger = new Ledger(0);
ledger.deposit(0.1);
ledger.deposit(0.2);
assert.equal(ledger.balance(), 0.3);
assert.equal(ledger.withdraw(0.3), 0);
''',
        hidden_tests='''\
const l = new Ledger(1.0);
l.withdraw(0.1);
l.withdraw(0.2);
l.withdraw(0.7);
assert.equal(l.balance(), 0);
assert.equal(l.canAfford(0.01), false);
assert.throws(() => l.withdraw(0.01), RangeError);
l.deposit(19.99, "sale");
assert.equal(l.canAfford(19.99), true);
assert.equal(l.withdraw(19.99, "payout"), 0);
assert.equal(l.statement().length, 5);
''',
    ),
    MicroSWETask(
        id="micro-swe/js/050-rate-bucket-refill",
        language="javascript",
        category="numeric_finance",
        context_bucket="long_>2k",
        filename="src/ratelimit/token_bucket.js",
        issue_title="Backward clock jump drains TokenBucket negative instead of clamping elapsed time",
        bug_report=(
            "`TokenBucket._refill(now)` computes `elapsed = (now - this._lastRefill) / 1000` without "
            "clamping negative deltas to `0`. An NTP backward step turns `elapsed` negative, draining "
            "tokens and advancing `_lastRefill` backward."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected tokens to remain 5 after backward clock skew, got -5"
        ),
        buggy_code='''\
"use strict";

function validatePositive(value, name) {
  const num = Number(value);
  if (!Number.isFinite(num) || num <= 0) {
    throw new RangeError(`${name} must be a positive finite number`);
  }
  return num;
}

class TokenBucketMetrics {
  constructor() {
    this.allowed = 0;
    this.denied = 0;
    this.consumed = 0;
    this.refillEvents = 0;
  }

  recordAllow(cost) {
    this.allowed += 1;
    this.consumed += cost;
  }

  recordDeny() {
    this.denied += 1;
  }

  recordRefill() {
    this.refillEvents += 1;
  }

  denyRate() {
    const total = this.allowed + this.denied;
    return total > 0 ? this.denied / total : 0;
  }

  snapshot() {
    return {
      allowed: this.allowed,
      denied: this.denied,
      consumed: this.consumed,
      refillEvents: this.refillEvents,
      denyRate: this.denyRate(),
    };
  }

  reset() {
    this.allowed = 0;
    this.denied = 0;
    this.consumed = 0;
    this.refillEvents = 0;
  }
}

class TokenBucket {
  constructor(capacity, refillPerSecond, options = {}) {
    this.capacity = validatePositive(capacity, "capacity");
    this.refillPerSecond = validatePositive(refillPerSecond, "refillPerSecond");
    this._clock = typeof options.clock === "function" ? options.clock : () => Date.now();
    this._tokens = options.initialTokens !== undefined
      ? Math.min(this.capacity, Math.max(0, Number(options.initialTokens)))
      : this.capacity;
    this._lastRefillMs = this._clock();
    this.metrics = new TokenBucketMetrics();
  }

  _refill(nowMs) {
    const elapsedSec = (nowMs - this._lastRefillMs) / 1000;
    this._tokens = Math.min(this.capacity, this._tokens + elapsedSec * this.refillPerSecond);
    this._lastRefillMs = nowMs;
    this.metrics.recordRefill();
  }

  tryConsume(cost = 1) {
    const need = validatePositive(cost, "cost");
    const nowMs = this._clock();
    this._refill(nowMs);
    if (this._tokens >= need) {
      this._tokens -= need;
      this.metrics.recordAllow(need);
      return true;
    }
    this.metrics.recordDeny();
    return false;
  }

  available() {
    this._refill(this._clock());
    return this._tokens;
  }

  retryAfterMs(cost = 1) {
    const need = validatePositive(cost, "cost");
    this._refill(this._clock());
    if (this._tokens >= need) return 0;
    const deficit = need - this._tokens;
    return Math.ceil((deficit / this.refillPerSecond) * 1000);
  }

  reset(full = true) {
    this._tokens = full ? this.capacity : 0;
    this._lastRefillMs = this._clock();
    this.metrics.reset();
  }

  describe() {
    return {
      capacity: this.capacity,
      refillPerSecond: this.refillPerSecond,
      tokens: this.available(),
      metrics: this.metrics.snapshot(),
    };
  }
}

class KeyedRateLimiter {
  constructor(capacity, refillPerSecond, options = {}) {
    this.capacity = validatePositive(capacity, "capacity");
    this.refillPerSecond = validatePositive(refillPerSecond, "refillPerSecond");
    this._clock = typeof options.clock === "function" ? options.clock : () => Date.now();
    this._maxKeys = options.maxKeys || 10000;
    this._buckets = new Map();
  }

  _getBucket(key) {
    if (!this._buckets.has(key)) {
      if (this._buckets.size >= this._maxKeys) {
        const first = this._buckets.keys().next().value;
        this._buckets.delete(first);
      }
      this._buckets.set(
        key,
        new TokenBucket(this.capacity, this.refillPerSecond, { clock: this._clock })
      );
    }
    return this._buckets.get(key);
  }

  allow(key, cost = 1) {
    return this._getBucket(key).tryConsume(cost);
  }

  inspect(key) {
    const bucket = this._buckets.get(key);
    return bucket ? bucket.describe() : null;
  }

  retryAfterMs(key, cost = 1) {
    return this._getBucket(key).retryAfterMs(cost);
  }

  pruneIdle(maxIdleMs) {
    const now = this._clock();
    let removed = 0;
    for (const [k, bucket] of this._buckets.entries()) {
      if (now - bucket._lastRefillMs >= maxIdleMs && bucket.available() >= bucket.capacity) {
        this._buckets.delete(k);
        removed += 1;
      }
    }
    return removed;
  }

  size() {
    return this._buckets.size;
  }
}

function estimateBurstWindowSec(capacity, refillPerSecond, sustainedRps) {
  if (sustainedRps <= refillPerSecond) return Infinity;
  return capacity / (sustainedRps - refillPerSecond);
}

function createBurstPolicy(name, capacity, refillPerSecond) {
  return {
    name,
    capacity: validatePositive(capacity, "capacity"),
    refillPerSecond: validatePositive(refillPerSecond, "refillPerSecond"),
  };
}

module.exports = {
  KeyedRateLimiter,
  TokenBucket,
  TokenBucketMetrics,
  createBurstPolicy,
  estimateBurstWindowSec,
  validatePositive,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
  _refill(nowMs) {
    const elapsedSec = (nowMs - this._lastRefillMs) / 1000;
    this._tokens = Math.min(this.capacity, this._tokens + elapsedSec * this.refillPerSecond);
    this._lastRefillMs = nowMs;
    this.metrics.recordRefill();
  }
=======
  _refill(nowMs) {
    if (nowMs <= this._lastRefillMs) return;
    const elapsedSec = Math.max(0, (nowMs - this._lastRefillMs) / 1000);
    this._tokens = Math.min(this.capacity, this._tokens + elapsedSec * this.refillPerSecond);
    this._lastRefillMs = nowMs;
    this.metrics.recordRefill();
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
let now = 10000;
const bucket = new TokenBucket(10, 2, { initialTokens: 5, clock: () => now });
now = 5000; // NTP backward jump
assert.equal(bucket.available(), 5);
''',
        hidden_tests='''\
let now2 = 1000;
const b = new TokenBucket(10, 2, { initialTokens: 4, clock: () => now2 });
now2 = 200;
assert.equal(b.tryConsume(4), true);
assert.equal(b.available(), 0);
now2 = 1500;
assert.equal(b.available(), 1);
assert.equal(b.retryAfterMs(3), 1000);
now2 = 20000;
assert.equal(b.available(), 10);
const limiter = new KeyedRateLimiter(2, 1, { clock: () => now2 });
assert.equal(limiter.allow("u1"), true);
assert.equal(limiter.allow("u1"), true);
assert.equal(limiter.allow("u1"), false);
assert.equal(limiter.allow("u2"), true);
''',
    ),
    # ==================== 6. path_security ====================
    MicroSWETask(
        id="micro-swe/py/021-safe-join-traversal",
        language="python",
        category="path_security",
        context_bucket="short_<=2k",
        filename="src/fs/safe_path.py",
        issue_title="safe_join allows sibling-prefix directory escape",
        bug_report=(
            "`safe_join(root, user_path)` validates containment via `str(target).startswith(str(root))`, "
            "which accepts sibling directories like `/srv/uploads_secret/key.pem` when `root` is `/srv/uploads`."
        ),
        failing_traceback=(
            "AssertionError: expected ValueError for '../uploads_secret/key.pem', got PosixPath('/srv/uploads_secret/key.pem')"
        ),
        buggy_code='''\
from __future__ import annotations

from pathlib import Path


class PathTraversalError(ValueError):
    """Raised when a requested path escapes the configured root directory."""


def safe_join(root: str | Path, user_path: str | Path) -> Path:
    """Resolve `user_path` under `root`, rejecting any escape outside `root`."""
    base = Path(root).resolve()
    raw = str(user_path)
    if "\\x00" in raw:
        raise PathTraversalError("Null byte in path")
    target = (base / raw).resolve()
    if not str(target).startswith(str(base)):
        raise PathTraversalError(f"Path escapes root: {user_path!r}")
    return target


def read_safe_text(root: str | Path, rel_path: str | Path, encoding: str = "utf-8") -> str:
    return safe_join(root, rel_path).read_text(encoding=encoding)


def relative_display(root: str | Path, path: str | Path) -> str:
    return safe_join(root, path).relative_to(Path(root).resolve()).as_posix()
''',
        reference_patch='''\
<<<<<<< SEARCH
    if not str(target).startswith(str(base)):
        raise PathTraversalError(f"Path escapes root: {user_path!r}")
=======
    if not target.is_relative_to(base):
        raise PathTraversalError(f"Path escapes root: {user_path!r}")
>>>>>>> REPLACE''',
        public_test='''\
try:
    got = safe_join("/srv/uploads", "../uploads_secret/key.pem")
    assert False, f"expected PathTraversalError, got {got}"
except PathTraversalError:
    pass
''',
        hidden_tests='''\
from pathlib import Path
assert safe_join("/srv/uploads", "a/b.txt") == Path("/srv/uploads/a/b.txt").resolve()
assert safe_join("/srv/uploads", ".") == Path("/srv/uploads").resolve()
assert relative_display("/srv/uploads", "img/cat.png") == "img/cat.png"
for bad in ("../etc/passwd", "../uploads2/file", "/etc/passwd", "a/../../uploads_bak/x", "bad\\x00.txt"):
    try:
        safe_join("/srv/uploads", bad)
        assert False, f"should reject {bad!r}"
    except PathTraversalError:
        pass
''',
    ),
    MicroSWETask(
        id="micro-swe/py/022-url-redirect-host",
        language="python",
        category="path_security",
        context_bucket="short_<=2k",
        filename="src/auth/redirects.py",
        issue_title="is_safe_redirect allows protocol-relative //evil.com and host suffix bypass",
        bug_report=(
            "`is_safe_redirect(url, allowed_hosts)` accepts protocol-relative URLs like `//evil.example/x` "
            "and bypasses host matching via `host.startswith(allowed)` (`app.example.evil.com`)."
        ),
        failing_traceback=(
            "AssertionError: assert is_safe_redirect('//evil.example/login', {'app.example'}) is False"
        ),
        buggy_code='''\
from __future__ import annotations

from typing import Iterable
from urllib.parse import urlsplit


def is_safe_redirect(target: str, allowed_hosts: Iterable[str]) -> bool:
    """Return True iff `target` is a local relative path or an http(s) URL on `allowed_hosts`."""
    if not target or any(ch in target for ch in ("\\r", "\\n", "\\t", "\\\\")):
        return False
    stripped = target.strip()
    if stripped.startswith("/"):
        return True
    parsed = urlsplit(stripped)
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    return any(host.startswith(a.lower()) for a in allowed_hosts)


def sanitize_next_url(target: str | None, allowed_hosts: Iterable[str], fallback: str = "/") -> str:
    if target and is_safe_redirect(target, allowed_hosts):
        return target.strip()
    return fallback
''',
        reference_patch='''\
<<<<<<< SEARCH
    if stripped.startswith("/"):
        return True
    parsed = urlsplit(stripped)
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    return any(host.startswith(a.lower()) for a in allowed_hosts)
=======
    if stripped.startswith("/"):
        return not stripped.startswith("//")
    parsed = urlsplit(stripped)
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    allowed = {a.strip().lower() for a in allowed_hosts if a.strip()}
    return host in allowed
>>>>>>> REPLACE''',
        public_test='''\
assert is_safe_redirect("//evil.example/login", {"app.example"}) is False
assert is_safe_redirect("https://app.example.evil.com/", {"app.example"}) is False
''',
        hidden_tests='''\
allowed = {"app.example", "docs.example"}
assert is_safe_redirect("/dashboard?tab=1", allowed) is True
assert is_safe_redirect("https://app.example/callback", allowed) is True
assert is_safe_redirect("HTTP://DOCS.EXAMPLE/guide", allowed) is True
assert is_safe_redirect("//evil.example/phish", allowed) is False
assert is_safe_redirect("javascript:alert(1)", allowed) is False
assert is_safe_redirect("https://app.example.attacker.io/x", allowed) is False
assert is_safe_redirect("https://evil.com/x\\r\\nSet-Cookie: a=1", allowed) is False
assert sanitize_next_url("//evil.com", allowed, fallback="/home") == "/home"
assert sanitize_next_url("/settings", allowed, fallback="/home") == "/settings"
''',
    ),
    MicroSWETask(
        id="micro-swe/py/023-hmac-constant-time",
        language="python",
        category="path_security",
        context_bucket="long_>2k",
        filename="src/auth/webhook_sig.py",
        issue_title="WebhookVerifier skips timestamp replay window check",
        bug_report=(
            "`WebhookVerifier.verify()` checks the HMAC-SHA256 digest correctly, but skips validating "
            "that the signed Unix timestamp is within `tolerance_s` of `now`, allowing replayed old "
            "webhooks to pass verification indefinitely."
        ),
        failing_traceback=(
            "AssertionError: expected expired webhook (age=600s > tolerance=300s) to fail verification"
        ),
        buggy_code='''\
from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass
from typing import Callable, Mapping


class SignatureError(ValueError):
    """Raised when a webhook signature header cannot be parsed or fails verification."""


@dataclass(frozen=True)
class ParsedSignatureHeader:
    """Structured components of a `t=<unix>,v1=<hex>` webhook signature header."""

    timestamp: int
    signatures: tuple[str, ...]


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying a webhook request payload."""

    valid: bool
    reason: str
    timestamp: int | None = None
    skew_seconds: int | None = None


def parse_signature_header(header: str) -> ParsedSignatureHeader:
    """Parse `t=<epoch>,v1=<hex>[,v1=<hex>...]` into structured components."""
    if not header or not isinstance(header, str):
        raise SignatureError("Missing signature header")
    timestamp: int | None = None
    sigs: list[str] = []
    for part in header.split(","):
        piece = part.strip()
        if not piece or "=" not in piece:
            continue
        k, v = piece.split("=", 1)
        k = k.strip().lower()
        v = v.strip()
        if k == "t":
            try:
                timestamp = int(v)
            except ValueError as exc:
                raise SignatureError(f"Invalid timestamp in signature header: {v!r}") from exc
        elif k == "v1" and v:
            sigs.append(v.lower())
    if timestamp is None:
        raise SignatureError("Signature header missing timestamp 't'")
    if not sigs:
        raise SignatureError("Signature header missing 'v1' digest")
    return ParsedSignatureHeader(timestamp=timestamp, signatures=tuple(sigs))


def compute_hmac_sha256(secret: str | bytes, timestamp: int, payload: bytes) -> str:
    """Compute lowercase hex HMAC-SHA256 over `<timestamp>.<payload>`."""
    key = secret.encode("utf-8") if isinstance(secret, str) else secret
    signed = f"{int(timestamp)}.".encode("utf-8") + payload
    return hmac.new(key, signed, hashlib.sha256).hexdigest()


def build_signature_header(secret: str | bytes, payload: bytes, timestamp: int) -> str:
    """Construct a valid webhook signature header for outgoing deliveries."""
    digest = compute_hmac_sha256(secret, timestamp, payload)
    return f"t={int(timestamp)},v1={digest}"


def lookup_header_ci(headers: Mapping[str, str], target_name: str) -> str | None:
    """Case-insensitive header lookup helper."""
    want = target_name.lower()
    for k, v in headers.items():
        if k.lower() == want:
            return v
    return None


def rotate_secrets(primary: str, previous: str | None = None) -> tuple[str, ...]:
    """Return active verification secrets ordered from newest to oldest."""
    if previous and previous != primary:
        return (primary, previous)
    return (primary,)


class WebhookVerifier:
    """Verifies HMAC-SHA256 webhook signatures with secret rotation and replay protection."""

    def __init__(
        self,
        secrets: str | tuple[str, ...] | list[str],
        *,
        tolerance_s: int = 300,
        header_name: str = "X-Webhook-Signature",
        clock: Callable[[], float] | None = None,
    ) -> None:
        if isinstance(secrets, str):
            self._secrets = (secrets,)
        else:
            self._secrets = tuple(s for s in secrets if s)
        if not self._secrets:
            raise ValueError("At least one webhook secret is required")
        self.tolerance_s = max(0, int(tolerance_s))
        self.header_name = header_name
        self._clock = clock or time.time

    def inspect(self, payload: bytes, header: str) -> VerificationResult:
        """Validate header structure, timestamp freshness, and constant-time HMAC match."""
        try:
            parsed = parse_signature_header(header)
        except SignatureError as exc:
            return VerificationResult(valid=False, reason=str(exc))

        now_ts = int(self._clock())
        skew = abs(now_ts - parsed.timestamp)

        matched = False
        for secret in self._secrets:
            expected = compute_hmac_sha256(secret, parsed.timestamp, payload)
            for candidate in parsed.signatures:
                if hmac.compare_digest(expected, candidate):
                    matched = True
                    break
            if matched:
                break

        if not matched:
            return VerificationResult(
                valid=False,
                reason="signature_mismatch",
                timestamp=parsed.timestamp,
                skew_seconds=skew,
            )
        return VerificationResult(
            valid=True,
            reason="ok",
            timestamp=parsed.timestamp,
            skew_seconds=skew,
        )

    def verify(self, payload: bytes, header: str) -> bool:
        """Return True iff the signature is valid and within the replay tolerance window."""
        return self.inspect(payload, header).valid

    def verify_request(self, headers: Mapping[str, str], payload: bytes) -> bool:
        sig_header = lookup_header_ci(headers, self.header_name)
        if sig_header is None:
            return False
        return self.verify(payload, sig_header)

    def sign_outgoing(self, payload: bytes, *, timestamp: int | None = None) -> dict[str, str]:
        ts = int(self._clock()) if timestamp is None else int(timestamp)
        return {self.header_name: build_signature_header(self._secrets[0], payload, ts)}

    def add_secret(self, new_secret: str) -> None:
        if new_secret:
            self._secrets = (new_secret, *self._secrets)

    def secret_count(self) -> int:
        return len(self._secrets)


class ReplayGuard:
    """In-memory seen-signature deduplicator preventing intra-window replays."""

    def __init__(self, ttl_s: int = 300) -> None:
        self.ttl_s = max(1, int(ttl_s))
        self._seen: dict[str, int] = {}

    def _purge(self, now_ts: int) -> None:
        expired = [sig for sig, exp in self._seen.items() if exp <= now_ts]
        for sig in expired:
            del self._seen[sig]

    def check_and_mark(self, signature: str, now_ts: int) -> bool:
        self._purge(now_ts)
        if signature in self._seen:
            return False
        self._seen[signature] = now_ts + self.ttl_s
        return True

    def seen_count(self) -> int:
        return len(self._seen)
''',
        reference_patch='''\
<<<<<<< SEARCH
        now_ts = int(self._clock())
        skew = abs(now_ts - parsed.timestamp)

        matched = False
=======
        now_ts = int(self._clock())
        skew = abs(now_ts - parsed.timestamp)
        if skew > self.tolerance_s:
            return VerificationResult(
                valid=False,
                reason="timestamp_out_of_range",
                timestamp=parsed.timestamp,
                skew_seconds=skew,
            )

        matched = False
>>>>>>> REPLACE''',
        public_test='''\
now = 1_700_000_000
verifier = WebhookVerifier("whsec_test", tolerance_s=300, clock=lambda: now)
body = b'{"event":"paid"}'
old_hdr = build_signature_header("whsec_test", body, now - 600)
assert verifier.verify(body, old_hdr) is False, "expected expired webhook to fail"
''',
        hidden_tests='''\
now = 1_700_000_000
verifier = WebhookVerifier(["whsec_new", "whsec_old"], tolerance_s=300, clock=lambda: now)
body = b'{"id":1}'
fresh = build_signature_header("whsec_new", body, now - 120)
rotated = build_signature_header("whsec_old", body, now + 299)
future_bad = build_signature_header("whsec_new", body, now + 301)
tampered = build_signature_header("whsec_new", b'{"id":2}', now)
assert verifier.verify(body, fresh) is True
assert verifier.verify(body, rotated) is True
assert verifier.verify(body, future_bad) is False
assert verifier.verify(body, tampered) is False
assert verifier.verify_request({"x-webhook-signature": fresh}, body) is True
assert verifier.inspect(body, future_bad).reason == "timestamp_out_of_range"
''',
    ),
    MicroSWETask(
        id="micro-swe/py/024-header-crlf-inject",
        language="python",
        category="path_security",
        context_bucket="long_>2k",
        filename="src/http/response_headers.py",
        issue_title="sanitize_header_value leaves carriage return \\r enabling CRLF injection",
        bug_report=(
            "`sanitize_header_value()` strips only `\\n` and fails to reject/strip `\\r` and "
            "NUL characters, allowing HTTP response splitting via injected `\\r\\nSet-Cookie:` payloads."
        ),
        failing_traceback=(
            "AssertionError: assert '\\r' not in sanitize_header_value('ok\\r\\nSet-Cookie: admin=1')"
        ),
        buggy_code='''\
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\\-.^_`|~0-9A-Za-z]+$")


class HeaderValidationError(ValueError):
    """Raised when an HTTP header name or value violates protocol safety rules."""


@dataclass(frozen=True)
class HeaderPair:
    """Single canonical HTTP response header entry."""

    name: str
    value: str

    def format_line(self) -> str:
        return f"{self.name}: {self.value}"


def validate_header_name(name: str) -> str:
    """Validate an RFC 9110 field-name token."""
    cleaned = (name or "").strip()
    if not cleaned or not _HEADER_NAME_RE.match(cleaned):
        raise HeaderValidationError(f"Invalid HTTP header name: {name!r}")
    return cleaned


def sanitize_header_value(value: object) -> str:
    """Strip CR, LF, and NUL control characters from an HTTP header value."""
    text = str(value)
    return text.replace("\\n", "").strip()


def has_control_chars(value: str) -> bool:
    """Return True if `value` contains CR, LF, NUL, or other ASCII CTL bytes except HTAB."""
    for ch in value:
        code = ord(ch)
        if code == 9:
            continue
        if code < 32 or code == 127:
            return True
    return False


def assert_safe_header_value(value: str) -> str:
    """Reject header values containing forbidden control bytes."""
    if has_control_chars(value):
        raise HeaderValidationError("Header value contains forbidden control characters")
    return value


def canonical_case(name: str) -> str:
    """Format a header name in HTTP Title-Case (e.g. `content-type` -> `Content-Type`)."""
    valid = validate_header_name(name)
    return "-".join(part.capitalize() for part in valid.split("-"))


def parse_header_lines(raw_lines: Iterable[str]) -> list[HeaderPair]:
    """Parse raw `Name: Value` lines into validated `HeaderPair` entries."""
    pairs: list[HeaderPair] = []
    for line in raw_lines:
        if ":" not in line:
            raise HeaderValidationError(f"Malformed header line: {line!r}")
        raw_name, raw_val = line.split(":", 1)
        pairs.append(HeaderPair(name=validate_header_name(raw_name), value=sanitize_header_value(raw_val)))
    return pairs


def merge_security_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Ensure baseline HTTP security headers exist without overriding explicit values."""
    out = {k: sanitize_header_value(v) for k, v in headers.items()}
    lower_keys = {k.lower() for k in out}
    defaults = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "strict-origin-when-cross-origin",
    }
    for k, v in defaults.items():
        if k.lower() not in lower_keys:
            out[k] = v
    return out


class ResponseHeaders:
    """Case-insensitive ordered HTTP response header collection with safe sanitization."""

    def __init__(self, initial: Mapping[str, object] | None = None) -> None:
        self._items: list[HeaderPair] = []
        if initial:
            for k, v in initial.items():
                self.set(k, v)

    def set(self, name: str, value: object) -> None:
        valid_name = validate_header_name(name)
        safe_val = sanitize_header_value(value)
        low = valid_name.lower()
        self._items = [p for p in self._items if p.name.lower() != low]
        self._items.append(HeaderPair(name=valid_name, value=safe_val))

    def append(self, name: str, value: object) -> None:
        valid_name = validate_header_name(name)
        safe_val = sanitize_header_value(value)
        self._items.append(HeaderPair(name=valid_name, value=safe_val))

    def get(self, name: str, default: str | None = None) -> str | None:
        low = name.lower()
        for pair in self._items:
            if pair.name.lower() == low:
                return pair.value
        return default

    def get_all(self, name: str) -> list[str]:
        low = name.lower()
        return [p.value for p in self._items if p.name.lower() == low]

    def delete(self, name: str) -> int:
        low = name.lower()
        before = len(self._items)
        self._items = [p for p in self._items if p.name.lower() != low]
        return before - len(self._items)

    def set_content_type(self, media_type: str, charset: str | None = "utf-8") -> None:
        val = f"{media_type}; charset={charset}" if charset else media_type
        self.set("Content-Type", val)

    def set_cache_control(self, *, max_age: int = 0, private: bool = False, no_store: bool = False) -> None:
        parts: list[str] = []
        if no_store:
            parts.append("no-store")
        if private:
            parts.append("private")
        parts.append(f"max-age={max(0, int(max_age))}")
        self.set("Cache-Control", ", ".join(parts))

    def set_location(self, url: str) -> None:
        self.set("Location", url)

    def to_wire_block(self) -> str:
        return "\\r\\n".join(p.format_line() for p in self._items) + "\\r\\n"

    def to_dict(self) -> dict[str, str]:
        return {p.name: p.value for p in self._items}

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.get(name) is not None

    def __len__(self) -> int:
        return len(self._items)
''',
        reference_patch='''\
<<<<<<< SEARCH
def sanitize_header_value(value: object) -> str:
    """Strip CR, LF, and NUL control characters from an HTTP header value."""
    text = str(value)
    return text.replace("\\n", "").strip()
=======
def sanitize_header_value(value: object) -> str:
    """Strip CR, LF, and NUL control characters from an HTTP header value."""
    text = str(value)
    return text.replace("\\r", "").replace("\\n", "").replace("\\x00", "").strip()
>>>>>>> REPLACE''',
        public_test='''\
cleaned = sanitize_header_value("ok\\r\\nSet-Cookie: admin=1")
assert "\\r" not in cleaned and "\\n" not in cleaned
''',
        hidden_tests='''\
assert "\\x00" not in sanitize_header_value("abc\\x00def")
assert sanitize_header_value("  hello\\rworld\\n!  ") == "helloworld!"
h = ResponseHeaders({"Location": "https://example.test/ok\\r\\nX-Evil: 1"})
loc = h.get("location")
assert loc is not None and "\\r" not in loc and "\\n" not in loc
h.set_cache_control(max_age=60, private=True)
assert h.get("cache-control") == "private, max-age=60"
assert has_control_chars("ok\\rok") is True
assert has_control_chars("ok\\tok") is False
merged = merge_security_headers({"X-Frame-Options": "SAMEORIGIN"})
assert merged["X-Frame-Options"] == "SAMEORIGIN"
assert merged["X-Content-Type-Options"] == "nosniff"
''',
    ),
    MicroSWETask(
        id="micro-swe/js/051-static-root-escape",
        language="javascript",
        category="path_security",
        context_bucket="short_<=2k",
        filename="src/http/static_guard.js",
        issue_title="resolveStaticPath allows sibling prefix bypass (/app/public-admin)",
        bug_report=(
            "`resolveStaticPath(rootDir, reqPath)` checks `resolved.startsWith(root)` without "
            "requiring a trailing path separator, allowing `../public-admin/keys.json` to bypass `/app/public`."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected Error for '../public-admin/keys.json'"
        ),
        buggy_code='''\
"use strict";

const path = require("node:path");

function resolveStaticPath(rootDir, requestPath) {
  if (typeof requestPath !== "string" || requestPath.includes("\\0")) {
    throw new Error("Invalid request path");
  }
  const root = path.resolve(rootDir);
  const candidate = path.resolve(root, requestPath);
  if (!candidate.startsWith(root)) {
    throw new Error(`Path escapes static root: ${requestPath}`);
  }
  return candidate;
}

function isAllowedExtension(filePath, allowedExts) {
  const ext = path.extname(filePath).toLowerCase();
  return allowedExts.includes(ext);
}

function contentTypeFor(filePath) {
  const map = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
  };
  return map[path.extname(filePath).toLowerCase()] || "application/octet-stream";
}

module.exports = {
  contentTypeFor,
  isAllowedExtension,
  resolveStaticPath,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
  if (!candidate.startsWith(root)) {
    throw new Error(`Path escapes static root: ${requestPath}`);
  }
=======
  const rootWithSep = root.endsWith(path.sep) ? root : root + path.sep;
  if (candidate !== root && !candidate.startsWith(rootWithSep)) {
    throw new Error(`Path escapes static root: ${requestPath}`);
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
assert.throws(() => resolveStaticPath("/app/public", "../public-admin/keys.json"));
''',
        hidden_tests='''\
assert.equal(resolveStaticPath("/app/public", "assets/app.js"), path.resolve("/app/public/assets/app.js"));
assert.equal(resolveStaticPath("/app/public", "."), path.resolve("/app/public"));
assert.throws(() => resolveStaticPath("/app/public", "../etc/passwd"));
assert.throws(() => resolveStaticPath("/app/public", "/etc/passwd"));
assert.throws(() => resolveStaticPath("/app/public", "a/../../public2/x.txt"));
assert.throws(() => resolveStaticPath("/app/public", "evil\\0.png"));
assert.equal(contentTypeFor("/app/public/a.json"), "application/json; charset=utf-8");
assert.equal(isAllowedExtension("a.css", [".css", ".js"]), true);
''',
    ),
    MicroSWETask(
        id="micro-swe/js/052-markdown-link-scheme",
        language="javascript",
        category="path_security",
        context_bucket="long_>2k",
        filename="src/security/link_sanitizer.js",
        issue_title="sanitizeHref allows mixed-case JaVaScRiPt: and whitespace-padded XSS links",
        bug_report=(
            "`sanitizeHref()` blocks only lowercase `javascript:` using `url.startsWith('javascript:')`. "
            "Mixed-case schemes (`JaVaScRiPt:`), leading whitespace, and embedded tabs/newlines bypass the filter."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected null for '  JaVaScRiPt:alert(1)', got '  JaVaScRiPt:alert(1)'"
        ),
        buggy_code='''\
"use strict";

const DEFAULT_ALLOWED_SCHEMES = Object.freeze(["http:", "https:", "mailto:"]);
const SCHEME_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*:)/;

function stripControlChars(input) {
  let out = "";
  for (let i = 0; i < input.length; i += 1) {
    const code = input.charCodeAt(i);
    if (code <= 31 || code === 127) continue;
    out += input[i];
  }
  return out;
}

function escapeHtmlAttr(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/'/g, "&#39;");
}

function isRelativeUrl(url) {
  return (
    url.startsWith("/") && !url.startsWith("//") ||
    url.startsWith("./") ||
    url.startsWith("../") ||
    url.startsWith("#") ||
    url.startsWith("?")
  );
}

function extractScheme(url) {
  const match = SCHEME_RE.exec(url);
  return match ? match[1].toLowerCase() : null;
}

function sanitizeHref(rawUrl, options = {}) {
  if (typeof rawUrl !== "string") return null;
  const allowedSchemes = (options.allowedSchemes || DEFAULT_ALLOWED_SCHEMES).map((s) =>
    s.toLowerCase()
  );
  if (rawUrl.startsWith("javascript:") || rawUrl.startsWith("vbscript:") || rawUrl.startsWith("data:")) {
    return null;
  }
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  if (isRelativeUrl(trimmed)) return trimmed;
  const scheme = extractScheme(trimmed);
  if (!scheme) {
    return trimmed.startsWith("//") ? null : trimmed;
  }
  if (!allowedSchemes.includes(scheme)) {
    return null;
  }
  return trimmed;
}

function sanitizeImageSrc(rawUrl) {
  return sanitizeHref(rawUrl, { allowedSchemes: ["https:", "http:"] });
}

function renderSafeAnchor(label, rawUrl, options = {}) {
  const safeHref = sanitizeHref(rawUrl, options);
  const safeLabel = escapeHtmlAttr(label);
  if (safeHref === null) {
    return `<span>${safeLabel}</span>`;
  }
  const attrs = [`href="${escapeHtmlAttr(safeHref)}"`];
  if (options.external) {
    attrs.push('rel="noopener noreferrer"');
    attrs.push('target="_blank"');
  }
  return `<a ${attrs.join(" ")}>${safeLabel}</a>`;
}

function rewriteMarkdownLinks(markdown, options = {}) {
  return String(markdown).replace(/\\[([^\\]]+)\\]\\(([^)]+)\\)/g, (_m, text, url) => {
    const safe = sanitizeHref(url, options);
    if (safe === null) return text;
    return `[${text}](${safe})`;
  });
}

function extractDomain(rawUrl) {
  const safe = sanitizeHref(rawUrl, { allowedSchemes: ["http:", "https:"] });
  if (!safe || isRelativeUrl(safe)) return null;
  try {
    return new URL(safe).hostname.toLowerCase();
  } catch {
    return null;
  }
}

function isSameOrigin(urlA, urlB) {
  try {
    const a = new URL(urlA);
    const b = new URL(urlB);
    return a.origin === b.origin;
  } catch {
    return false;
  }
}

class LinkPolicy {
  constructor(config = {}) {
    this.allowedSchemes = (config.allowedSchemes || DEFAULT_ALLOWED_SCHEMES).map((s) =>
      s.toLowerCase()
    );
    this.blockedHosts = new Set((config.blockedHosts || []).map((h) => h.toLowerCase()));
    this.allowRelative = config.allowRelative !== false;
  }

  check(rawUrl) {
    const safe = sanitizeHref(rawUrl, { allowedSchemes: this.allowedSchemes });
    if (safe === null) return { allowed: false, reason: "unsafe_scheme", url: null };
    if (isRelativeUrl(safe)) {
      return this.allowRelative
        ? { allowed: true, reason: "relative", url: safe }
        : { allowed: false, reason: "relative_disallowed", url: null };
    }
    const host = extractDomain(safe);
    if (host && this.blockedHosts.has(host)) {
      return { allowed: false, reason: "blocked_host", url: null };
    }
    return { allowed: true, reason: "ok", url: safe };
  }

  sanitize(rawUrl) {
    const res = this.check(rawUrl);
    return res.allowed ? res.url : null;
  }

  addBlockedHost(host) {
    if (host) this.blockedHosts.add(String(host).toLowerCase());
  }

  removeBlockedHost(host) {
    this.blockedHosts.delete(String(host).toLowerCase());
  }
}

function collectSafeLinks(urls, policy = new LinkPolicy()) {
  const out = [];
  for (const u of urls) {
    const clean = policy.sanitize(u);
    if (clean !== null) out.push(clean);
  }
  return out;
}

function classifyLinks(urls, policy = new LinkPolicy()) {
  const accepted = [];
  const rejected = [];
  for (const u of urls) {
    const res = policy.check(u);
    if (res.allowed) {
      accepted.push(res.url);
    } else {
      rejected.push({ raw: u, reason: res.reason });
    }
  }
  return { accepted, rejected };
}

module.exports = {
  DEFAULT_ALLOWED_SCHEMES,
  LinkPolicy,
  classifyLinks,
  collectSafeLinks,
  escapeHtmlAttr,
  extractDomain,
  extractScheme,
  isRelativeUrl,
  isSameOrigin,
  renderSafeAnchor,
  rewriteMarkdownLinks,
  sanitizeHref,
  sanitizeImageSrc,
  stripControlChars,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
  if (rawUrl.startsWith("javascript:") || rawUrl.startsWith("vbscript:") || rawUrl.startsWith("data:")) {
    return null;
  }
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
=======
  const trimmed = stripControlChars(rawUrl).trim();
  if (!trimmed) return null;
  const lowered = trimmed.toLowerCase();
  if (lowered.startsWith("javascript:") || lowered.startsWith("vbscript:") || lowered.startsWith("data:")) {
    return null;
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
assert.equal(sanitizeHref("  JaVaScRiPt:alert(1)"), null);
''',
        hidden_tests='''\
assert.equal(sanitizeHref("java\\tscript:alert(1)"), null);
assert.equal(sanitizeHref("  \\nDATA:text/html,<script>"), null);
assert.equal(sanitizeHref("VbScript:msgbox(1)"), null);
assert.equal(sanitizeHref("//evil.example/x"), null);
assert.equal(sanitizeHref("https://example.com/docs"), "https://example.com/docs");
assert.equal(sanitizeHref("/guide#intro"), "/guide#intro");
assert.equal(sanitizeHref("mailto:hi@example.com"), "mailto:hi@example.com");
assert.equal(renderSafeAnchor("click", "JaVaScRiPt:x"), "<span>click</span>");
assert.equal(rewriteMarkdownLinks("[x](java\\nscript:1) [ok](https://a.test)"), "x [ok](https://a.test)");
const pol = new LinkPolicy({ blockedHosts: ["bad.test"] });
assert.equal(pol.sanitize("https://bad.test/a"), null);
assert.equal(pol.sanitize("https://good.test/a"), "https://good.test/a");
''',
    ),
)

# ==================== 7. tree_config ====================
_TASKS_F7_F8: tuple[MicroSWETask, ...] = (
    MicroSWETask(
        id="micro-swe/py/025-deep-merge-override",
        language="python",
        category="tree_config",
        context_bucket="short_<=2k",
        filename="src/config/merge.py",
        issue_title="deep_merge replaces nested dictionaries instead of merging keys",
        bug_report=(
            "`deep_merge(base, override)` does a shallow dict update, wiping sibling keys inside "
            "nested dictionaries whenever `override` sets a single nested option."
        ),
        failing_traceback=(
            "AssertionError: assert deep_merge({'db': {'host': 'a', 'port': 5432}}, {'db': {'port': 5433}}) "
            "== {'db': {'host': 'a', 'port': 5433}}"
        ),
        buggy_code='''\
from __future__ import annotations

import copy
from typing import Any, Mapping


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` onto a deep copy of `base` without mutating inputs."""
    result = copy.deepcopy(dict(base))
    for key, val in override.items():
        result[key] = copy.deepcopy(val)
    return result


def merge_all(*configs: Mapping[str, Any]) -> dict[str, Any]:
    acc: dict[str, Any] = {}
    for cfg in configs:
        acc = deep_merge(acc, cfg)
    return acc


def prune_none(data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        if v is None:
            continue
        out[k] = prune_none(v) if isinstance(v, Mapping) else copy.deepcopy(v)
    return out
''',
        reference_patch='''\
<<<<<<< SEARCH
    for key, val in override.items():
        result[key] = copy.deepcopy(val)
    return result
=======
    for key, val in override.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(val, Mapping):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result
>>>>>>> REPLACE''',
        public_test='''\
base = {"db": {"host": "a", "port": 5432}}
override = {"db": {"port": 5433}}
assert deep_merge(base, override) == {"db": {"host": "a", "port": 5433}}
''',
        hidden_tests='''\
base = {"a": {"x": 1, "nested": {"k1": "v1", "k2": "v2"}}, "tags": ["base"]}
ovr = {"a": {"nested": {"k2": "new"}, "y": 2}, "tags": ["ovr"]}
merged = deep_merge(base, ovr)
assert merged == {"a": {"x": 1, "y": 2, "nested": {"k1": "v1", "k2": "new"}}, "tags": ["ovr"]}
assert base["a"]["nested"]["k2"] == "v2"
merged["tags"].append("mut")
assert ovr["tags"] == ["ovr"]
assert merge_all({"a": {"b": 1}}, {"a": {"c": 2}}, {"d": 3}) == {"a": {"b": 1, "c": 2}, "d": 3}
assert prune_none({"a": 1, "b": None, "c": {"d": None, "e": 2}}) == {"a": 1, "c": {"e": 2}}
''',
    ),
    MicroSWETask(
        id="micro-swe/py/026-dotpath-nested-set",
        language="python",
        category="tree_config",
        context_bucket="short_<=2k",
        filename="src/config/dotpath.py",
        issue_title="get_path returns default for valid falsy values (0, False, '')",
        bug_report=(
            "`get_path(data, 'a.b', default)` checks `if not cur:` after traversing, which drops "
            "legitimate leaf values like `0`, `False`, `''`, and `[]`."
        ),
        failing_traceback=(
            "AssertionError: assert get_path({'retries': 0}, 'retries', default=3) == 0 (got 3)"
        ),
        buggy_code='''\
from __future__ import annotations

from typing import Any, Mapping


_MISSING = object()


def get_path(data: Mapping[str, Any], path: str, default: Any = None) -> Any:
    """Resolve a dot-separated key path in nested mappings, returning `default` if absent."""
    cur: Any = data
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur if cur else default


def set_path(data: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    parts = path.split(".")
    cur = data
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value
    return data


def has_path(data: Mapping[str, Any], path: str) -> bool:
    return get_path(data, path, default=_MISSING) is not _MISSING
''',
        reference_patch='''\
<<<<<<< SEARCH
    return cur if cur else default
=======
    return cur
>>>>>>> REPLACE''',
        public_test='''\
assert get_path({"retries": 0}, "retries", default=3) == 0
''',
        hidden_tests='''\
cfg = {"debug": False, "prefix": "", "items": [], "count": 0, "none_val": None, "nested": {"ok": False}}
assert get_path(cfg, "debug", default=True) is False
assert get_path(cfg, "prefix", default="x") == ""
assert get_path(cfg, "items", default=[1]) == []
assert get_path(cfg, "count", default=9) == 0
assert get_path(cfg, "none_val", default="fallback") is None
assert get_path(cfg, "nested.ok", default=True) is False
assert get_path(cfg, "nested.missing", default=42) == 42
assert has_path(cfg, "debug") is True
assert has_path(cfg, "absent") is False
d = {}
set_path(d, "a.b.c", 0)
assert get_path(d, "a.b.c", default=5) == 0
''',
    ),
    MicroSWETask(
        id="micro-swe/py/027-feature-flag-inherit",
        language="python",
        category="tree_config",
        context_bucket="long_>2k",
        filename="src/flags/evaluator.py",
        issue_title="Parent group rule overrides more-specific environment feature flag",
        bug_report=(
            "`FlagEvaluator.is_enabled()` walks rules from root default -> group -> environment, "
            "returning the *first* match instead of the *most specific* match (env -> group -> default)."
        ),
        failing_traceback=(
            "AssertionError: expected env='staging' override True to beat group='beta' default False"
        ),
        buggy_code='''\
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable, Mapping


@dataclass(frozen=True)
class EvaluationContext:
    """Request attributes used to evaluate hierarchical feature flags."""

    env: str = "prod"
    group: str | None = None
    user_id: str | None = None
    tenant_id: str | None = None
    attributes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FlagDefinition:
    """Declarative feature flag with global default, group/env overrides, and rollout %."""

    key: str
    default: bool = False
    rollout_pct: int = 100
    description: str = ""
    env_overrides: dict[str, bool] = field(default_factory=dict)
    group_overrides: dict[str, bool] = field(default_factory=dict)
    user_overrides: dict[str, bool] = field(default_factory=dict)
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not (0 <= self.rollout_pct <= 100):
            raise ValueError(f"rollout_pct must be 0..100, got {self.rollout_pct}")


@dataclass(frozen=True)
class EvaluationResult:
    key: str
    enabled: bool
    reason: str
    bucket: int | None = None


def compute_rollout_bucket(flag_key: str, user_id: str) -> int:
    """Deterministically map `(flag_key, user_id)` to a bucket in `[0, 99]`."""
    digest = hashlib.sha256(f"{flag_key}:{user_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 100


def parse_flag_spec(key: str, raw: Mapping[str, object]) -> FlagDefinition:
    """Construct a `FlagDefinition` from a raw JSON/TOML dictionary."""
    return FlagDefinition(
        key=key,
        default=bool(raw.get("default", False)),
        rollout_pct=int(raw.get("rollout_pct", 100)),
        description=str(raw.get("description", "")),
        env_overrides={str(k): bool(v) for k, v in dict(raw.get("env_overrides") or {}).items()},
        group_overrides={str(k): bool(v) for k, v in dict(raw.get("group_overrides") or {}).items()},
        user_overrides={str(k): bool(v) for k, v in dict(raw.get("user_overrides") or {}).items()},
        tags=tuple(str(t) for t in (raw.get("tags") or ())),
    )


class FlagRegistry:
    """In-memory catalog of declared feature flags."""

    def __init__(self, flags: Iterable[FlagDefinition] = ()) -> None:
        self._flags: dict[str, FlagDefinition] = {}
        for f in flags:
            self.register(f)

    def register(self, flag: FlagDefinition) -> None:
        self._flags[flag.key] = flag

    def get(self, key: str) -> FlagDefinition | None:
        return self._flags.get(key)

    def remove(self, key: str) -> bool:
        return self._flags.pop(key, None) is not None

    def keys(self) -> list[str]:
        return sorted(self._flags.keys())

    def by_tag(self, tag: str) -> list[FlagDefinition]:
        return [f for f in self._flags.values() if tag in f.tags]

    def load_mapping(self, mapping: Mapping[str, Mapping[str, object]]) -> int:
        count = 0
        for key, raw in mapping.items():
            self.register(parse_flag_spec(key, raw))
            count += 1
        return count


class FlagEvaluator:
    """Evaluates flags using precedence: user_override > env_override > group_override > rollout/default."""

    def __init__(self, registry: FlagRegistry) -> None:
        self.registry = registry
        self._audit: list[EvaluationResult] = []

    def evaluate(self, key: str, ctx: EvaluationContext) -> EvaluationResult:
        flag = self.registry.get(key)
        if flag is None:
            res = EvaluationResult(key=key, enabled=False, reason="unknown_flag")
            self._audit.append(res)
            return res

        # Bug: evaluates broader group override before narrower env/user overrides!
        if ctx.group and ctx.group in flag.group_overrides:
            res = EvaluationResult(key=key, enabled=flag.group_overrides[ctx.group], reason="group_override")
        elif ctx.env in flag.env_overrides:
            res = EvaluationResult(key=key, enabled=flag.env_overrides[ctx.env], reason="env_override")
        elif ctx.user_id and ctx.user_id in flag.user_overrides:
            res = EvaluationResult(key=key, enabled=flag.user_overrides[ctx.user_id], reason="user_override")
        elif flag.default and ctx.user_id and flag.rollout_pct < 100:
            bucket = compute_rollout_bucket(flag.key, ctx.user_id)
            res = EvaluationResult(
                key=key,
                enabled=bucket < flag.rollout_pct,
                reason="rollout",
                bucket=bucket,
            )
        else:
            res = EvaluationResult(key=key, enabled=flag.default, reason="default")

        self._audit.append(res)
        return res

    def is_enabled(self, key: str, ctx: EvaluationContext) -> bool:
        return self.evaluate(key, ctx).enabled

    def evaluate_all(self, ctx: EvaluationContext) -> dict[str, bool]:
        return {k: self.is_enabled(k, ctx) for k in self.registry.keys()}

    def audit_log(self) -> list[EvaluationResult]:
        return list(self._audit)

    def clear_audit(self) -> None:
        self._audit.clear()

    def enabled_keys(self, ctx: EvaluationContext) -> list[str]:
        return [k for k, v in self.evaluate_all(ctx).items() if v]

    def explain(self, key: str, ctx: EvaluationContext) -> str:
        res = self.evaluate(key, ctx)
        extra = f" (bucket={res.bucket})" if res.bucket is not None else ""
        return f"{res.key}={res.enabled} via {res.reason}{extra}"
''',
        reference_patch='''\
<<<<<<< SEARCH
        # Bug: evaluates broader group override before narrower env/user overrides!
        if ctx.group and ctx.group in flag.group_overrides:
            res = EvaluationResult(key=key, enabled=flag.group_overrides[ctx.group], reason="group_override")
        elif ctx.env in flag.env_overrides:
            res = EvaluationResult(key=key, enabled=flag.env_overrides[ctx.env], reason="env_override")
        elif ctx.user_id and ctx.user_id in flag.user_overrides:
            res = EvaluationResult(key=key, enabled=flag.user_overrides[ctx.user_id], reason="user_override")
=======
        if ctx.user_id and ctx.user_id in flag.user_overrides:
            res = EvaluationResult(key=key, enabled=flag.user_overrides[ctx.user_id], reason="user_override")
        elif ctx.env in flag.env_overrides:
            res = EvaluationResult(key=key, enabled=flag.env_overrides[ctx.env], reason="env_override")
        elif ctx.group and ctx.group in flag.group_overrides:
            res = EvaluationResult(key=key, enabled=flag.group_overrides[ctx.group], reason="group_override")
>>>>>>> REPLACE''',
        public_test='''\
reg = FlagRegistry([
    FlagDefinition("new_ui", default=False, group_overrides={"beta": False}, env_overrides={"staging": True}),
])
ev = FlagEvaluator(reg)
assert ev.is_enabled("new_ui", EvaluationContext(env="staging", group="beta")) is True
''',
        hidden_tests='''\
reg = FlagRegistry([
    FlagDefinition(
        "checkout_v2",
        default=False,
        group_overrides={"beta": True},
        env_overrides={"staging": False},
        user_overrides={"u_vip": True},
    ),
    FlagDefinition("rollout_feat", default=True, rollout_pct=0),
])
ev = FlagEvaluator(reg)
assert ev.evaluate("checkout_v2", EvaluationContext(env="staging", group="beta", user_id="u_vip")).reason == "user_override"
assert ev.is_enabled("checkout_v2", EvaluationContext(env="staging", group="beta", user_id="u_vip")) is True
assert ev.is_enabled("checkout_v2", EvaluationContext(env="staging", group="beta")) is False
assert ev.is_enabled("checkout_v2", EvaluationContext(env="prod", group="beta")) is True
assert ev.is_enabled("checkout_v2", EvaluationContext(env="prod", group="other")) is False
assert ev.is_enabled("rollout_feat", EvaluationContext(user_id="alice")) is False
assert ev.is_enabled("missing", EvaluationContext()) is False
''',
    ),
    MicroSWETask(
        id="micro-swe/py/028-tree-prune-empty",
        language="python",
        category="tree_config",
        context_bucket="long_>2k",
        filename="src/catalog/category_tree.py",
        issue_title="prune_empty_branches leaves parent categories that became empty",
        bug_report=(
            "`prune_empty_branches()` checks whether a node has children *before* recursively "
            "pruning those children, so parent folders containing only empty subfolders remain in the tree."
        ),
        failing_traceback=(
            "AssertionError: expected root to have no empty branches after pruning, got ['empty_parent']"
        ),
        buggy_code='''\
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable


@dataclass
class CategoryNode:
    """Hierarchical catalog category node holding direct items and child categories."""

    id: str
    name: str
    items: list[str] = field(default_factory=list)
    children: list[CategoryNode] = field(default_factory=list)

    def item_count_direct(self) -> int:
        return len(self.items)

    def item_count_total(self) -> int:
        return len(self.items) + sum(child.item_count_total() for child in self.children)

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(child.depth() for child in self.children)

    def clone(self) -> CategoryNode:
        return CategoryNode(
            id=self.id,
            name=self.name,
            items=list(self.items),
            children=[c.clone() for c in self.children],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "items": list(self.items),
            "children": [c.to_dict() for c in self.children],
        }


def find_category(root: CategoryNode, category_id: str) -> CategoryNode | None:
    """Depth-first lookup returning the node matching `category_id`, or None."""
    if root.id == category_id:
        return root
    for child in root.children:
        found = find_category(child, category_id)
        if found is not None:
            return found
    return None


def iter_categories(root: CategoryNode) -> Iterable[CategoryNode]:
    """Pre-order generator yielding every node in the subtree rooted at `root`."""
    yield root
    for child in root.children:
        yield from iter_categories(child)


def collect_all_items(root: CategoryNode) -> list[str]:
    out: list[str] = []
    for node in iter_categories(root):
        out.extend(node.items)
    return out


def list_category_paths(root: CategoryNode, sep: str = " / ") -> list[str]:
    paths: list[str] = []

    def _walk(node: CategoryNode, trail: list[str]) -> None:
        cur = [*trail, node.name]
        paths.append(sep.join(cur))
        for child in node.children:
            _walk(child, cur)

    _walk(root, [])
    return paths


def filter_items(root: CategoryNode, predicate: Callable[[str], bool]) -> CategoryNode:
    """Return a cloned tree keeping only items satisfying `predicate`."""
    return CategoryNode(
        id=root.id,
        name=root.name,
        items=[it for it in root.items if predicate(it)],
        children=[filter_items(c, predicate) for c in root.children],
    )


def prune_empty_branches(node: CategoryNode) -> CategoryNode:
    """Return a cloned tree removing any child subtree that contains zero items."""
    kept: list[CategoryNode] = []
    for child in node.children:
        # Bug: evaluates emptiness BEFORE pruning child's descendants!
        if child.items or child.children:
            kept.append(prune_empty_branches(child))
    return CategoryNode(
        id=node.id,
        name=node.name,
        items=list(node.items),
        children=kept,
    )


def build_category_index(root: CategoryNode) -> dict[str, CategoryNode]:
    return {node.id: node for node in iter_categories(root)}


def sort_tree_alphabetically(root: CategoryNode) -> CategoryNode:
    return CategoryNode(
        id=root.id,
        name=root.name,
        items=sorted(root.items),
        children=sorted(
            (sort_tree_alphabetically(c) for c in root.children),
            key=lambda n: n.name.lower(),
        ),
    )


def tree_stats(root: CategoryNode) -> dict[str, int]:
    nodes = list(iter_categories(root))
    leaf_nodes = sum(1 for n in nodes if not n.children)
    empty_nodes = sum(1 for n in nodes if n.item_count_total() == 0)
    return {
        "nodes": len(nodes),
        "leaves": leaf_nodes,
        "empty_nodes": empty_nodes,
        "total_items": root.item_count_total(),
        "depth": root.depth(),
    }


def merge_trees(left: CategoryNode, right: CategoryNode) -> CategoryNode:
    """Merge two category trees sharing the same root id."""
    combined_items = list(dict.fromkeys([*left.items, *right.items]))
    by_id: dict[str, CategoryNode] = {}
    for c in left.children:
        by_id[c.id] = c.clone()
    for c in right.children:
        if c.id in by_id:
            by_id[c.id] = merge_trees(by_id[c.id], c)
        else:
            by_id[c.id] = c.clone()
    return CategoryNode(id=left.id, name=left.name, items=combined_items, children=list(by_id.values()))
''',
        reference_patch='''\
<<<<<<< SEARCH
    for child in node.children:
        # Bug: evaluates emptiness BEFORE pruning child's descendants!
        if child.items or child.children:
            kept.append(prune_empty_branches(child))
=======
    for child in node.children:
        pruned = prune_empty_branches(child)
        if pruned.items or pruned.children:
            kept.append(pruned)
>>>>>>> REPLACE''',
        public_test='''\
root = CategoryNode("root", "Root", children=[
    CategoryNode("empty_parent", "Empty Parent", children=[
        CategoryNode("empty_leaf", "Empty Leaf"),
    ]),
    CategoryNode("books", "Books", items=["SIC"]),
])
pruned = prune_empty_branches(root)
ids = [c.id for c in pruned.children]
assert ids == ["books"], f"got {ids}"
''',
        hidden_tests='''\
root = CategoryNode("r", "Root", children=[
    CategoryNode("p1", "P1", children=[CategoryNode("c1", "C1", children=[CategoryNode("g1", "G1")])]),
    CategoryNode("p2", "P2", children=[CategoryNode("c2", "C2", items=["x"]), CategoryNode("c3", "C3")]),
    CategoryNode("p3", "P3", items=["y"]),
])
pruned = prune_empty_branches(root)
assert [c.id for c in pruned.children] == ["p2", "p3"]
assert [c.id for c in pruned.children[0].children] == ["c2"]
assert len(root.children) == 3  # original not mutated
filtered = prune_empty_branches(filter_items(root, lambda it: it == "y"))
assert [c.id for c in filtered.children] == ["p3"]
assert tree_stats(filtered)["empty_nodes"] == 0
''',
    ),
    MicroSWETask(
        id="micro-swe/js/053-config-flatten-arrays",
        language="javascript",
        category="tree_config",
        context_bucket="short_<=2k",
        filename="src/config/flatten.js",
        issue_title="flattenObject crashes on null values and explodes arrays into numeric keys",
        bug_report=(
            "`flattenObject()` checks `typeof val === 'object'` without excluding `null` or arrays. "
            "In JS, `typeof null === 'object'` causes `Object.keys(null)` to throw, and arrays should "
            "be preserved as leaf values."
        ),
        failing_traceback=(
            "TypeError: Cannot convert undefined or null to object"
        ),
        buggy_code='''\
"use strict";

function flattenObject(obj, prefix = "", sep = ".") {
  const out = {};
  for (const key of Object.keys(obj)) {
    const fullKey = prefix ? `${prefix}${sep}${key}` : key;
    const val = obj[key];
    if (typeof val === "object") {
      Object.assign(out, flattenObject(val, fullKey, sep));
    } else {
      out[fullKey] = val;
    }
  }
  return out;
}

function unflattenObject(flat, sep = ".") {
  const root = {};
  for (const [k, v] of Object.entries(flat)) {
    const parts = k.split(sep);
    let cur = root;
    for (let i = 0; i < parts.length - 1; i += 1) {
      const part = parts[i];
      if (!cur[part] || typeof cur[part] !== "object") {
        cur[part] = {};
      }
      cur = cur[part];
    }
    cur[parts[parts.length - 1]] = v;
  }
  return root;
}

module.exports = { flattenObject, unflattenObject };
''',
        reference_patch='''\
<<<<<<< SEARCH
    if (typeof val === "object") {
      Object.assign(out, flattenObject(val, fullKey, sep));
    } else {
      out[fullKey] = val;
    }
=======
    if (val !== null && typeof val === "object" && !Array.isArray(val)) {
      Object.assign(out, flattenObject(val, fullKey, sep));
    } else {
      out[fullKey] = val;
    }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const got = flattenObject({ db: { host: "localhost", password: null }, tags: ["a", "b"] });
assert.deepEqual(got, { "db.host": "localhost", "db.password": null, tags: ["a", "b"] });
''',
        hidden_tests='''\
const input = { a: { b: { c: 0, d: false, e: "" } }, empty: null, list: [1, 2] };
const flat = flattenObject(input);
assert.deepEqual(flat, {
  "a.b.c": 0,
  "a.b.d": false,
  "a.b.e": "",
  empty: null,
  list: [1, 2],
});
assert.deepEqual(unflattenObject(flat), input);
assert.deepEqual(flattenObject({}), {});
assert.deepEqual(flattenObject({ a: { b: 1 } }, "", "/"), { "a/b": 1 });
''',
    ),
    MicroSWETask(
        id="micro-swe/js/054-menu-breadcrumb-path",
        language="javascript",
        category="tree_config",
        context_bucket="long_>2k",
        filename="src/nav/tree.js",
        issue_title="findBreadcrumbPath leaves dead-branch siblings in returned trail",
        bug_report=(
            "`findBreadcrumbPath(root, targetId)` pushes each visited node onto `trail` during DFS "
            "but never pops it when backtracking from a non-matching branch, polluting the breadcrumb path."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected ['Home', 'Docs', 'API'], got ['Home', 'Blog', 'Posts', 'Docs', 'API']"
        ),
        buggy_code='''\
"use strict";

function normalizeNode(node) {
  return {
    id: String(node.id),
    label: node.label || node.id,
    href: node.href || `/${node.id}`,
    badge: node.badge || null,
    children: Array.isArray(node.children) ? node.children.map(normalizeNode) : [],
  };
}

function collectNodeIds(root) {
  const ids = [];
  function walk(node) {
    ids.push(node.id);
    for (const child of node.children || []) {
      walk(child);
    }
  }
  walk(root);
  return ids;
}

function findNodeById(root, targetId) {
  if (root.id === targetId) return root;
  for (const child of root.children || []) {
    const found = findNodeById(child, targetId);
    if (found) return found;
  }
  return null;
}

function findBreadcrumbPath(root, targetId) {
  const trail = [];

  function dfs(node) {
    trail.push(node.label);
    if (node.id === targetId) {
      return true;
    }
    for (const child of node.children || []) {
      if (dfs(child)) {
        return true;
      }
    }
    return false;
  }

  return dfs(root) ? trail : null;
}

function findBreadcrumbNodes(root, targetId) {
  const trail = [];
  function dfs(node) {
    trail.push({ id: node.id, label: node.label, href: node.href || `/${node.id}` });
    if (node.id === targetId) return true;
    for (const child of node.children || []) {
      if (dfs(child)) return true;
    }
    trail.pop();
    return false;
  }
  return dfs(root) ? trail : null;
}

function treeDepth(root) {
  const kids = root.children || [];
  if (kids.length === 0) return 1;
  return 1 + Math.max(...kids.map(treeDepth));
}

function countNodes(root) {
  let total = 1;
  for (const child of root.children || []) {
    total += countNodes(child);
  }
  return total;
}

function listLeafNodes(root) {
  const kids = root.children || [];
  if (kids.length === 0) return [root];
  const leaves = [];
  for (const child of kids) {
    leaves.push(...listLeafNodes(child));
  }
  return leaves;
}

function filterVisibleNodes(root, predicate) {
  if (!predicate(root)) return null;
  const kids = [];
  for (const child of root.children || []) {
    const kept = filterVisibleNodes(child, predicate);
    if (kept) kids.push(kept);
  }
  return { ...root, children: kids };
}

class NavMenu {
  constructor(root) {
    this.root = normalizeNode(root);
  }

  getBreadcrumbLabels(targetId) {
    return findBreadcrumbPath(this.root, targetId);
  }

  getBreadcrumbItems(targetId) {
    return findBreadcrumbNodes(this.root, targetId);
  }

  has(targetId) {
    return findNodeById(this.root, targetId) !== null;
  }

  find(targetId) {
    return findNodeById(this.root, targetId);
  }

  ids() {
    return collectNodeIds(this.root);
  }

  stats() {
    return {
      nodes: countNodes(this.root),
      depth: treeDepth(this.root),
      leaves: listLeafNodes(this.root).length,
    };
  }

  formatTrail(targetId, sep = " > ") {
    const path = this.getBreadcrumbLabels(targetId);
    return path ? path.join(sep) : "";
  }

  siblingIds(targetId) {
    let foundSiblings = [];
    const walk = (node) => {
      const kids = node.children || [];
      if (kids.some((c) => c.id === targetId)) {
        foundSiblings = kids.filter((c) => c.id !== targetId).map((c) => c.id);
        return true;
      }
      return kids.some(walk);
    };
    walk(this.root);
    return foundSiblings;
  }

  activeHrefMap(targetId) {
    const crumbs = this.getBreadcrumbItems(targetId) || [];
    const activeIds = new Set(crumbs.map((c) => c.id));
    const map = {};
    const walk = (node) => {
      map[node.id] = activeIds.has(node.id);
      for (const child of node.children || []) walk(child);
    };
    walk(this.root);
    return map;
  }
}

module.exports = {
  NavMenu,
  collectNodeIds,
  countNodes,
  filterVisibleNodes,
  findBreadcrumbNodes,
  findBreadcrumbPath,
  findNodeById,
  listLeafNodes,
  normalizeNode,
  treeDepth,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
    for (const child of node.children || []) {
      if (dfs(child)) {
        return true;
      }
    }
    return false;
  }
=======
    for (const child of node.children || []) {
      if (dfs(child)) {
        return true;
      }
    }
    trail.pop();
    return false;
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const tree = {
  id: "home",
  label: "Home",
  children: [
    { id: "blog", label: "Blog", children: [{ id: "posts", label: "Posts" }] },
    { id: "docs", label: "Docs", children: [{ id: "api", label: "API" }] },
  ],
};
assert.deepEqual(findBreadcrumbPath(tree, "api"), ["Home", "Docs", "API"]);
''',
        hidden_tests='''\
const tree2 = {
  id: "r",
  label: "Root",
  children: [
    { id: "a", label: "A", children: [{ id: "a1", label: "A1" }] },
    { id: "b", label: "B", children: [{ id: "b1", label: "B1" }, { id: "b2", label: "B2" }] },
  ],
};
assert.deepEqual(findBreadcrumbPath(tree2, "b2"), ["Root", "B", "B2"]);
assert.deepEqual(findBreadcrumbPath(tree2, "r"), ["Root"]);
assert.equal(findBreadcrumbPath(tree2, "missing"), null);
const menu = new NavMenu(tree2);
assert.equal(menu.formatTrail("b1"), "Root > B > B1");
assert.deepEqual(menu.siblingIds("b1"), ["b2"]);
assert.equal(menu.stats().nodes, 6);
''',
    ),
    # ==================== 8. protocol_http ====================
    MicroSWETask(
        id="micro-swe/py/029-chunked-body-decode",
        language="python",
        category="protocol_http",
        context_bucket="short_<=2k",
        filename="src/http/chunked.py",
        issue_title="decode_chunked parses chunk sizes in decimal and rejects chunk extensions",
        bug_report=(
            "Per RFC 9112, HTTP chunk sizes are hexadecimal (`a` == 10 bytes) and may include "
            "optional `;ext=val` extensions. `decode_chunked()` calls `int(size_line)` in base 10."
        ),
        failing_traceback=(
            "ValueError: invalid literal for int() with base 10: 'a'"
        ),
        buggy_code='''\
from __future__ import annotations


class ChunkedDecodeError(ValueError):
    """Raised when a Transfer-Encoding: chunked payload is malformed."""


def decode_chunked(data: bytes) -> bytes:
    """Decode an HTTP/1.1 chunked transfer-encoded payload into raw bytes."""
    pos = 0
    total = len(data)
    parts: list[bytes] = []
    while True:
        line_end = data.find(b"\\r\\n", pos)
        if line_end == -1:
            raise ChunkedDecodeError("Missing CRLF after chunk size")
        size_line = data[pos:line_end].decode("ascii").strip()
        size = int(size_line)
        pos = line_end + 2
        if size == 0:
            break
        if pos + size + 2 > total:
            raise ChunkedDecodeError("Truncated chunk payload")
        parts.append(data[pos : pos + size])
        if data[pos + size : pos + size + 2] != b"\\r\\n":
            raise ChunkedDecodeError("Missing trailing CRLF after chunk data")
        pos += size + 2
    return b"".join(parts)


def encode_chunked(payload: bytes, chunk_size: int = 8) -> bytes:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    out = bytearray()
    for i in range(0, len(payload), chunk_size):
        chunk = payload[i : i + chunk_size]
        out.extend(f"{len(chunk):x}\\r\\n".encode("ascii"))
        out.extend(chunk)
        out.extend(b"\\r\\n")
    out.extend(b"0\\r\\n\\r\\n")
    return bytes(out)
''',
        reference_patch='''\
<<<<<<< SEARCH
        size_line = data[pos:line_end].decode("ascii").strip()
        size = int(size_line)
=======
        size_line = data[pos:line_end].decode("ascii").split(";", 1)[0].strip()
        try:
            size = int(size_line, 16)
        except ValueError as exc:
            raise ChunkedDecodeError(f"Invalid hex chunk size: {size_line!r}") from exc
        if size < 0:
            raise ChunkedDecodeError(f"Negative chunk size: {size}")
>>>>>>> REPLACE''',
        public_test='''\
assert decode_chunked(b"a\\r\\n0123456789\\r\\n0\\r\\n\\r\\n") == b"0123456789"
''',
        hidden_tests='''\
assert decode_chunked(b"5;ext=1\\r\\nhello\\r\\n6\\r\\n world\\r\\n0\\r\\n\\r\\n") == b"hello world"
assert decode_chunked(b"0\\r\\n\\r\\n") == b""
payload = b"abcdefghijklmnopqrstuvwxyz012345"
assert decode_chunked(encode_chunked(payload, chunk_size=12)) == payload
try:
    decode_chunked(b"zz\\r\\nhi\\r\\n0\\r\\n\\r\\n")
    assert False
except ChunkedDecodeError:
    pass
''',
    ),
    MicroSWETask(
        id="micro-swe/py/030-retry-after-parse",
        language="python",
        category="protocol_http",
        context_bucket="short_<=2k",
        filename="src/http/backoff.py",
        issue_title="parse_retry_after ignores explicit 0 delay and max_delay ceiling",
        bug_report=(
            "`parse_retry_after('0', default=5.0, max_delay=30.0)` returns `5.0` because of a "
            "truthiness check (`if delay:`), and fails to cap excessive server values at `max_delay`."
        ),
        failing_traceback=(
            "AssertionError: assert parse_retry_after('0', default=5.0, max_delay=30.0) == 0.0 (got 5.0)"
        ),
        buggy_code='''\
from __future__ import annotations


def parse_retry_after(
    header: str | None,
    *,
    default: float = 1.0,
    max_delay: float = 60.0,
) -> float:
    """Parse numeric `Retry-After` seconds clamped to `[0, max_delay]`."""
    if header is None or not str(header).strip():
        return float(default)
    try:
        delay = float(str(header).strip())
    except ValueError:
        return float(default)
    if delay:
        return delay
    return float(default)


def exponential_backoff(attempt: int, base: float = 0.5, max_delay: float = 30.0) -> float:
    raw = base * (2 ** max(0, int(attempt) - 1))
    return min(float(max_delay), raw)
''',
        reference_patch='''\
<<<<<<< SEARCH
    if delay:
        return delay
    return float(default)
=======
    if delay < 0:
        return 0.0
    return min(float(max_delay), delay)
>>>>>>> REPLACE''',
        public_test='''\
assert parse_retry_after("0", default=5.0, max_delay=30.0) == 0.0
''',
        hidden_tests='''\
assert parse_retry_after("12", default=5.0, max_delay=30.0) == 12.0
assert parse_retry_after("120", default=5.0, max_delay=30.0) == 30.0
assert parse_retry_after("-3", default=5.0, max_delay=30.0) == 0.0
assert parse_retry_after("not-a-number", default=4.0, max_delay=30.0) == 4.0
assert parse_retry_after(None, default=2.5, max_delay=30.0) == 2.5
assert parse_retry_after("   ", default=2.5, max_delay=30.0) == 2.5
assert exponential_backoff(1, base=0.5) == 0.5
assert exponential_backoff(10, base=0.5, max_delay=8.0) == 8.0
''',
    ),
    MicroSWETask(
        id="micro-swe/py/031-etag-weak-match",
        language="python",
        category="protocol_http",
        context_bucket="long_>2k",
        filename="src/http/conditional.py",
        issue_title="If-None-Match ignores weak ETag equivalence and wildcard '*'",
        bug_report=(
            "Per RFC 9110 §8.8.3.2, `If-None-Match` uses weak comparison (`W/\"abc\"` matches `\"abc\"`) "
            "and must treat `*` as matching any existing representation. Currently strict equality is used."
        ),
        failing_traceback=(
            "AssertionError: assert matches_if_none_match('W/\"abc\"', '\"abc\"') is True (got False)"
        ),
        buggy_code='''\
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class EntityTag:
    """Represents a parsed HTTP ETag value (strong or weak)."""

    opaque: str
    weak: bool = False

    def format(self) -> str:
        quoted = f'"{self.opaque}"'
        return f"W/{quoted}" if self.weak else quoted

    def strong_equals(self, other: EntityTag) -> bool:
        return not self.weak and not other.weak and self.opaque == other.opaque

    def weak_equals(self, other: EntityTag) -> bool:
        return self.opaque == other.opaque


def parse_etag(raw: str) -> EntityTag | None:
    """Parse a single ETag token like `"abc"` or `W/"abc"`."""
    s = (raw or "").strip()
    if not s:
        return None
    weak = False
    if s.startswith("W/") or s.startswith("w/"):
        weak = True
        s = s[2:].strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return EntityTag(opaque=s[1:-1], weak=weak)
    return None


def split_etag_list(header: str) -> list[str]:
    """Split a comma-separated ETag header value honoring quoted commas."""
    tokens: list[str] = []
    buf: list[str] = []
    in_quotes = False
    for ch in header or "":
        if ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == "," and not in_quotes:
            tok = "".join(buf).strip()
            if tok:
                tokens.append(tok)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        tokens.append(tail)
    return tokens


def matches_if_none_match(header: str | None, current_etag: str | None) -> bool:
    """Return True if `If-None-Match` matches `current_etag` using RFC 9110 weak comparison."""
    if not header or not current_etag:
        return False
    cur = current_etag.strip()
    for token in split_etag_list(header):
        if token == cur:
            return True
    return False


def matches_if_match(header: str | None, current_etag: str | None) -> bool:
    """Return True if `If-Match` passes using RFC 9110 strong comparison."""
    if not header:
        return True
    if not current_etag:
        return False
    tokens = split_etag_list(header)
    if "*" in tokens:
        return True
    cur = parse_etag(current_etag)
    if cur is None:
        return False
    for tok in tokens:
        cand = parse_etag(tok)
        if cand is not None and cur.strong_equals(cand):
            return True
    return False


def lookup_ci(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def evaluate_conditional_get(headers: Mapping[str, str], current_etag: str | None) -> int:
    """Return 304 when `If-None-Match` matches `current_etag`, otherwise 200."""
    inm = lookup_ci(headers, "If-None-Match")
    if matches_if_none_match(inm, current_etag):
        return 304
    return 200


def evaluate_conditional_put(headers: Mapping[str, str], current_etag: str | None) -> int:
    """Return 412 when `If-Match` precondition fails, otherwise 200."""
    im = lookup_ci(headers, "If-Match")
    if not matches_if_match(im, current_etag):
        return 412
    return 200


def format_strong_etag(opaque: str) -> str:
    return EntityTag(opaque=opaque, weak=False).format()


def format_weak_etag(opaque: str) -> str:
    return EntityTag(opaque=opaque, weak=True).format()


class ConditionalCache:
    """Small resource store demonstrating ETag-based GET/PUT conditional semantics."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[bytes, str]] = {}

    def put(self, key: str, body: bytes, etag: str, *, headers: Mapping[str, str] | None = None) -> int:
        existing_etag = self._items[key][1] if key in self._items else None
        if headers:
            status = evaluate_conditional_put(headers, existing_etag)
            if status == 412:
                return 412
        self._items[key] = (bytes(body), etag)
        return 200 if existing_etag is not None else 201

    def get(self, key: str, *, headers: Mapping[str, str] | None = None) -> tuple[int, bytes | None, str | None]:
        entry = self._items.get(key)
        if entry is None:
            return 404, None, None
        body, etag = entry
        if headers and evaluate_conditional_get(headers, etag) == 304:
            return 304, None, etag
        return 200, body, etag

    def delete(self, key: str) -> bool:
        return self._items.pop(key, None) is not None

    def keys(self) -> list[str]:
        return sorted(self._items.keys())
''',
        reference_patch='''\
<<<<<<< SEARCH
def matches_if_none_match(header: str | None, current_etag: str | None) -> bool:
    """Return True if `If-None-Match` matches `current_etag` using RFC 9110 weak comparison."""
    if not header or not current_etag:
        return False
    cur = current_etag.strip()
    for token in split_etag_list(header):
        if token == cur:
            return True
    return False
=======
def matches_if_none_match(header: str | None, current_etag: str | None) -> bool:
    """Return True if `If-None-Match` matches `current_etag` using RFC 9110 weak comparison."""
    if not header or not current_etag:
        return False
    tokens = split_etag_list(header)
    if "*" in tokens:
        return True
    cur = parse_etag(current_etag)
    if cur is None:
        return False
    for token in tokens:
        cand = parse_etag(token)
        if cand is not None and cur.weak_equals(cand):
            return True
    return False
>>>>>>> REPLACE''',
        public_test='''\
assert matches_if_none_match('W/"abc"', '"abc"') is True
assert matches_if_none_match('*', '"abc"') is True
''',
        hidden_tests='''\
assert matches_if_none_match('"x", W/"abc"', '"abc"') is True
assert matches_if_none_match('"abc"', 'W/"abc"') is True
assert matches_if_none_match('"a,b"', '"a,b"') is True
assert matches_if_none_match('"other"', '"abc"') is False
assert matches_if_none_match('*', None) is False
assert evaluate_conditional_get({"if-none-match": 'W/"v1"'}, '"v1"') == 304
assert evaluate_conditional_put({"If-Match": 'W/"v1"'}, '"v1"') == 412
assert evaluate_conditional_put({"If-Match": '"v1"'}, '"v1"') == 200
store = ConditionalCache()
assert store.put("doc", b"hi", '"e1"') == 201
assert store.get("doc", headers={"If-None-Match": 'W/"e1"'}) == (304, None, '"e1"')
''',
    ),
    MicroSWETask(
        id="micro-swe/py/032-content-range-parse",
        language="python",
        category="protocol_http",
        context_bucket="long_>2k",
        filename="src/http/content_range.py",
        issue_title="parse_content_range rejects single-byte range 0-0/1 and unknown total '*'",
        bug_report=(
            "`parse_content_range()` fails to parse `Content-Range: bytes 0-9/*` when total size "
            "is unknown, and wrongly rejects valid single-byte ranges like `bytes 0-0/1` using `start >= end`."
        ),
        failing_traceback=(
            "ContentRangeError: Invalid byte span in 'bytes 0-0/1'"
        ),
        buggy_code='''\
from __future__ import annotations

import re
from dataclasses import dataclass

_CONTENT_RANGE_RE = re.compile(r"^([A-Za-z0-9!#$%&'*+\\-.^_`|~]+)\\s+(?:(\\d+)-(\\d+)|(\\*))/(\\d+)$")


class ContentRangeError(ValueError):
    """Raised when an HTTP Content-Range header is malformed or inconsistent."""


@dataclass(frozen=True)
class ContentRange:
    """Structured representation of an RFC 9110 `Content-Range` header."""

    unit: str
    start: int | None
    end: int | None
    complete_length: int | None

    @property
    def is_unsatisfied(self) -> bool:
        return self.start is None and self.end is None

    @property
    def byte_length(self) -> int | None:
        if self.start is None or self.end is None:
            return None
        return self.end - self.start + 1

    def is_full_representation(self) -> bool:
        if self.start is None or self.end is None or self.complete_length is None:
            return False
        return self.start == 0 and self.end == self.complete_length - 1

    def format(self) -> str:
        total = "*" if self.complete_length is None else str(self.complete_length)
        if self.is_unsatisfied:
            return f"{self.unit} */{total}"
        return f"{self.unit} {self.start}-{self.end}/{total}"


def parse_content_range(header: str) -> ContentRange:
    """Parse an RFC 9110 `Content-Range` header."""
    text = (header or "").strip()
    match = _CONTENT_RANGE_RE.match(text)
    if not match:
        raise ContentRangeError(f"Malformed Content-Range header: {header!r}")
    unit, raw_start, raw_end, raw_star, raw_total = match.groups()
    total = None if raw_total == "*" else int(raw_total)
    if raw_star == "*":
        if total is None:
            raise ContentRangeError("Unsatisfied range must specify complete length")
        return ContentRange(unit=unit, start=None, end=None, complete_length=total)
    start = int(raw_start)
    end = int(raw_end)
    if start >= end:
        raise ContentRangeError(f"Invalid byte span in {header!r}")
    if total is not None and end >= total:
        raise ContentRangeError(f"Range end {end} exceeds total length {total}")
    return ContentRange(unit=unit, start=start, end=end, complete_length=total)


def build_content_range(start: int, end: int, total: int | None = None, unit: str = "bytes") -> str:
    if start < 0 or end < start:
        raise ContentRangeError(f"Invalid span {start}-{end}")
    if total is not None and end >= total:
        raise ContentRangeError(f"End {end} >= total {total}")
    return ContentRange(unit=unit, start=start, end=end, complete_length=total).format()


def build_unsatisfied_range(total: int, unit: str = "bytes") -> str:
    if total < 0:
        raise ContentRangeError("total must be non-negative")
    return ContentRange(unit=unit, start=None, end=None, complete_length=total).format()


class ResumableBuffer:
    """Tracks received byte intervals for resumable HTTP 206 downloads."""

    def __init__(self, expected_size: int | None = None) -> None:
        self.expected_size = expected_size
        self._chunks: list[tuple[int, bytes]] = []

    def ingest(self, header: str, body: bytes) -> ContentRange:
        cr = parse_content_range(header)
        if cr.is_unsatisfied or cr.start is None or cr.end is None:
            raise ContentRangeError("Cannot ingest unsatisfied Content-Range")
        if len(body) != cr.byte_length:
            raise ContentRangeError(f"Payload length {len(body)} != range length {cr.byte_length}")
        if self.expected_size is None and cr.complete_length is not None:
            self.expected_size = cr.complete_length
        self._chunks.append((cr.start, bytes(body)))
        return cr

    def received_spans(self) -> list[tuple[int, int]]:
        spans = sorted((s, s + len(b) - 1) for s, b in self._chunks if b)
        if not spans:
            return []
        merged: list[list[int]] = [[spans[0][0], spans[0][1]]]
        for s, e in spans[1:]:
            if s <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return [(s, e) for s, e in merged]

    def missing_spans(self) -> list[tuple[int, int]]:
        if self.expected_size is None:
            return []
        cur = 0
        gaps: list[tuple[int, int]] = []
        for s, e in self.received_spans():
            if s > cur:
                gaps.append((cur, s - 1))
            cur = max(cur, e + 1)
        if cur < self.expected_size:
            gaps.append((cur, self.expected_size - 1))
        return gaps

    def is_complete(self) -> bool:
        return self.expected_size is not None and not self.missing_spans()

    def assemble(self) -> bytes:
        if self.expected_size is None or not self.is_complete():
            raise ContentRangeError("Download is incomplete")
        out = bytearray(self.expected_size)
        for start, data in self._chunks:
            out[start : start + len(data)] = data
        return bytes(out)
''',
        reference_patch='''\
<<<<<<< SEARCH
_CONTENT_RANGE_RE = re.compile(r"^([A-Za-z0-9!#$%&'*+\\-.^_`|~]+)\\s+(?:(\\d+)-(\\d+)|(\\*))/(\\d+)$")
=======
_CONTENT_RANGE_RE = re.compile(r"^([A-Za-z0-9!#$%&'*+\\-.^_`|~]+)\\s+(?:(\\d+)-(\\d+)|(\\*))/(\\d+|\\*)$")
>>>>>>> REPLACE
<<<<<<< SEARCH
    if start >= end:
        raise ContentRangeError(f"Invalid byte span in {header!r}")
=======
    if start > end:
        raise ContentRangeError(f"Invalid byte span in {header!r}")
>>>>>>> REPLACE''',
        public_test='''\
cr1 = parse_content_range("bytes 0-0/1")
assert cr1.start == 0 and cr1.end == 0 and cr1.byte_length == 1
cr2 = parse_content_range("bytes 0-9/*")
assert cr2.complete_length is None and cr2.byte_length == 10
''',
        hidden_tests='''\
assert parse_content_range("bytes */100").is_unsatisfied is True
assert parse_content_range("bytes 0-9/10").is_full_representation() is True
for bad in ("bytes 5-2/10", "bytes 0-10/10", "bytes */*", "bad"):
    try:
        parse_content_range(bad)
        assert False, f"expected error for {bad!r}"
    except ContentRangeError:
        pass
rb = ResumableBuffer()
rb.ingest("bytes 0-0/4", b"a")
rb.ingest("bytes 1-3/4", b"bcd")
assert rb.is_complete() is True
assert rb.assemble() == b"abcd"
''',
    ),
    MicroSWETask(
        id="micro-swe/js/055-header-case-lookup",
        language="javascript",
        category="protocol_http",
        context_bucket="short_<=2k",
        filename="src/http/headers.js",
        issue_title="HeaderBag.get('authorization') fails when set as 'Authorization'",
        bug_report=(
            "HTTP header names are case-insensitive, but `HeaderBag` stores and looks up raw "
            "header names directly on a plain object, returning `undefined` on casing mismatches."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected 'Bearer tok', got undefined"
        ),
        buggy_code='''\
"use strict";

class HeaderBag {
  constructor(initial = {}) {
    this._values = {};
    for (const [k, v] of Object.entries(initial)) {
      this.set(k, v);
    }
  }

  set(name, value) {
    this._values[name] = String(value);
  }

  get(name) {
    return this._values[name];
  }

  has(name) {
    return Object.prototype.hasOwnProperty.call(this._values, name);
  }

  delete(name) {
    const existed = this.has(name);
    delete this._values[name];
    return existed;
  }

  toJSON() {
    return { ...this._values };
  }
}

module.exports = { HeaderBag };
''',
        reference_patch='''\
<<<<<<< SEARCH
  set(name, value) {
    this._values[name] = String(value);
  }

  get(name) {
    return this._values[name];
  }

  has(name) {
    return Object.prototype.hasOwnProperty.call(this._values, name);
  }

  delete(name) {
    const existed = this.has(name);
    delete this._values[name];
    return existed;
  }
=======
  set(name, value) {
    this._values[String(name).toLowerCase()] = String(value);
  }

  get(name) {
    return this._values[String(name).toLowerCase()];
  }

  has(name) {
    return Object.prototype.hasOwnProperty.call(this._values, String(name).toLowerCase());
  }

  delete(name) {
    const key = String(name).toLowerCase();
    const existed = Object.prototype.hasOwnProperty.call(this._values, key);
    delete this._values[key];
    return existed;
  }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const bag = new HeaderBag({ Authorization: "Bearer tok" });
assert.equal(bag.get("authorization"), "Bearer tok");
''',
        hidden_tests='''\
const h = new HeaderBag({ "Content-Type": "application/json" });
assert.equal(h.has("content-type"), true);
assert.equal(h.has("CONTENT-TYPE"), true);
h.set("content-type", "text/plain");
assert.equal(h.get("Content-Type"), "text/plain");
assert.equal(h.delete("CONTENT-TYPE"), true);
assert.equal(h.get("content-type"), undefined);
assert.equal(Object.keys(h.toJSON()).length, 0);
''',
    ),
    MicroSWETask(
        id="micro-swe/js/056-query-string-encode",
        language="javascript",
        category="protocol_http",
        context_bucket="long_>2k",
        filename="src/http/url_builder.js",
        issue_title="encodeQuery drops falsy query values 0 and false",
        bug_report=(
            "`encodeQuery()` filters parameters with `if (!value) continue`, silently dropping "
            "valid parameters such as `page=0` and `dryRun=false`."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected 'page=0&dryRun=false', got ''"
        ),
        buggy_code='''\
"use strict";

function joinPaths(basePath, segment) {
  const left = String(basePath || "").replace(/\\/+$/, "");
  const right = String(segment || "").replace(/^\\/+/, "");
  if (!left) return `/${right}`;
  if (!right) return left;
  return `${left}/${right}`;
}

function normalizeOrigin(origin) {
  return String(origin || "").replace(/\\/+$/, "");
}

function encodeParam(key, value) {
  return `${encodeURIComponent(String(key))}=${encodeURIComponent(String(value))}`;
}

function encodeQuery(params = {}, options = {}) {
  const { sort = false } = options;
  const entries = Object.entries(params);
  if (sort) {
    entries.sort(([a], [b]) => a.localeCompare(b));
  }
  const parts = [];
  for (const [key, value] of entries) {
    if (!value) continue;
    if (Array.isArray(value)) {
      for (const item of value) {
        if (item === undefined || item === null) continue;
        parts.push(encodeParam(key, item));
      }
    } else {
      parts.push(encodeParam(key, value));
    }
  }
  return parts.join("&");
}

function parseQuery(rawQuery) {
  const cleaned = String(rawQuery || "").replace(/^\\?/, "");
  if (!cleaned) return {};
  const out = {};
  for (const part of cleaned.split("&")) {
    if (!part) continue;
    const eq = part.indexOf("=");
    const k = decodeURIComponent(eq === -1 ? part : part.slice(0, eq));
    const v = eq === -1 ? "" : decodeURIComponent(part.slice(eq + 1));
    if (Object.prototype.hasOwnProperty.call(out, k)) {
      out[k] = Array.isArray(out[k]) ? [...out[k], v] : [out[k], v];
    } else {
      out[k] = v;
    }
  }
  return out;
}

class UrlBuilder {
  constructor(baseUrl) {
    const parsed = new URL(baseUrl);
    this._origin = normalizeOrigin(parsed.origin);
    this._path = parsed.pathname || "/";
    this._params = parseQuery(parsed.search);
    this._hash = parsed.hash ? parsed.hash.slice(1) : "";
  }

  path(segment) {
    this._path = joinPaths(this._path, segment);
    return this;
  }

  param(key, value) {
    this._params[key] = value;
    return this;
  }

  params(obj) {
    for (const [k, v] of Object.entries(obj)) {
      this._params[k] = v;
    }
    return this;
  }

  removeParam(key) {
    delete this._params[key];
    return this;
  }

  hash(fragment) {
    this._hash = String(fragment || "").replace(/^#/, "");
    return this;
  }

  queryString(options = {}) {
    return encodeQuery(this._params, options);
  }

  build(options = {}) {
    const qs = this.queryString(options);
    const hashPart = this._hash ? `#${this._hash}` : "";
    return `${this._origin}${this._path}${qs ? `?${qs}` : ""}${hashPart}`;
  }

  toString() {
    return this.build();
  }

  clone() {
    return new UrlBuilder(this.build());
  }
}

function appendQuery(url, extraParams) {
  const builder = new UrlBuilder(url);
  return builder.params(extraParams).build();
}

function stripQueryParams(url, keysToRemove) {
  const builder = new UrlBuilder(url);
  for (const k of keysToRemove) builder.removeParam(k);
  return builder.build();
}

function buildApiUrl(origin, resource, id = null, query = {}) {
  const builder = new UrlBuilder(origin).path(resource);
  if (id !== null && id !== undefined) {
    builder.path(encodeURIComponent(String(id)));
  }
  return builder.params(query).build({ sort: true });
}

function hasQueryParam(url, key) {
  const idx = url.indexOf("?");
  if (idx === -1) return false;
  const q = url.slice(idx + 1).split("#")[0];
  return Object.prototype.hasOwnProperty.call(parseQuery(q), key);
}

module.exports = {
  UrlBuilder,
  appendQuery,
  buildApiUrl,
  encodeParam,
  encodeQuery,
  hasQueryParam,
  joinPaths,
  normalizeOrigin,
  parseQuery,
  stripQueryParams,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
  for (const [key, value] of entries) {
    if (!value) continue;
=======
  for (const [key, value] of entries) {
    if (value === undefined || value === null) continue;
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
assert.equal(encodeQuery({ page: 0, dryRun: false }), "page=0&dryRun=false");
''',
        hidden_tests='''\
assert.equal(encodeQuery({ a: 0, b: false, c: "", d: null, e: undefined, f: "ok" }), "a=0&b=false&c=&f=ok");
assert.equal(encodeQuery({ tag: ["x", null, 0] }), "tag=x&tag=0");
assert.equal(
  buildApiUrl("https://api.example.com", "items", 42, { offset: 0, active: false, q: "hi" }),
  "https://api.example.com/items/42?active=false&offset=0&q=hi"
);
assert.equal(hasQueryParam("https://x.test/p?k=0#h", "k"), true);
assert.equal(stripQueryParams("https://x.test/p?a=1&b=0", ["a"]), "https://x.test/p?b=0");
''',
    ),
)

# ==================== 9. cli_validation ====================
_TASKS_F9_F10: tuple[MicroSWETask, ...] = (
    MicroSWETask(
        id="micro-swe/py/033-flag-equals-value",
        language="python",
        category="cli_validation",
        context_bucket="short_<=2k",
        filename="src/cli/arg_parser.py",
        issue_title="parse_flags ignores --flag=value form and loses '=' inside values",
        bug_report=(
            "`parse_flags(argv)` supports `--flag value` and boolean `--verbose`, but treats "
            "`--token=abc=def` as a boolean flag named `'token=abc=def'` instead of splitting on the first `=`."
        ),
        failing_traceback=(
            "AssertionError: assert parse_flags(['--token=abc=def']) == ({'token': 'abc=def'}, [])"
        ),
        buggy_code='''\
from __future__ import annotations


def parse_flags(argv: list[str]) -> tuple[dict[str, str | bool], list[str]]:
    """Parse `--key value`, `--key=value`, and boolean `--flag` CLI arguments."""
    flags: dict[str, str | bool] = {}
    positionals: list[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            positionals.extend(argv[i + 1 :])
            break
        if tok.startswith("--") and len(tok) > 2:
            name = tok[2:]
            if i + 1 < n and not argv[i + 1].startswith("-"):
                flags[name] = argv[i + 1]
                i += 2
            else:
                flags[name] = True
                i += 1
        else:
            positionals.append(tok)
            i += 1
    return flags, positionals


def require_flag(flags: dict[str, str | bool], name: str) -> str:
    val = flags.get(name)
    if not isinstance(val, str) or not val:
        raise ValueError(f"Missing required flag --{name}")
    return val
''',
        reference_patch='''\
<<<<<<< SEARCH
        if tok.startswith("--") and len(tok) > 2:
            name = tok[2:]
            if i + 1 < n and not argv[i + 1].startswith("-"):
                flags[name] = argv[i + 1]
                i += 2
            else:
                flags[name] = True
                i += 1
=======
        if tok.startswith("--") and len(tok) > 2:
            body = tok[2:]
            if "=" in body:
                name, val = body.split("=", 1)
                flags[name] = val
                i += 1
            elif i + 1 < n and not argv[i + 1].startswith("-"):
                flags[body] = argv[i + 1]
                i += 2
            else:
                flags[body] = True
                i += 1
>>>>>>> REPLACE''',
        public_test='''\
flags, pos = parse_flags(["--token=abc=def"])
assert (flags, pos) == ({"token": "abc=def"}, []), (flags, pos)
''',
        hidden_tests='''\
f, p = parse_flags(["--host", "0.0.0.0", "--port=8080", "serve", "--debug", "--", "--not-a-flag"])
assert f == {"host": "0.0.0.0", "port": "8080", "debug": True}
assert p == ["serve", "--not-a-flag"]
assert parse_flags(["--empty=", "file.txt"]) == ({"empty": ""}, ["file.txt"])
assert require_flag(f, "host") == "0.0.0.0"
''',
    ),
    MicroSWETask(
        id="micro-swe/py/034-port-range-check",
        language="python",
        category="cli_validation",
        context_bucket="short_<=2k",
        filename="src/cli/net_flags.py",
        issue_title="validate_port rejects 65535 and accepts boolean True as port 1",
        bug_report=(
            "`validate_port(value)` uses strict `< 65535` (rejecting valid max port 65535) and "
            "checks `isinstance(value, int)` without rejecting `bool` (`isinstance(True, int)` is `True`)."
        ),
        failing_traceback=(
            "AssertionError: assert validate_port(65535) == 65535"
        ),
        buggy_code='''\
from __future__ import annotations


def validate_port(value: object) -> int:
    """Validate a TCP/UDP port number in `[1, 65535]`, rejecting booleans."""
    if not isinstance(value, int):
        raise ValueError(f"Port must be an integer, got {value!r}")
    if value < 1 or value >= 65535:
        raise ValueError(f"Port out of range: {value}")
    return value


def parse_host_port(raw: str, default_port: int = 8080) -> tuple[str, int]:
    text = raw.strip()
    if ":" not in text:
        return text, validate_port(default_port)
    host, raw_port = text.rsplit(":", 1)
    try:
        port_num = int(raw_port)
    except ValueError as exc:
        raise ValueError(f"Invalid port in {raw!r}") from exc
    return host.strip(), validate_port(port_num)
''',
        reference_patch='''\
<<<<<<< SEARCH
    if not isinstance(value, int):
        raise ValueError(f"Port must be an integer, got {value!r}")
    if value < 1 or value >= 65535:
        raise ValueError(f"Port out of range: {value}")
=======
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Port must be an integer, got {value!r}")
    if value < 1 or value > 65535:
        raise ValueError(f"Port out of range: {value}")
>>>>>>> REPLACE''',
        public_test='''\
assert validate_port(65535) == 65535
try:
    validate_port(True)
    assert False, "expected ValueError for bool True"
except ValueError:
    pass
''',
        hidden_tests='''\
assert validate_port(1) == 1
assert validate_port(8080) == 8080
assert parse_host_port("localhost:65535") == ("localhost", 65535)
assert parse_host_port("api.local") == ("api.local", 8080)
for bad in (0, -1, 65536, False, "80", 80.0):
    try:
        validate_port(bad)
        assert False, f"expected ValueError for {bad!r}"
    except ValueError:
        pass
''',
    ),
    MicroSWETask(
        id="micro-swe/py/035-duration-parser",
        language="python",
        category="cli_validation",
        context_bucket="long_>2k",
        filename="src/cli/duration.py",
        issue_title="parse_duration misparses '500ms' because 'm' matches before 'ms'",
        bug_report=(
            "`_DURATION_TOKEN_RE` lists single-letter unit `m` before `ms`, causing regex alternation "
            "to match `'500m'` (500 minutes) and fail on the leftover `'s'`."
        ),
        failing_traceback=(
            "DurationParseError: Unexpected trailing token 's' in '500ms'"
        ),
        buggy_code='''\
from __future__ import annotations

import re
from dataclasses import dataclass

_UNIT_SECONDS: dict[str, float] = {
    "w": 7 * 86400.0,
    "d": 86400.0,
    "h": 3600.0,
    "m": 60.0,
    "s": 1.0,
    "ms": 0.001,
}

# Bug: 'm' precedes 'ms' in regex alternation!
_DURATION_TOKEN_RE = re.compile(r"(\\d+(?:\\.\\d+)?)\\s*(w|d|h|m|s|ms)")


class DurationParseError(ValueError):
    """Raised when a human-readable duration string cannot be parsed."""


@dataclass(frozen=True)
class Duration:
    """Immutable duration stored internally in seconds."""

    seconds: float

    @property
    def milliseconds(self) -> float:
        return self.seconds * 1000.0

    @property
    def minutes(self) -> float:
        return self.seconds / 60.0

    @property
    def hours(self) -> float:
        return self.seconds / 3600.0

    def is_zero(self) -> bool:
        return self.seconds == 0.0

    def clamp(self, min_seconds: float, max_seconds: float) -> Duration:
        return Duration(seconds=max(min_seconds, min(max_seconds, self.seconds)))

    def format_human(self) -> str:
        return format_duration(self.seconds)


def parse_duration(raw: str | float | int) -> float:
    """Parse durations like `'1h30m'`, `'500ms'`, `'2d 4h'`, or bare seconds into float seconds."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if raw < 0:
            raise DurationParseError(f"Negative duration not allowed: {raw}")
        return float(raw)
    if not isinstance(raw, str):
        raise DurationParseError(f"Unsupported duration type: {type(raw).__name__}")
    text = raw.strip().lower()
    if not text:
        raise DurationParseError("Empty duration string")
    if re.fullmatch(r"\\d+(?:\\.\\d+)?", text):
        return float(text)

    total = 0.0
    pos = 0
    for match in _DURATION_TOKEN_RE.finditer(text):
        gap = text[pos : match.start()].strip()
        if gap:
            raise DurationParseError(f"Unexpected token {gap!r} in {raw!r}")
        value = float(match.group(1))
        unit = match.group(2)
        total += value * _UNIT_SECONDS[unit]
        pos = match.end()
    trailing = text[pos:].strip()
    if trailing:
        raise DurationParseError(f"Unexpected trailing token {trailing!r} in {raw!r}")
    if pos == 0:
        raise DurationParseError(f"Malformed duration: {raw!r}")
    return total


def parse_duration_ms(raw: str | float | int) -> int:
    return int(round(parse_duration(raw) * 1000.0))


def format_duration(seconds: float) -> str:
    """Format a non-negative duration in compact canonical units."""
    if seconds < 0:
        raise DurationParseError("Cannot format negative duration")
    if seconds == 0:
        return "0s"
    if seconds < 1.0:
        return f"{int(round(seconds * 1000.0))}ms"
    rem = int(round(seconds))
    parts: list[str] = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        qty, rem = divmod(rem, size)
        if qty:
            parts.append(f"{qty}{unit}")
    return "".join(parts) if parts else "0s"


def parse_timeout_budget(
    raw: str | None,
    *,
    default: str = "30s",
    min_s: float = 0.05,
    max_s: float = 300.0,
) -> float:
    secs = parse_duration(default if not raw else raw)
    return max(min_s, min(max_s, secs))


def add_durations(*items: str | float | int) -> float:
    return sum(parse_duration(it) for it in items)


def compare_durations(a: str | float | int, b: str | float | int) -> int:
    sa = parse_duration(a)
    sb = parse_duration(b)
    if sa < sb:
        return -1
    if sa > sb:
        return 1
    return 0


class DeadlineTracker:
    """Tracks elapsed time against a parsed duration budget."""

    def __init__(self, budget: str | float | int, *, start_time: float = 0.0) -> None:
        self.budget_s = parse_duration(budget)
        self.start_time = float(start_time)

    def remaining(self, now: float) -> float:
        return max(0.0, self.budget_s - (now - self.start_time))

    def expired(self, now: float) -> bool:
        return (now - self.start_time) >= self.budget_s

    def extend(self, extra: str | float | int) -> None:
        self.budget_s += parse_duration(extra)
''',
        reference_patch='''\
<<<<<<< SEARCH
# Bug: 'm' precedes 'ms' in regex alternation!
_DURATION_TOKEN_RE = re.compile(r"(\\d+(?:\\.\\d+)?)\\s*(w|d|h|m|s|ms)")
=======
_DURATION_TOKEN_RE = re.compile(r"(\\d+(?:\\.\\d+)?)\\s*(ms|w|d|h|m|s)")
>>>>>>> REPLACE''',
        public_test='''\
assert abs(parse_duration("500ms") - 0.5) < 1e-9
''',
        hidden_tests='''\
assert abs(parse_duration("1h30m") - 5400.0) < 1e-9
assert abs(parse_duration("2s500ms") - 2.5) < 1e-9
assert parse_duration_ms("1.5s") == 1500
assert abs(parse_duration("1d 2h 3m 4s") - 93784.0) < 1e-9
assert abs(parse_duration("45") - 45.0) < 1e-9
assert format_duration(0.25) == "250ms"
assert format_duration(3661) == "1h1m1s"
assert add_durations("500ms", "1m") == 60.5
assert compare_durations("1500ms", "2s") == -1
''',
    ),
    MicroSWETask(
        id="micro-swe/py/036-schema-extra-keys",
        language="python",
        category="cli_validation",
        context_bucket="long_>2k",
        filename="src/cli/manifest_check.py",
        issue_title="validate_object ignores unexpected extra keys when strict=True",
        bug_report=(
            "`validate_object(data, schema, strict=True)` validates required fields and field types, "
            "but never checks for unknown extra keys, allowing typos like `timeot: 10` to pass silently."
        ),
        failing_traceback=(
            "AssertionError: expected error for unknown key 'timeot' when strict=True"
        ),
        buggy_code='''\
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class FieldSpec:
    """Declarative field schema for CLI manifest validation."""

    name: str
    expected_type: type | tuple[type, ...]
    required: bool = True
    nested: dict[str, FieldSpec] | None = None
    choices: tuple[Any, ...] = field(default_factory=tuple)
    min_value: int | float | None = None
    max_value: int | float | None = None
    allow_none: bool = False


@dataclass(frozen=True)
class ValidationIssue:
    path: str
    message: str

    def format(self) -> str:
        return f"{self.path}: {self.message}" if self.path else self.message


def _check_type(value: Any, expected: type | tuple[type, ...]) -> bool:
    if expected is int or (isinstance(expected, tuple) and int in expected):
        if isinstance(value, bool):
            return False
    return isinstance(value, expected)


def _join_path(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def validate_field(value: Any, spec: FieldSpec, path: str, *, strict: bool = True) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if value is None:
        if spec.allow_none:
            return issues
        issues.append(ValidationIssue(path, "value cannot be null"))
        return issues
    if not _check_type(value, spec.expected_type):
        issues.append(ValidationIssue(path, f"expected {spec.expected_type}, got {type(value).__name__}"))
        return issues
    if spec.choices and value not in spec.choices:
        issues.append(ValidationIssue(path, f"value {value!r} not in allowed choices {spec.choices!r}"))
    if spec.min_value is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < spec.min_value:
            issues.append(ValidationIssue(path, f"value {value} < minimum {spec.min_value}"))
    if spec.max_value is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
        if value > spec.max_value:
            issues.append(ValidationIssue(path, f"value {value} > maximum {spec.max_value}"))
    if spec.nested is not None and isinstance(value, Mapping):
        issues.extend(validate_object(value, spec.nested, prefix=path, strict=strict))
    return issues


def validate_object(
    data: Mapping[str, Any],
    schema: Mapping[str, FieldSpec],
    *,
    prefix: str = "",
    strict: bool = True,
) -> list[ValidationIssue]:
    """Validate `data` against `schema`, reporting missing keys, type errors, and extra keys when `strict`."""
    issues: list[ValidationIssue] = []
    for key, spec in schema.items():
        field_path = _join_path(prefix, key)
        if key not in data:
            if spec.required:
                issues.append(ValidationIssue(field_path, "missing required field"))
            continue
        issues.extend(validate_field(data[key], spec, field_path, strict=strict))
    return issues


def assert_valid_manifest(
    data: Mapping[str, Any],
    schema: Mapping[str, FieldSpec],
    *,
    strict: bool = True,
) -> None:
    issues = validate_object(data, schema, strict=strict)
    if issues:
        formatted = "; ".join(it.format() for it in issues)
        raise ValueError(f"Invalid manifest: {formatted}")


def default_service_schema() -> dict[str, FieldSpec]:
    return {
        "name": FieldSpec("name", str, required=True),
        "version": FieldSpec("version", str, required=True),
        "timeout_s": FieldSpec("timeout_s", (int, float), required=False, min_value=0.1, max_value=300.0),
        "env": FieldSpec("env", str, required=False, choices=("dev", "staging", "prod")),
        "server": FieldSpec(
            "server",
            dict,
            required=False,
            nested={
                "host": FieldSpec("host", str, required=True),
                "port": FieldSpec("port", int, required=True, min_value=1, max_value=65535),
            },
        ),
    }


def summarize_issues(issues: list[ValidationIssue]) -> list[str]:
    return [it.format() for it in issues]


class ManifestChecker:
    """Reusable validator wrapper around a declarative `FieldSpec` schema."""

    def __init__(self, schema: Mapping[str, FieldSpec], *, strict: bool = True) -> None:
        self.schema = dict(schema)
        self.strict = strict

    def check(self, manifest: Mapping[str, Any]) -> list[ValidationIssue]:
        return validate_object(manifest, self.schema, strict=self.strict)

    def is_valid(self, manifest: Mapping[str, Any]) -> bool:
        return len(self.check(manifest)) == 0

    def require_valid(self, manifest: Mapping[str, Any]) -> None:
        assert_valid_manifest(manifest, self.schema, strict=self.strict)
''',
        reference_patch='''\
<<<<<<< SEARCH
        issues.extend(validate_field(data[key], spec, field_path, strict=strict))
    return issues
=======
        issues.extend(validate_field(data[key], spec, field_path, strict=strict))
    if strict:
        for extra_key in sorted(set(data.keys()) - set(schema.keys())):
            issues.append(ValidationIssue(_join_path(prefix, str(extra_key)), "unknown extra field"))
    return issues
>>>>>>> REPLACE''',
        public_test='''\
schema = default_service_schema()
issues = validate_object({"name": "api", "version": "1.0", "timeot": 10}, schema, strict=True)
assert any("timeot" in it.path for it in issues), f"expected unknown key issue, got {issues}"
''',
        hidden_tests='''\
schema = default_service_schema()
assert validate_object({"name": "api", "version": "1.0", "extra": 1}, schema, strict=False) == []
nested_bad = validate_object(
    {"name": "api", "version": "1.0", "server": {"host": "0.0.0.0", "port": 80, "bogus": True}},
    schema,
    strict=True,
)
assert [it.path for it in nested_bad] == ["server.bogus"]
ok = {"name": "api", "version": "1.0", "timeout_s": 5.0, "env": "prod", "server": {"host": "127.0.0.1", "port": 8080}}
assert validate_object(ok, schema, strict=True) == []
missing = validate_object({"name": "api"}, schema, strict=True)
assert [it.path for it in missing] == ["version"]
checker = ManifestChecker(schema, strict=True)
assert checker.is_valid(ok) is True
assert checker.is_valid({"name": "api", "version": "1.0", "nope": 1}) is False
''',
    ),
    MicroSWETask(
        id="micro-swe/js/057-cli-negated-flag",
        language="javascript",
        category="cli_validation",
        context_bucket="short_<=2k",
        filename="src/cli/flags.js",
        issue_title="parseArgs sets flags.noColor=true instead of flags.color=false for --no-color",
        bug_report=(
            "Standard GNU/POSIX negation flags like `--no-color` or `--no-cache` should set "
            "`flags.color = false` and `flags.cache = false` (camelCased), not `flags.noColor = true`."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected flags.color === false, got undefined"
        ),
        buggy_code='''\
"use strict";

function toCamelCase(flagName) {
  return flagName.replace(/-([a-z])/g, (_m, ch) => ch.toUpperCase());
}

function parseArgs(argv) {
  const flags = {};
  const rest = [];
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--") {
      rest.push(...argv.slice(i + 1));
      break;
    }
    if (arg.startsWith("--") && arg.length > 2) {
      const body = arg.slice(2);
      const eq = body.indexOf("=");
      if (eq !== -1) {
        flags[toCamelCase(body.slice(0, eq))] = body.slice(eq + 1);
      } else {
        flags[toCamelCase(body)] = true;
      }
    } else {
      rest.push(arg);
    }
  }
  return { flags, rest };
}

module.exports = { parseArgs, toCamelCase };
''',
        reference_patch='''\
<<<<<<< SEARCH
      if (eq !== -1) {
        flags[toCamelCase(body.slice(0, eq))] = body.slice(eq + 1);
      } else {
        flags[toCamelCase(body)] = true;
      }
=======
      if (eq !== -1) {
        flags[toCamelCase(body.slice(0, eq))] = body.slice(eq + 1);
      } else if (body.startsWith("no-") && body.length > 3) {
        flags[toCamelCase(body.slice(3))] = false;
      } else {
        flags[toCamelCase(body)] = true;
      }
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const { flags } = parseArgs(["--no-color"]);
assert.equal(flags.color, false);
assert.equal("noColor" in flags, false);
''',
        hidden_tests='''\
const res = parseArgs(["--no-dry-run", "--verbose", "--output=out.json", "input.txt", "--", "--no-skip"]);
assert.deepEqual(res.flags, { dryRun: false, verbose: true, output: "out.json" });
assert.deepEqual(res.rest, ["input.txt", "--no-skip"]);
assert.equal(toCamelCase("max-retries"), "maxRetries");
''',
    ),
    MicroSWETask(
        id="micro-swe/js/058-email-norm-alias",
        language="javascript",
        category="cli_validation",
        context_bucket="long_>2k",
        filename="src/validate/email.js",
        issue_title="isValidEmail accepts consecutive dots '..' and trailing dot in local part",
        bug_report=(
            "`isValidEmail()` accepts syntactically invalid addresses such as `'alice..smith@example.com'`, "
            "`'.alice@example.com'`, and `'alice.@example.com'`."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected false for 'alice..smith@example.com', got true"
        ),
        buggy_code='''\
"use strict";

const MAX_EMAIL_LENGTH = 254;
const MAX_LOCAL_LENGTH = 64;
const LOCAL_ALLOWED_RE = /^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+$/;
const DOMAIN_LABEL_RE = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$/;

function splitEmail(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  const at = trimmed.indexOf("@");
  if (at === -1 || at !== trimmed.lastIndexOf("@")) return null;
  return {
    local: trimmed.slice(0, at),
    domain: trimmed.slice(at + 1),
  };
}

function isValidDomain(domain) {
  if (!domain || domain.length > 253) return false;
  if (domain.startsWith(".") || domain.endsWith(".") || domain.includes("..")) return false;
  const labels = domain.split(".");
  if (labels.length < 2) return false;
  for (const label of labels) {
    if (!DOMAIN_LABEL_RE.test(label)) return false;
  }
  const tld = labels[labels.length - 1];
  return tld.length >= 2 && !/^\\d+$/.test(tld);
}

function isValidLocalPart(local) {
  if (!local || local.length > MAX_LOCAL_LENGTH) return false;
  return LOCAL_ALLOWED_RE.test(local);
}

function isValidEmail(raw) {
  if (typeof raw !== "string") return false;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > MAX_EMAIL_LENGTH) return false;
  const parts = splitEmail(trimmed);
  if (!parts) return false;
  return isValidLocalPart(parts.local) && isValidDomain(parts.domain);
}

function normalizeEmail(raw, options = {}) {
  const { stripPlusTag = false, lowercaseLocal = true } = options;
  const parts = splitEmail(raw);
  if (!parts || !isValidLocalPart(parts.local) || !isValidDomain(parts.domain)) {
    throw new TypeError(`Invalid email address: ${raw}`);
  }
  let local = lowercaseLocal ? parts.local.toLowerCase() : parts.local;
  if (stripPlusTag) {
    const plus = local.indexOf("+");
    if (plus !== -1) local = local.slice(0, plus);
  }
  return `${local}@${parts.domain.toLowerCase()}`;
}

function extractDomain(raw) {
  const parts = splitEmail(raw);
  return parts ? parts.domain.toLowerCase() : null;
}

function maskEmail(raw) {
  const parts = splitEmail(raw);
  if (!parts) return "***";
  const visible = parts.local.slice(0, Math.min(2, parts.local.length));
  return `${visible}***@${parts.domain.toLowerCase()}`;
}

function isDomainAllowed(raw, allowedDomains) {
  const domain = extractDomain(raw);
  if (!domain) return false;
  const set = new Set(allowedDomains.map((d) => d.toLowerCase()));
  return set.has(domain);
}

function filterValidEmails(list) {
  const valid = [];
  const invalid = [];
  for (const item of list) {
    if (isValidEmail(item)) {
      valid.push(item.trim());
    } else {
      invalid.push(item);
    }
  }
  return { valid, invalid };
}

class EmailAllowlist {
  constructor(domains = []) {
    this._domains = new Set(domains.map((d) => d.toLowerCase()));
    this._blockedExact = new Set();
  }

  allowDomain(domain) {
    this._domains.add(String(domain).toLowerCase());
  }

  blockAddress(email) {
    this._blockedExact.add(normalizeEmail(email));
  }

  isPermitted(email) {
    if (!isValidEmail(email)) return false;
    const norm = normalizeEmail(email);
    if (this._blockedExact.has(norm)) return false;
    if (this._domains.size === 0) return true;
    return this._domains.has(extractDomain(norm));
  }
}

module.exports = {
  EmailAllowlist,
  MAX_EMAIL_LENGTH,
  MAX_LOCAL_LENGTH,
  extractDomain,
  filterValidEmails,
  isDomainAllowed,
  isValidDomain,
  isValidEmail,
  isValidLocalPart,
  maskEmail,
  normalizeEmail,
  splitEmail,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
function isValidLocalPart(local) {
  if (!local || local.length > MAX_LOCAL_LENGTH) return false;
  return LOCAL_ALLOWED_RE.test(local);
}
=======
function isValidLocalPart(local) {
  if (!local || local.length > MAX_LOCAL_LENGTH) return false;
  if (local.startsWith(".") || local.endsWith(".") || local.includes("..")) return false;
  return LOCAL_ALLOWED_RE.test(local);
}
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
assert.equal(isValidEmail("alice..smith@example.com"), false);
assert.equal(isValidEmail("alice.@example.com"), false);
assert.equal(isValidEmail(".alice@example.com"), false);
''',
        hidden_tests='''\
assert.equal(isValidEmail("alice.smith+dev@Example.COM"), true);
assert.equal(normalizeEmail("Alice+tag@EXAMPLE.COM", { stripPlusTag: true }), "alice@example.com");
assert.equal(isValidEmail("bad@localhost"), false);
assert.equal(isValidEmail("two@@example.com"), false);
assert.equal(maskEmail("alice@example.com"), "al***@example.com");
const list = new EmailAllowlist(["example.com"]);
assert.equal(list.isPermitted("bob@example.com"), true);
assert.equal(list.isPermitted("bob..x@example.com"), false);
assert.equal(list.isPermitted("bob@other.com"), false);
''',
    ),
    # ==================== 10. data_pipeline ====================
    MicroSWETask(
        id="micro-swe/py/037-dedupe-preserve-order",
        language="python",
        category="data_pipeline",
        context_bucket="short_<=2k",
        filename="src/pipeline/dedupe.py",
        issue_title="dedupe_by compares raw record instead of computed key",
        bug_report=(
            "`dedupe_by(records, key_fn)` checks `seen` using the whole `record` tuple/value "
            "instead of `key_fn(record)`, keeping duplicate records that share the same deduplication key."
        ),
        failing_traceback=(
            "AssertionError: expected [{'id': 1, 'v': 'a'}, {'id': 2, 'v': 'b'}], got 3 items"
        ),
        buggy_code='''\
from __future__ import annotations

from typing import Callable, Hashable, Iterable, TypeVar

T = TypeVar("T")
K = TypeVar("K", bound=Hashable)


def dedupe_by(records: Iterable[T], key_fn: Callable[[T], K] | None = None) -> list[T]:
    """Deduplicate `records` preserving first occurrence order using optional `key_fn`."""
    seen: set[object] = set()
    out: list[T] = []
    for item in records:
        k = item if key_fn is None else key_fn(item)
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def unique_sorted(values: Iterable[str]) -> list[str]:
    return sorted(dedupe_by(values, key_fn=lambda s: s.strip().lower()))
''',
        reference_patch='''\
<<<<<<< SEARCH
        k = item if key_fn is None else key_fn(item)
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
=======
        k = item if key_fn is None else key_fn(item)
        if k in seen:
            continue
        seen.add(k)
        out.append(item)
>>>>>>> REPLACE''',
        public_test='''\
rows = [{"id": 1, "v": "a"}, {"id": 1, "v": "dup"}, {"id": 2, "v": "b"}]
got = dedupe_by(rows, key_fn=lambda r: r["id"])
assert got == [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}], f"got {got}"
''',
        hidden_tests='''\
assert dedupe_by([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]
assert dedupe_by(["Alice", "bob", "ALICE", "Bob"], key_fn=str.lower) == ["Alice", "bob"]
assert unique_sorted([" Foo ", "bar", "FOO"]) == [" Foo ", "bar"]
assert dedupe_by([], key_fn=lambda x: x) == []
''',
    ),
    MicroSWETask(
        id="micro-swe/py/038-window-median-even",
        language="python",
        category="data_pipeline",
        context_bucket="short_<=2k",
        filename="src/pipeline/stats.py",
        issue_title="median returns upper-middle item instead of average for even lengths",
        bug_report=(
            "`median(values)` indexes `sorted_vals[len(vals) // 2]` for both odd and even counts, "
            "returning `3` instead of `2.5` for `[1, 2, 3, 4]`."
        ),
        failing_traceback=(
            "AssertionError: assert median([1, 2, 3, 4]) == 2.5 (got 3.0)"
        ),
        buggy_code='''\
from __future__ import annotations

from typing import Sequence


def median(values: Sequence[float]) -> float:
    """Compute exact arithmetic median of a non-empty numeric sequence."""
    if not values:
        raise ValueError("Cannot compute median of empty sequence")
    ordered = sorted(float(v) for v in values)
    mid = len(ordered) // 2
    return ordered[mid]


def iqr(values: Sequence[float]) -> float:
    """Compute interquartile range (Q3 - Q1) using simple median halves."""
    if len(values) < 2:
        return 0.0
    ordered = sorted(float(v) for v in values)
    mid = len(ordered) // 2
    lower = ordered[:mid]
    upper = ordered[mid:] if len(ordered) % 2 == 0 else ordered[mid + 1 :]
    return median(upper) - median(lower)


def rolling_medians(values: Sequence[float], window: int) -> list[float]:
    if window <= 0:
        raise ValueError("window must be positive")
    return [median(values[max(0, i - window + 1) : i + 1]) for i in range(len(values))]
''',
        reference_patch='''\
<<<<<<< SEARCH
    ordered = sorted(float(v) for v in values)
    mid = len(ordered) // 2
    return ordered[mid]
=======
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0
>>>>>>> REPLACE''',
        public_test='''\
assert median([1, 2, 3, 4]) == 2.5
''',
        hidden_tests='''\
assert median([10]) == 10.0
assert median([5, 1, 9]) == 5.0
assert median([40, 10, 30, 20]) == 25.0
assert rolling_medians([1, 5, 2, 8], window=2) == [1.0, 3.0, 3.5, 5.0]
assert iqr([1, 2, 3, 4, 5, 6, 7, 8]) == 4.0
try:
    median([])
    assert False
except ValueError:
    pass
''',
    ),
    MicroSWETask(
        id="micro-swe/py/039-join-null-keys",
        language="python",
        category="data_pipeline",
        context_bucket="long_>2k",
        filename="src/pipeline/hash_join.py",
        issue_title="inner_join falsely matches records whose join key is None",
        bug_report=(
            "SQL-style inner joins must treat `None` keys as never equal (`NULL != NULL`). "
            "`inner_join()` indexes `None` inside its hash bucket dictionary, creating spurious "
            "Cartesian matches between unrelated null-keyed rows."
        ),
        failing_traceback=(
            "AssertionError: expected 1 matched row, got 2 (None key matched None key)"
        ),
        buggy_code='''\
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class JoinMetrics:
    """Row-count diagnostics emitted by relational join helpers."""

    left_rows: int
    right_rows: int
    matched_rows: int
    unmatched_left: int
    unmatched_right: int


def _merge_record(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    right_prefix: str = "right_",
) -> dict[str, Any]:
    out = dict(left)
    for k, v in right.items():
        target = k if k not in out else f"{right_prefix}{k}"
        out[target] = v
    return out


def build_hash_index(
    rows: Iterable[Mapping[str, Any]],
    key_field: str,
    *,
    ignore_null: bool = True,
) -> dict[Any, list[dict[str, Any]]]:
    """Group rows by `key_field` into a hash index dict."""
    index: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = row.get(key_field)
        if ignore_null and key is None:
            continue
        index[key].append(dict(row))
    return index


def inner_join(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    left_key: str,
    right_key: str | None = None,
    *,
    right_prefix: str = "right_",
) -> list[dict[str, Any]]:
    """Perform an equijoin with SQL NULL semantics (`None` never matches `None`)."""
    rkey = left_key if right_key is None else right_key
    right_index = build_hash_index(right_rows, rkey, ignore_null=False)
    output: list[dict[str, Any]] = []
    for left in left_rows:
        key = left.get(left_key)
        for right in right_index.get(key, ()):
            output.append(_merge_record(left, right, right_prefix=right_prefix))
    return output


def left_join(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    left_key: str,
    right_key: str | None = None,
    *,
    right_prefix: str = "right_",
) -> list[dict[str, Any]]:
    """Perform a left outer join keeping unmatched left rows (including `None` keys)."""
    rkey = left_key if right_key is None else right_key
    right_index = build_hash_index(right_rows, rkey, ignore_null=True)
    output: list[dict[str, Any]] = []
    for left in left_rows:
        key = left.get(left_key)
        matches = [] if key is None else right_index.get(key, ())
        if not matches:
            output.append(dict(left))
        else:
            for right in matches:
                output.append(_merge_record(left, right, right_prefix=right_prefix))
    return output


def semi_join(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    left_key: str,
    right_key: str | None = None,
) -> list[dict[str, Any]]:
    """Return left rows whose non-null key exists on the right side."""
    rkey = left_key if right_key is None else right_key
    right_keys = {r.get(rkey) for r in right_rows if r.get(rkey) is not None}
    return [dict(r) for r in left_rows if r.get(left_key) in right_keys]


def anti_join(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    left_key: str,
    right_key: str | None = None,
) -> list[dict[str, Any]]:
    """Return left rows whose key has no non-null match on the right side."""
    rkey = left_key if right_key is None else right_key
    right_keys = {r.get(rkey) for r in right_rows if r.get(rkey) is not None}
    return [dict(r) for r in left_rows if r.get(left_key) is None or r.get(left_key) not in right_keys]


def join_with_metrics(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    key_field: str,
) -> tuple[list[dict[str, Any]], JoinMetrics]:
    matched = inner_join(left_rows, right_rows, key_field)
    unmatched_l = len(anti_join(left_rows, right_rows, key_field))
    unmatched_r = len(anti_join(right_rows, left_rows, key_field))
    return matched, JoinMetrics(
        left_rows=len(left_rows),
        right_rows=len(right_rows),
        matched_rows=len(matched),
        unmatched_left=unmatched_l,
        unmatched_right=unmatched_r,
    )


def project(rows: Iterable[Mapping[str, Any]], fields: Sequence[str]) -> list[dict[str, Any]]:
    return [{f: r.get(f) for f in fields} for r in rows]


def group_aggregate(
    rows: Iterable[Mapping[str, Any]],
    group_key: str,
    reducer: Callable[[list[dict[str, Any]]], Any],
) -> dict[Any, Any]:
    buckets = build_hash_index(rows, group_key, ignore_null=False)
    return {k: reducer(v) for k, v in buckets.items()}
''',
        reference_patch='''\
<<<<<<< SEARCH
    rkey = left_key if right_key is None else right_key
    right_index = build_hash_index(right_rows, rkey, ignore_null=False)
    output: list[dict[str, Any]] = []
    for left in left_rows:
        key = left.get(left_key)
        for right in right_index.get(key, ()):
            output.append(_merge_record(left, right, right_prefix=right_prefix))
=======
    rkey = left_key if right_key is None else right_key
    right_index = build_hash_index(right_rows, rkey, ignore_null=True)
    output: list[dict[str, Any]] = []
    for left in left_rows:
        key = left.get(left_key)
        if key is None:
            continue
        for right in right_index.get(key, ()):
            output.append(_merge_record(left, right, right_prefix=right_prefix))
>>>>>>> REPLACE''',
        public_test='''\
left = [{"user_id": 1, "name": "ada"}, {"user_id": None, "name": "anon"}]
right = [{"user_id": 1, "tier": "pro"}, {"user_id": None, "tier": "ghost"}]
got = inner_join(left, right, "user_id")
assert len(got) == 1 and got[0]["name"] == "ada" and got[0]["tier"] == "pro"
''',
        hidden_tests='''\
l = [{"k": "a", "x": 1}, {"k": None, "x": 2}, {"k": "b", "x": 3}]
r = [{"k": "a", "y": 10}, {"k": None, "y": 20}, {"k": "a", "y": 30}]
assert len(inner_join(l, r, "k")) == 2
lj = left_join(l, r, "k")
assert len(lj) == 4
assert any(row["x"] == 2 and "y" not in row for row in lj)
assert len(semi_join(l, r, "k")) == 1
assert [row["x"] for row in anti_join(l, r, "k")] == [2, 3]
_, metrics = join_with_metrics(l, r, "k")
assert metrics.matched_rows == 2 and metrics.unmatched_left == 2 and metrics.unmatched_right == 1
''',
    ),
    MicroSWETask(
        id="micro-swe/py/040-batch-flush-tail",
        language="python",
        category="data_pipeline",
        context_bucket="long_>2k",
        filename="src/pipeline/batch_writer.py",
        issue_title="BatchWriter.close() drops the final partial batch without flushing",
        bug_report=(
            "`BatchWriter` flushes automatically whenever the buffer reaches `batch_size`, but "
            "`close()` marks the writer closed without flushing leftover items, silently losing tail records."
        ),
        failing_traceback=(
            "AssertionError: expected total flushed items 5, got 4 (tail item dropped on close)"
        ),
        buggy_code='''\
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence


class WriterClosedError(RuntimeError):
    """Raised when attempting to write to a closed `BatchWriter`."""


@dataclass
class BatchStats:
    """Operational telemetry collected across flushed batches."""

    batches_flushed: int = 0
    items_written: int = 0
    items_flushed: int = 0
    max_batch_seen: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def avg_batch_size(self) -> float:
        return (self.items_flushed / self.batches_flushed) if self.batches_flushed > 0 else 0.0

    def snapshot(self) -> dict[str, Any]:
        return {
            "batches_flushed": self.batches_flushed,
            "items_written": self.items_written,
            "items_flushed": self.items_flushed,
            "max_batch_seen": self.max_batch_seen,
            "avg_batch_size": self.avg_batch_size,
            "error_count": len(self.errors),
        }


def chunk_records(records: Sequence[Any], batch_size: int) -> list[list[Any]]:
    """Split `records` into contiguous chunks of at most `batch_size`."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [list(records[i : i + batch_size]) for i in range(0, len(records), batch_size)]


class BatchWriter:
    """Context-managed buffered writer invoking `sink(batch)` in fixed-size chunks."""

    def __init__(
        self,
        sink: Callable[[list[Any]], None],
        *,
        batch_size: int = 100,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._sink = sink
        self.batch_size = int(batch_size)
        self._transform = transform
        self._buffer: list[Any] = []
        self._closed = False
        self.stats = BatchStats()

    def write(self, item: Any) -> int:
        """Buffer one record and auto-flush when `batch_size` is reached."""
        if self._closed:
            raise WriterClosedError("Cannot write to a closed BatchWriter")
        rec = self._transform(item) if self._transform is not None else item
        self._buffer.append(rec)
        self.stats.items_written += 1
        if len(self._buffer) >= self.batch_size:
            return self.flush()
        return 0

    def write_many(self, items: Iterable[Any]) -> int:
        flushed = 0
        for item in items:
            flushed += self.write(item)
        return flushed

    def flush(self) -> int:
        """Deliver buffered records to `sink` immediately and clear the buffer."""
        if not self._buffer:
            return 0
        batch = list(self._buffer)
        self._buffer.clear()
        try:
            self._sink(batch)
        except Exception as exc:
            self.stats.errors.append(f"{type(exc).__name__}: {exc}")
            raise
        self.stats.batches_flushed += 1
        self.stats.items_flushed += len(batch)
        self.stats.max_batch_seen = max(self.stats.max_batch_seen, len(batch))
        return len(batch)

    def pending_count(self) -> int:
        return len(self._buffer)

    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> int:
        """Flush any remaining buffered records and permanently close the writer."""
        if self._closed:
            return 0
        self._closed = True
        return 0

    def __enter__(self) -> BatchWriter:
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> bool:
        if exc_type is None:
            self.close()
        else:
            self._closed = True
        return False


class MemorySink:
    """In-memory sink recording every received batch for testing and inspection."""

    def __init__(self) -> None:
        self.batches: list[list[Any]] = []

    def __call__(self, batch: list[Any]) -> None:
        self.batches.append(list(batch))

    def all_items(self) -> list[Any]:
        out: list[Any] = []
        for b in self.batches:
            out.extend(b)
        return out

    def clear(self) -> None:
        self.batches.clear()


def stream_to_batches(
    items: Iterable[Any],
    sink: Callable[[list[Any]], None],
    *,
    batch_size: int = 100,
    transform: Callable[[Any], Any] | None = None,
) -> BatchStats:
    with BatchWriter(sink, batch_size=batch_size, transform=transform) as writer:
        writer.write_many(items)
        return writer.stats
''',
        reference_patch='''\
<<<<<<< SEARCH
    def close(self) -> int:
        """Flush any remaining buffered records and permanently close the writer."""
        if self._closed:
            return 0
        self._closed = True
        return 0
=======
    def close(self) -> int:
        """Flush any remaining buffered records and permanently close the writer."""
        if self._closed:
            return 0
        flushed = self.flush()
        self._closed = True
        return flushed
>>>>>>> REPLACE''',
        public_test='''\
sink = MemorySink()
with BatchWriter(sink, batch_size=2) as w:
    w.write_many([1, 2, 3, 4, 5])
assert sink.all_items() == [1, 2, 3, 4, 5], f"got {sink.all_items()}"
''',
        hidden_tests='''\
sink = MemorySink()
w = BatchWriter(sink, batch_size=3, transform=lambda x: x * 10)
w.write_many([1, 2, 3, 4])
assert sink.batches == [[10, 20, 30]]
assert w.pending_count() == 1
assert w.close() == 1
assert sink.batches == [[10, 20, 30], [40]]
assert w.close() == 0
assert w.stats.items_flushed == 4 and w.stats.batches_flushed == 2
try:
    w.write(99)
    assert False
except WriterClosedError:
    pass
''',
    ),
    MicroSWETask(
        id="micro-swe/js/059-groupby-proto-key",
        language="javascript",
        category="data_pipeline",
        context_bucket="short_<=2k",
        filename="src/pipeline/group_by.js",
        issue_title="groupBy collides with Object.prototype keys like 'toString'",
        bug_report=(
            "`groupBy(items, keyFn)` accumulates buckets inside a plain `{}` object and checks "
            "`if (!groups[k])`. Keys matching inherited prototype properties (`'toString'`, "
            "`'constructor'`) are truthy functions, causing `.push()` to throw `TypeError`."
        ),
        failing_traceback=(
            "TypeError: groups[key].push is not a function"
        ),
        buggy_code='''\
"use strict";

function groupBy(items, keyFn) {
  const groups = {};
  for (const item of items) {
    const key = String(keyFn(item));
    if (!groups[key]) {
      groups[key] = [];
    }
    groups[key].push(item);
  }
  return groups;
}

function countBy(items, keyFn) {
  const grouped = groupBy(items, keyFn);
  const counts = Object.create(null);
  for (const key of Object.keys(grouped)) {
    counts[key] = grouped[key].length;
  }
  return counts;
}

module.exports = { countBy, groupBy };
''',
        reference_patch='''\
<<<<<<< SEARCH
function groupBy(items, keyFn) {
  const groups = {};
  for (const item of items) {
    const key = String(keyFn(item));
    if (!groups[key]) {
      groups[key] = [];
    }
    groups[key].push(item);
  }
  return groups;
}
=======
function groupBy(items, keyFn) {
  const groups = Object.create(null);
  for (const item of items) {
    const key = String(keyFn(item));
    if (!groups[key]) {
      groups[key] = [];
    }
    groups[key].push(item);
  }
  return groups;
}
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const rows = [{ k: "toString", v: 1 }, { k: "constructor", v: 2 }, { k: "toString", v: 3 }];
const got = groupBy(rows, (r) => r.k);
assert.equal(got.toString.length, 2);
assert.equal(got.constructor.length, 1);
''',
        hidden_tests='''\
const counts = countBy([{ t: "a" }, { t: "valueOf" }, { t: "a" }], (x) => x.t);
assert.equal(counts.a, 2);
assert.equal(counts.valueOf, 1);
const g = groupBy([{ t: "x" }, { t: "y" }, { t: "x" }], (r) => r.t);
assert.deepEqual(g.x.map((r) => r.t), ["x", "x"]);
assert.equal(Object.keys(groupBy([], (x) => x)).length, 0);
''',
    ),
    MicroSWETask(
        id="micro-swe/js/060-csv-agg-missing",
        language="javascript",
        category="data_pipeline",
        context_bucket="long_>2k",
        filename="src/pipeline/rollup.js",
        issue_title="computeMean divides sum by total row count including null and NaN entries",
        bug_report=(
            "`computeMean(rows, field)` skips `null`/`undefined`/`NaN` values when accumulating "
            "`sum`, but divides by `rows.length` instead of the count of valid numeric observations."
        ),
        failing_traceback=(
            "AssertionError [ERR_ASSERTION]: Expected mean 20 for [10, null, 30, NaN], got 10"
        ),
        buggy_code='''\
"use strict";

function isValidNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function extractNumericSeries(rows, field) {
  const values = [];
  for (const row of rows) {
    if (!row || typeof row !== "object") continue;
    const raw = row[field];
    if (isValidNumber(raw)) {
      values.push(raw);
    }
  }
  return values;
}

function computeSum(rows, field) {
  let sum = 0;
  for (const row of rows) {
    const val = row && row[field];
    if (isValidNumber(val)) {
      sum += val;
    }
  }
  return sum;
}

function computeMean(rows, field) {
  if (!Array.isArray(rows) || rows.length === 0) return null;
  let sum = 0;
  let validCount = 0;
  for (const row of rows) {
    const val = row && row[field];
    if (isValidNumber(val)) {
      sum += val;
      validCount += 1;
    }
  }
  if (validCount === 0) return null;
  return sum / rows.length;
}

function computeMinMax(rows, field) {
  const vals = extractNumericSeries(rows, field);
  if (vals.length === 0) return { min: null, max: null };
  let min = vals[0];
  let max = vals[0];
  for (let i = 1; i < vals.length; i += 1) {
    if (vals[i] < min) min = vals[i];
    if (vals[i] > max) max = vals[i];
  }
  return { min, max };
}

function computePercentile(rows, field, pct) {
  const vals = extractNumericSeries(rows, field).sort((a, b) => a - b);
  if (vals.length === 0) return null;
  if (pct <= 0) return vals[0];
  if (pct >= 100) return vals[vals.length - 1];
  const rank = (pct / 100) * (vals.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  if (lo === hi) return vals[lo];
  const weight = rank - lo;
  return vals[lo] * (1 - weight) + vals[hi] * weight;
}

function summarizeField(rows, field) {
  const vals = extractNumericSeries(rows, field);
  const { min, max } = computeMinMax(rows, field);
  return {
    field,
    totalRows: rows.length,
    validCount: vals.length,
    missingCount: rows.length - vals.length,
    sum: computeSum(rows, field),
    mean: computeMean(rows, field),
    min,
    max,
    p50: computePercentile(rows, field, 50),
    p95: computePercentile(rows, field, 95),
  };
}

function rollupByGroup(rows, groupField, metricField) {
  const buckets = new Map();
  for (const row of rows) {
    const key = row && row[groupField] !== undefined ? String(row[groupField]) : "__null__";
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(row);
  }
  const report = {};
  for (const [key, groupRows] of buckets.entries()) {
    report[key] = summarizeField(groupRows, metricField);
  }
  return report;
}

class RollingAggregator {
  constructor(metricField, maxRows = 1000) {
    this.metricField = metricField;
    this.maxRows = maxRows;
    this._rows = [];
  }

  push(row) {
    this._rows.push(row);
    if (this._rows.length > this.maxRows) {
      this._rows.shift();
    }
  }

  pushMany(rows) {
    for (const r of rows) this.push(r);
  }

  mean() {
    return computeMean(this._rows, this.metricField);
  }

  summary() {
    return summarizeField(this._rows, this.metricField);
  }

  clear() {
    this._rows = [];
  }

  get size() {
    return this._rows.length;
  }
}

module.exports = {
  RollingAggregator,
  computeMean,
  computeMinMax,
  computePercentile,
  computeSum,
  extractNumericSeries,
  isValidNumber,
  rollupByGroup,
  summarizeField,
};
''',
        reference_patch='''\
<<<<<<< SEARCH
  if (validCount === 0) return null;
  return sum / rows.length;
=======
  if (validCount === 0) return null;
  return sum / validCount;
>>>>>>> REPLACE''',
        public_test='''\
const assert = require("node:assert/strict");
const rows = [{ ms: 10 }, { ms: null }, { ms: 30 }, { ms: Number.NaN }];
assert.equal(computeMean(rows, "ms"), 20);
''',
        hidden_tests='''\
assert.equal(computeMean([{ x: null }, { x: undefined }, { x: Number.NaN }], "x"), null);
assert.equal(computeMean([], "x"), null);
assert.equal(computeMean([{ x: 0 }, { x: 10 }, { x: null }], "x"), 5);
const rollup = rollupByGroup(
  [
    { svc: "a", lat: 10 },
    { svc: "a", lat: null },
    { svc: "a", lat: 20 },
    { svc: "b", lat: 40 },
  ],
  "svc",
  "lat"
);
assert.equal(rollup.a.mean, 15);
assert.equal(rollup.a.missingCount, 1);
assert.equal(rollup.b.mean, 40);
const agg = new RollingAggregator("v", 3);
agg.pushMany([{ v: 10 }, { v: null }, { v: 20 }]);
assert.equal(agg.mean(), 15);
''',
    ),
)

MICRO_SWE_TASKS = MICRO_SWE_TASKS + _TASKS_F3_F4 + _TASKS_F5_F6 + _TASKS_F7_F8 + _TASKS_F9_F10

# Authentic domain-matched sibling classes/helpers spliced into `long_>2k` modules so every
# `long_>2k` prompt genuinely exceeds 2,100 est. tokens (< 6,000) with real surrounding code.
_LONG_COMPANIONS: dict[str, str] = {
    "micro-swe/py/003-chunk-overlap-merge": r'''

class ChunkIndexCache:
    """In-memory index storing precomputed chunks and digests by document identifier."""

    def __init__(self, chunker: DocumentChunker | None = None) -> None:
        self._chunker = chunker or DocumentChunker()
        self._by_doc: dict[str, list[TextChunk]] = {}
        self._by_digest: dict[str, tuple[str, int]] = {}

    def index(self, doc_id: str, text: str, *, tags: Sequence[str] = ()) -> list[TextChunk]:
        chunks = self._chunker.chunk_document(doc_id, text, tags=tags)
        self.remove(doc_id)
        self._by_doc[doc_id] = chunks
        for chunk in chunks:
            self._by_digest[chunk.metadata.digest] = (doc_id, chunk.metadata.chunk_index)
        return chunks

    def get(self, doc_id: str) -> list[TextChunk]:
        return list(self._by_doc.get(doc_id, ()))

    def lookup_digest(self, digest: str) -> TextChunk | None:
        hit = self._by_digest.get(digest)
        if hit is None:
            return None
        doc_id, idx = hit
        chunks = self._by_doc.get(doc_id)
        return chunks[idx] if chunks and idx < len(chunks) else None

    def remove(self, doc_id: str) -> bool:
        existing = self._by_doc.pop(doc_id, None)
        if existing is None:
            return False
        for chunk in existing:
            self._by_digest.pop(chunk.metadata.digest, None)
        return True
''',
    "micro-swe/py/004-range-coalesce": r'''

class RangeCacheEntry:
    """Tracks cached byte blocks of a remote object and answers coverage queries."""

    def __init__(self, object_key: str, total_size: int) -> None:
        self.object_key = object_key
        self.total_size = max(0, int(total_size))
        self._cached: list[tuple[int, int]] = []
        self._hit_bytes = 0
        self._miss_bytes = 0

    def mark_cached(self, start: int, end: int) -> None:
        if start < 0 or end >= self.total_size or start > end:
            raise RangeError(f"Range {start}-{end} out of bounds for {self.total_size}")
        self._cached = coalesce_ranges([*self._cached, (start, end)])

    def missing_for(self, start: int, end: int) -> list[tuple[int, int]]:
        gaps = subtract_ranges((start, end), self._cached)
        miss = total_bytes(gaps)
        req = end - start + 1
        self._miss_bytes += miss
        self._hit_bytes += max(0, req - miss)
        return gaps

    def is_complete(self) -> bool:
        if self.total_size == 0:
            return True
        return self._cached == [(0, self.total_size - 1)]

    def coverage_ratio(self) -> float:
        if self.total_size == 0:
            return 1.0
        return total_bytes(self._cached) / float(self.total_size)

    def hit_ratio(self) -> float:
        total = self._hit_bytes + self._miss_bytes
        return (self._hit_bytes / float(total)) if total > 0 else 0.0

    def cached_ranges(self) -> list[tuple[int, int]]:
        return list(self._cached)

    def clear(self) -> None:
        self._cached.clear()
        self._hit_bytes = 0
        self._miss_bytes = 0


def format_content_range(start: int, end: int, total_size: int) -> str:
    """Format an RFC 9110 `Content-Range` response header value."""
    if start < 0 or end < start or end >= total_size:
        raise RangeError(f"Invalid Content-Range bounds: {start}-{end}/{total_size}")
    return f"bytes {start}-{end}/{total_size}"


def format_multipart_ranges(ranges: Sequence[tuple[int, int]]) -> str:
    """Serialize inclusive tuples back into a `Range: bytes=...` request header."""
    if not ranges:
        raise RangeError("Cannot format empty range list")
    parts = [f"{s}-{e}" for s, e in ranges]
    return "bytes=" + ", ".join(parts)


def clamp_range(start: int, end: int, total_size: int) -> tuple[int, int] | None:
    """Clamp an inclusive range into `[0, total_size - 1]`, or return None when empty."""
    if total_size <= 0:
        return None
    s = max(0, int(start))
    e = min(total_size - 1, int(end))
    return (s, e) if s <= e else None
''',
    "micro-swe/js/042-calendar-week-window": r'''

function shiftUtcDays(ts, deltaDays) {
  return toEpochMs(ts) + deltaDays * MS_PER_DAY;
}

function getWeekBounds(ts) {
  const startMs = startOfUtcWeek(ts);
  return {
    startMs,
    endMs: startMs + 7 * MS_PER_DAY,
    startIso: formatUtcIso(startMs),
    endIso: formatUtcIso(startMs + 7 * MS_PER_DAY),
  };
}

function groupEventsByCalendar(events) {
  const grouped = {};
  for (const raw of events) {
    const ev = normalizeEvent(raw);
    if (!grouped[ev.calendar]) {
      grouped[ev.calendar] = [];
    }
    grouped[ev.calendar].push(ev);
  }
  for (const key of Object.keys(grouped)) {
    grouped[key] = sortEventsChronologically(grouped[key]);
  }
  return grouped;
}

function findOverlappingEvents(events, candidate) {
  const target = normalizeEvent(candidate);
  const matches = [];
  for (const raw of events) {
    const ev = normalizeEvent(raw);
    if (ev.id && target.id && ev.id === target.id) continue;
    if (ev.startMs < target.endMs && target.startMs < ev.endMs) {
      matches.push(ev);
    }
  }
  return sortEventsChronologically(matches);
}

class RecurringRule {
  constructor(baseEvent, intervalDays, count) {
    this.baseEvent = normalizeEvent(baseEvent);
    this.intervalDays = Math.max(1, Number(intervalDays) || 1);
    this.count = Math.max(1, Number(count) || 1);
  }

  expand() {
    const instances = [];
    const duration = this.baseEvent.endMs - this.baseEvent.startMs;
    for (let i = 0; i < this.count; i += 1) {
      const startMs = this.baseEvent.startMs + i * this.intervalDays * MS_PER_DAY;
      instances.push({
        ...this.baseEvent,
        id: `${this.baseEvent.id}#${i}`,
        startMs,
        endMs: startMs + duration,
      });
    }
    return instances;
  }

  expandInWindow(windowStart, windowEnd) {
    return filterEventsInWindow(this.expand(), windowStart, windowEnd);
  }
}

function formatAgendaLine(event) {
  const startIso = formatUtcIso(event.startMs).slice(11, 16);
  const endIso = formatUtcIso(event.endMs).slice(11, 16);
  return `[${event.calendar}] ${startIso}-${endIso} ${event.title}`;
}
''',
    "micro-swe/py/007-cache-entry-evict": r'''

class WriteThroughCache:
    """Wraps a backing store with `TTLStore` read-through and write-through helpers."""

    def __init__(
        self,
        cache: TTLStore,
        reader: Callable[[str], Any],
        writer: Callable[[str, Any], None],
        deleter: Callable[[str], None] | None = None,
    ) -> None:
        self._cache = cache
        self._reader = reader
        self._writer = writer
        self._deleter = deleter
        self.writes = 0
        self.reads = 0

    def read(self, key: str, ttl_s: float | None = None) -> Any:
        self.reads += 1
        return self._cache.get_or_load(key, lambda: self._reader(key), ttl_s=ttl_s)

    def write(self, key: str, value: Any, ttl_s: float | None = None) -> None:
        self.writes += 1
        self._writer(key, copy.deepcopy(value))
        self._cache.set(key, value, ttl_s=ttl_s)

    def remove(self, key: str) -> None:
        if self._deleter is not None:
            self._deleter(key)
        self._cache.delete(key)

    def prefetch(self, keys: list[str], ttl_s: float | None = None) -> int:
        loaded = 0
        for key in keys:
            if key not in self._cache:
                self._cache.set(key, self._reader(key), ttl_s=ttl_s)
                loaded += 1
        return loaded

    def metrics(self) -> dict[str, float]:
        snap = self._cache.stats.snapshot()
        snap["reads"] = float(self.reads)
        snap["writes"] = float(self.writes)
        return snap


class TaggedInvalidator:
    """Tracks inverted tag-to-key mappings so groups of cached entries can be invalidated."""

    def __init__(self, store: TTLStore) -> None:
        self._store = store
        self._tag_map: dict[str, set[str]] = {}

    def set_tagged(self, key: str, value: Any, tags: list[str], ttl_s: float | None = None) -> None:
        self._store.set(key, value, ttl_s=ttl_s)
        for tag in tags:
            self._tag_map.setdefault(tag, set()).add(key)

    def invalidate_tag(self, tag: str) -> int:
        keys = self._tag_map.pop(tag, set())
        removed = 0
        for k in keys:
            if self._store.delete(k):
                removed += 1
        return removed

    def tagged_keys(self, tag: str) -> list[str]:
        return sorted(self._tag_map.get(tag, set()))
''',
    "micro-swe/py/008-retry-headers-mutate": r'''

class RequestInterceptorChain:
    """Composable pre-request hook runner for auth signing, tracing, and logging."""

    def __init__(self) -> None:
        self._hooks: list[Callable[[HttpRequest], HttpRequest]] = []

    def add(self, hook: Callable[[HttpRequest], HttpRequest]) -> None:
        self._hooks.append(hook)

    def apply(self, request: HttpRequest) -> HttpRequest:
        cur = request
        for hook in self._hooks:
            cur = hook(cur)
        return cur

    def clear(self) -> None:
        self._hooks.clear()

    def count(self) -> int:
        return len(self._hooks)


class ResponseCachePolicy:
    """Decides whether an `HttpResponse` may be cached according to status and headers."""

    def __init__(self, cacheable_statuses: tuple[int, ...] = (200, 203, 204, 300, 301)) -> None:
        self.cacheable_statuses = set(cacheable_statuses)

    def is_cacheable(self, response: HttpResponse) -> bool:
        if response.status not in self.cacheable_statuses:
            return False
        cc = ""
        for k, v in response.headers.items():
            if k.lower() == "cache-control":
                cc = v.lower()
                break
        return "no-store" not in cc and "private" not in cc

    def parse_max_age(self, response: HttpResponse) -> int | None:
        for k, v in response.headers.items():
            if k.lower() != "cache-control":
                continue
            for part in v.split(","):
                tok = part.strip().lower()
                if tok.startswith("max-age="):
                    try:
                        return max(0, int(tok.split("=", 1)[1]))
                    except ValueError:
                        return None
        return None


def summarize_attempts(history: list[AttemptRecord]) -> dict[str, object]:
    """Build a compact telemetry summary over recorded retry attempts."""
    if not history:
        return {"attempts": 0, "total_delay_s": 0.0, "final_status": None, "retried": False}
    return {
        "attempts": len(history),
        "total_delay_s": round(sum(r.delay_s for r in history), 4),
        "final_status": history[-1].status,
        "retried": len(history) > 1,
        "statuses": [r.status for r in history],
    }


def merge_header_sets(*mappings: dict[str, str]) -> dict[str, str]:
    """Combine multiple header dicts into a new dict without mutating inputs."""
    merged: dict[str, str] = {}
    for mapping in mappings:
        for k, v in mapping.items():
            merged[k] = v
    return merged
''',
    "micro-swe/js/044-event-bus-unsubscribe": r'''

class EventReplayBuffer {
  constructor(maxEvents = 100) {
    this._maxEvents = Math.max(1, Number(maxEvents) || 100);
    this._events = [];
  }

  record(eventName, args) {
    this._events.push({
      eventName,
      args: [...args],
      timestamp: Date.now(),
    });
    if (this._events.length > this._maxEvents) {
      this._events.shift();
    }
  }

  replayTo(bus, filterFn = null) {
    let replayed = 0;
    for (const entry of this._events) {
      if (filterFn && !filterFn(entry)) continue;
      bus.emit(entry.eventName, ...entry.args);
      replayed += 1;
    }
    return replayed;
  }

  eventsFor(eventName) {
    return this._events.filter((e) => e.eventName === eventName);
  }

  size() {
    return this._events.length;
  }

  clear() {
    this._events = [];
  }
}

class DebouncedEmitter {
  constructor(bus, delayMs = 25) {
    this._bus = bus;
    this._delayMs = Math.max(0, Number(delayMs) || 0);
    this._timers = new Map();
    this._pendingArgs = new Map();
  }

  schedule(eventName, ...args) {
    this._pendingArgs.set(eventName, args);
    if (this._timers.has(eventName)) {
      clearTimeout(this._timers.get(eventName));
    }
    const timer = setTimeout(() => {
      this.flush(eventName);
    }, this._delayMs);
    this._timers.set(eventName, timer);
  }

  flush(eventName) {
    if (this._timers.has(eventName)) {
      clearTimeout(this._timers.get(eventName));
      this._timers.delete(eventName);
    }
    if (!this._pendingArgs.has(eventName)) return false;
    const args = this._pendingArgs.get(eventName);
    this._pendingArgs.delete(eventName);
    this._bus.emit(eventName, ...args);
    return true;
  }

  cancel(eventName) {
    if (this._timers.has(eventName)) {
      clearTimeout(this._timers.get(eventName));
      this._timers.delete(eventName);
    }
    return this._pendingArgs.delete(eventName);
  }

  cancelAll() {
    for (const timer of this._timers.values()) clearTimeout(timer);
    this._timers.clear();
    this._pendingArgs.clear();
  }
}

function attachDiagnosticLogger(bus, events, sink = () => {}) {
  const subs = [];
  for (const ev of events) {
    subs.push(
      bus.on(ev, (...args) => {
        sink({ event: ev, args, ts: Date.now() });
      })
    );
  }
  return new Subscription(() => {
    for (const s of subs) s.unsubscribe();
  });
}

function collectEmits(bus, eventName, limit) {
  const captured = [];
  return new Promise((resolve) => {
    const sub = bus.on(eventName, (...args) => {
      captured.push(args);
      if (captured.length >= limit) {
        sub.unsubscribe();
        resolve(captured);
      }
    });
  });
}
''',
    "micro-swe/js/046-cookie-header-parse": r'''

function parseCookiePairs(header) {
  const pairs = [];
  if (typeof header !== "string" || !header.trim()) return pairs;
  for (const chunk of header.split(";")) {
    const trimmed = chunk.trim();
    if (!trimmed) continue;
    const eq = trimmed.indexOf("=");
    if (eq === -1) continue;
    const name = trimmed.slice(0, eq).trim();
    const rawValue = trimmed.slice(eq + 1).trim();
    if (!name) continue;
    pairs.push([name, stripOptionalQuotes(rawValue)]);
  }
  return pairs;
}

function mergeCookieHeaders(baseHeader, overrideHeader) {
  const merged = new Map();
  for (const [k, v] of parseCookiePairs(baseHeader)) {
    merged.set(k, v);
  }
  for (const [k, v] of parseCookiePairs(overrideHeader)) {
    merged.set(k, v);
  }
  return Array.from(merged.entries())
    .map(([k, v]) => `${k}=${v}`)
    .join("; ");
}

function removeCookieFromHeader(header, nameToRemove) {
  return parseCookiePairs(header)
    .filter(([k]) => k !== nameToRemove)
    .map(([k, v]) => `${k}=${v}`)
    .join("; ");
}

function cookieMatchesDomain(cookieDomain, requestHost) {
  if (!cookieDomain || !requestHost) return false;
  const cd = cookieDomain.toLowerCase().replace(/^\./, "");
  const rh = requestHost.toLowerCase();
  return rh === cd || rh.endsWith(`.${cd}`);
}

function cookieMatchesPath(cookiePath, requestPath) {
  if (!cookiePath || cookiePath === "/") return true;
  if (!requestPath) return false;
  if (requestPath === cookiePath) return true;
  if (!requestPath.startsWith(cookiePath)) return false;
  return cookiePath.endsWith("/") || requestPath[cookiePath.length] === "/";
}

class CookiePolicyValidator {
  constructor(options = {}) {
    this.requireSecure = Boolean(options.requireSecure);
    this.requireHttpOnly = Boolean(options.requireHttpOnly);
    this.maxCookieBytes = options.maxCookieBytes || 4096;
  }

  validate(setCookieLine) {
    const parsed = parseSetCookieHeader(setCookieLine);
    const errors = [];
    if (Buffer.byteLength(setCookieLine, "utf8") > this.maxCookieBytes) {
      errors.push(`Cookie exceeds max size of ${this.maxCookieBytes} bytes`);
    }
    if (this.requireSecure && !parsed.attrs.secure) {
      errors.push("Cookie must include Secure attribute");
    }
    if (this.requireHttpOnly && !parsed.attrs.httponly) {
      errors.push("Cookie must include HttpOnly attribute");
    }
    if (parsed.attrs.samesite && parsed.attrs.samesite.toLowerCase() === "none" && !parsed.attrs.secure) {
      errors.push("SameSite=None requires Secure attribute");
    }
    return { valid: errors.length === 0, errors, parsed };
  }
}
''',
    "micro-swe/py/015-debounce-seq-guard": r'''

def latest_seq_by_key(events: list[SyncEvent]) -> dict[str, int]:
    """Return the highest accepted sequence number recorded per key across `events`."""
    watermarks: dict[str, int] = {}
    for ev in events:
        if ev.accepted:
            prev = watermarks.get(ev.key, 0)
            if ev.seq > prev:
                watermarks[ev.key] = ev.seq
    return watermarks


def count_rejection_reasons(events: list[SyncEvent]) -> dict[str, int]:
    """Aggregate dropped sync events by rejection reason string."""
    counts: dict[str, int] = {}
    for ev in events:
        if not ev.accepted:
            counts[ev.reason] = counts.get(ev.reason, 0) + 1
    return counts
''',
    "micro-swe/py/016-topo-sort-cycle": r'''

def validate_dag(deps_map: Mapping[str, Iterable[str]]) -> tuple[bool, str]:
    """Validate that `deps_map` is acyclic, returning `(ok, message)`."""
    try:
        order = topological_order(deps_map)
        return True, f"Valid DAG with {len(order)} nodes"
    except CycleError as exc:
        return False, str(exc)


def render_dot_graph(deps_map: Mapping[str, Iterable[str]], graph_name: str = "build_dag") -> str:
    """Export the dependency graph in Graphviz DOT syntax."""
    graph = normalize_graph(deps_map, strict=False)
    lines = [f"digraph {graph_name} {{"]
    for node in sorted(graph.keys()):
        deps = graph[node]
        if not deps:
            lines.append(f'  "{node}";')
        for dep in deps:
            lines.append(f'  "{dep}" -> "{node}";')
    lines.append("}")
    return "\n".join(lines)


def longest_depth_per_node(deps_map: Mapping[str, Iterable[str]]) -> dict[str, int]:
    """Return 0-based topological layer depth for every task in an acyclic graph."""
    graph = normalize_graph(deps_map, strict=False)
    depths: dict[str, int] = {}
    for node in topological_order(graph):
        deps = graph[node]
        depths[node] = 0 if not deps else (1 + max(depths[d] for d in deps))
    return depths
''',
    "micro-swe/js/048-task-pool-order": r'''

class TaskQueue {
  constructor(concurrency = 4) {
    this.concurrency = normalizeConcurrency(concurrency);
    this._running = 0;
    this._pending = [];
    this._completed = 0;
    this._failed = 0;
  }

  enqueue(taskFn) {
    if (typeof taskFn !== "function") {
      throw new TypeError("taskFn must be a function");
    }
    return new Promise((resolve, reject) => {
      this._pending.push({ taskFn, resolve, reject });
      this._drain();
    });
  }

  _drain() {
    while (this._running < this.concurrency && this._pending.length > 0) {
      const job = this._pending.shift();
      this._running += 1;
      Promise.resolve()
        .then(job.taskFn)
        .then(
          (val) => {
            this._completed += 1;
            job.resolve(val);
          },
          (err) => {
            this._failed += 1;
            job.reject(err);
          }
        )
        .finally(() => {
          this._running -= 1;
          this._drain();
        });
    }
  }

  stats() {
    return {
      running: this._running,
      pending: this._pending.length,
      completed: this._completed,
      failed: this._failed,
    };
  }

  onIdle() {
    if (this._running === 0 && this._pending.length === 0) {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      const check = () => {
        if (this._running === 0 && this._pending.length === 0) {
          resolve();
        } else {
          setTimeout(check, 5);
        }
      };
      setTimeout(check, 5);
    });
  }
}

async function reduceWithConcurrency(items, concurrency, mapper, reducer, initialValue) {
  const mapped = await mapWithConcurrency(items, concurrency, mapper);
  return mapped.reduce(reducer, initialValue);
}

async function findFirstMatching(items, concurrency, predicate) {
  const flags = await mapWithConcurrency(items, concurrency, predicate);
  for (let i = 0; i < items.length; i += 1) {
    if (flags[i]) return items[i];
  }
  return undefined;
}

async function partitionByPredicate(items, concurrency, predicate) {
  const flags = await mapWithConcurrency(items, concurrency, predicate);
  const truthy = [];
  const falsy = [];
  for (let i = 0; i < items.length; i += 1) {
    if (flags[i]) truthy.push(items[i]);
    else falsy.push(items[i]);
  }
  return { truthy, falsy };
}

class ProgressTracker {
  constructor(total) {
    this.total = Math.max(0, Number(total) || 0);
    this.done = 0;
    this.errors = 0;
    this.startedAt = Date.now();
  }

  tick(succeeded = true) {
    this.done += 1;
    if (!succeeded) this.errors += 1;
  }

  fraction() {
    return this.total === 0 ? 1 : Math.min(1, this.done / this.total);
  }

  elapsedMs() {
    return Math.max(0, Date.now() - this.startedAt);
  }

  etaMs() {
    if (this.done === 0 || this.done >= this.total) return 0;
    const rate = this.elapsedMs() / this.done;
    return Math.round(rate * (this.total - this.done));
  }

  summary() {
    return {
      total: this.total,
      done: this.done,
      errors: this.errors,
      progress: Number(this.fraction().toFixed(3)),
      elapsedMs: this.elapsedMs(),
      etaMs: this.etaMs(),
    };
  }
}

async function mapWithProgress(items, concurrency, worker, onProgress) {
  const tracker = new ProgressTracker(items.length);
  return mapWithConcurrency(items, concurrency, async (item, idx) => {
    try {
      const res = await worker(item, idx);
      tracker.tick(true);
      if (typeof onProgress === "function") onProgress(tracker.summary());
      return res;
    } catch (err) {
      tracker.tick(false);
      if (typeof onProgress === "function") onProgress(tracker.summary());
      throw err;
    }
  });
}
''',
    "micro-swe/py/019-ema-warmup-bias": r'''

class DualEmaCrossover:
    """Tracks fast and slow EWMAs to detect bullish/bearish crossover transitions."""

    def __init__(self, fast_alpha: float = 0.3, slow_alpha: float = 0.1) -> None:
        if fast_alpha <= slow_alpha:
            raise ValueError("fast_alpha must exceed slow_alpha")
        self.fast = ExponentialMovingAverage(alpha=fast_alpha)
        self.slow = ExponentialMovingAverage(alpha=slow_alpha)
        self._last_diff: float | None = None

    def update(self, sample: float) -> str | None:
        f = self.fast.update(sample)
        s = self.slow.update(sample)
        diff = f - s
        signal: str | None = None
        if self._last_diff is not None:
            if self._last_diff <= 0.0 and diff > 0.0:
                signal = "up"
            elif self._last_diff >= 0.0 and diff < 0.0:
                signal = "down"
        self._last_diff = diff
        return signal

    def spread(self) -> float | None:
        if self.fast.value is None or self.slow.value is None:
            return None
        return self.fast.value - self.slow.value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self._last_diff = None


def percentile_rank(values: Sequence[float], target: float) -> float:
    """Return fraction `[0, 1]` of observations less than or equal to `target`."""
    if not values:
        return 0.0
    hits = sum(1 for v in values if v <= target)
    return hits / float(len(values))


def exponential_decay_weights(length: int, alpha: float) -> list[float]:
    """Return normalized recency weights summing to 1.0 for a series of `length` items."""
    if length <= 0:
        return []
    raw = [(1.0 - alpha) ** (length - 1 - i) for i in range(length)]
    total = sum(raw)
    return [w / total for w in raw]
''',
    "micro-swe/py/020-discount-stack-cap": r'''

@dataclass(frozen=True)
class VolumeTier:
    """Defines a minimum quantity threshold and per-unit discount percentage."""

    min_qty: int
    discount_pct: int


def best_volume_tier(quantity: int, tiers: Sequence[VolumeTier]) -> VolumeTier | None:
    """Return the highest eligible volume tier for `quantity`, or None."""
    eligible = [t for t in tiers if quantity >= t.min_qty]
    if not eligible:
        return None
    return max(eligible, key=lambda t: (t.min_qty, t.discount_pct))


def apply_volume_pricing(unit_cents: int, quantity: int, tiers: Sequence[VolumeTier]) -> int:
    """Compute total line cents after applying the best matching volume tier."""
    if quantity <= 0 or unit_cents <= 0:
        return 0
    base = int(unit_cents) * int(quantity)
    tier = best_volume_tier(quantity, tiers)
    if tier is None:
        return base
    return max(0, base - _round_percent_cents(base, tier.discount_pct))


class CouponAuditLog:
    """Records coupon redemption decisions for billing support and fraud review."""

    def __init__(self) -> None:
        self._entries: list[dict[str, object]] = []

    def record(self, order_id: str, pricing: CheckoutPricing) -> None:
        self._entries.append(
            {
                "order_id": order_id,
                "original_cents": pricing.original_cents,
                "discount_cents": pricing.total_discount_cents,
                "final_cents": pricing.final_cents,
                "applied_codes": [line.code for line in pricing.applied],
                "skipped_codes": list(pricing.skipped),
            }
        )

    def total_discounts_cents(self) -> int:
        return sum(int(e["discount_cents"]) for e in self._entries)

    def entries_for(self, order_id: str) -> list[dict[str, object]]:
        return [dict(e) for e in self._entries if e["order_id"] == order_id]

    def redemption_count(self, code: str) -> int:
        target = code.upper()
        return sum(1 for e in self._entries if target in [c.upper() for c in e["applied_codes"]])

    def clear(self) -> None:
        self._entries.clear()


def format_price_usd(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    dollars, rem = divmod(abs(int(cents)), 100)
    return f"{sign}${dollars}.{rem:02d}"


def validate_coupon_batch(coupons: Sequence[Coupon]) -> list[str]:
    seen: set[str] = set()
    warnings: list[str] = []
    for c in coupons:
        key = c.code.upper()
        if key in seen:
            warnings.append(f"Duplicate coupon code: {c.code}")
        seen.add(key)
        if c.kind == "percent" and c.amount == 0:
            warnings.append(f"Zero-percent coupon has no effect: {c.code}")
        if c.kind == "fixed" and c.amount == 0:
            warnings.append(f"Zero-value coupon has no effect: {c.code}")
    return warnings
''',
    "micro-swe/js/050-rate-bucket-refill": r'''

class SlidingWindowCounter {
  constructor(limit, windowMs, options = {}) {
    this.limit = validatePositive(limit, "limit");
    this.windowMs = validatePositive(windowMs, "windowMs");
    this._clock = typeof options.clock === "function" ? options.clock : () => Date.now();
    this._hits = new Map();
  }

  _prune(key, nowMs) {
    const list = this._hits.get(key);
    if (!list) return [];
    const cutoff = nowMs - this.windowMs;
    const kept = list.filter((ts) => ts > cutoff);
    if (kept.length > 0) {
      this._hits.set(key, kept);
    } else {
      this._hits.delete(key);
    }
    return kept;
  }

  allow(key) {
    const nowMs = this._clock();
    const kept = this._prune(key, nowMs);
    if (kept.length >= this.limit) {
      return false;
    }
    kept.push(nowMs);
    this._hits.set(key, kept);
    return true;
  }

  remaining(key) {
    const kept = this._prune(key, this._clock());
    return Math.max(0, this.limit - kept.length);
  }

  reset(key) {
    if (key === undefined) {
      this._hits.clear();
    } else {
      this._hits.delete(key);
    }
  }
}

class CompositeRateLimiter {
  constructor(limiters = []) {
    this._limiters = [...limiters];
  }

  addLimiter(limiter) {
    this._limiters.push(limiter);
  }

  allow(key, cost = 1) {
    for (const lim of this._limiters) {
      if (lim instanceof KeyedRateLimiter) {
        if (!lim.allow(key, cost)) return false;
      } else if (!lim.allow(key)) {
        return false;
      }
    }
    return true;
  }

  count() {
    return this._limiters.length;
  }
}

class LeakyBucket {
  constructor(capacity, leakPerSecond, options = {}) {
    this.capacity = validatePositive(capacity, "capacity");
    this.leakPerSecond = validatePositive(leakPerSecond, "leakPerSecond");
    this._clock = typeof options.clock === "function" ? options.clock : () => Date.now();
    this._level = 0;
    this._lastLeakMs = this._clock();
  }

  _drain(nowMs) {
    if (nowMs <= this._lastLeakMs) return;
    const elapsedSec = (nowMs - this._lastLeakMs) / 1000;
    this._level = Math.max(0, this._level - elapsedSec * this.leakPerSecond);
    this._lastLeakMs = nowMs;
  }

  add(amount = 1) {
    const amt = validatePositive(amount, "amount");
    this._drain(this._clock());
    if (this._level + amt > this.capacity) {
      return false;
    }
    this._level += amt;
    return true;
  }

  level() {
    this._drain(this._clock());
    return this._level;
  }
}

function formatRateLimitHeaders(limit, remaining, retryAfterMs = 0) {
  const headers = {
    "X-RateLimit-Limit": String(limit),
    "X-RateLimit-Remaining": String(Math.max(0, Math.floor(remaining))),
  };
  if (retryAfterMs > 0) {
    headers["Retry-After"] = String(Math.ceil(retryAfterMs / 1000));
  }
  return headers;
}

function computeBackoffDelayMs(attempt, baseMs = 100, maxMs = 10000) {
  const exp = Math.max(0, Number(attempt) - 1);
  return Math.min(maxMs, baseMs * (2 ** exp));
}
''',
}

_LONG_COMPANIONS.update({
    "micro-swe/py/023-hmac-constant-time": r'''

class WebhookDeliveryLog:
    """In-memory ring log of webhook signature inspection outcomes for observability."""

    def __init__(self, max_entries: int = 500) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: list[VerificationResult] = []

    def append(self, result: VerificationResult) -> None:
        self._entries.append(result)
        if len(self._entries) > self._max_entries:
            self._entries.pop(0)

    def failure_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for res in self._entries:
            if not res.valid:
                counts[res.reason] = counts.get(res.reason, 0) + 1
        return counts

    def accept_rate(self) -> float:
        if not self._entries:
            return 0.0
        ok = sum(1 for r in self._entries if r.valid)
        return ok / float(len(self._entries))

    def max_skew_seen(self) -> int:
        skews = [r.skew_seconds for r in self._entries if r.skew_seconds is not None]
        return max(skews) if skews else 0

    def clear(self) -> None:
        self._entries.clear()


def verify_multi_header(
    verifier: WebhookVerifier,
    payload: bytes,
    headers: Mapping[str, str],
    header_candidates: tuple[str, ...] = ("X-Webhook-Signature", "X-Signature-256"),
) -> VerificationResult:
    """Inspect the first present signature header among `header_candidates`."""
    for name in header_candidates:
        val = lookup_ci(headers, name)
        if val is not None:
            return verifier.inspect(payload, val)
    return VerificationResult(valid=False, reason="missing_signature_header")


def generate_key_id(secret: str) -> str:
    """Return a non-reversible short identifier for referencing active webhook secrets in logs."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:10]
''',
    "micro-swe/py/024-header-crlf-inject": r'''

class ContentSecurityPolicyBuilder:
    """Fluent builder producing safe Content-Security-Policy header strings."""

    def __init__(self) -> None:
        self._directives: dict[str, list[str]] = {}

    def set_directive(self, name: str, *sources: str) -> ContentSecurityPolicyBuilder:
        key = name.strip().lower()
        clean = [sanitize_header_value(s) for s in sources if sanitize_header_value(s)]
        self._directives[key] = clean
        return self

    def add_source(self, name: str, source: str) -> ContentSecurityPolicyBuilder:
        key = name.strip().lower()
        clean = sanitize_header_value(source)
        if not clean:
            return self
        bucket = self._directives.setdefault(key, [])
        if clean not in bucket:
            bucket.append(clean)
        return self

    def build(self) -> str:
        parts: list[str] = []
        for name in sorted(self._directives.keys()):
            sources = self._directives[name]
            parts.append(f"{name} {' '.join(sources)}" if sources else name)
        return "; ".join(parts)


class CorsHeaderPolicy:
    """Generates consistent CORS response headers from explicit origin and method allowlists."""

    def __init__(
        self,
        allowed_origins: Iterable[str],
        allowed_methods: Iterable[str] = ("GET", "POST", "OPTIONS"),
        allow_credentials: bool = False,
        max_age_s: int = 600,
    ) -> None:
        self.allowed_origins = {sanitize_header_value(o) for o in allowed_origins}
        self.allowed_methods = [m.upper().strip() for m in allowed_methods]
        self.allow_credentials = bool(allow_credentials)
        self.max_age_s = max(0, int(max_age_s))

    def apply(self, headers: ResponseHeaders, origin: str | None) -> bool:
        if not origin:
            return False
        clean_origin = sanitize_header_value(origin)
        if "*" not in self.allowed_origins and clean_origin not in self.allowed_origins:
            return False
        headers.set("Access-Control-Allow-Origin", "*" if "*" in self.allowed_origins and not self.allow_credentials else clean_origin)
        headers.set("Access-Control-Allow-Methods", ", ".join(self.allowed_methods))
        headers.set("Access-Control-Max-Age", str(self.max_age_s))
        if self.allow_credentials:
            headers.set("Access-Control-Allow-Credentials", "true")
        headers.set("Vary", "Origin")
        return True


def strip_hop_by_hop_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Remove RFC 9110 hop-by-hop headers before proxying responses upstream."""
    hop_by_hop = {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
    return {k: v for k, v in headers.items() if k.lower() not in hop_by_hop}


def format_link_header(entries: Iterable[tuple[str, str]]) -> str:
    """Serialize `(url, rel)` tuples into an RFC 8288 `Link` header string."""
    parts = [f'<{sanitize_header_value(url)}>; rel="{sanitize_header_value(rel)}"' for url, rel in entries]
    return ", ".join(parts)
''',
    "micro-swe/js/052-markdown-link-scheme": r'''

function normalizeWhitespaceUrl(url) {
  return stripControlChars(String(url || "")).replace(/\s+/g, " ").trim();
}

function addQueryToUrl(rawUrl, params) {
  const safe = sanitizeHref(rawUrl);
  if (!safe) return null;
  if (isRelativeUrl(safe)) {
    const [base, hash = ""] = safe.split("#");
    const sep = base.includes("?") ? "&" : "?";
    const qs = Object.entries(params)
      .filter(([, v]) => v !== undefined && v !== null)
      .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`)
      .join("&");
    return `${base}${qs ? sep + qs : ""}${hash ? "#" + hash : ""}`;
  }
  const parsed = new URL(safe);
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null) continue;
    parsed.searchParams.set(k, String(v));
  }
  return parsed.toString();
}

function stripTrackingParams(rawUrl, trackingKeys = ["utm_source", "utm_medium", "utm_campaign", "fbclid", "gclid"]) {
  const safe = sanitizeHref(rawUrl, { allowedSchemes: ["http:", "https:"] });
  if (!safe || isRelativeUrl(safe)) return safe;
  try {
    const parsed = new URL(safe);
    for (const key of trackingKeys) {
      parsed.searchParams.delete(key);
    }
    return parsed.toString();
  } catch {
    return null;
  }
}

function extractMarkdownLinks(markdown) {
  const results = [];
  const regex = /\[([^\]]+)\]\(([^)]+)\)/g;
  let match;
  while ((match = regex.exec(String(markdown))) !== null) {
    results.push({ label: match[1], rawUrl: match[2], safeUrl: sanitizeHref(match[2]) });
  }
  return results;
}

class AnchorRenderer {
  constructor(policy = new LinkPolicy()) {
    this.policy = policy;
    this.stats = { rendered: 0, stripped: 0, external: 0 };
  }

  render(label, rawUrl, baseOrigin = null) {
    const safe = this.policy.sanitize(rawUrl);
    if (!safe) {
      this.stats.stripped += 1;
      return `<span>${escapeHtmlAttr(label)}</span>`;
    }
    this.stats.rendered += 1;
    const isExt = baseOrigin && !isRelativeUrl(safe) && !isSameOrigin(baseOrigin, safe);
    if (isExt) this.stats.external += 1;
    return renderSafeAnchor(label, safe, { external: Boolean(isExt) });
  }

  resetStats() {
    this.stats = { rendered: 0, stripped: 0, external: 0 };
  }
}

function isMailtoUrl(rawUrl) {
  const safe = sanitizeHref(rawUrl, { allowedSchemes: ["mailto:"] });
  return Boolean(safe && safe.toLowerCase().startsWith("mailto:"));
}

function buildMailtoUrl(email, subject = "", body = "") {
  const cleanEmail = String(email || "").trim();
  if (!cleanEmail || !cleanEmail.includes("@")) return null;
  const params = [];
  if (subject) params.push(`subject=${encodeURIComponent(subject)}`);
  if (body) params.push(`body=${encodeURIComponent(body)}`);
  return `mailto:${cleanEmail}${params.length ? "?" + params.join("&") : ""}`;
}

function isExternalUrl(rawUrl, baseOrigin) {
  const safe = sanitizeHref(rawUrl);
  if (!safe || isRelativeUrl(safe)) return false;
  return !isSameOrigin(baseOrigin, safe);
}
''',
    "micro-swe/py/027-feature-flag-inherit": r'''

class FlagSnapshotDiff:
    """Compares two flag evaluation maps to highlight toggled keys during rollouts."""

    @staticmethod
    def compare(before: Mapping[str, bool], after: Mapping[str, bool]) -> dict[str, dict[str, bool | None]]:
        all_keys = sorted(set(before.keys()) | set(after.keys()))
        diff: dict[str, dict[str, bool | None]] = {}
        for key in all_keys:
            b = before.get(key)
            a = after.get(key)
            if b != a:
                diff[key] = {"before": b, "after": a}
        return diff

    @staticmethod
    def added(before: Mapping[str, bool], after: Mapping[str, bool]) -> list[str]:
        return sorted(set(after.keys()) - set(before.keys()))

    @staticmethod
    def removed(before: Mapping[str, bool], after: Mapping[str, bool]) -> list[str]:
        return sorted(set(before.keys()) - set(after.keys()))


class ScopedFlagClient:
    """Convenience client binding a fixed `EvaluationContext` to a `FlagEvaluator`."""

    def __init__(self, evaluator: FlagEvaluator, context: EvaluationContext) -> None:
        self._evaluator = evaluator
        self._context = context

    def enabled(self, key: str) -> bool:
        return self._evaluator.is_enabled(key, self._context)

    def disabled(self, key: str) -> bool:
        return not self.enabled(key)

    def with_user(self, user_id: str) -> ScopedFlagClient:
        updated = EvaluationContext(
            env=self._context.env,
            group=self._context.group,
            user_id=user_id,
            tenant_id=self._context.tenant_id,
            attributes=dict(self._context.attributes),
        )
        return ScopedFlagClient(self._evaluator, updated)

    def with_group(self, group: str) -> ScopedFlagClient:
        updated = EvaluationContext(
            env=self._context.env,
            group=group,
            user_id=self._context.user_id,
            tenant_id=self._context.tenant_id,
            attributes=dict(self._context.attributes),
        )
        return ScopedFlagClient(self._evaluator, updated)

    def snapshot(self) -> dict[str, bool]:
        return self._evaluator.evaluate_all(self._context)


def summarize_rollout_distribution(flag_key: str, user_ids: Iterable[str], rollout_pct: int) -> dict[str, int]:
    """Count how many `user_ids` fall inside versus outside `rollout_pct`."""
    in_rollout = 0
    out_rollout = 0
    for uid in user_ids:
        if compute_rollout_bucket(flag_key, uid) < rollout_pct:
            in_rollout += 1
        else:
            out_rollout += 1
    return {"enabled": in_rollout, "disabled": out_rollout}


def validate_flag_registry(registry: FlagRegistry) -> list[str]:
    """Return human-readable warnings for flags with unusual or contradictory settings."""
    warnings: list[str] = []
    for key in registry.keys():
        flag = registry.get(key)
        assert flag is not None
        if not flag.default and flag.rollout_pct < 100:
            warnings.append(f"{key}: rollout_pct={flag.rollout_pct} has no effect while default=False")
        if not flag.description:
            warnings.append(f"{key}: missing description")
    return warnings
''',
    "micro-swe/py/028-tree-prune-empty": r'''

def flatten_categories(root: CategoryNode) -> list[dict[str, object]]:
    """Serialize the tree into flat rows carrying `parent_id` and `depth` metadata."""
    rows: list[dict[str, object]] = []

    def _visit(node: CategoryNode, parent_id: str | None, depth: int) -> None:
        rows.append(
            {
                "id": node.id,
                "name": node.name,
                "parent_id": parent_id,
                "depth": depth,
                "direct_items": len(node.items),
                "total_items": node.item_count_total(),
            }
        )
        for child in node.children:
            _visit(child, node.id, depth + 1)

    _visit(root, None, 0)
    return rows


def find_path_to_category(root: CategoryNode, category_id: str) -> list[CategoryNode] | None:
    """Return the root-to-node chain matching `category_id`, or None if absent."""
    trail: list[CategoryNode] = []

    def _dfs(node: CategoryNode) -> bool:
        trail.append(node)
        if node.id == category_id:
            return True
        for child in node.children:
            if _dfs(child):
                return True
        trail.pop()
        return False

    return trail if _dfs(root) else None


def find_category_for_item(root: CategoryNode, item_name: str) -> CategoryNode | None:
    """Locate the first category node that directly contains `item_name`."""
    for node in iter_categories(root):
        if item_name in node.items:
            return node
    return None


def rename_category(root: CategoryNode, category_id: str, new_name: str) -> bool:
    """Rename a category node in-place, returning True if found."""
    target = find_category(root, category_id)
    if target is None:
        return False
    target.name = new_name
    return True


def move_item(root: CategoryNode, item_name: str, target_category_id: str) -> bool:
    """Move `item_name` from its current category into `target_category_id`."""
    src = find_category_for_item(root, item_name)
    dst = find_category(root, target_category_id)
    if src is None or dst is None:
        return False
    src.items.remove(item_name)
    if item_name not in dst.items:
        dst.items.append(item_name)
    return True


def render_tree_ascii(root: CategoryNode) -> str:
    """Render an indented plain-text outline of the category hierarchy."""
    lines: list[str] = []

    def _emit(node: CategoryNode, prefix: str, is_last: bool) -> None:
        connector = "`-- " if is_last else "|-- "
        label = f"{node.name} ({node.item_count_total()})"
        lines.append(f"{prefix}{connector}{label}" if prefix else label)
        child_pref = prefix + ("    " if is_last else "|   ") if prefix else "  "
        for idx, child in enumerate(node.children):
            _emit(child, child_pref, idx == len(node.children) - 1)

    _emit(root, "", True)
    return "\n".join(lines)


def prune_to_depth(root: CategoryNode, max_depth: int) -> CategoryNode:
    """Return a cloned tree truncated at `max_depth` levels (root is depth 1)."""
    if max_depth <= 1:
        return CategoryNode(id=root.id, name=root.name, items=collect_all_items(root), children=[])
    return CategoryNode(
        id=root.id,
        name=root.name,
        items=list(root.items),
        children=[prune_to_depth(c, max_depth - 1) for c in root.children],
    )
''',
    "micro-swe/js/054-menu-breadcrumb-path": r'''

function flattenMenu(root) {
  const rows = [];
  function walk(node, parentId, depth) {
    rows.push({
      id: node.id,
      label: node.label,
      href: node.href || `/${node.id}`,
      parentId,
      depth,
      hasChildren: Boolean(node.children && node.children.length > 0),
    });
    for (const child of node.children || []) {
      walk(child, node.id, depth + 1);
    }
  }
  walk(root, null, 0);
  return rows;
}

function findNodeByHref(root, href) {
  const target = String(href || "").replace(/\/+$/, "") || "/";
  const current = String(root.href || `/${root.id}`).replace(/\/+$/, "") || "/";
  if (current === target) return root;
  for (const child of root.children || []) {
    const hit = findNodeByHref(child, target);
    if (hit) return hit;
  }
  return null;
}

function searchNodes(root, query) {
  const needle = String(query || "").trim().toLowerCase();
  if (!needle) return [];
  const matches = [];
  function walk(node, trail) {
    const curTrail = [...trail, node.label];
    if (node.label.toLowerCase().includes(needle) || node.id.toLowerCase().includes(needle)) {
      matches.push({ id: node.id, label: node.label, trail: curTrail });
    }
    for (const child of node.children || []) {
      walk(child, curTrail);
    }
  }
  walk(root, []);
  return matches;
}

function cloneTree(node) {
  return {
    ...node,
    children: (node.children || []).map(cloneTree),
  };
}

function sortTreeByLabel(node) {
  const children = (node.children || [])
    .map(sortTreeByLabel)
    .sort((a, b) => a.label.localeCompare(b.label));
  return { ...node, children };
}

function mergeMenuTrees(primary, secondary) {
  const merged = cloneTree(primary);
  const byId = new Map((merged.children || []).map((c) => [c.id, c]));
  for (const child of secondary.children || []) {
    if (byId.has(child.id)) {
      const idx = merged.children.findIndex((c) => c.id === child.id);
      merged.children[idx] = mergeMenuTrees(byId.get(child.id), child);
    } else {
      merged.children.push(cloneTree(child));
    }
  }
  return merged;
}

function validateUniqueIds(root) {
  const seen = new Set();
  const duplicates = [];
  function walk(node) {
    if (seen.has(node.id)) {
      duplicates.push(node.id);
    } else {
      seen.add(node.id);
    }
    for (const child of node.children || []) {
      walk(child);
    }
  }
  walk(root);
  return duplicates;
}

function getAncestorsMap(root) {
  const map = {};
  function walk(node, ancestors) {
    map[node.id] = [...ancestors];
    const next = [...ancestors, node.id];
    for (const child of node.children || []) {
      walk(child, next);
    }
  }
  walk(root, []);
  return map;
}

function pruneMenuDepth(node, maxDepth) {
  if (maxDepth <= 1) {
    return { ...node, children: [] };
  }
  return {
    ...node,
    children: (node.children || []).map((c) => pruneMenuDepth(c, maxDepth - 1)),
  };
}

function renderMenuOutline(root, indent = 0) {
  const pad = "  ".repeat(indent);
  const lines = [`${pad}- ${root.label} (${root.href || `/${root.id}`})`];
  for (const child of root.children || []) {
    lines.push(...renderMenuOutline(child, indent + 1));
  }
  return indent === 0 ? lines.join("\n") : lines;
}

function buildSidebarSections(root) {
  return (root.children || []).map((section) => ({
    heading: section.label,
    id: section.id,
    items: (section.children || []).map((item) => ({
      id: item.id,
      label: item.label,
      href: item.href || `/${item.id}`,
      badge: item.badge || null,
    })),
  }));
}

function findFirstLeaf(node) {
  const kids = node.children || [];
  if (kids.length === 0) return node;
  return findFirstLeaf(kids[0]);
}

function collectBadges(root) {
  const badges = [];
  function walk(node) {
    if (node.badge) badges.push({ id: node.id, badge: node.badge });
    for (const child of node.children || []) walk(child);
  }
  walk(root);
  return badges;
}
''',
    "micro-swe/py/031-etag-weak-match": r'''

def compute_weak_etag(payload: bytes, *, digest_len: int = 16) -> str:
    """Compute a deterministic weak ETag from raw response bytes."""
    import hashlib

    digest = hashlib.sha256(payload).hexdigest()[:digest_len]
    return format_weak_etag(digest)


def compute_strong_etag(payload: bytes, *, digest_len: int = 16) -> str:
    """Compute a deterministic strong ETag from raw response bytes."""
    import hashlib

    digest = hashlib.sha256(payload).hexdigest()[:digest_len]
    return format_strong_etag(digest)


def parse_etag_list(header: str | None) -> list[EntityTag]:
    """Parse all valid `EntityTag` values from a comma-separated header."""
    if not header:
        return []
    parsed: list[EntityTag] = []
    for raw in split_etag_list(header):
        tag = parse_etag(raw)
        if tag is not None:
            parsed.append(tag)
    return parsed


def format_etag_list(tags: list[EntityTag]) -> str:
    return ", ".join(tag.format() for tag in tags)


def is_wildcard_header(header: str | None) -> bool:
    if not header:
        return False
    return "*" in split_etag_list(header)


def build_cache_headers(
    etag: str,
    *,
    max_age: int = 300,
    public: bool = True,
    vary: tuple[str, ...] = ("Accept-Encoding",),
) -> dict[str, str]:
    """Construct standard HTTP caching headers paired with `etag`."""
    visibility = "public" if public else "private"
    headers = {
        "ETag": etag,
        "Cache-Control": f"{visibility}, max-age={max(0, int(max_age))}",
    }
    if vary:
        headers["Vary"] = ", ".join(vary)
    return headers


class ConditionalRequestDispatcher:
    """Evaluates HTTP GET/HEAD/PUT/DELETE preconditions against stored resource ETags."""

    def __init__(self, cache: ConditionalCache) -> None:
        self._cache = cache
        self.not_modified_hits = 0
        self.precondition_failures = 0

    def handle_get(self, key: str, headers: Mapping[str, str] | None = None) -> tuple[int, bytes | None, dict[str, str]]:
        status, body, etag = self._cache.get(key, headers=headers)
        if status == 404:
            return 404, None, {}
        resp_headers = build_cache_headers(etag or "")
        if status == 304:
            self.not_modified_hits += 1
            return 304, None, resp_headers
        return 200, body, resp_headers

    def handle_put(self, key: str, body: bytes, headers: Mapping[str, str] | None = None) -> tuple[int, dict[str, str]]:
        new_etag = compute_strong_etag(body)
        status = self._cache.put(key, body, new_etag, headers=headers)
        if status == 412:
            self.precondition_failures += 1
            return 412, {}
        return status, {"ETag": new_etag}

    def stats(self) -> dict[str, int]:
        return {
            "resources": len(self._cache.keys()),
            "not_modified_hits": self.not_modified_hits,
            "precondition_failures": self.precondition_failures,
        }


def compare_etags(left_raw: str, right_raw: str, *, weak: bool = True) -> bool:
    """Compare two raw ETag strings under RFC 9110 weak or strong comparison rules."""
    left = parse_etag(left_raw)
    right = parse_etag(right_raw)
    if left is None or right is None:
        return False
    return left.weak_equals(right) if weak else left.strong_equals(right)
''',
    "micro-swe/py/032-content-range-parse": r'''

def merge_adjacent_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Coalesce overlapping and immediately adjacent inclusive byte intervals."""
    if not spans:
        return []
    ordered = sorted((int(s), int(e)) for s, e in spans if s <= e)
    if not ordered:
        return []
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def format_range_request(start: int, end: int | None = None, unit: str = "bytes") -> str:
    """Build an outbound `Range` request header for resumable downloads."""
    if start < 0:
        raise ContentRangeError(f"Range start must be non-negative: {start}")
    if end is None:
        return f"{unit}={start}-"
    if end < start:
        raise ContentRangeError(f"Range end {end} < start {start}")
    return f"{unit}={start}-{end}"


def plan_next_ranges(
    missing: list[tuple[int, int]],
    *,
    chunk_size: int = 65536,
    max_requests: int = 8,
) -> list[tuple[int, int]]:
    """Split missing spans into bounded fetch ranges suitable for parallel HTTP GETs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    planned: list[tuple[int, int]] = []
    for start, end in missing:
        cursor = start
        while cursor <= end:
            part_end = min(cursor + chunk_size - 1, end)
            planned.append((cursor, part_end))
            if len(planned) >= max_requests:
                return planned
            cursor = part_end + 1
    return planned


def completion_percentage(buf: ResumableBuffer) -> float:
    """Return `[0.0, 100.0]` percentage of received bytes when total size is known."""
    if buf.expected_size is None:
        return 0.0
    if buf.expected_size == 0:
        return 100.0
    received = sum(e - s + 1 for s, e in buf.received_spans())
    return min(100.0, (received / float(buf.expected_size)) * 100.0)


def validate_chunk_consistency(ranges: list[ContentRange]) -> bool:
    """Return True when all ranges agree on unit and known complete length."""
    if not ranges:
        return True
    unit = ranges[0].unit
    known_totals = {r.complete_length for r in ranges if r.complete_length is not None}
    if any(r.unit != unit for r in ranges):
        return False
    return len(known_totals) <= 1


def split_payload_for_ranges(payload: bytes, chunk_size: int) -> list[tuple[str, bytes]]:
    """Slice `payload` into `(Content-Range, chunk)` tuples for simulated 206 servers."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    total = len(payload)
    out: list[tuple[str, bytes]] = []
    for start in range(0, total, chunk_size):
        chunk = payload[start : start + chunk_size]
        end = start + len(chunk) - 1
        out.append((build_content_range(start, end, total), chunk))
    return out
''',
    "micro-swe/js/056-query-string-encode": r'''

function mergeQueryStrings(baseQuery, extraQuery, options = {}) {
  const merged = { ...parseQuery(baseQuery), ...parseQuery(extraQuery) };
  return encodeQuery(merged, options);
}

function getQueryParam(url, key, fallback = null) {
  const idx = url.indexOf("?");
  if (idx === -1) return fallback;
  const raw = url.slice(idx + 1).split("#")[0];
  const parsed = parseQuery(raw);
  return Object.prototype.hasOwnProperty.call(parsed, key) ? parsed[key] : fallback;
}

function getQueryList(url, key) {
  const val = getQueryParam(url, key, null);
  if (val === null) return [];
  return Array.isArray(val) ? val : [val];
}

function pickQueryParams(params, allowedKeys) {
  const allow = new Set(allowedKeys);
  const out = {};
  for (const [k, v] of Object.entries(params || {})) {
    if (allow.has(k)) out[k] = v;
  }
  return out;
}

function omitQueryParams(params, blockedKeys) {
  const block = new Set(blockedKeys);
  const out = {};
  for (const [k, v] of Object.entries(params || {})) {
    if (!block.has(k)) out[k] = v;
  }
  return out;
}

function canonicalizeUrl(rawUrl, options = {}) {
  const { ignoredParams = [], trailingSlash = false } = options;
  const builder = new UrlBuilder(rawUrl);
  for (const key of ignoredParams) {
    builder.removeParam(key);
  }
  if (!trailingSlash && builder._path.length > 1) {
    builder._path = builder._path.replace(/\/+$/, "");
  }
  return builder.build({ sort: true });
}

function buildPaginationUrls(baseUrl, page, pageSize, totalItems) {
  const totalPages = totalItems > 0 ? Math.ceil(totalItems / pageSize) : 0;
  const safePage = Math.max(1, page);
  const makeUrl = (p) => appendQuery(baseUrl, { page: p, pageSize });
  return {
    self: makeUrl(safePage),
    first: totalPages > 0 ? makeUrl(1) : null,
    last: totalPages > 0 ? makeUrl(totalPages) : null,
    prev: safePage > 1 && totalPages > 0 ? makeUrl(safePage - 1) : null,
    next: safePage < totalPages ? makeUrl(safePage + 1) : null,
    totalPages,
  };
}

class RouteTemplate {
  constructor(pattern) {
    this.pattern = String(pattern || "/");
    this.paramNames = [];
    const regexBody = this.pattern.replace(/:([A-Za-z_][A-Za-z0-9_]*)/g, (_m, name) => {
      this.paramNames.push(name);
      return "([^/]+)";
    });
    this._regex = new RegExp(`^${regexBody}$`);
  }

  expand(values = {}, query = {}) {
    let path = this.pattern;
    for (const name of this.paramNames) {
      if (!Object.prototype.hasOwnProperty.call(values, name)) {
        throw new Error(`Missing route parameter: ${name}`);
      }
      path = path.replace(`:${name}`, encodeURIComponent(String(values[name])));
    }
    const qs = encodeQuery(query, { sort: true });
    return qs ? `${path}?${qs}` : path;
  }

  match(pathname) {
    const clean = String(pathname || "").split("?")[0].split("#")[0];
    const m = this._regex.exec(clean);
    if (!m) return null;
    const params = {};
    this.paramNames.forEach((name, idx) => {
      params[name] = decodeURIComponent(m[idx + 1]);
    });
    return params;
  }
}

function buildSearchUrl(origin, queryText, filters = {}) {
  return new UrlBuilder(origin)
    .path("search")
    .param("q", queryText)
    .params(filters)
    .build({ sort: true });
}

function encodeFormData(obj) {
  return encodeQuery(obj, { sort: false }).replace(/%20/g, "+");
}

function parseFormData(raw) {
  const normalized = String(raw || "").replace(/\+/g, "%20");
  return parseQuery(normalized);
}

function buildAbsoluteRedirect(origin, path, params = {}) {
  const builder = new UrlBuilder(origin).path(path).params(params);
  return builder.build({ sort: true });
}

function isRelativePath(target) {
  if (typeof target !== "string") return false;
  return target.startsWith("/") && !target.startsWith("//");
}

function sanitizeRedirectPath(target, fallback = "/") {
  if (!isRelativePath(target)) return fallback;
  if (/[\r\n\t\\]/.test(target)) return fallback;
  return target;
}

class QueryDiff {
  static compare(beforeQuery, afterQuery) {
    const left = parseQuery(beforeQuery);
    const right = parseQuery(afterQuery);
    const keys = new Set([...Object.keys(left), ...Object.keys(right)]);
    const added = {};
    const removed = {};
    const changed = {};
    for (const key of keys) {
      const hasL = Object.prototype.hasOwnProperty.call(left, key);
      const hasR = Object.prototype.hasOwnProperty.call(right, key);
      if (!hasL && hasR) added[key] = right[key];
      else if (hasL && !hasR) removed[key] = left[key];
      else if (JSON.stringify(left[key]) !== JSON.stringify(right[key])) {
        changed[key] = { before: left[key], after: right[key] };
      }
    }
    return { added, removed, changed };
  }
}
''',
    "micro-swe/py/035-duration-parser": r'''

def format_duration_verbose(seconds: float) -> str:
    """Format duration using full English unit words (e.g. `'1 hour, 2 minutes'`)."""
    if seconds < 0:
        raise DurationParseError("Cannot format negative duration")
    rem = int(round(seconds))
    if rem == 0:
        return "0 seconds"
    units = (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1))
    parts: list[str] = []
    for name, size in units:
        qty, rem = divmod(rem, size)
        if qty == 1:
            parts.append(f"1 {name}")
        elif qty > 1:
            parts.append(f"{qty} {name}s")
    return ", ".join(parts)


def parse_schedule_intervals(specs: list[str]) -> list[Duration]:
    """Parse a list of duration strings into `Duration` objects."""
    return [Duration(seconds=parse_duration(spec)) for spec in specs]


def split_duration_components(seconds: float) -> dict[str, int]:
    """Decompose `seconds` into integer days, hours, minutes, seconds, and milliseconds."""
    if seconds < 0:
        raise DurationParseError("Negative duration")
    total_ms = int(round(seconds * 1000.0))
    days, rem = divmod(total_ms, 86400 * 1000)
    hours, rem = divmod(rem, 3600 * 1000)
    minutes, rem = divmod(rem, 60 * 1000)
    secs, ms = divmod(rem, 1000)
    return {
        "days": days,
        "hours": hours,
        "minutes": minutes,
        "seconds": secs,
        "milliseconds": ms,
    }


def scale_duration(raw: str | float | int, factor: float) -> float:
    if factor < 0:
        raise DurationParseError("Scale factor must be non-negative")
    return parse_duration(raw) * float(factor)


def min_duration(*items: str | float | int) -> float:
    if not items:
        raise DurationParseError("Need at least one duration")
    return min(parse_duration(it) for it in items)


def max_duration(*items: str | float | int) -> float:
    if not items:
        raise DurationParseError("Need at least one duration")
    return max(parse_duration(it) for it in items)


def average_duration(items: list[str | float | int]) -> float:
    if not items:
        raise DurationParseError("Cannot average empty durations")
    return sum(parse_duration(it) for it in items) / float(len(items))


class RetrySchedule:
    """Computes bounded exponential backoff intervals defined via duration strings."""

    def __init__(self, initial: str = "200ms", max_delay: str = "30s", multiplier: float = 2.0, max_attempts: int = 5) -> None:
        self.initial_s = parse_duration(initial)
        self.max_delay_s = parse_duration(max_delay)
        self.multiplier = max(1.0, float(multiplier))
        self.max_attempts = max(1, int(max_attempts))

    def delay_for_attempt(self, attempt: int) -> float:
        idx = max(0, int(attempt) - 1)
        return min(self.max_delay_s, self.initial_s * (self.multiplier ** idx))

    def all_delays(self) -> list[float]:
        return [self.delay_for_attempt(i) for i in range(1, self.max_attempts + 1)]

    def total_wait_s(self) -> float:
        return sum(self.all_delays())

    def format_delays(self) -> list[str]:
        return [format_duration(d) for d in self.all_delays()]


def is_valid_duration(raw: object) -> bool:
    try:
        parse_duration(raw)  # type: ignore[arg-type]
        return True
    except DurationParseError:
        return False


def clamp_duration(raw: str | float | int, *, min_duration: str | float = "0s", max_duration: str | float = "1h") -> float:
    """Parse `raw` and clamp it within `[min_duration, max_duration]` seconds."""
    value = parse_duration(raw)
    lo = parse_duration(min_duration)
    hi = parse_duration(max_duration)
    if lo > hi:
        raise DurationParseError("min_duration cannot exceed max_duration")
    return max(lo, min(hi, value))


def format_stopwatch(seconds: float) -> str:
    """Format seconds as `HH:MM:SS` (or `MM:SS` when under one hour)."""
    if seconds < 0:
        raise DurationParseError("Negative duration")
    rem = int(round(seconds))
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
''',
    "micro-swe/py/036-schema-extra-keys": r'''

def schema_to_doc(schema: Mapping[str, FieldSpec], *, indent: int = 0) -> str:
    """Render a human-readable schema reference for CLI `--help` output."""
    pad = "  " * indent
    lines: list[str] = []
    for key, spec in schema.items():
        if isinstance(spec.expected_type, tuple):
            type_label = " | ".join(t.__name__ for t in spec.expected_type)
        else:
            type_label = spec.expected_type.__name__
        req_label = "required" if spec.required else "optional"
        extras: list[str] = []
        if spec.choices:
            extras.append(f"choices={list(spec.choices)!r}")
        if spec.min_value is not None:
            extras.append(f"min={spec.min_value}")
        if spec.max_value is not None:
            extras.append(f"max={spec.max_value}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        lines.append(f"{pad}- {key}: {type_label} [{req_label}]{suffix}")
        if spec.nested:
            lines.append(schema_to_doc(spec.nested, indent=indent + 1))
    return "\n".join(lines)


def diff_manifest_keys(data: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> dict[str, list[str]]:
    """Classify top-level keys into `missing`, `extra`, and `present` lists."""
    schema_keys = set(schema.keys())
    data_keys = set(data.keys())
    missing = sorted(k for k in schema_keys - data_keys if schema[k].required)
    extra = sorted(str(k) for k in data_keys - schema_keys)
    present = sorted(str(k) for k in data_keys & schema_keys)
    return {"missing": missing, "extra": extra, "present": present}


def strip_unknown_keys(data: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> dict[str, Any]:
    """Return a copy of `data` retaining only keys declared in `schema` recursively."""
    cleaned: dict[str, Any] = {}
    for key, spec in schema.items():
        if key not in data:
            continue
        val = data[key]
        if spec.nested is not None and isinstance(val, Mapping):
            cleaned[key] = strip_unknown_keys(val, spec.nested)
        else:
            cleaned[key] = val
    return cleaned


def apply_manifest_defaults(
    data: Mapping[str, Any],
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge default values into a manifest copy without overwriting explicit entries."""
    merged = dict(defaults)
    for k, v in data.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = apply_manifest_defaults(v, merged[k])
        else:
            merged[k] = v
    return merged


def collect_required_paths(schema: Mapping[str, FieldSpec], prefix: str = "") -> list[str]:
    """Return dot-separated paths for all required fields across nested schemas."""
    paths: list[str] = []
    for key, spec in schema.items():
        full = _join_path(prefix, key)
        if spec.required:
            paths.append(full)
        if spec.nested:
            paths.extend(collect_required_paths(spec.nested, prefix=full))
    return sorted(paths)


def validate_manifest_batch(
    manifests: list[Mapping[str, Any]],
    schema: Mapping[str, FieldSpec],
    *,
    strict: bool = True,
) -> dict[int, list[str]]:
    """Validate a list of manifests and return `{index: [formatted_issues...]}` for failing entries."""
    failures: dict[int, list[str]] = {}
    for idx, manifest in enumerate(manifests):
        issues = validate_object(manifest, schema, strict=strict)
        if issues:
            failures[idx] = summarize_issues(issues)
    return failures
''',
    "micro-swe/js/058-email-norm-alias": r'''

function parseDisplayAddress(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  const match = /^(?:"([^"]+)"|([^<]+?))\s*<([^>]+)>$/.exec(trimmed);
  if (!match) {
    return isValidEmail(trimmed) ? { name: "", email: trimmed } : null;
  }
  const name = (match[1] || match[2] || "").trim();
  const email = match[3].trim();
  if (!isValidEmail(email)) return null;
  return { name, email };
}

function formatDisplayAddress(name, email) {
  const cleanEmail = String(email || "").trim();
  if (!isValidEmail(cleanEmail)) {
    throw new TypeError(`Invalid email address: ${email}`);
  }
  const cleanName = String(name || "").trim();
  if (!cleanName) return cleanEmail;
  const safeName = /[,;<>"]/.test(cleanName) ? `"${cleanName.replace(/"/g, '\\"')}"` : cleanName;
  return `${safeName} <${cleanEmail}>`;
}

function deduplicateEmails(emails, options = {}) {
  const seen = new Set();
  const unique = [];
  for (const raw of emails) {
    if (!isValidEmail(raw)) continue;
    const norm = normalizeEmail(raw, options);
    if (seen.has(norm)) continue;
    seen.add(norm);
    unique.push(norm);
  }
  return unique;
}

function groupEmailsByDomain(emails) {
  const groups = {};
  for (const raw of emails) {
    if (!isValidEmail(raw)) continue;
    const norm = normalizeEmail(raw);
    const domain = extractDomain(norm);
    if (!groups[domain]) groups[domain] = [];
    groups[domain].push(norm);
  }
  for (const domain of Object.keys(groups)) {
    groups[domain].sort();
  }
  return groups;
}

function isDisposableDomain(raw, disposableList = ["mailinator.com", "tempmail.com", "10minutemail.com"]) {
  const domain = extractDomain(raw);
  if (!domain) return false;
  const block = new Set(disposableList.map((d) => d.toLowerCase()));
  if (block.has(domain)) return true;
  for (const bad of block) {
    if (domain.endsWith(`.${bad}`)) return true;
  }
  return false;
}

function parseAddressList(headerValue) {
  if (typeof headerValue !== "string" || !headerValue.trim()) return [];
  const entries = [];
  let buf = "";
  let inQuotes = false;
  for (let i = 0; i < headerValue.length; i += 1) {
    const ch = headerValue[i];
    if (ch === '"') inQuotes = !inQuotes;
    if (ch === "," && !inQuotes) {
      const parsed = parseDisplayAddress(buf);
      if (parsed) entries.push(parsed);
      buf = "";
    } else {
      buf += ch;
    }
  }
  if (buf.trim()) {
    const parsed = parseDisplayAddress(buf);
    if (parsed) entries.push(parsed);
  }
  return entries;
}

function suggestDomainTypo(raw, commonDomains = ["gmail.com", "outlook.com", "yahoo.com", "icloud.com"]) {
  const parts = splitEmail(raw);
  if (!parts) return null;
  const domain = parts.domain.toLowerCase();
  if (commonDomains.includes(domain)) return null;
  const typos = {
    "gmial.com": "gmail.com",
    "gamil.com": "gmail.com",
    "gmail.con": "gmail.com",
    "outlok.com": "outlook.com",
    "yaho.com": "yahoo.com",
    "iclod.com": "icloud.com",
  };
  const fixed = typos[domain];
  return fixed ? `${parts.local}@${fixed}` : null;
}

class ContactValidator {
  constructor(options = {}) {
    this.allowDisposable = Boolean(options.allowDisposable);
    this.stripPlusTag = Boolean(options.stripPlusTag);
    this.allowlist = options.allowedDomains ? new EmailAllowlist(options.allowedDomains) : null;
  }

  validate(raw) {
    if (!isValidEmail(raw)) {
      return { ok: false, reason: "invalid_syntax", normalized: null };
    }
    if (!this.allowDisposable && isDisposableDomain(raw)) {
      return { ok: false, reason: "disposable_domain", normalized: null };
    }
    if (this.allowlist && !this.allowlist.isPermitted(raw)) {
      return { ok: false, reason: "domain_not_allowed", normalized: null };
    }
    return {
      ok: true,
      reason: "ok",
      normalized: normalizeEmail(raw, { stripPlusTag: this.stripPlusTag }),
    };
  }

  validateMany(addresses) {
    const accepted = [];
    const rejected = [];
    for (const addr of addresses) {
      const res = this.validate(addr);
      if (res.ok) accepted.push(res.normalized);
      else rejected.push({ input: addr, reason: res.reason });
    }
    return { accepted, rejected };
  }
}

function sameMailbox(a, b, options = {}) {
  try {
    return normalizeEmail(a, options) === normalizeEmail(b, options);
  } catch {
    return false;
  }
}
''',
    "micro-swe/py/039-join-null-keys": r'''

def full_outer_join(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    left_key: str,
    right_key: str | None = None,
    *,
    right_prefix: str = "right_",
) -> list[dict[str, Any]]:
    """Perform a full outer join keeping unmatched rows from both sides."""
    rkey = left_key if right_key is None else right_key
    right_index = build_hash_index(right_rows, rkey, ignore_null=True)
    matched_right_keys: set[Any] = set()
    output: list[dict[str, Any]] = []
    for left in left_rows:
        key = left.get(left_key)
        matches = [] if key is None else right_index.get(key, ())
        if not matches:
            output.append(dict(left))
        else:
            matched_right_keys.add(key)
            for right in matches:
                output.append(_merge_record(left, right, right_prefix=right_prefix))
    for right in right_rows:
        rval = right.get(rkey)
        if rval is None or rval not in matched_right_keys:
            output.append(dict(right))
    return output


def cross_join(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    *,
    right_prefix: str = "right_",
) -> list[dict[str, Any]]:
    """Return the Cartesian product of `left_rows` and `right_rows`."""
    return [
        _merge_record(left, right, right_prefix=right_prefix)
        for left in left_rows
        for right in right_rows
    ]


def count_null_keys(rows: Iterable[Mapping[str, Any]], key_field: str) -> int:
    return sum(1 for row in rows if row.get(key_field) is None)


def distinct_keys(rows: Iterable[Mapping[str, Any]], key_field: str, *, include_null: bool = False) -> list[Any]:
    seen: list[Any] = []
    for row in rows:
        k = row.get(key_field)
        if k is None and not include_null:
            continue
        if k not in seen:
            seen.append(k)
    return seen


def validate_unique_key(rows: Sequence[Mapping[str, Any]], key_field: str) -> tuple[bool, list[Any]]:
    """Check whether all non-null values of `key_field` are unique across `rows`."""
    seen: set[Any] = set()
    duplicates: list[Any] = []
    for row in rows:
        k = row.get(key_field)
        if k is None:
            continue
        if k in seen and k not in duplicates:
            duplicates.append(k)
        seen.add(k)
    return (len(duplicates) == 0), duplicates


class QueryPipeline:
    """Composable in-memory table transformation pipeline built on join helpers."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self._rows: list[dict[str, Any]] = [dict(r) for r in rows]

    def where(self, predicate: Callable[[dict[str, Any]], bool]) -> QueryPipeline:
        return QueryPipeline([r for r in self._rows if predicate(r)])

    def select(self, fields: Sequence[str]) -> QueryPipeline:
        return QueryPipeline(project(self._rows, fields))

    def inner(
        self,
        other: Sequence[Mapping[str, Any]],
        left_key: str,
        right_key: str | None = None,
    ) -> QueryPipeline:
        return QueryPipeline(inner_join(self._rows, other, left_key, right_key))

    def left(
        self,
        other: Sequence[Mapping[str, Any]],
        left_key: str,
        right_key: str | None = None,
    ) -> QueryPipeline:
        return QueryPipeline(left_join(self._rows, other, left_key, right_key))

    def sort_by(self, field: str, *, reverse: bool = False) -> QueryPipeline:
        ordered = sorted(self._rows, key=lambda r: (r.get(field) is None, r.get(field)), reverse=reverse)
        return QueryPipeline(ordered)

    def limit(self, n: int) -> QueryPipeline:
        return QueryPipeline(self._rows[: max(0, int(n))])

    def to_list(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows]
''',
    "micro-swe/py/040-batch-flush-tail": r'''

class PartitionedBatchWriter:
    """Routes incoming records into independent per-partition `BatchWriter` instances."""

    def __init__(
        self,
        partition_fn: Callable[[Any], str],
        sink_factory: Callable[[str], Callable[[list[Any]], None]],
        *,
        batch_size: int = 100,
    ) -> None:
        self._partition_fn = partition_fn
        self._sink_factory = sink_factory
        self._batch_size = max(1, int(batch_size))
        self._writers: dict[str, BatchWriter] = {}

    def _writer_for(self, key: str) -> BatchWriter:
        writer = self._writers.get(key)
        if writer is None:
            writer = BatchWriter(self._sink_factory(key), batch_size=self._batch_size)
            self._writers[key] = writer
        return writer

    def write(self, item: Any) -> int:
        key = str(self._partition_fn(item))
        return self._writer_for(key).write(item)

    def write_many(self, items: Iterable[Any]) -> int:
        total = 0
        for item in items:
            total += self.write(item)
        return total

    def flush_all(self) -> int:
        return sum(writer.flush() for writer in self._writers.values())

    def close_all(self) -> int:
        return sum(writer.close() for writer in self._writers.values())

    def pending_by_partition(self) -> dict[str, int]:
        return {k: w.pending_count() for k, w in sorted(self._writers.items())}

    def partition_names(self) -> list[str]:
        return sorted(self._writers.keys())


class RetryingSink:
    """Wraps a downstream batch sink with bounded retry attempts on transient exceptions."""

    def __init__(self, target: Callable[[list[Any]], None], *, max_retries: int = 2) -> None:
        self._target = target
        self._max_retries = max(0, int(max_retries))
        self.attempts = 0
        self.failures = 0

    def __call__(self, batch: list[Any]) -> None:
        last_exc: Exception | None = None
        for _ in range(self._max_retries + 1):
            self.attempts += 1
            try:
                self._target(batch)
                return
            except Exception as exc:
                self.failures += 1
                last_exc = exc
        assert last_exc is not None
        raise last_exc


class FilteringBatchSink:
    """Drops empty or predicate-rejected records before forwarding batches downstream."""

    def __init__(
        self,
        downstream: Callable[[list[Any]], None],
        predicate: Callable[[Any], bool],
    ) -> None:
        self._downstream = downstream
        self._predicate = predicate
        self.dropped = 0
        self.forwarded = 0

    def __call__(self, batch: list[Any]) -> None:
        kept = [item for item in batch if self._predicate(item)]
        self.dropped += len(batch) - len(kept)
        if kept:
            self.forwarded += len(kept)
            self._downstream(kept)


def estimate_batch_count(total_items: int, batch_size: int) -> int:
    if total_items <= 0:
        return 0
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return (total_items + batch_size - 1) // batch_size
''',
    "micro-swe/js/060-csv-agg-missing": r'''

function computeVariance(rows, field, options = {}) {
  const { sample = false } = options;
  const vals = extractNumericSeries(rows, field);
  if (vals.length === 0 || (sample && vals.length < 2)) return null;
  const mean = vals.reduce((acc, v) => acc + v, 0) / vals.length;
  const sqSum = vals.reduce((acc, v) => acc + (v - mean) ** 2, 0);
  return sqSum / (sample ? vals.length - 1 : vals.length);
}

function computeStdDev(rows, field, options = {}) {
  const variance = computeVariance(rows, field, options);
  return variance === null ? null : Math.sqrt(variance);
}

function computeMedian(rows, field) {
  return computePercentile(rows, field, 50);
}

function filterRowsByRange(rows, field, minVal, maxVal) {
  return rows.filter((row) => {
    const val = row && row[field];
    return isValidNumber(val) && val >= minVal && val <= maxVal;
  });
}

function imputeMissingWithMean(rows, field) {
  const mean = computeMean(rows, field);
  if (mean === null) return rows.map((r) => ({ ...r }));
  return rows.map((row) => {
    const val = row && row[field];
    if (isValidNumber(val)) return { ...row };
    return { ...row, [field]: mean };
  });
}

function dropMissingRows(rows, fields) {
  return rows.filter((row) =>
    fields.every((field) => row && isValidNumber(row[field]))
  );
}

function computeMovingAverages(rows, field, windowSize) {
  if (!Number.isInteger(windowSize) || windowSize <= 0) {
    throw new RangeError("windowSize must be a positive integer");
  }
  const results = [];
  for (let i = 0; i < rows.length; i += 1) {
    const start = Math.max(0, i - windowSize + 1);
    const slice = rows.slice(start, i + 1);
    results.push(computeMean(slice, field));
  }
  return results;
}

function computeWeightedMean(rows, valueField, weightField) {
  let num = 0;
  let den = 0;
  for (const row of rows) {
    const v = row && row[valueField];
    const w = row && row[weightField];
    if (isValidNumber(v) && isValidNumber(w) && w > 0) {
      num += v * w;
      den += w;
    }
  }
  return den === 0 ? null : num / den;
}

function detectOutliersIQR(rows, field, multiplier = 1.5) {
  const q1 = computePercentile(rows, field, 25);
  const q3 = computePercentile(rows, field, 75);
  if (q1 === null || q3 === null) return [];
  const iqr = q3 - q1;
  const lo = q1 - multiplier * iqr;
  const hi = q3 + multiplier * iqr;
  return rows.filter((row) => {
    const val = row && row[field];
    return isValidNumber(val) && (val < lo || val > hi);
  });
}

function computeCoverageReport(rows, fields) {
  const report = {};
  const total = Array.isArray(rows) ? rows.length : 0;
  for (const field of fields) {
    const valid = total > 0 ? extractNumericSeries(rows, field).length : 0;
    report[field] = {
      totalRows: total,
      validCount: valid,
      missingCount: total - valid,
      completeness: total === 0 ? 0 : valid / total,
    };
  }
  return report;
}

function formatRollupTable(rollup) {
  const lines = ["group\tvalid\tmissing\tmean\tp95"];
  for (const key of Object.keys(rollup).sort()) {
    const s = rollup[key];
    const meanStr = s.mean === null ? "n/a" : s.mean.toFixed(2);
    const p95Str = s.p95 === null ? "n/a" : s.p95.toFixed(2);
    lines.push(`${key}\t${s.validCount}\t${s.missingCount}\t${meanStr}\t${p95Str}`);
  }
  return lines.join("\n");
}

function normalizeMinMax(rows, field) {
  const { min, max } = computeMinMax(rows, field);
  if (min === null || max === null) return rows.map((r) => ({ ...r }));
  const span = max - min;
  return rows.map((row) => {
    const val = row && row[field];
    if (!isValidNumber(val)) return { ...row };
    return { ...row, [field]: span === 0 ? 0 : (val - min) / span };
  });
}

function standardizeZScore(rows, field, options = {}) {
  const mean = computeMean(rows, field);
  const std = computeStdDev(rows, field, options);
  if (mean === null || std === null) return rows.map((r) => ({ ...r }));
  return rows.map((row) => {
    const val = row && row[field];
    if (!isValidNumber(val)) return { ...row };
    return { ...row, [field]: std === 0 ? 0 : (val - mean) / std };
  });
}

function summarizeMultipleFields(rows, fields) {
  const out = {};
  for (const field of fields) {
    out[field] = summarizeField(rows, field);
  }
  return out;
}

function computeDeltaSeries(rows, field) {
  const vals = extractNumericSeries(rows, field);
  const deltas = [];
  for (let i = 1; i < vals.length; i += 1) {
    deltas.push(vals[i] - vals[i - 1]);
  }
  return deltas;
}

function computeCumulativeSum(rows, field) {
  let running = 0;
  return rows.map((row) => {
    const val = row && row[field];
    if (isValidNumber(val)) {
      running += val;
    }
    return running;
  });
}
''',
})


def _apply_long_companion(task: MicroSWETask) -> MicroSWETask:
    extra = _LONG_COMPANIONS.get(task.id)
    if not extra:
        return task
    code = task.buggy_code.rstrip()
    if task.language == "javascript" and "\nmodule.exports = {" in code:
        head, tail = code.split("\nmodule.exports = {", 1)
        merged = f"{head}\n{extra.strip()}\n\nmodule.exports = {{{tail}\n"
    else:
        merged = f"{code}\n\n{extra.strip()}\n"
    return MicroSWETask(
        id=task.id,
        language=task.language,
        category=task.category,
        context_bucket=task.context_bucket,
        filename=task.filename,
        issue_title=task.issue_title,
        bug_report=task.bug_report,
        failing_traceback=task.failing_traceback,
        buggy_code=merged,
        reference_patch=task.reference_patch,
        public_test=task.public_test,
        hidden_tests=task.hidden_tests,
    )


MICRO_SWE_TASKS = tuple(_apply_long_companion(t) for t in MICRO_SWE_TASKS)
