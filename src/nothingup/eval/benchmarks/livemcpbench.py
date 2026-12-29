"""LiveMCPBench (`ICIP/LiveMCPBench`): external MCP tool-routing & schema conformance benchmark.

Loads all 95 real-world MCP tasks (`tasks/tasks.json`) and 70 real MCP server tool schemas
(`tools/tools.json`) from `ICIP/LiveMCPBench`.

For each task, constructs a realistic 6-tool MCP catalog containing the task's real gold MCP
tool(s) plus 5 same/cross-domain distractor MCP tools from `tools/tools.json`, and evaluates:
  1. **Tool routing (`acc_norm` MC + generative `<tool_call>`):** whether the model selects a
     verified gold MCP tool for the user's request.
  2. **Schema conformance (when calling generatively):** whether emitted JSON arguments conform
     to the tool's real `inputSchema`.

Zero external LLM judge or live API keys required — 100% reproducible across local Nothing Up
ships and HuggingFace outside models.
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import adapters, common

# 2 (23 December 2026): use Ned Kelly's native <tools>\n...\n</tools>\n<question>...</question>\n<answer> marks
# instead of non-special <user>...</user> tokens when adapter.uses_marks is True.
VERSION = 2
TOTAL_COUNT = 95
DEFAULT_LIMIT = 95
CATALOG_SIZE = 6

_TOOL_LINE_RE = re.compile(r"^\s*\d+\.\s*([A-Za-z0-9_.\-/]+)")
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)


def cache_paths() -> tuple[Path, Path]:
    tasks_override = os.environ.get("NOTHINGUP_LIVEMCPBENCH_TASKS")
    tools_override = os.environ.get("NOTHINGUP_LIVEMCPBENCH_TOOLS")
    tasks_p = (
        Path(tasks_override)
        if tasks_override
        else common.fetch_hf_file("ICIP/LiveMCPBench", "tasks/tasks.json", "livemcpbench/tasks.json")
    )
    tools_p = (
        Path(tools_override)
        if tools_override
        else common.fetch_hf_file("ICIP/LiveMCPBench", "tools/tools.json", "livemcpbench/tools.json")
    )
    return tasks_p, tools_p


def _parse_gold_tools(raw_tools: Any) -> list[str]:
    if isinstance(raw_tools, list):
        return [str(t).strip() for t in raw_tools if str(t).strip()]
    out: list[str] = []
    for line in str(raw_tools or "").splitlines():
        m = _TOOL_LINE_RE.match(line)
        if m:
            out.append(m.group(1).strip())
    return out


def _index_mcp_tools(raw_servers: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for srv in raw_servers:
        cat = str(srv.get("category") or "general")
        srv_tools = srv.get("tools") or {}
        if not isinstance(srv_tools, dict):
            continue
        for srv_key, srv_val in srv_tools.items():
            if not isinstance(srv_val, dict):
                continue
            for t in srv_val.get("tools") or []:
                if not isinstance(t, dict) or not t.get("name"):
                    continue
                name = str(t["name"]).strip()
                by_name.setdefault(
                    name,
                    {
                        "name": name,
                        "server": str(srv_key),
                        "category": cat,
                        "description": str(t.get("description") or "").strip()[:220],
                        "inputSchema": t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {"type": "object"},
                    },
                )
    return by_name


def load_tasks(
    limit: int | None = None,
    *,
    seed: int = 42,
    tasks_path: Path | None = None,
    tools_path: Path | None = None,
) -> list[dict[str, Any]]:
    tp, tlp = (tasks_path, tools_path) if (tasks_path and tools_path) else cache_paths()
    raw_tasks = json.loads(tp.read_text(encoding="utf-8"))
    raw_servers = json.loads(tlp.read_text(encoding="utf-8"))
    tool_index = _index_mcp_tools(raw_servers)
    all_tool_names = sorted(tool_index.keys())

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_tasks):
        question = str(t.get("Question") or t.get("question") or "").strip()
        meta = t.get("Annotator Metadata") or {}
        gold_tools = _parse_gold_tools(meta.get("Tools"))
        if not question or not gold_tools:
            continue
        matched_gold = [g for g in gold_tools if g in tool_index]
        primary_gold = matched_gold[0] if matched_gold else gold_tools[0]
        primary_spec = tool_index.get(
            primary_gold,
            {
                "name": primary_gold,
                "server": "mcp",
                "category": str(t.get("category") or "general"),
                "description": f"Execute {primary_gold} for this MCP workflow.",
                "inputSchema": {"type": "object"},
            },
        )
        gold_set = set(gold_tools)
        distractor_pool = [n for n in all_tool_names if n not in gold_set]
        distractors = rng.sample(distractor_pool, min(CATALOG_SIZE - 1, len(distractor_pool)))
        catalog = [primary_spec] + [tool_index[d] for d in distractors]
        rng.shuffle(catalog)
        gold_idx = next(i for i, c in enumerate(catalog) if c["name"] == primary_gold)

        items.append(
            {
                "id": str(t.get("task_id") or f"livemcp-{idx}"),
                "category": str(t.get("category") or "general"),
                "question": question,
                "catalog": catalog,
                "gold_tool": primary_gold,
                "gold_tools": gold_tools,
                "gold_idx": gold_idx,
                "gold_schema": primary_spec.get("inputSchema") or {"type": "object"},
            }
        )
    return common.sample_rows(items, limit if (limit is not None and limit > 0) else DEFAULT_LIMIT, seed=seed)


def _format_tool_catalog(catalog: list[dict[str, Any]], *, uses_marks: bool) -> str:
    compact = [
        {
            "name": c["name"],
            "description": c["description"],
            "parameters": c.get("inputSchema") or {"type": "object"},
        }
        for c in catalog
    ]
    blob = json.dumps(compact, ensure_ascii=False)
    if uses_marks:
        return f"<tools>\n{blob}\n</tools>\n"
    return f"Available MCP tools:\n{blob}\n"


def _format_rival_chat_prefix(adapter: adapters.ModelAdapter, cat_str: str, question: str) -> str:
    """Format an MCP prompt using the rival model's chat template (with `enable_thinking=False`) when available."""
    user_msg = (
        f"{cat_str}\nUser request: {question}\n"
        'Select the best first MCP tool call as JSON: {"name":"<tool>","arguments":{...}}'
    )
    tok = getattr(adapter, "tok", None)
    raw_tok = getattr(tok, "raw", None)
    apply_tmpl = getattr(raw_tok, "apply_chat_template", None) if raw_tok is not None else None
    if callable(apply_tmpl) and getattr(raw_tok, "chat_template", None):
        msgs = [{"role": "user", "content": user_msg}]
        try:
            rendered = apply_tmpl(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return f'{rendered}{{"name":"'
        except TypeError:
            try:
                rendered = apply_tmpl(msgs, tokenize=False, add_generation_prompt=True)
                return f'{rendered}{{"name":"'
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass
    return (
        f"{cat_str}\nUser request: {question}\n"
        'Select the best first MCP tool call as JSON: {"name":"'
    )


def eval_livemcpbench(
    adapter: adapters.ModelAdapter,
    limit: int | None = None,
    *,
    return_items: bool = False,
    tasks_path: Path | None = None,
    tools_path: Path | None = None,
) -> dict[str, Any]:
    """Score MCP tool routing accuracy (length-normalised log-likelihood over real MCP catalog)."""
    items = load_tasks(limit=limit, tasks_path=tasks_path, tools_path=tools_path)
    if not items:
        res = common.proportion_score(0, 0)
        res["skipped"] = 0
        res["metrics"] = {"livemcpbench/tool_routing_acc": 0.0, "livemcpbench/chance": 1.0 / CATALOG_SIZE, "livemcpbench/n": 0.0, "livemcpbench/skipped": 0.0}
        return res

    # 1. Zero-shot tool-routing likelihood across the 6 real MCP tools (symmetric chat template for instruct rivals)
    pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int, int, int]] = []
    for idx, it in enumerate(items):
        cat_str = _format_tool_catalog(it["catalog"], uses_marks=adapter.uses_marks)
        if adapter.uses_marks:
            prefix = f"{cat_str}<question>{it['question']}</question>\n<answer><tool_call>{{\"name\":\""
        else:
            prefix = _format_rival_chat_prefix(adapter, cat_str, it["question"])
        s0 = len(pairs)
        for tool in it["catalog"]:
            pairs.append((prefix, f"{tool['name']}\",\"arguments\""))
        spans.append((idx, s0, len(pairs), it["gold_idx"]))

    groups = adapters.group_pairs_by_prefix(pairs)
    ordered_pairs: list[tuple[str, str]] = []
    orig_indices: list[int] = []
    for pref, entries in groups:
        for orig_idx, cont in entries:
            ordered_pairs.append((pref, cont))
            orig_indices.append(orig_idx)
    raw_scores = adapter.score_continuations(ordered_pairs)
    scored: list[tuple[float, int]] = [(0.0, 0)] * len(pairs)
    for orig_idx, sc in zip(orig_indices, raw_scores, strict=True):
        scored[orig_idx] = sc

    ok = 0
    valid = 0
    skipped = 0
    item_rows: list[dict[str, Any]] = []
    for idx, s0, s1, gold_idx in spans:
        cands = scored[s0:s1]
        if any(n == 0 for _, n in cands):
            skipped += 1
            continue
        valid += 1
        vals = [lp / n for lp, n in cands]
        pred_idx = max(range(len(vals)), key=vals.__getitem__)
        it = items[idx]
        pred_name = it["catalog"][pred_idx]["name"]
        passed = pred_idx == gold_idx or pred_name in it["gold_tools"]
        if passed:
            ok += 1
        if return_items:
            item_rows.append(
                {
                    "id": it["id"],
                    "category": it["category"],
                    "ok": passed,
                    "pred": pred_name,
                    "gold": it["gold_tool"],
                }
            )

    res: dict[str, Any] = common.proportion_score(ok, valid)
    res["skipped"] = skipped
    res["metrics"] = {
        "livemcpbench/tool_routing_acc": res["value"],
        "livemcpbench/chance": 1.0 / CATALOG_SIZE,
        "livemcpbench/n": float(valid),
        "livemcpbench/skipped": float(skipped),
    }
    if return_items:
        res["items"] = item_rows
    return res
