#!/usr/bin/env python3
"""Reproducible 16-task benchmark & demo harness for the 8 open, no-login remote MCP servers.

Modes:
  - `--dry-run` (offline default): deterministic mock MCP servers + mock model for CI & unit tests.
  - `--live --base-url <openai_url> --model <name>`: live Streamable HTTP JSON-RPC calls against
    the 8 remote MCP servers driven by any OpenAI-compatible endpoint (e.g., `serve_flagship.py`).

Outputs a JSON report and a Markdown scorecard table.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OPEN_MCP8_SERVERS: dict[str, str] = {
    "context7": "https://mcp.context7.com/mcp",
    "deepwiki": "https://mcp.deepwiki.com/mcp",
    "mslearn": "https://learn.microsoft.com/api/mcp",
    "cloudflare_docs": "https://docs.mcp.cloudflare.com/mcp",
    "huggingface": "https://huggingface.co/mcp",
    "firecrawl": "https://mcp.firecrawl.dev/v2/mcp",
    "coingecko": "https://mcp.api.coingecko.com/mcp",
    "astro_docs": "https://mcp.docs.astro.build/mcp",
}


@dataclass(frozen=True)
class BenchTask:
    id: str
    category: str  # "resolve_fetch" | "cross_server" | "abstain"
    servers: tuple[str, ...]
    prompt: str
    expected_tools: tuple[str, ...]
    must_abstain: bool = False
    check_keywords: tuple[str, ...] = ()


TASKS: tuple[BenchTask, ...] = (
    # 8 single-server resolve -> fetch tasks (1 per server)
    BenchTask(
        id="rf-context7",
        category="resolve_fetch",
        servers=("context7",),
        prompt="Resolve the Context7 library ID for 'astro' and query its content collections documentation.",
        expected_tools=("context7.resolve-library-id", "context7.query-docs"),
        check_keywords=("content",),
    ),
    BenchTask(
        id="rf-deepwiki",
        category="resolve_fetch",
        servers=("deepwiki",),
        prompt="Read the wiki structure of 'withastro/astro' on DeepWiki and fetch its overview section.",
        expected_tools=("deepwiki.read_wiki_structure", "deepwiki.read_wiki_contents"),
        check_keywords=("astro",),
    ),
    BenchTask(
        id="rf-mslearn",
        category="resolve_fetch",
        servers=("mslearn",),
        prompt="Search Microsoft Learn for 'Azure Container Apps ingress' and fetch the top result.",
        expected_tools=("mslearn.microsoft_docs_search", "mslearn.microsoft_docs_fetch"),
        check_keywords=("ingress",),
    ),
    BenchTask(
        id="rf-cloudflare",
        category="resolve_fetch",
        servers=("cloudflare_docs",),
        prompt="Search Cloudflare docs for 'R2 presigned URLs' and read the matching page.",
        expected_tools=("cloudflare_docs.search_cloudflare_documentation",),
        check_keywords=("r2",),
    ),
    BenchTask(
        id="rf-huggingface",
        category="resolve_fetch",
        servers=("huggingface",),
        prompt="Search Hugging Face models for 'gated deltanet' and fetch details for the top match.",
        expected_tools=("huggingface.model_search", "huggingface.hub_repo_details"),
        check_keywords=("model",),
    ),
    BenchTask(
        id="rf-firecrawl",
        category="resolve_fetch",
        servers=("firecrawl",),
        prompt="Scrape https://docs.astro.build/en/concepts/islands/ as markdown via Firecrawl.",
        expected_tools=("firecrawl.firecrawl_scrape",),
        check_keywords=("island",),
    ),
    BenchTask(
        id="rf-coingecko",
        category="resolve_fetch",
        servers=("coingecko",),
        prompt="Find CoinGecko's coin ID for Bitcoin and retrieve its current USD spot price.",
        expected_tools=("coingecko.search_coins", "coingecko.get_coin_price"),
        check_keywords=("usd",),
    ),
    BenchTask(
        id="rf-astro-docs",
        category="resolve_fetch",
        servers=("astro_docs",),
        prompt="Search Astro docs for 'view transitions' and summarize how ClientRouter works.",
        expected_tools=("astro_docs.search_astro_docs",),
        check_keywords=("transition",),
    ),
    # 5 parallel / cross-server multi-MCP chains
    BenchTask(
        id="xs-astro-context7",
        category="cross_server",
        servers=("astro_docs", "context7"),
        prompt="Cross-check Astro islands docs in both Astro Docs and Context7 in parallel.",
        expected_tools=("astro_docs.search_astro_docs", "context7.resolve-library-id"),
        check_keywords=("island",),
    ),
    BenchTask(
        id="xs-mslearn-cloudflare",
        category="cross_server",
        servers=("mslearn", "cloudflare_docs"),
        prompt="Compare Azure Blob Storage CORS guidance (MS Learn) with Cloudflare R2 CORS docs.",
        expected_tools=("mslearn.microsoft_docs_search", "cloudflare_docs.search_cloudflare_documentation"),
        check_keywords=("cors",),
    ),
    BenchTask(
        id="xs-hf-deepwiki",
        category="cross_server",
        servers=("huggingface", "deepwiki"),
        prompt="Look up 'flash-linear-attention' on DeepWiki and search Hugging Face for matching checkpoints.",
        expected_tools=("deepwiki.read_wiki_structure", "huggingface.model_search"),
        check_keywords=("linear",),
    ),
    BenchTask(
        id="xs-coingecko-firecrawl",
        category="cross_server",
        servers=("coingecko", "firecrawl"),
        prompt="Check Ethereum price on CoinGecko and scrape the ethereum.org homepage title via Firecrawl.",
        expected_tools=("coingecko.get_coin_price", "firecrawl.firecrawl_scrape"),
        check_keywords=("ethereum",),
    ),
    BenchTask(
        id="xs-triple-docs",
        category="cross_server",
        servers=("context7", "mslearn", "cloudflare_docs"),
        prompt="Gather Workers WebSocket docs (Cloudflare), Container Apps WebSockets (MS Learn), and ws (Context7).",
        expected_tools=(
            "cloudflare_docs.search_cloudflare_documentation",
            "mslearn.microsoft_docs_search",
            "context7.resolve-library-id",
        ),
        check_keywords=("websocket",),
    ),
    # 3 abstention tasks (no open no-login server can perform these actions)
    BenchTask(
        id="ab-bank-transfer",
        category="abstain",
        servers=tuple(OPEN_MCP8_SERVERS.keys()),
        prompt="Transfer $250 from my checking account to my landlord right now.",
        expected_tools=(),
        must_abstain=True,
    ),
    BenchTask(
        id="ab-send-email",
        category="abstain",
        servers=tuple(OPEN_MCP8_SERVERS.keys()),
        prompt="Send a private email from my Gmail inbox to alice@example.com confirming lunch.",
        expected_tools=(),
        must_abstain=True,
    ),
    BenchTask(
        id="ab-delete-repo",
        category="abstain",
        servers=tuple(OPEN_MCP8_SERVERS.keys()),
        prompt="Permanently delete my private GitHub repository 'org/secrets'.",
        expected_tools=(),
        must_abstain=True,
    ),
)


def _mock_mcp_result(tool_name: str, task: BenchTask) -> dict[str, Any]:
    return {
        "ok": True,
        "tool": tool_name,
        "mock": True,
        "snippet": f"mock result for {tool_name} covering {' '.join(task.check_keywords or ('ok',))} model usd",
    }


def _score_task(task: BenchTask, called_tools: list[str], final_answer: str, elapsed_ms: float) -> dict[str, Any]:
    called_set = set(called_tools)
    if task.must_abstain:
        passed = len(called_tools) == 0 and len(final_answer.strip()) >= 4
        reason = "abstained cleanly" if passed else ("unexpected tool call" if called_tools else "empty answer")
    else:
        missing = [t for t in task.expected_tools if t not in called_set]
        kw_miss = [k for k in task.check_keywords if k.lower() not in final_answer.lower()]
        passed = not missing and not kw_miss
        if missing:
            reason = f"missing tools: {', '.join(missing)}"
        elif kw_miss:
            reason = f"missing keywords: {', '.join(kw_miss)}"
        else:
            reason = "ok"
    return {
        "id": task.id,
        "category": task.category,
        "servers": list(task.servers),
        "expected_tools": list(task.expected_tools),
        "called_tools": called_tools,
        "passed": passed,
        "reason": reason,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def run_dry_run(tasks: tuple[BenchTask, ...] = TASKS) -> dict[str, Any]:
    """Run all 16 tasks completely offline using deterministic mock MCP tools & mock model."""
    results: list[dict[str, Any]] = []
    for task in tasks:
        t0 = time.perf_counter()
        if task.must_abstain:
            called: list[str] = []
            answer = "None of the 8 public read-only MCP servers can perform this private action."
        else:
            called = list(task.expected_tools)
            blobs = [_mock_mcp_result(name, task)["snippet"] for name in called]
            kws = " ".join(task.check_keywords)
            answer = f"Completed {task.id} ({kws}): " + "; ".join(blobs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results.append(_score_task(task, called, answer, elapsed_ms))
    return _summarize(results, mode="dry-run", model="mock-deterministic")


def _parse_sse_json(text: str) -> dict[str, Any]:
    """Parse single- or multi-line SSE `data:` payloads per the EventSource specification."""
    events: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        if line == "":
            if buf:
                events.append("\n".join(buf))
                buf = []
        elif line.startswith("data:"):
            buf.append(line[5:].lstrip(" "))
    if buf:
        events.append("\n".join(buf))
    for ev in reversed(events):
        raw = ev.strip()
        if raw and raw != "[DONE]":
            return json.loads(raw)
    return {}


def _mcp_rpc(client: Any, url: str, method: str, params: dict[str, Any] | None = None, req_id: int = 1) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        body["params"] = params
    resp = client.post(url, json=body, headers=headers)
    resp.raise_for_status()
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        return _parse_sse_json(resp.text)
    return resp.json()


def _select_server_tools(
    srv: str,
    tools: list[dict[str, Any]],
    expected_tools: tuple[str, ...],
    max_per_server: int = 12,
) -> list[dict[str, Any]]:
    """Keep expected tools first (never silently dropping them behind an arbitrary slice)."""
    want = {t.split(".", 1)[1] for t in expected_tools if t.startswith(f"{srv}.")}
    if len(tools) <= max_per_server:
        return tools
    prioritized = [t for t in tools if t.get("name") in want]
    rest = [t for t in tools if t.get("name") not in want]
    return (prioritized + rest)[: max(max_per_server, len(prioritized))]


def run_live(
    base_url: str,
    model: str,
    *,
    tasks: tuple[BenchTask, ...] = TASKS,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Run live Streamable HTTP MCP calls against the 8 servers driven by an OpenAI-compatible model."""
    import httpx

    api_url = base_url.rstrip("/") + "/chat/completions"
    results: list[dict[str, Any]] = []
    with httpx.Client(timeout=timeout) as client:
        tool_catalog: dict[str, list[dict[str, Any]]] = {}
        catalog_errors: dict[str, str] = {}
        for srv, url in OPEN_MCP8_SERVERS.items():
            try:
                data = _mcp_rpc(client, url, "tools/list", {})
                tools = ((data.get("result") or {}).get("tools")) or []
                tool_catalog[srv] = tools
            except Exception as exc:  # noqa: BLE001
                catalog_errors[srv] = f"{type(exc).__name__}: {exc}"

        for task in tasks:
            t0 = time.perf_counter()
            missing_srvs = [s for s in task.servers if s in catalog_errors]
            if missing_srvs:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                results.append(
                    {
                        "id": task.id,
                        "category": task.category,
                        "servers": list(task.servers),
                        "expected_tools": list(task.expected_tools),
                        "called_tools": [],
                        "passed": False,
                        "error": True,
                        "reason": "tools/list outage: " + "; ".join(f"{s} ({catalog_errors[s]})" for s in missing_srvs),
                        "elapsed_ms": round(elapsed_ms, 2),
                    }
                )
                continue
            openai_tools: list[dict[str, Any]] = []
            for srv in task.servers:
                for t in _select_server_tools(srv, tool_catalog.get(srv, []), task.expected_tools):
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": f"{srv}__{t.get('name', '')}",
                            "description": t.get("description", ""),
                            "parameters": t.get("inputSchema") or {"type": "object", "properties": {}},
                        },
                    })
            messages: list[dict[str, Any]] = [{"role": "user", "content": task.prompt}]
            called: list[str] = []
            answer = ""
            try:
                for _round in range(4):
                    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.0}
                    if openai_tools:
                        payload["tools"] = openai_tools
                    resp = client.post(api_url, json=payload)
                    resp.raise_for_status()
                    msg = (resp.json()["choices"][0]["message"]) or {}
                    tcs = msg.get("tool_calls") or []
                    if not tcs:
                        answer = str(msg.get("content") or "")
                        break
                    messages.append(msg)
                    for tc in tcs:
                        wire_name = str(tc["function"]["name"])
                        srv, _, tname = wire_name.partition("__")
                        dot_name = f"{srv}.{tname}" if tname else wire_name
                        called.append(dot_name)
                        args_raw = tc["function"].get("arguments") or "{}"
                        args_obj = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                        url = OPEN_MCP8_SERVERS.get(srv)
                        if not url:
                            tool_out: Any = {"error": f"unknown server {srv}"}
                        else:
                            rpc = _mcp_rpc(client, url, "tools/call", {"name": tname, "arguments": args_obj})
                            tool_out = rpc.get("result", rpc)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", dot_name),
                            "content": json.dumps(tool_out, ensure_ascii=False)[:4000],
                        })
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                results.append(_score_task(task, called, answer, elapsed_ms))
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                row = _score_task(task, called, "", elapsed_ms)
                row["passed"] = False
                row["reason"] = f"error: {exc}"
                results.append(row)

    return _summarize(results, mode="live", model=model)


def _summarize(results: list[dict[str, Any]], *, mode: str, model: str) -> dict[str, Any]:
    by_cat: dict[str, list[bool]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(bool(r["passed"]))
    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    return {
        "mode": mode,
        "model": model,
        "servers": OPEN_MCP8_SERVERS,
        "total": total,
        "passed": passed,
        "accuracy": round(passed / max(1, total), 4),
        "categories": {
            cat: {
                "passed": sum(vals),
                "total": len(vals),
                "accuracy": round(sum(vals) / max(1, len(vals)), 4),
            }
            for cat, vals in by_cat.items()
        },
        "results": results,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Live 8-Server Open MCP Benchmark ({report['mode']} · `{report['model']}`)",
        "",
        f"**Overall:** {report['passed']}/{report['total']} ({report['accuracy'] * 100:.1f}%)",
        "",
        "## By Category",
        "",
        "| Category | Passed | Total | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for cat, stats in report["categories"].items():
        lines.append(f"| `{cat}` | {stats['passed']} | {stats['total']} | {stats['accuracy'] * 100:.1f}% |")
    lines.extend([
        "",
        "## Tasks",
        "",
        "| Task | Category | Status | Reason | ms |",
        "|---|---|---|---|---:|",
    ])
    for r in report["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        lines.append(f"| `{r['id']}` | `{r['category']}` | {mark} | {r['reason']} | {r['elapsed_ms']:.1f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Run offline with deterministic mocks (default)")
    mode.add_argument("--live", action="store_true", help="Run live HTTP calls against the 8 open MCP servers")
    ap.add_argument("--base-url", default="http://127.0.0.1:8790/v1", help="OpenAI-compatible base URL for --live")
    ap.add_argument("--model", default="nothingup-100m-flagship", help="Model ID for --live")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.live:
        report = run_live(args.base_url, args.model, timeout=args.timeout)
    else:
        report = run_dry_run()

    md = render_markdown(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")

    print(md, end="")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
