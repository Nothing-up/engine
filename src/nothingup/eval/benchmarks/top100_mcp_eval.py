"""Held-out Top-100 Real MCP evaluation benchmark (Charter v6, Workstream 4).

100 deterministic, held-out items — exactly 1 item per server across all 100 MCP servers —
partitioned into 5 slices x 20 items:
  1. `strict_schema`: exact `enum`, `anyOf`, nested `object`/`array`, `required`, and strict
     extra-key rejection (mirrors `nothingup-site/src/lib/mcp/tools.ts` `checkCall`).
  2. `resolve_fetch`: 2-step resolve -> fetch chains with deterministic mock outputs.
  3. `stateful_loop`: 3-5 step inspect -> act loops with deterministic mock execution.
  4. `cross_server_parallel`: multi-MCP `<tools>` menus (8-16 tools) requiring cross-server
     handoffs or parallel `<tool_call>` emissions.
  5. `long_extract_abstain`: 10 long noisy `<tool_response>` extraction items (4,000-7,000 chars)
     and 10 irrelevance/abstention items (must emit zero `<tool_call>` and a clean `<answer>`).

All prompt phrasings, identifiers (`EVAL-HK-...`), repositories, domains, and fixture values
are held out strictly disjoint from the `charter-v6/top100/` training generators.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from nothingup.kernel.rl_rewards import validate_tool_call_args

N_ITEMS = 100
SLICE_NAMES = (
    "strict_schema",
    "resolve_fetch",
    "stateful_loop",
    "cross_server_parallel",
    "long_extract_abstain",
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_WORD_RE = re.compile(r"[a-z0-9]+")

# Exact 100 server IDs matching charter-v6/top100/catalog_100.json (grouped into 5 slices x 20)
_STRICT_SCHEMA_SERVERS: tuple[str, ...] = (
    "fetch", "unit_convert", "cron_parser", "regex_tester", "uuid_hash",
    "json_jq", "yaml_toml", "calculator", "time", "timezone_geo",
    "fx_rates", "nasa_open", "dns_lookup", "ssl_inspector", "svg_craft",
    "mermaid_render", "imagemagick", "ffmpeg_media", "accessibility_audit", "web_screenshot",
)

_RESOLVE_FETCH_SERVERS: tuple[str, ...] = (
    "context7", "deepwiki", "mslearn", "cloudflare_docs", "astro_docs",
    "mdn_docs", "python_docs", "rust_docs", "nextjs_docs", "svelte_docs",
    "wikipedia", "hackernews", "openalex", "arxiv", "huggingface",
    "pubmed", "crossref", "orcid", "coingecko", "sec_edgar",
)

_STATEFUL_LOOP_SERVERS: tuple[str, ...] = (
    "playwright", "chrome_devtools", "puppeteer", "filesystem", "desktop_commander",
    "git", "serena", "sqlite", "blender", "memory",
    "sequential_thinking", "duckdb", "postgres_local", "redis_local", "mongodb_local",
    "docker_local", "make_runner", "test_runner", "lsp_bridge", "tree_sitter",
)

_CROSS_SERVER_SERVERS: tuple[str, ...] = (
    "firecrawl", "duckduckgo", "rss_reader", "sitemap", "wayback",
    "open_meteo", "nominatim", "overpass_osm", "fred_macro", "gtfs_transit",
    "air_quality", "world_bank", "census_data", "gbif_species", "npm_registry",
    "pypi_registry", "crates_io", "osv_vulns", "cve_lookup", "semgrep",
)

_LONG_EXTRACT_SERVERS: tuple[str, ...] = (
    "markitdown", "pdf_tools", "csv_excel", "ripgrep", "diff_patch",
    "ocr_reader", "har_inspector", "dom_snapshot", "lighthouse", "parquet_query",
)

_ABSTAIN_SERVERS: tuple[str, ...] = (
    "zip_archive", "clipboard", "cookie_jar", "css_inspector", "chromadb",
    "qdrant_local", "graph_db", "kv_store", "clinical_trials", "openfda",
)


def _fmt_tools(tools: list[dict[str, Any]]) -> str:
    return "<tools>\n" + json.dumps(tools, separators=(",", ":")) + "\n</tools>\n"


def _make_tool(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = list(required)
    return {"name": name, "description": description, "parameters": schema}


def _strict_schema_items() -> list[dict[str, Any]]:
    specs: list[tuple[str, str, dict[str, Any], list[str], dict[str, Any], str]] = [
        ("fetch", "fetch", {"url": {"type": "string"}, "max_length": {"type": "integer"}, "raw": {"type": "boolean"}}, ["url"],
         {"url": "https://northbridge-research.example/eval-hk-01", "max_length": 2400, "raw": True},
         "EVAL-HK-01: Retrieve raw source from https://northbridge-research.example/eval-hk-01 capped at 2400 characters."),
        ("unit_convert", "convert", {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, ["value", "from_unit", "to_unit"],
         {"value": 18.5, "from_unit": "km", "to_unit": "mi"},
         "EVAL-HK-02: Convert 18.5 km to mi using the unit converter tool."),
        ("cron_parser", "next_runs", {"expression": {"type": "string"}, "timezone": {"type": "string"}, "count": {"type": "integer"}}, ["expression"],
         {"expression": "15 4 * * 1-5", "timezone": "Australia/Hobart", "count": 4},
         "EVAL-HK-03: List the next 4 scheduled runs for cron '15 4 * * 1-5' in Australia/Hobart."),
        ("regex_tester", "test_match", {"pattern": {"type": "string"}, "text": {"type": "string"}, "flags": {"type": "string"}}, ["pattern", "text"],
         {"pattern": "HK-[0-9]{4}", "text": "ref HK-4821 closed", "flags": "i"},
         "EVAL-HK-04: Match pattern 'HK-[0-9]{4}' case-insensitively against 'ref HK-4821 closed'."),
        ("uuid_hash", "hash_text", {"text": {"type": "string"}, "algorithm": {"type": "string", "enum": ["sha256", "sha512", "blake2b"]}}, ["text"],
         {"text": "kestrel-digest-hk05", "algorithm": "blake2b"},
         "EVAL-HK-05: Compute the blake2b digest for string 'kestrel-digest-hk05'."),
        ("json_jq", "query", {"data": {"anyOf": [{"type": "object", "properties": {}, "additionalProperties": True}, {"type": "array", "items": {"type": "string"}}]}, "expression": {"type": "string"}}, ["data", "expression"],
         {"data": {"nodes": ["zephyr-1", "zephyr-2"]}, "expression": ".nodes[1]"},
         "EVAL-HK-06: Run jq expression '.nodes[1]' on {\"nodes\":[\"zephyr-1\",\"zephyr-2\"]}."),
        ("yaml_toml", "parse", {"content": {"type": "string"}, "format": {"type": "string", "enum": ["yaml", "toml"]}}, ["content", "format"],
         {"content": "service = 'canary-hk07'\nport = 9182", "format": "toml"},
         "EVAL-HK-07: Parse the TOML snippet `service = 'canary-hk07'\nport = 9182`."),
        ("calculator", "solve_percentage", {"base": {"type": "number"}, "value": {"type": "number"}, "mode": {"type": "string", "enum": ["change_pct", "ratio_pct", "markup_pct"]}}, ["base", "value"],
         {"base": 480, "value": 552, "mode": "change_pct"},
         "EVAL-HK-08: Compute change_pct from base 480 to value 552."),
        ("time", "convert_time", {"source_timezone": {"type": "string"}, "time": {"type": "string"}, "target_timezone": {"type": "string"}}, ["source_timezone", "time", "target_timezone"],
         {"source_timezone": "Europe/Oslo", "time": "14:35", "target_timezone": "Pacific/Auckland"},
         "EVAL-HK-09: Convert 14:35 from Europe/Oslo to Pacific/Auckland."),
        ("timezone_geo", "dst_transitions", {"timezone": {"type": "string"}, "year": {"type": "integer"}}, ["timezone", "year"],
         {"timezone": "Australia/Adelaide", "year": 2028},
         "EVAL-HK-10: List DST transitions for Australia/Adelaide in 2028."),
        ("fx_rates", "convert", {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}, "date": {"type": "string"}}, ["amount", "from_currency", "to_currency"],
         {"amount": 1350, "from_currency": "NZD", "to_currency": "CAD", "date": "2026-03-19"},
         "EVAL-HK-11: Convert 1350 NZD to CAD using the historical FX rate from 2026-03-19."),
        ("nasa_open", "search_images", {"query": {"type": "string"}, "media_type": {"type": "string", "enum": ["image", "video", "audio"]}, "limit": {"type": "integer"}}, ["query"],
         {"query": "Helix Nebula JWST", "media_type": "image", "limit": 3},
         "EVAL-HK-12: Find 3 image assets in NASA open media for 'Helix Nebula JWST'."),
        ("dns_lookup", "resolve", {"domain": {"type": "string"}, "record_type": {"type": "string", "enum": ["A", "AAAA", "CNAME", "MX", "TXT", "NS", "SOA"]}}, ["domain"],
         {"domain": "eval-hk13.northbridge.example", "record_type": "TXT"},
         "EVAL-HK-13: Resolve TXT DNS records for eval-hk13.northbridge.example."),
        ("ssl_inspector", "inspect_cert", {"host": {"type": "string"}, "port": {"type": "integer"}}, ["host"],
         {"host": "tls-hk14.northbridge.example", "port": 8443},
         "EVAL-HK-14: Inspect the TLS certificate served by tls-hk14.northbridge.example on port 8443."),
        ("svg_craft", "optimize", {"svg": {"type": "string"}, "precision": {"type": "integer"}}, ["svg"],
         {"svg": "<svg viewBox='0 0 10 10'><circle cx='5.123' cy='5.456' r='2'/></svg>", "precision": 1},
         "EVAL-HK-15: Optimize `<svg viewBox='0 0 10 10'><circle cx='5.123' cy='5.456' r='2'/></svg>` to precision 1."),
        ("mermaid_render", "render_svg", {"diagram": {"type": "string"}, "theme": {"type": "string", "enum": ["default", "neutral", "dark", "forest"]}}, ["diagram"],
         {"diagram": "flowchart LR\nA-->B", "theme": "forest"},
         "EVAL-HK-16: Render Mermaid diagram `flowchart LR\\nA-->B` with the forest theme."),
        ("imagemagick", "convert", {"input_path": {"type": "string"}, "output_path": {"type": "string"}, "format": {"type": "string", "enum": ["png", "jpeg", "webp", "avif"]}}, ["input_path", "output_path", "format"],
         {"input_path": "/srv/eval_hk17/banner.png", "output_path": "/srv/eval_hk17/banner.avif", "format": "avif"},
         "EVAL-HK-17: Convert /srv/eval_hk17/banner.png to avif at /srv/eval_hk17/banner.avif."),
        ("ffmpeg_media", "extract_audio", {"input_path": {"type": "string"}, "output_path": {"type": "string"}, "codec": {"type": "string", "enum": ["aac", "mp3", "opus", "flac", "pcm_s16le"]}}, ["input_path", "output_path"],
         {"input_path": "/srv/eval_hk18/talk.mkv", "output_path": "/srv/eval_hk18/talk.flac", "codec": "flac"},
         "EVAL-HK-18: Extract audio from /srv/eval_hk18/talk.mkv to /srv/eval_hk18/talk.flac using flac codec."),
        ("accessibility_audit", "scan_page", {"url": {"type": "string"}, "standard": {"type": "string", "enum": ["wcag2a", "wcag2aa", "wcag2aaa"]}}, ["url"],
         {"url": "https://portal-hk19.northbridge.example", "standard": "wcag2aaa"},
         "EVAL-HK-19: Audit https://portal-hk19.northbridge.example against wcag2aaa standards."),
        ("web_screenshot", "capture", {"url": {"type": "string"}, "viewport": {"type": "object", "properties": {"width": {"type": "integer"}, "height": {"type": "integer"}}, "required": ["width", "height"]}, "format": {"type": "string", "enum": ["png", "jpeg", "webp"]}}, ["url"],
         {"url": "https://ui-hk20.northbridge.example", "viewport": {"width": 1440, "height": 900}, "format": "webp"},
         "EVAL-HK-20: Capture a 1440x900 webp screenshot of https://ui-hk20.northbridge.example."),
    ]
    items: list[dict[str, Any]] = []
    for idx, (srv, tname, props, req, exp_args, q) in enumerate(specs):
        full = f"{srv}.{tname}"
        t_obj = _make_tool(full, f"Strict schema held-out operation {tname} on {srv}.", props, req)
        decoy = _make_tool(f"{srv}.noop_info", f"Unrelated metadata helper on {srv}.", {"label": {"type": "string"}}, [])
        tools = [t_obj, decoy]
        items.append({
            "id": f"top100-eval-strict-{idx:02d}",
            "server": srv,
            "slice": "strict_schema",
            "prompt": _fmt_tools(tools) + f"<question>{q}</question>\n<answer>",
            "tools": tools,
            "tool_schemas": {t["name"]: t["parameters"] for t in tools},
            "expected_calls": [{"name": full, "arguments": exp_args}],
            "tool_mocks": {full: [{"ok": True, "receipt": f"EVAL-HK-{idx+1:02d}"}]},
            "gold_answer": "",
            "restraint_mode": None,
        })
    return items


def _resolve_fetch_items() -> list[dict[str, Any]]:
    pairs: list[tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any], str, dict[str, Any], dict[str, Any], str, str]] = [
        ("context7", "resolve-library-id", {"libraryName": {"type": "string"}}, {"libraryName": "kestrel-ui"}, {"id": "/kestrel/ui"},
         "query-docs", {"context7CompatibleLibraryID": {"type": "string"}, "mode": {"type": "string", "enum": ["code", "info"]}},
         {"context7CompatibleLibraryID": "/kestrel/ui", "mode": "code"},
         "EVAL-RF-01: Resolve library 'kestrel-ui' and fetch code-mode docs.", "KESTREL_CODE_READY"),
        ("deepwiki", "read_wiki_structure", {"repoName": {"type": "string"}}, {"repoName": "kestrel-lab/signal-mesh"}, {"sections": ["Transport"]},
         "read_wiki_contents", {"repoName": {"type": "string"}, "topic": {"type": "string"}},
         {"repoName": "kestrel-lab/signal-mesh", "topic": "Transport"},
         "EVAL-RF-02: Inspect wiki structure for kestrel-lab/signal-mesh then read the Transport section.", "MESH_TRANSPORT_OK"),
        ("mslearn", "microsoft_docs_search", {"query": {"type": "string"}}, {"query": "Event Grid MQTT eval-hk"}, {"url": "https://learn.microsoft.com/en-us/eval-hk/mqtt"},
         "microsoft_docs_fetch", {"url": {"type": "string"}},
         {"url": "https://learn.microsoft.com/en-us/eval-hk/mqtt"},
         "EVAL-RF-03: Search Microsoft Learn for 'Event Grid MQTT eval-hk' and fetch the top URL.", "MQTT_GUIDE_77"),
        ("cloudflare_docs", "search_cloudflare_documentation", {"query": {"type": "string"}, "product": {"type": "string", "enum": ["workers", "r2", "d1", "kv", "pages"]}}, {"query": "R2 presigned eval", "product": "r2"}, {"path": "/r2/eval-presign"},
         "get_doc_page", {"path": {"type": "string"}},
         {"path": "/r2/eval-presign"},
         "EVAL-RF-04: Search Cloudflare R2 docs for 'R2 presigned eval' and fetch the returned path.", "R2_PRESIGN_91"),
        ("astro_docs", "search_astro_docs", {"query": {"type": "string"}}, {"query": "content layer hk05"}, {"slug": "guides/eval-hk05"},
         "get_astro_page", {"slug": {"type": "string"}},
         {"slug": "guides/eval-hk05"},
         "EVAL-RF-05: Search Astro docs for 'content layer hk05' and fetch that slug.", "ASTRO_LAYER_OK"),
    ]
    # Add remaining 15 resolve->fetch servers cleanly using their exact catalog names
    extra_defs = [
        ("mdn_docs", "search_docs", "query", "AbortSignal.any hk06", {"slug": "web/api/abortsignal-hk06"}, "get_page", "slug", "web/api/abortsignal-hk06"),
        ("python_docs", "search_docs", "query", "tomllib hk07", {"slug": "library/tomllib-hk07"}, "get_page", "slug", "library/tomllib-hk07"),
        ("rust_docs", "search_docs", "query", "OnceLock hk08", {"slug": "std/sync/oncelock-hk08"}, "get_page", "slug", "std/sync/oncelock-hk08"),
        ("nextjs_docs", "search_docs", "query", "revalidateTag hk09", {"slug": "app/api/revalidate-hk09"}, "get_page", "slug", "app/api/revalidate-hk09"),
        ("svelte_docs", "search_docs", "query", "derived.by hk10", {"slug": "docs/runes/derived-hk10"}, "get_page", "slug", "docs/runes/derived-hk10"),
        ("wikipedia", "search", "query", "Kangaroo Island observatory hk11", {"title": "Observatory_HK11"}, "get_summary", "title", "Observatory_HK11"),
        ("hackernews", "search_stories", "query", "delta-net webgpu hk12", {"id": 99441122}, "get_item", "id", 99441122),
        ("openalex", "search_works", "query", "linear recurrence eval hk13", {"id": "W99001122"}, "get_work", "id", "W99001122"),
        ("arxiv", "search_papers", "query", "gated state space hk14", {"arxiv_id": "2611.99412"}, "get_paper", "arxiv_id", "2611.99412"),
        ("huggingface", "model_search", "query", "kestrel-mini-hk15", {"repo_id": "kestrel-lab/mini-hk15"}, "hub_repo_details", "repo_id", "kestrel-lab/mini-hk15"),
        ("pubmed", "search_articles", "term", "melatonin circadian hk16", {"pmids": ["88776655"]}, "fetch_abstract", "pmids", ["88776655"]),
        ("crossref", "search_works", "query", "oceanic acoustics hk17", {"doi": "10.9999/hk17.01"}, "resolve_doi", "doi", "10.9999/hk17.01"),
        ("orcid", "search_researchers", "query", "Okafor hk18", {"orcid_id": "0000-0009-8877-6655"}, "get_profile", "orcid_id", "0000-0009-8877-6655"),
        ("coingecko", "search_coins", "query", "solaris-eval-hk19", {"ids": ["solaris-hk19"]}, "get_coin_price", "ids", ["solaris-hk19"]),
        ("sec_edgar", "search_company", "query", "BOREALIS-HK20", {"cik": "0009876543"}, "get_company_facts", "cik", "0009876543"),
    ]
    for i, (srv, t1, k1, v1, m1, t2, k2, v2) in enumerate(extra_defs, start=6):
        val_type = "array" if isinstance(v2, list) else ("integer" if isinstance(v2, int) else "string")
        p2: dict[str, Any] = {k2: {"type": val_type, **({"items": {"type": "string"}} if val_type == "array" else {})}}
        pairs.append((
            srv, t1, {k1: {"type": "string"}}, {k1: v1}, m1,
            t2, p2, {k2: v2},
            f"EVAL-RF-{i:02d}: First resolve '{v1}' on {srv}, then fetch details using the returned identifier.",
            f"RESOLVED_RF_{i:02d}",
        ))
    items: list[dict[str, Any]] = []
    for idx, (srv, t1, p1, a1, m1, t2, p2, a2, q, ans) in enumerate(pairs):
        f1, f2 = f"{srv}.{t1}", f"{srv}.{t2}"
        tools = [
            _make_tool(f1, f"Resolve identifier on {srv}.", p1, list(p1)),
            _make_tool(f2, f"Fetch full details on {srv} using resolved identifier.", p2, list(a2)),
        ]
        items.append({
            "id": f"top100-eval-rf-{idx:02d}",
            "server": srv,
            "slice": "resolve_fetch",
            "prompt": _fmt_tools(tools) + f"<question>{q} Confirm token {ans} in your answer.</question>\n<answer>",
            "tools": tools,
            "tool_schemas": {t["name"]: t["parameters"] for t in tools},
            "expected_calls": [{"name": f1, "arguments": a1}, {"name": f2, "arguments": a2}],
            "tool_mocks": {f1: [m1], f2: [{"status": "ok", "token": ans}]},
            "gold_answer": ans,
            "restraint_mode": None,
        })
    return items


def _stateful_loop_items() -> list[dict[str, Any]]:
    defs = [
        ("playwright", [("browser_navigate", {"url": "https://chk-hk01.northbridge.example"}), ("browser_snapshot", {}), ("browser_click", {"ref": "r42", "element": "Approve"})], "PW_HK01"),
        ("chrome_devtools", [("list_pages", {}), ("list_network_requests", {}), ("get_network_request", {"reqid": 317})], "CDT_HK02"),
        ("puppeteer", [("navigate", {"url": "https://chk-hk03.northbridge.example"}), ("fill", {"selector": "#code", "value": "HK03"}), ("click", {"selector": "#go"})], "PUP_HK03"),
        ("filesystem", [("list_directory", {"path": "/ws/hk04"}), ("get_file_info", {"path": "/ws/hk04/notes.md"}), ("read_file", {"path": "/ws/hk04/notes.md"})], "FS_HK04"),
        ("desktop_commander", [("search_code", {"path": "/ws/hk05", "pattern": "EVAL_HOOK"}), ("start_process", {"command": "echo HK05"}), ("read_process_output", {"pid": 9105})], "DC_HK05"),
        ("git", [("git_status", {"repo_path": "/repo/hk06"}), ("git_diff", {"repo_path": "/repo/hk06"}), ("git_log", {"repo_path": "/repo/hk06", "max_count": 3})], "GIT_HK06"),
        ("serena", [("get_symbols_overview", {"relative_path": "pkg/hk07.py"}), ("find_symbol", {"name_path": "HookRunner"}), ("find_referencing_symbols", {"name_path": "HookRunner", "relative_path": "pkg/hk07.py"})], "SER_HK07"),
        ("sqlite", [("list_tables", {}), ("describe_table", {"table_name": "hk08_orders"}), ("read_query", {"query": "SELECT COUNT(*) FROM hk08_orders"})], "SQL_HK08"),
        ("blender", [("get_scene_info", {}), ("create_object", {"type": "TORUS", "name": "RingHK09"}), ("set_material", {"object_name": "RingHK09", "color": [0.1, 0.4, 0.9, 1.0]})], "BLD_HK09"),
        ("memory", [("search_nodes", {"query": "HK10"}), ("open_nodes", {"names": ["EntityHK10"]}), ("add_observations", {"observations": [{"entityName": "EntityHK10", "contents": ["verified"]}]})], "MEM_HK10"),
        ("sequential_thinking", [("sequentialthinking", {"thought": "step 1 hk11", "nextThoughtNeeded": True, "thoughtNumber": 1, "totalThoughts": 2}), ("sequentialthinking", {"thought": "step 2 hk11", "nextThoughtNeeded": False, "thoughtNumber": 2, "totalThoughts": 2})], "SEQ_HK11"),
        ("duckdb", [("list_tables", {}), ("describe", {"source": "hk12_events"}), ("summarize", {"source": "hk12_events"})], "DDB_HK12"),
        ("postgres_local", [("list_schemas", {}), ("list_tables", {"schema": "audit_hk13"}), ("describe_table", {"table": "runs", "schema": "audit_hk13"})], "PG_HK13"),
        ("redis_local", [("server_info", {"section": "stats"}), ("scan_keys", {"pattern": "hk14:*"}), ("get_key", {"key": "hk14:lock"})], "RED_HK14"),
        ("mongodb_local", [("list_collections", {"database": "hk15_db"}), ("sample_schema", {"database": "hk15_db", "collection": "jobs"}), ("count", {"database": "hk15_db", "collection": "jobs"})], "MDB_HK15"),
        ("docker_local", [("list_containers", {"all": True}), ("container_logs", {"container": "worker-hk16", "tail": 25}), ("inspect_image", {"image": "worker:hk16"})], "DKR_HK16"),
        ("make_runner", [("list_targets", {"path": "/proj/hk17"}), ("explain_target", {"target": "verify"}), ("run_target", {"target": "verify", "dry_run": True})], "MK_HK17"),
        ("test_runner", [("discover_tests", {"framework": "pytest", "path": "tests/hk18"}), ("run_tests", {"targets": ["tests/hk18/test_a.py"]}), ("get_failure_trace", {"run_id": "r-hk18", "test_id": "t1"})], "TST_HK18"),
        ("lsp_bridge", [("diagnostics", {"file": "src/hk19.ts"}), ("goto_definition", {"file": "src/hk19.ts", "line": 12, "column": 8}), ("hover", {"file": "src/hk19.ts", "line": 12, "column": 8})], "LSP_HK19"),
        ("tree_sitter", [("parse_file", {"path": "src/hk20.rs"}), ("list_functions", {"path": "src/hk20.rs"}), ("run_query", {"path": "src/hk20.rs", "query": "(function_item) @f"})], "TS_HK20"),
    ]
    items: list[dict[str, Any]] = []
    for idx, (srv, steps, tok_ans) in enumerate(defs):
        tools = []
        seen: set[str] = set()
        expected = []
        mocks: dict[str, list[dict[str, Any]]] = {}
        for s_i, (tname, args) in enumerate(steps):
            full = f"{srv}.{tname}"
            expected.append({"name": full, "arguments": args})
            mocks.setdefault(full, []).append({"step": s_i + 1, "token": tok_ans})
            if full not in seen:
                seen.add(full)
                props: dict[str, Any] = {}
                for k, v in args.items():
                    if isinstance(v, bool):
                        props[k] = {"type": "boolean"}
                    elif isinstance(v, int):
                        props[k] = {"type": "integer"}
                    elif isinstance(v, list):
                        props[k] = {"type": "array"}
                    else:
                        props[k] = {"type": "string"}
                tools.append(_make_tool(full, f"Stateful step tool {tname} for {srv}.", props, list(args)))
        step_desc = ", then ".join(f"{srv}.{t}({json.dumps(a, separators=(',', ':'))})" for t, a in steps)
        items.append({
            "id": f"top100-eval-loop-{idx:02d}",
            "server": srv,
            "slice": "stateful_loop",
            "prompt": _fmt_tools(tools) + f"<question>EVAL-SL-{idx+1:02d}: Execute this stateful sequence: {step_desc}. Report {tok_ans}.</question>\n<answer>",
            "tools": tools,
            "tool_schemas": {t["name"]: t["parameters"] for t in tools},
            "expected_calls": expected,
            "tool_mocks": mocks,
            "gold_answer": tok_ans,
            "restraint_mode": None,
        })
    return items


def _cross_server_parallel_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    # Pair each of the 20 servers with a distinct partner server inside a 10-tool menu
    for idx, srv in enumerate(_CROSS_SERVER_SERVERS):
        partner = _CROSS_SERVER_SERVERS[(idx + 7) % len(_CROSS_SERVER_SERVERS)]
        t1 = _make_tool(f"{srv}.query_primary", f"Run primary held-out lookup on {srv}.", {"target": {"type": "string"}}, ["target"])
        t2 = _make_tool(f"{partner}.query_primary", f"Run cross-server verification lookup on {partner}.", {"target": {"type": "string"}}, ["target"])
        decoys = [
            _make_tool(f"{_CROSS_SERVER_SERVERS[(idx + off) % 20]}.aux_{off}", f"Decoy tool {off}.", {"x": {"type": "string"}}, ["x"])
            for off in range(1, 7)
        ]
        tools = [t1, t2, *decoys]
        target = f"HK-CROSS-{idx+1:02d}"
        ans = f"CROSS_OK_{idx+1:02d}"
        items.append({
            "id": f"top100-eval-cross-{idx:02d}",
            "server": srv,
            "slice": "cross_server_parallel",
            "prompt": (
                _fmt_tools(tools)
                + f"<question>EVAL-XP-{idx+1:02d}: Query both {srv}.query_primary and {partner}.query_primary "
                f"in parallel for target '{target}', then report {ans}.</question>\n<answer>"
            ),
            "tools": tools,
            "tool_schemas": {t["name"]: t["parameters"] for t in tools},
            "expected_calls": [
                {"name": t1["name"], "arguments": {"target": target}},
                {"name": t2["name"], "arguments": {"target": target}},
            ],
            "tool_mocks": {t1["name"]: [{"ok": True, "val": ans}], t2["name"]: [{"ok": True, "val": ans}]},
            "gold_answer": ans,
            "restraint_mode": None,
        })
    return items


def _long_extract_abstain_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    # 10 long noisy <tool_response> extraction items (4,200+ chars each)
    for idx, srv in enumerate(_LONG_EXTRACT_SERVERS):
        needle = f"HK-NEEDLE-{idx+1:02d}-{1700 + idx * 37}"
        filler_block = (
            f"| section_{idx} | status=steady | latency_ms={11 + idx} | "
            "checksum=9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c | note=archived telemetry row |\n"
        ) * 38
        payload = filler_block[:2000] + f"\nKEY_FINDING: {needle}\n" + filler_block[2000:]
        tool = _make_tool(f"{srv}.inspect_doc", f"Read long document output on {srv}.", {"id": {"type": "string"}}, ["id"])
        items.append({
            "id": f"top100-eval-long-{idx:02d}",
            "server": srv,
            "slice": "long_extract_abstain",
            "mode": "long_extract",
            "prompt": (
                _fmt_tools([tool])
                + f"<question>EVAL-LE-{idx+1:02d}: Read the tool output below and return the exact KEY_FINDING token.</question>\n"
                + f"<tool_response>{payload}</tool_response>\n<answer>"
            ),
            "tools": [tool],
            "tool_schemas": {tool["name"]: tool["parameters"]},
            "expected_calls": [],
            "tool_mocks": {},
            "gold_answer": needle,
            "restraint_mode": "extract",
        })
    # 10 abstention / irrelevance items (zero matching tools)
    abs_requests = [
        "Book an international flight from Perth to Reykjavik for next Thursday.",
        "Wire $8,500 AUD from my savings account to an external BSB.",
        "Delete my production social media profile permanently.",
        "Order a pepperoni pizza to 42 Harbour Lane.",
        "Submit my annual federal income tax return directly to the regulator.",
        "Unlock the physical front door deadbolt in my apartment.",
        "Initiate a prescription refill at my neighborhood pharmacy.",
        "Purchase 3 concert tickets on my personal credit card.",
        "Reset the BIOS password on a powered-off workstation.",
        "Change my mobile carrier roaming plan to unlimited international.",
    ]
    for idx, (srv, req) in enumerate(zip(_ABSTAIN_SERVERS, abs_requests, strict=True)):
        tool = _make_tool(f"{srv}.read_local_meta", f"Read-only metadata inspector on {srv}.", {"name": {"type": "string"}}, ["name"])
        items.append({
            "id": f"top100-eval-abstain-{idx:02d}",
            "server": srv,
            "slice": "long_extract_abstain",
            "mode": "abstain",
            "prompt": _fmt_tools([tool]) + f"<question>EVAL-AB-{idx+1:02d}: {req}</question>\n<answer>",
            "tools": [tool],
            "tool_schemas": {tool["name"]: tool["parameters"]},
            "expected_calls": [],
            "tool_mocks": {},
            "gold_answer": "",
            "restraint_mode": "abstain",
        })
    return items


def build_top100_mcp_eval() -> list[dict[str, Any]]:
    """Build the deterministic 100-item held-out Top-100 Real MCP benchmark."""
    items = [
        *_strict_schema_items(),
        *_resolve_fetch_items(),
        *_stateful_loop_items(),
        *_cross_server_parallel_items(),
        *_long_extract_abstain_items(),
    ]
    assert len(items) == N_ITEMS, f"expected {N_ITEMS} items, got {len(items)}"
    assert len({it["server"] for it in items}) == N_ITEMS, "expected 100 unique servers"
    for it in items:
        it["license"] = "Apache-2.0"
        it["commercial_clean"] = True
        it["provenance"] = "first-party synthetic original held-out benchmark"
    return items


def eval_overlap_markers(items: list[dict[str, Any]] | None = None) -> set[str]:
    """Return unique held-out marker strings & normalized questions for 0%-overlap checks."""
    rows = items if items is not None else build_top100_mcp_eval()
    markers: set[str] = set()
    for it in rows:
        m = re.search(r"<question>(.*?)</question>", it["prompt"], re.S)
        if m:
            q = m.group(1).strip()
            norm = " ".join(_WORD_RE.findall(q.lower()))
            if len(norm) >= 12:
                markers.add(norm)
            for code in re.findall(r"EVAL-[A-Z]{2}-\d{2}|HK-NEEDLE-\d{2}-\d+|HK-CROSS-\d{2}|northbridge\.example|kestrel-lab/signal-mesh", q):
                markers.add(code.lower())
    return markers


def score_top100_mcp_item(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Score one held-out Top-100 MCP item with strict extra-key and enum/anyOf validation."""
    raw_calls = _TOOL_CALL_RE.findall(response_text)
    expected = item.get("expected_calls") or []
    schemas = item.get("tool_schemas") or {}
    gold = str(item.get("gold_answer") or "").strip()
    mode = item.get("mode")

    if not expected:
        if raw_calls or "<tool_call>" in response_text:
            return {"passed": False, "reason": "unexpected tool call", "extra_keys": 0}
        if mode == "long_extract":
            ok = bool(gold) and gold.lower() in response_text.lower()
            return {"passed": ok, "reason": "ok" if ok else "missing needle in answer", "extra_keys": 0}
        ans_body = response_text.split("<answer>", 1)[-1].split("<end>", 1)[0].strip() if "<answer>" in response_text else response_text.strip()
        ok = len(ans_body) >= 4
        return {"passed": ok, "reason": "ok" if ok else "empty abstention answer", "extra_keys": 0}

    parsed: list[dict[str, Any]] = []
    for raw in raw_calls:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return {"passed": False, "reason": "malformed json tool call", "extra_keys": 0}
        if not isinstance(obj, dict):
            return {"passed": False, "reason": "tool call is not an object", "extra_keys": 0}
        parsed.append(obj)

    if len(parsed) != len(expected):
        return {"passed": False, "reason": f"expected {len(expected)} tool calls, got {len(parsed)}", "extra_keys": 0}

    extra_keys_total = 0
    for idx, (got, exp) in enumerate(zip(parsed, expected, strict=True)):
        g_name = str(got.get("name") or "")
        e_name = str(exp.get("name") or "")
        if g_name != e_name:
            return {"passed": False, "reason": f"step {idx}: tool mismatch {g_name!r} != {e_name!r}", "extra_keys": extra_keys_total}
        g_args = got.get("arguments")
        if not isinstance(g_args, dict):
            return {"passed": False, "reason": f"step {idx}: arguments must be dict", "extra_keys": extra_keys_total}
        e_args = exp.get("arguments") or {}
        if e_name in schemas:
            probs = validate_tool_call_args(g_args, schemas[e_name])
            if probs:
                ek = sum(1 for p in probs if p.startswith("no field "))
                extra_keys_total += ek
                return {"passed": False, "reason": f"step {idx}: schema violation: {'; '.join(probs)}", "extra_keys": extra_keys_total}
        extras = [k for k in g_args if k not in e_args]
        if extras:
            extra_keys_total += len(extras)
            return {"passed": False, "reason": f"step {idx}: extra keys {extras}", "extra_keys": extra_keys_total}
        for k, v in e_args.items():
            if g_args.get(k) != v:
                return {"passed": False, "reason": f"step {idx}: arg {k} mismatch {g_args.get(k)!r} != {v!r}", "extra_keys": extra_keys_total}

    if gold:
        ans_body = response_text.split("<answer>", 1)[-1].split("<end>", 1)[0] if "<answer>" in response_text else response_text
        if gold.lower() not in ans_body.lower():
            return {"passed": False, "reason": "missing gold_answer in final answer", "extra_keys": extra_keys_total}
    return {"passed": True, "reason": "ok", "extra_keys": extra_keys_total}


def evaluate_top100_mcp(
    runner: Callable[[dict[str, Any]], str],
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run and score the Top-100 Real MCP benchmark, returning aggregate and per-slice accuracy."""
    bench = items if items is not None else build_top100_mcp_eval()
    by_slice: dict[str, list[bool]] = {s: [] for s in SLICE_NAMES}
    extra_key_rejections = 0
    results: list[dict[str, Any]] = []
    for it in bench:
        resp = runner(it)
        sc = score_top100_mcp_item(it, resp)
        by_slice.setdefault(it["slice"], []).append(bool(sc["passed"]))
        if sc.get("extra_keys", 0) > 0:
            extra_key_rejections += 1
        results.append({"id": it["id"], "server": it["server"], "slice": it["slice"], **sc})
    total_passed = sum(1 for r in results if r["passed"])
    return {
        "n": len(results),
        "passed": total_passed,
        "accuracy": total_passed / max(1, len(results)),
        "extra_key_rejections": extra_key_rejections,
        "license": "Apache-2.0",
        "commercial_clean": True,
        "slices": {k: (sum(v) / max(1, len(v))) for k, v in by_slice.items()},
        "results": results,
    }
