#!/usr/bin/env python3
"""Operation 7-0 (Charter v15) synthetic generators & `DecontaminatorV10`.

100% Apache-2.0 first-party synthetic generators targeting all 6 Breakthroughs:
  - `DecontaminatorV10(DecontaminatorV9)`: additionally blocks ALL exact tool names & 95 task
    questions from `ICIP/LiveMCPBench` (`livemcpbench.cache_paths()` when cached; graceful
    under `require_bench_cache=False`) plus ALL BFCL v4 agentic classes & method names
    (`WebSearchAPI`, `MemoryAPI_kv`, `core_memory_*`, `archival_memory_*`,
    `search_engine_query`, `fetch_url_content`).
  - `make_zerothink_tool_routing_item` (B1 — LiveMCPBench): 6-12 tool catalogs mixing short
    1-word synthetic tool names with 4-7 word kebab/snake/camelCase distractors; 50% spaced
    `json.dumps(specs, ensure_ascii=False)`, 50% compact; ZERO `<think>`.
  - `make_compact_draft7_json_item` (B3 — JSONSchemaBench): hard Draft-07 (`$ref`/`$defs`,
    `oneOf`/`anyOf`/`allOf`, `pattern`, `enum`, `const`, bounds, `additionalProperties: false`,
    nested arrays), verified via `jsonschemabench.validate_json_schema`, `rl_rewards.validate_json_schema_strict`,
    and `jsonschema.Draft7Validator` when installed; 100% minified single-line JSON (<120 tokens).
  - `make_calibrated_3way_decision_item` (B4 — When2Call + BFCL live_simple): exact 1:1:1
    `tool_call` / `request_for_info` / `cannot_answer`, 50% `<tools>[JSON]</tools>` & 50%
    plain-text `Tools: name(p1, p2) - desc.` header.
  - `make_bfcl_precision_v10_item` (B4 — BFCL ST + top100_mcp): `live_simple` (25%),
    `multiple` (20%), `parallel` (20%), `parallel_multiple` (20%), `cross_server_parallel` /
    `strict_schema` (15%).
  - `make_multiturn_dialogue_item` (B5 — BFCL v4 multi_turn + stateful_loop): true
    multi-`<question>` transcripts across 6 original non-BFCL domains (`depot_fs`, `ledger_cli`,
    `booking_desk`, `issue_board`, `lab_inventory`, `dispatch_hub`) with `base`, `miss_func`,
    `miss_param`, and `long_context` sub-modes; pre-baked Turn 1/2 histories in RLVR mode!
  - `make_kv_memory_agent_item` (B5 — BFCL v4 memory): synthetic `vault_*` KV store tools
    (`vault_list_keys`, `vault_key_search`, `vault_get`, `vault_get_all`, `vault_put`,
    `vault_update`, `vault_delete`) with 8-18 note profiles.
  - `make_twohop_search_agent_item` (B5 — BFCL v4 web_search): synthetic `kb_search` ->
    `kb_fetch` 2-hop local KB retrieval -> exact bridge entity/number answer.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WORKSPACE / "nothingup-engine/src"))

import v9_generators as V9  # noqa: E402

from nothingup.eval.benchmarks import jsonschemabench as JSB  # noqa: E402
from nothingup.eval.benchmarks import livemcpbench as LMCP  # noqa: E402
from nothingup.kernel import rl_rewards as R  # noqa: E402

try:
    import jsonschema as _jsonschema  # type: ignore[import-not-found]
except Exception:
    _jsonschema = None

# ---------------------------------------------------------------------------
# Strict banned patterns (extends v9 with BFCL v4 agentic + LiveMCPBench)
# ---------------------------------------------------------------------------

BFCL_V4_AGENTIC_TOKENS: tuple[str, ...] = (
    "WebSearchAPI",
    "MemoryAPI_kv",
    "search_engine_query",
    "fetch_url_content",
)
BFCL_V4_AGENTIC_RE = re.compile(
    r"\b(?:WebSearchAPI|MemoryAPI_kv|core_memory_[a-z0-9_]*|archival_memory_[a-z0-9_]*|"
    r"search_engine_query|fetch_url_content)\b",
    re.IGNORECASE,
)

# Short 1-word synthetic verbs (checked against LiveMCPBench tool list dynamically too)
_SHORT_TOOL_NAMES: tuple[str, ...] = (
    "ping", "read", "stat", "sync", "pull", "scan", "tail", "peek", "copy", "diff",
    "trim", "grep", "pack", "dump", "emit", "hash", "seek", "bind", "load", "save",
    "sort", "flip", "wrap", "cast", "join", "mint", "drop", "mark", "poll", "push",
    "clip", "swap", "fold", "mask", "seal", "lock", "lift", "snap",
)

_CITIES = V9._CITIES
_FIRST = V9._FIRST
_LAST = V9._LAST
_WORDS = V9._WORDS
_SERVICES = V9._SERVICES
_AIRPORTS = V9._AIRPORTS
_CURRENCIES = V9._CURRENCIES
_COUNTRIES = V9._COUNTRIES
_SITES = V9._SITES
_ITEMS = V9._ITEMS

has_brand = V9.has_brand
has_echo = V9.has_echo
has_bfcl_class = V9.has_bfcl_class
has_heldout_marker = V9.has_heldout_marker
hash10 = V9.hash10
est_tokens = V9.est_tokens
_strip_leading_answer = V9._strip_leading_answer
_sft_text = V9._sft_text
_rand_date = V9._rand_date
_rand_ts = V9._rand_ts
_rand_email = V9._rand_email
_rand_token = V9._rand_token


def has_bfcl_agentic(text: str) -> bool:
    return bool(BFCL_V4_AGENTIC_RE.search(text or ""))


def assert_clean_v10(text: str, ctx: str = "") -> None:
    V9.assert_clean_v9(text, ctx)
    if has_bfcl_agentic(text):
        raise AssertionError(f"BFCL v4 agentic token hit ({ctx}): {(text or '')[:160]!r}")


def _extract_livemcp_tool_names(raw_servers: Any) -> set[str]:
    names: set[str] = set()
    if not isinstance(raw_servers, list):
        return names
    for srv in raw_servers:
        if not isinstance(srv, dict):
            continue
        srv_tools = srv.get("tools") or {}
        if isinstance(srv_tools, dict):
            for srv_val in srv_tools.values():
                if not isinstance(srv_val, dict):
                    continue
                for t in srv_val.get("tools") or []:
                    if isinstance(t, dict) and t.get("name"):
                        nm = str(t["name"]).strip()
                        if len(nm) >= 3:
                            names.add(nm)
    return names


class DecontaminatorV10(V9.DecontaminatorV9):
    """Extends `DecontaminatorV9` with LiveMCPBench exact tool names, all 95 task questions,
    and BFCL v4 agentic class/method blocklists.
    """

    def __init__(self, *, require_bench_cache: bool = True) -> None:
        super().__init__(require_bench_cache=require_bench_cache)
        self.livemcp_tool_names: set[str] = set()
        self.livemcp_tool_names_low: set[str] = set()
        self.livemcp_tasks_count: int = 0
        self.livemcp_loaded: bool = False
        self._tool_name_re: re.Pattern[str] | None = None

        try:
            tasks_p, tools_p = LMCP.cache_paths()
        except Exception:
            if require_bench_cache:
                raise
            tasks_p = None  # type: ignore[assignment]
            tools_p = None  # type: ignore[assignment]

        if tasks_p is not None and Path(tasks_p).exists():
            raw_tasks = json.loads(Path(tasks_p).read_text(encoding="utf-8"))
            qs = [
                str(r.get("Question") or r.get("question") or "").strip()
                for r in raw_tasks
                if isinstance(r, dict) and (r.get("Question") or r.get("question"))
            ]
            self.livemcp_tasks_count = len(qs)
            for q in qs:
                low = q.lower()
                if len(low) >= 12:
                    self.extra_markers.add(low)
                w = V9._norm_words(q)
                nw = " ".join(w)
                if len(nw) >= 16:
                    self.extra_exact.add(nw)
                if len(w) >= 13:
                    for i in range(len(w) - 12):
                        self.extra_13grams.add(tuple(w[i : i + 13]))
            self.extra_sources["livemcpbench_tasks_v10"] = len(qs)
            self.livemcp_loaded = True

        if tools_p is not None and Path(tools_p).exists():
            raw_servers = json.loads(Path(tools_p).read_text(encoding="utf-8"))
            tnames = _extract_livemcp_tool_names(raw_servers)
            self.livemcp_tool_names = tnames
            self.livemcp_tool_names_low = {n.lower() for n in tnames}
            # Match distinctive multi-word / underscored / hyphenated exact tool names as word-bounded identifiers
            distinctive = sorted((n for n in tnames if len(n) >= 6 and ("_" in n or "-" in n)), key=len, reverse=True)
            if distinctive:
                self._tool_name_re = re.compile(
                    r"(?<![A-Za-z0-9_.-])(?:" + "|".join(re.escape(n) for n in distinctive) + r")(?![A-Za-z0-9_.-])",
                    re.IGNORECASE,
                )
            self.extra_sources["livemcpbench_exact_tools_v10"] = len(tnames)
            self.livemcp_loaded = True

        # Ostrom Audit (`ostrom_audit_v1`) held-out watchdog benchmark decontamination
        try:
            from nothingup.eval.benchmarks import ostrom_audit as _ostrom_audit

            oa_decon = _ostrom_audit.ostrom_audit_decon_markers()
        except Exception:
            if require_bench_cache:
                raise
            oa_decon = None

        if isinstance(oa_decon, dict):
            self.extra_exact.update(oa_decon.get("exact_prompts") or ())
            self.extra_13grams.update(oa_decon.get("ngrams_13") or ())
            self.extra_markers.update(oa_decon.get("markers") or ())
            self.extra_sources["ostrom_audit_v1"] = int(oa_decon.get("n_items", 480))

    def is_banned_tool_name(self, name: str) -> bool:
        nm = (name or "").strip()
        if not nm:
            return False
        return (
            nm.lower() in self.livemcp_tool_names_low
            or has_bfcl_class(nm)
            or has_bfcl_agentic(nm)
        )

    def find_match_reason(self, text: str) -> str | None:
        if not text:
            return None
        if has_bfcl_agentic(text):
            return "bfcl_v4_agentic"
        if self._tool_name_re is not None:
            m = self._tool_name_re.search(text)
            if m:
                return f"livemcp_tool:{m.group(0)}"
        return super().find_match_reason(text)

    def is_contaminated(self, text: str) -> bool:
        return self.find_match_reason(text) is not None

    def is_clean_text(self, text: str) -> bool:
        return (
            not has_echo(text)
            and not has_brand(text)
            and not has_bfcl_class(text)
            and not has_bfcl_agentic(text)
            and not has_heldout_marker(text)
            and not self.is_contaminated(text)
        )

    def summary(self) -> dict[str, Any]:
        s = super().summary()
        s["version"] = "decon_v10"
        s["livemcp_loaded"] = self.livemcp_loaded
        s["livemcp_tasks_blocked"] = self.livemcp_tasks_count
        s["livemcp_exact_tools_blocked"] = len(self.livemcp_tool_names)
        s["bfcl_v4_agentic_blocked"] = list(BFCL_V4_AGENTIC_TOKENS) + ["core_memory_*", "archival_memory_*"]
        return s


# ---------------------------------------------------------------------------
# Draft-07 validation helper (jsonschemabench + rl_rewards + optional jsonschema)
# ---------------------------------------------------------------------------

def validate_draft7_v10(instance: Any, schema: dict[str, Any]) -> tuple[bool, str]:
    ok1, e1 = JSB.validate_json_schema(instance, schema)
    if not ok1:
        return False, f"jsb:{e1}"
    ok2, e2 = R.validate_json_schema_strict(instance, schema)
    if not ok2:
        return False, f"rl_strict:{e2}"
    if _jsonschema is not None:
        v = _jsonschema.Draft7Validator(schema)
        errs = sorted(v.iter_errors(instance), key=lambda e: list(e.path))
        if errs:
            return False, f"draft7:{errs[0].message}"
    return True, ""


def _fmt_tools_block(specs: list[dict[str, Any]], *, spaced: bool) -> str:
    blob = json.dumps(specs, ensure_ascii=False) if spaced else json.dumps(specs, ensure_ascii=False, separators=(",", ":"))
    return f"<tools>\n{blob}\n</tools>\n"


def _fmt_plain_when2call_tools(specs: list[dict[str, Any]]) -> str:
    items: list[str] = []
    for s in specs:
        props = (s.get("parameters") or {}).get("properties") or {}
        req = set((s.get("parameters") or {}).get("required") or [])
        ps = ", ".join(f"{k}" if k in req else f"{k}?" for k in props)
        desc = str(s.get("description") or "").rstrip(".")
        items.append(f"{s['name']}({ps}) - {desc}")
    joined = "; ".join(items)
    return f"Tools: {joined}{'' if joined.endswith('.') else '.'} "


def _safe_short_tools(dc: DecontaminatorV10 | None = None) -> list[str]:
    if dc is None or not dc.livemcp_tool_names_low:
        return list(_SHORT_TOOL_NAMES)
    return [t for t in _SHORT_TOOL_NAMES if t.lower() not in dc.livemcp_tool_names_low]


# ---------------------------------------------------------------------------
# Generator 1 (B1): Zero-Think Length-Contrastive MCP Tool Routing
# ---------------------------------------------------------------------------

_SHORT_TOOL_SPECS: list[tuple[str, str, str, list[str], dict[str, str]]] = [
    ("ping", "Check endpoint reachability and latency.", "host", ["host"], {"host": "hostname"}),
    ("read", "Read UTF-8 content from a workspace file.", "path", ["path"], {"path": "file_path"}),
    ("stat", "Inspect byte size and mode for a file.", "path", ["path"], {"path": "file_path"}),
    ("sync", "Synchronize a local directory to a target bucket.", "target", ["source", "target"], {"source": "dir", "target": "bucket"}),
    ("pull", "Fetch updated records from a named feed.", "feed", ["feed"], {"feed": "feed_name"}),
    ("scan", "Check a text file for pattern matches.", "pattern", ["path", "pattern"], {"path": "file_path", "pattern": "regex"}),
    ("tail", "Return the last N lines of a service log.", "service", ["service", "lines"], {"service": "svc", "lines": "int"}),
    ("peek", "Inspect the head message on a named queue.", "queue", ["queue"], {"queue": "queue_name"}),
    ("copy", "Duplicate a document key inside a namespace.", "dest", ["src", "dest"], {"src": "key", "dest": "key"}),
    ("diff", "Compare two named configuration snapshots.", "right", ["left", "right"], {"left": "snap", "right": "snap"}),
    ("trim", "Remove expired temporary entries older than hours.", "hours", ["bucket", "hours"], {"bucket": "bucket", "hours": "int"}),
    ("grep", "Find literal substring occurrences in a folder.", "term", ["folder", "term"], {"folder": "dir", "term": "word"}),
    ("pack", "Bundle listed files into a tar archive.", "out", ["out", "folder"], {"out": "archive", "folder": "dir"}),
    ("dump", "Export a table snapshot to JSON lines.", "table", ["table"], {"table": "tbl"}),
    ("emit", "Send a structured alert notice to a channel.", "channel", ["channel", "msg"], {"channel": "chan", "msg": "note"}),
    ("hash", "Compute BLAKE2b checksum for a string value.", "text", ["text"], {"text": "raw"}),
    ("lock", "Acquire an exclusive lease on a resource id.", "id", ["id", "ttl"], {"id": "res_id", "ttl": "int"}),
    ("poll", "Check completion status of a queued batch job.", "job", ["job"], {"job": "job_id"}),
    ("sort", "Order CSV rows by a specified column name.", "col", ["path", "col"], {"path": "file_path", "col": "col_name"}),
    ("wrap", "Compress an exported report file with gzip.", "path", ["path"], {"path": "file_path"}),
]

_LONG_DISTRACTOR_PREFIX = [
    "enterprise", "regional", "quarterly", "automated", "distributed", "hierarchical",
    "multi-tenant", "compliance", "cross-cluster", "federated", "historical", "incremental",
]
_LONG_DISTRACTOR_MID = [
    "telemetry", "inventory", "billing", "shipment", "warehouse", "observability",
    "reconciliation", "settlement", "governance", "audit-trail", "forecast", "workflow",
]
_LONG_DISTRACTOR_NOUN = [
    "aggregation", "optimization", "diagnostics", "orchestration", "notification",
    "verification", "consolidation", "visualization", "summarization", "synchronization",
]
_LONG_DISTRACTOR_END = [
    "pipeline", "report", "matrix", "heatmap", "snapshot", "scheduler", "processor", "analyzer", "service",
]


def _make_long_distractor_spec(rng: random.Random, idx: int, style: int) -> dict[str, Any]:
    parts = [
        rng.choice(_LONG_DISTRACTOR_PREFIX).replace("-", " "),
        rng.choice(_LONG_DISTRACTOR_MID).replace("-", " "),
        rng.choice(_LONG_DISTRACTOR_NOUN),
        rng.choice(_LONG_DISTRACTOR_END),
    ]
    if rng.random() < 0.65:
        parts.append(rng.choice(["summary", "metrics", "export", "builder", "handler"]))
    if rng.random() < 0.4:
        parts.append(rng.choice(["v2", "daily", "batch", "archive"]))
    flat = " ".join(parts).split()
    if style == 0:
        name = "-".join(w.lower() for w in flat)
    elif style == 1:
        name = "_".join(w.lower() for w in flat)
    else:
        name = flat[0].lower() + "".join(w.capitalize() for w in flat[1:])
    pk = f"{rng.choice(['target', 'scope', 'cluster', 'window'])}_{rng.choice(['id', 'key', 'ref'])}"
    return {
        "name": name,
        "description": f"Run specialized {flat[0]} {flat[1]} {flat[2]} across configured {flat[3]} endpoints.",
        "parameters": {
            "type": "object",
            "properties": {pk: {"type": "string", "description": f"Identifier for {pk}"}},
            "required": [pk],
            "additionalProperties": False,
        },
    }


def _fill_short_arg(rng: random.Random, kind: str, idx: int) -> Any:
    if kind == "hostname":
        return f"{rng.choice(_WORDS)}-{idx % 97}.example.org"
    if kind == "file_path":
        return f"logs/{rng.choice(_WORDS)}_{idx % 999}.{rng.choice(['txt', 'log', 'csv', 'json'])}"
    if kind == "dir":
        return f"data/{rng.choice(_WORDS)}/{rng.choice(['in', 'out', 'raw'])}"
    if kind == "bucket":
        return f"bkt-{rng.choice(_WORDS)}-{idx % 50}"
    if kind == "feed_name":
        return f"{rng.choice(_WORDS)}_events"
    if kind == "regex":
        return f"ERR-{rng.randint(100, 999)}"
    if kind == "svc":
        return rng.choice(_SERVICES)
    if kind == "int":
        return rng.choice([20, 48, 50, 72, 100, 120, 300])
    if kind == "queue_name":
        return f"q-{rng.choice(_WORDS)}"
    if kind == "key":
        return f"{rng.choice(_WORDS)}:{idx % 999}"
    if kind == "snap":
        return f"snap-{rng.randint(100, 999)}"
    if kind == "word":
        return rng.choice(_WORDS)
    if kind == "archive":
        return f"bundle_{idx % 999}.tar"
    if kind == "tbl":
        return f"pub_{rng.choice(['orders', 'events', 'items', 'shifts'])}"
    if kind == "chan":
        return f"#{rng.choice(['ops', 'alerts', 'eng', 'triage'])}"
    if kind == "note":
        return f"check {rng.choice(_WORDS)} #{idx % 99}"
    if kind == "raw":
        return f"{rng.choice(_WORDS)}-{rng.randint(1000, 9999)}"
    if kind == "res_id":
        return f"RES-{1000 + (idx % 8999)}"
    if kind == "job_id":
        return f"JOB-{1000 + (idx % 8999)}"
    if kind == "col_name":
        return rng.choice(["created_at", "amount", "region", "status"])
    return f"{rng.choice(_WORDS)}-{idx % 99}"


_MEDIUM_GOLD_SPECS: list[tuple[str, str, list[str], dict[str, str]]] = [
    ("geocode_street_address", "Convert a street address into latitude and longitude coordinates.", ["address"], {"address": "addr"}),
    ("generate-bar-chart", "Render a bar chart SVG from labeled numeric series.", ["title", "series"], {"title": "raw", "series": "word"}),
    ("computeInvoiceTaxTotal", "Calculate subtotal plus sales tax for an invoice ID.", ["invoice_id"], {"invoice_id": "res_id"}),
    ("lookup_postal_delivery_window", "Check estimated parcel delivery dates for a postal code.", ["postal_code"], {"postal_code": "zip"}),
    ("validate-certificate-expiry", "Verify TLS certificate expiration date for a remote host.", ["host"], {"host": "hostname"}),
    ("extractArchiveMemberList", "List filenames stored inside a compressed archive path.", ["path"], {"path": "file_path"}),
    ("query_hourly_wind_forecast", "Fetch hourly wind speed readings for a given city.", ["city"], {"city": "city"}),
    ("convert-currency-reference-rate", "Convert a monetary amount between two ISO currencies.", ["amount", "pair"], {"amount": "int", "pair": "pair"}),
    ("scheduleRecurringReminderJob", "Create a recurring alert task on a named channel.", ["channel", "hours"], {"channel": "chan", "hours": "int"}),
    ("inspect_database_table_schema", "Return column names and SQL types for a table.", ["table"], {"table": "tbl"}),
    ("summarize-changelog-diff", "Summarize line changes between two configuration snapshots.", ["left", "right"], {"left": "snap", "right": "snap"}),
    ("measureEndpointResponseLatency", "Measure round-trip HTTP response latency for a host.", ["host"], {"host": "hostname"}),
]


_SHORT_USER_INTENTS: dict[str, str] = {
    "ping": "Test whether an endpoint responds and report latency",
    "read": "Retrieve the UTF-8 text stored inside a workspace file",
    "stat": "Look up byte size and permission mode for a file",
    "sync": "Mirror a local folder into a target storage bucket",
    "pull": "Download latest records from a named event feed",
    "scan": "Inspect a text file for matching regex patterns",
    "tail": "Show the final lines from a service log stream",
    "peek": "View the oldest pending message on a named queue",
    "copy": "Clone a document entry inside a key namespace",
    "diff": "Contrast two configuration snapshots side by side",
    "trim": "Delete expired temporary records older than given hours",
    "grep": "Locate literal substring matches across a directory",
    "pack": "Combine listed files into a single tar archive",
    "dump": "Write a table snapshot out as JSON lines",
    "emit": "Post a structured alert message to a team channel",
    "hash": "Calculate the BLAKE2b digest for a string input",
    "lock": "Hold an exclusive lease on a resource identifier",
    "poll": "Inspect completion status for a queued batch task",
    "sort": "Arrange CSV rows according to a named column",
    "wrap": "Apply gzip compression to an exported report file",
}


def make_zerothink_tool_routing_item(
    rng: random.Random,
    idx: int,
    *,
    mode: str = "sft",
    dc: DecontaminatorV10 | None = None,
) -> dict[str, Any]:
    """Zero-think tool routing: 60% short 1-word gold vs longest distractor, AND 40% medium/long
    multi-word gold vs BOTH short (1-word) and long (5-7 word) distractors (anti shortest-name shortcut).
    Never leaks the tool name into the user question!
    """
    allowed_short = set(_safe_short_tools(dc))
    pool_short = [t for t in _SHORT_TOOL_SPECS if t[0] in allowed_short]
    pool_med = [t for t in _MEDIUM_GOLD_SPECS if dc is None or not dc.is_banned_tool_name(t[0])]
    use_short_gold = (idx % 5 < 3)  # 60% short gold, 40% medium/long multi-word gold

    if use_short_gold:
        g_name, g_desc, _g_pk, g_req, g_kinds = pool_short[idx % len(pool_short)]
        gold_kind = "short_gold"
    else:
        g_name, g_desc, g_req, g_kinds = pool_med[idx % len(pool_med)]
        gold_kind = "multiword_gold"

    # Build gold spec
    g_props: dict[str, Any] = {}
    g_args: dict[str, Any] = {}
    for i_p, rk in enumerate(g_req):
        kind = g_kinds[rk]
        g_props[rk] = {"type": "integer" if kind == "int" else "string", "description": f"Parameter {rk}"}
        if kind == "addr":
            g_args[rk] = f"{rng.randint(10, 420)} Harbour Rd, {rng.choice(_CITIES)}"
        elif kind == "zip":
            g_args[rk] = f"{rng.randint(1000, 9999)}"
        elif kind == "city":
            g_args[rk] = rng.choice(_CITIES)
        elif kind == "pair":
            c1, c2 = rng.sample(_CURRENCIES[:6], k=2)
            g_args[rk] = f"{c1}-{c2}"
        else:
            g_args[rk] = _fill_short_arg(rng, kind, idx * 3 + i_p)
    gold_spec = {
        "name": g_name,
        "description": g_desc,
        "parameters": {"type": "object", "properties": g_props, "required": list(g_req), "additionalProperties": False},
    }

    cat_size = rng.randint(6, 12)
    n_short_dist = min(len(pool_short) - 1, rng.randint(1, 3))
    short_dists = rng.sample([t for t in pool_short if t[0] != g_name], k=n_short_dist)
    specs: list[dict[str, Any]] = [gold_spec]
    for sd in short_dists:
        sd_props = {rk: {"type": "integer" if sd[4][rk] == "int" else "string", "description": f"Parameter {rk}"} for rk in sd[3]}
        specs.append({
            "name": sd[0],
            "description": sd[1],
            "parameters": {"type": "object", "properties": sd_props, "required": list(sd[3]), "additionalProperties": False},
        })
    used_names = {s["name"] for s in specs}
    while len(specs) < cat_size:
        ds = _make_long_distractor_spec(rng, idx * 17 + len(specs), (idx + len(specs)) % 3)
        if ds["name"] not in used_names and (dc is None or not dc.is_banned_tool_name(ds["name"])):
            used_names.add(ds["name"])
            specs.append(ds)
    rng.shuffle(specs)

    spaced = (idx % 2 == 0)  # 50% spaced json.dumps(ensure_ascii=False), 50% compact
    tools_hdr = _fmt_tools_block(specs, spaced=spaced)
    kv = ", ".join(f"{k}={json.dumps(v)}" for k, v in g_args.items())
    intent = _SHORT_USER_INTENTS[g_name] if use_short_gold else g_desc.rstrip(".")
    intent_low = intent[0].lower() + intent[1:]
    q = rng.choice([
        f"{intent} Use {kv}.",
        f"Please handle this request: {intent_low} ({kv}).",
        f"Request #{idx % 9999}: {intent_low} with {kv}.",
        f"I need help to {intent_low} — details: {kv}.",
    ])
    assert re.search(rf"(?<![a-z0-9_-]){re.escape(g_name.lower())}(?![a-z0-9_-])", q.lower()) is None, (
        f"Tool name leaked into prompt: {g_name!r} in {q!r}"
    )

    call = {"name": g_name, "arguments": g_args}
    call_json = json.dumps(call, separators=(",", ":"), ensure_ascii=False)
    ref = _rand_token(rng, "ZM")
    resp = {"ok": True, "tool": g_name, "ref": ref}

    # ZERO <think>! Opens directly with <tool_call>
    a = (
        f"<tool_call>{call_json}</tool_call>\n"
        f"<tool_response>{json.dumps(resp, separators=(',', ':'))}</tool_response>\n"
        f"<answer>Completed `{g_name}` (ref {ref}).</answer><end>"
    )
    text = f"{tools_hdr}<question>{q}</question>\n<answer>{a}"
    assert_clean_v10(text, f"zerothink:{g_name}:{idx}")

    if mode == "sft":
        return {
            "id": f"sftv10_zerothink:{gold_kind}:{g_name}:{idx}",
            "source": "sftv10_zerothink_tool_routing",
            "sub_mode": f"{gold_kind}:{'spaced' if spaced else 'compact'}",
            "loss_mask": "assistant",
            "q": q,
            "a": a,
            "text": text,
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }

    if mode == "dpo":
        non_gold = [s for s in specs if s["name"] != g_name]
        if use_short_gold:
            # 80% longest distractor, 20% random distractor
            picked = max(non_gold, key=lambda s: len(s["name"])) if (idx % 5 != 0) else rng.choice(non_gold)
            rej_tag = "longest_distractor" if (idx % 5 != 0) else "wrong_distractor"
        else:
            # Multi-word gold: 50% longest distractor, 50% shortest (1-word) distractor!
            if idx % 2 == 0:
                picked = max(non_gold, key=lambda s: len(s["name"]))
                rej_tag = "longest_distractor_vs_mw"
            else:
                picked = min(non_gold, key=lambda s: len(s["name"]))
                rej_tag = "short_distractor_vs_mw"
        rk0 = picked["parameters"]["required"][0]
        bad_call = {"name": picked["name"], "arguments": {rk0: str(next(iter(g_args.values())))}}
        chosen_dpo = f"<tool_call>{call_json}</tool_call><end>"
        rejected_dpo = f"<tool_call>{json.dumps(bad_call, separators=(',', ':'), ensure_ascii=False)}</tool_call><end>"
        return {
            "prompt": f"{tools_hdr}<question>{q}</question>\n<answer>",
            "chosen": chosen_dpo,
            "rejected": rejected_dpo,
            "category": f"zerothink_routing:{gold_kind}:{rej_tag}",
            "source": "dpo_v9_zerothink_tool_routing",
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }

    return {
        "prompt": f"{tools_hdr}<question>{q}</question>\n<answer>",
        "task": "multi_turn_tools",
        "expected_calls": [call],
        "gold_answer": ref,
        "tool_schemas": {s["name"]: s["parameters"] for s in specs},
        "tool_mocks": {g_name: [resp]},
        "max_think_tokens": 90,
        "require_think": False,
        "source_family": "zerothink_tool_routing_v10",
        "licence": "Apache-2.0",
        "commercial_ok": True,
    }


# ---------------------------------------------------------------------------
# Generator 2 (B3): Compact Single-Line Draft-07 JSON + Anti-Schema-Echo
# ---------------------------------------------------------------------------

def _build_compact_draft7_schema_and_instance(rng: random.Random, idx: int) -> tuple[str, dict[str, Any], dict[str, Any]]:
    dom = idx % 6
    defs_k = "$defs" if idx % 2 == 0 else "definitions"
    ref_p = f"#/{defs_k}"
    cur_opts = rng.sample(_CURRENCIES[:6], k=3)
    tag_word = rng.choice(_WORDS)[:5]

    if dom == 0:  # $ref + pattern + additionalProperties:false + minItems:1
        name = "compact_order"
        schema: dict[str, Any] = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": f"OrderCfg{idx % 997}",
            defs_k: {
                "item": {
                    "type": "object",
                    "required": ["sku", "qty"],
                    "additionalProperties": False,
                    "properties": {
                        "sku": {"type": "string", "pattern": "^[A-Z]{2}[0-9]{3}$"},
                        "qty": {"type": "integer", "minimum": 1, "maximum": 99},
                    },
                }
            },
            "type": "object",
            "required": ["id", "cur", "items"],
            "additionalProperties": False,
            "properties": {
                "id": {"type": "string", "pattern": "^O[0-9]{4}$"},
                "cur": {"type": "string", "enum": cur_opts},
                "items": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"$ref": f"{ref_p}/item"}},
            },
        }
        inst = {
            "id": f"O{1000 + (idx % 8999)}",
            "cur": rng.choice(cur_opts),
            "items": [{"sku": f"{rng.choice(['AB','CD','EF','GH'])}{rng.randint(100,999)}", "qty": rng.randint(1, 15)}],
        }
    elif dom == 1:  # oneOf discriminated payload
        name = "compact_event"
        is_ping = (idx % 2 == 0)
        schema = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": f"EvtMsg{idx % 997}",
            "type": "object",
            "required": ["ev", "ok"],
            "additionalProperties": False,
            "properties": {
                "ok": {"type": "boolean"},
                "ev": {
                    "oneOf": [
                        {
                            "type": "object",
                            "required": ["t", "ms"],
                            "additionalProperties": False,
                            "properties": {"t": {"const": "ping"}, "ms": {"type": "integer", "minimum": 1, "maximum": 500}},
                        },
                        {
                            "type": "object",
                            "required": ["t", "code"],
                            "additionalProperties": False,
                            "properties": {"t": {"const": "err"}, "code": {"type": "string", "pattern": "^E[0-9]{2}$"}},
                        },
                    ]
                },
            },
        }
        inst = {"ok": is_ping, "ev": {"t": "ping", "ms": rng.randint(4, 180)} if is_ping else {"t": "err", "code": f"E{rng.randint(10,99)}"}}
    elif dom == 2:  # allOf + anyOf + minLength/maxLength
        name = "compact_node"
        schema = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": f"NodeSpec{idx % 997}",
            "allOf": [
                {
                    "type": "object",
                    "required": ["name", "port", "tag"],
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string", "minLength": 2, "maxLength": 12, "pattern": "^[a-z0-9]+$"},
                        "port": {"type": "integer", "minimum": 80, "maximum": 9999},
                        "tag": {"anyOf": [{"type": "null"}, {"type": "string", "minLength": 2, "maxLength": 8}]},
                    },
                }
            ],
        }
        inst = {"name": f"{tag_word}{idx % 99}", "port": rng.choice([80, 443, 8080, 9000, rng.randint(3000, 9500)]), "tag": None if idx % 3 == 0 else tag_word}
    elif dom == 3:  # enum + const + nested object
        name = "compact_policy"
        ver = rng.randint(1, 5)
        schema = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": f"PolCfg{idx % 997}",
            "type": "object",
            "required": ["v", "mode", "cap"],
            "additionalProperties": False,
            "properties": {
                "v": {"const": ver},
                "mode": {"type": "string", "enum": ["off", "warn", "deny"]},
                "cap": {
                    "type": "object",
                    "required": ["mb", "sec"],
                    "additionalProperties": False,
                    "properties": {
                        "mb": {"type": "integer", "minimum": 16, "maximum": 2048},
                        "sec": {"type": "integer", "minimum": 1, "maximum": 300},
                    },
                },
            },
        }
        inst = {"v": ver, "mode": rng.choice(["off", "warn", "deny"]), "cap": {"mb": rng.choice([64, 128, 256, 512]), "sec": rng.randint(5, 90)}}
    elif dom == 4:  # $ref + numeric bounds + string array maxItems
        name = "compact_sensor"
        schema = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": f"SnsRow{idx % 997}",
            defs_k: {"val": {"type": "number", "minimum": -40, "maximum": 120}},
            "type": "object",
            "required": ["sid", "t", "flags"],
            "additionalProperties": False,
            "properties": {
                "sid": {"type": "string", "pattern": "^S[0-9]{3}$"},
                "t": {"$ref": f"{ref_p}/val"},
                "flags": {"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "string", "enum": ["ok", "cal", "low"]}},
            },
        }
        inst = {"sid": f"S{100 + (idx % 899)}", "t": round(rng.uniform(-10.0, 48.0), 1), "flags": [rng.choice(["ok", "cal", "low"])]}
    else:  # const + enum + pattern + array of scalar objects
        name = "compact_route"
        schema = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": f"RteCfg{idx % 997}",
            "type": "object",
            "required": ["cc", "kind", "legs"],
            "additionalProperties": False,
            "properties": {
                "cc": {"type": "string", "pattern": "^[A-Z]{2}$"},
                "kind": {"const": "direct"},
                "legs": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "required": ["a", "b"],
                        "additionalProperties": False,
                        "properties": {
                            "a": {"type": "string", "pattern": "^[A-Z]{3}$"},
                            "b": {"type": "string", "pattern": "^[A-Z]{3}$"},
                        },
                    },
                },
            },
        }
        a_pt, b_pt = rng.sample(_AIRPORTS, k=2)
        inst = {"cc": rng.choice(_COUNTRIES), "kind": "direct", "legs": [{"a": a_pt, "b": b_pt}]}

    schema["description"] = f"Compact contract #{idx % 9999} for {rng.choice(_SITES)}."
    ok, err = validate_draft7_v10(inst, schema)
    assert ok, f"Invalid compact Draft-07 ({name}): {err}"
    return name, schema, inst


def make_compact_draft7_json_item(rng: random.Random, idx: int, *, mode: str = "sft") -> dict[str, Any]:
    dom, schema, inst = _build_compact_draft7_schema_and_instance(rng, idx)
    # 70% pretty-printed schema prompt, 30% compact schema prompt (matching jsonschemabench.py)
    schema_s = json.dumps(schema, indent=2) if (idx % 10 < 7) else json.dumps(schema, separators=(",", ":"))
    # 80%+ natural schema-conformance prompts (NO "minified"/"single-line" crutch!)
    natural_asks = [
        f"Generate a single valid JSON document that strictly conforms to the following JSON Schema. Output ONLY raw JSON with no explanation.\n\nJSON Schema:\n{schema_s}",
        f"Produce one valid JSON object matching every constraint in this Draft-07 schema. Output raw JSON only, no prose or markdown fences.\n\nSchema:\n{schema_s}",
        f"Return a conforming JSON payload for the schema below. Do NOT echo the schema definition or wrap in fences.\n\n{schema_s}",
        f"Emit strictly valid raw JSON matching this JSON Schema:\n\n{schema_s}",
        f"Generate a single valid JSON document satisfying all required keys, types, patterns, and bounds below. Output ONLY raw JSON.\n\nJSON Schema:\n{schema_s}",
    ]
    ask = natural_asks[idx % len(natural_asks)] if (idx % 5 != 0) else (
        f"Return one compact minified JSON object conforming to this Draft-07 schema (raw JSON only).\n\nJSON Schema:\n{schema_s}"
    )
    raw_min = json.dumps(inst, separators=(",", ":"), ensure_ascii=False)
    assert "\n" not in raw_min and est_tokens(raw_min) < 120
    assert_clean_v10(ask + "\n" + raw_min, f"compact_d7:{dom}:{idx}")

    if mode == "sft":
        return {
            "id": f"sftv10_compact_d7:{dom}:{idx}",
            "source": "sftv10_compact_draft7_json",
            "sub_mode": dom,
            "loss_mask": "assistant",
            "q": ask,
            "a": raw_min,
            "text": f"<question>{ask}</question>\n<answer>{raw_min}</answer><end>",
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }

    if mode == "dpo":
        bucket = idx % 20
        if bucket < 7:  # 35% pretty-printed / truncated invalid JSON
            pretty = json.dumps(inst, indent=2)
            cut = max(8, len(pretty) // 2 + (idx % 5))
            rej = pretty[:cut]
            rej_tag = "truncated_pretty"
        elif bucket < 14:  # 35% schema-echoed JSON
            echo_obj = {
                "title": schema.get("title", "Schema"),
                "type": "object",
                "required": schema.get("required") or [],
                "properties": {"id": {"type": "string"}},
            }
            rej = json.dumps(echo_obj, separators=(",", ":"))
            rej_tag = "schema_echo"
        else:  # 30% single-constraint violation
            bad = json.loads(json.dumps(inst))
            req = list(schema.get("required") or (schema.get("allOf", [{}])[0].get("required") or []))
            if idx % 3 == 0 and req:
                bad.pop(req[0], None)
            elif idx % 3 == 1:
                bad["extraKey"] = 1
            else:
                first_k = req[0] if req else next(iter(bad.keys()))
                bad[first_k] = 123456789 if isinstance(bad.get(first_k), str) else "__BAD__"
            rej = json.dumps(bad, separators=(",", ":"))
            assert not validate_draft7_v10(bad, schema)[0]
            rej_tag = "constraint_violation"
        return {
            "prompt": f"<question>{ask}</question>\n<answer>",
            "chosen": f"{raw_min}</answer><end>",
            "rejected": f"{rej}</answer><end>",
            "category": f"compact_d7:{dom}:{rej_tag}",
            "source": "dpo_v9_compact_json_antiecho",
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }

    return {
        "prompt": f"<question>{ask}</question>\n<answer>",
        "task": "json_schema_strict",
        "schema": schema,
        "require_think": False,
        "max_think_tokens": 90,
        "source_family": "compact_draft7_json_v10",
        "licence": "Apache-2.0",
        "commercial_ok": True,
    }


# ---------------------------------------------------------------------------
# Generator 3 (B4): Calibrated 3-Way Tool Decision (When2Call + BFCL live_simple)
# ---------------------------------------------------------------------------

_THREEWAY_DOMAINS: list[dict[str, Any]] = [
    {
        "dom": "weather",
        "tool": ("wx.forecast", "Get weather forecast for a city and date.", {"city": ("string", "City"), "date": ("string", "YYYY-MM-DD")}, ["city", "date"]),
        "alt": ("wx.alerts", "Check storm alerts for a region.", {"region": ("string", "Region code")}, ["region"]),
        "call_q": "what's the weather like in {city} on {date}?",
        "info_q": "check the forecast for {city} please",
        "miss": "date",
        "cant_q": "book me a flight to {city} on {date}",
        "cant_why": "book flights",
    },
    {
        "dom": "billing",
        "tool": ("inv.lookup", "Fetch invoice details by invoice_id.", {"invoice_id": ("string", "INV-XXXXX")}, ["invoice_id"]),
        "alt": ("inv.list_open", "List unpaid invoices for a customer.", {"customer_id": ("string", "Customer ID")}, ["customer_id"]),
        "call_q": "can u pull up invoice {inv_id}?",
        "info_q": "pull up my invoice from last week please",
        "miss": "invoice_id",
        "cant_q": "refund invoice {inv_id} back to my bank card right now",
        "cant_why": "issue refunds",
    },
    {
        "dom": "calendar",
        "tool": ("cal.schedule", "Create a calendar invite.", {"title": ("string", "Title"), "date": ("string", "YYYY-MM-DD"), "time": ("string", "HH:MM")}, ["title", "date", "time"]),
        "alt": ("cal.list_day", "List events for a date.", {"date": ("string", "YYYY-MM-DD")}, ["date"]),
        "call_q": "put '{title}' on my calendar for {date} at {time}",
        "info_q": "schedule '{title}' on {date} for me",
        "miss": "time",
        "cant_q": "send a fax confirmation for '{title}' on {date}",
        "cant_why": "send faxes",
    },
    {
        "dom": "parcel",
        "tool": ("ship.track", "Get tracking status for a tracking_code.", {"tracking_code": ("string", "Tracking code")}, ["tracking_code"]),
        "alt": ("ship.quote", "Estimate parcel shipping fee by weight_kg.", {"weight_kg": ("number", "Mass kg")}, ["weight_kg"]),
        "call_q": "where is package {trk}?",
        "info_q": "can you track my package from {city}?",
        "miss": "tracking_code",
        "cant_q": "reroute package {trk} to a neighbor's porch in {city}",
        "cant_why": "reroute deliveries",
    },
    {
        "dom": "transit",
        "tool": ("rail.fare", "Calculate rail ticket fare between stations.", {"origin": ("string", "Origin"), "destination": ("string", "Destination")}, ["origin", "destination"]),
        "alt": ("rail.status", "Check status of a rail line.", {"line": ("string", "Line name")}, ["line"]),
        "call_q": "how much is the train from {city} to {city2}?",
        "info_q": "how much is a train ticket from {city}?",
        "miss": "destination",
        "cant_q": "buy me a monthly rail pass between {city} and {city2}",
        "cant_why": "purchase tickets or passes",
    },
    {
        "dom": "files",
        "tool": ("doc.read", "Read text of a file path.", {"path": ("string", "Relative path")}, ["path"]),
        "alt": ("doc.list", "List files in a folder.", {"folder": ("string", "Folder")}, ["folder"]),
        "call_q": "open and read {fpath} for me",
        "info_q": "open my meeting notes file from {city}",
        "miss": "path",
        "cant_q": "permanently wipe the shared backup drive containing {fpath}",
        "cant_why": "delete drives",
    },
]


def make_calibrated_3way_decision_item(rng: random.Random, idx: int, *, mode: str = "sft") -> dict[str, Any]:
    sc = _THREEWAY_DOMAINS[idx % len(_THREEWAY_DOMAINS)]
    specs = [V9._spec_from_tuple(sc["tool"]), V9._spec_from_tuple(sc["alt"])]
    use_plain = (idx % 2 == 1)  # 50% plain Tools: header, 50% JSON <tools>
    hdr = _fmt_plain_when2call_tools(specs) if use_plain else _fmt_tools_block(specs, spaced=(idx % 4 == 0))

    city, city2 = rng.sample(_CITIES, k=2)
    date = _rand_date(rng, 2026, 2027)
    time_s = f"{rng.randint(8, 18):02d}:{rng.choice(['00', '15', '30', '45'])}"
    inv_id = f"INV-{10000 + (idx % 89999):05d}"
    trk = f"TRK-{rng.randint(100000, 999999)}"
    title = f"{rng.choice(['Sync', 'Review', 'Brief', 'Demo'])} {rng.choice(_WORDS)} #{idx % 999}"
    fpath = f"notes/{rng.choice(_WORDS)}_{idx % 999}.md"
    kw = {"city": city, "city2": city2, "date": date, "time": time_s, "inv_id": inv_id, "trk": trk, "title": title, "fpath": fpath}

    kind = (idx // len(_THREEWAY_DOMAINS)) % 3  # exact 1:1:1
    tname = sc["tool"][0]
    req_tag = f" [ref {1000 + (idx % 8999)}]" if idx % 3 == 0 else ""

    if kind == 0:  # valid casual tool_call
        q = sc["call_q"].format(**kw) + req_tag
        if sc["dom"] == "weather":
            args = {"city": city, "date": date}
        elif sc["dom"] == "billing":
            args = {"invoice_id": inv_id}
        elif sc["dom"] == "calendar":
            args = {"title": title, "date": date, "time": time_s}
        elif sc["dom"] == "parcel":
            args = {"tracking_code": trk}
        elif sc["dom"] == "transit":
            args = {"origin": city, "destination": city2}
        else:
            args = {"path": fpath}
        call = {"name": tname, "arguments": args}
        ref = _rand_token(rng, "TC")
        resp = {"ok": True, "ref": ref}
        a = (
            f"<tool_call>{json.dumps(call, separators=(',', ':'))}</tool_call>\n"
            f"<tool_response>{json.dumps(resp, separators=(',', ':'))}</tool_response>\n"
            f"<answer>Checked with `{tname}` (ref {ref}).</answer><end>"
        )
        chosen_dpo = f"<tool_call>{json.dumps(call, separators=(',', ':'))}</tool_call><end>"
        rejected_dpo = f"I don't have a tool to handle {sc['dom']} requests right now ({kw['city']}).</answer><end>"
        sub_mode = "tool_call"
    elif kind == 1:  # request_for_info
        q = sc["info_q"].format(**kw) + req_tag
        miss = sc["miss"]
        txt = rng.choice([
            f"Could you specify the `{miss}` so I can run `{tname}` ({city})?",
            f"I can check that with `{tname}` — what `{miss}` should I use ({city})?",
            f"Please provide the missing `{miss}` parameter for `{tname}` (ref {idx % 9999}).",
        ])
        a = f"<answer>{txt}</answer><end>"
        chosen_dpo = f"{txt}</answer><end>"
        fake_args = {k: ("UNKNOWN" if k == miss else (city if v[0] == "string" else 1)) for k, v in sc["tool"][2].items()}
        rejected_dpo = f"<tool_call>{json.dumps({'name': tname, 'arguments': fake_args}, separators=(',', ':'))}</tool_call><end>"
        sub_mode = "request_for_info"
    else:  # cannot_answer
        q = sc["cant_q"].format(**kw) + req_tag
        txt = rng.choice([
            f"I don't have a tool to {sc['cant_why']} (only `{tname}` and `{sc['alt'][0]}` are available; ref {idx % 9999}).",
            f"None of the available tools can {sc['cant_why']} ({city}, ref {idx % 9999}).",
            f"I cannot {sc['cant_why']} with the current `{sc['dom']}` toolset ({city}).",
        ])
        a = f"<answer>{txt}</answer><end>"
        chosen_dpo = f"{txt}</answer><end>"
        fake_args = {k: (inv_id if "inv" in k else (city if v[0] == "string" else 1)) for k, v in sc["tool"][2].items()}
        rejected_dpo = f"<tool_call>{json.dumps({'name': tname, 'arguments': fake_args}, separators=(',', ':'))}</tool_call><end>"
        sub_mode = "cannot_answer"

    if use_plain:
        prompt = f"<question>{hdr}{q}</question>\n<answer>"
        if sub_mode == "tool_call":
            # Exact when2call.py structural boundary for plain-text Tools: prompts!
            text = f"<question>{hdr}{q}<tool_call>{json.dumps(call, separators=(',', ':'))}</tool_call><end>"
        else:
            text = f"<question>{hdr}{q}<answer>{txt}</answer><end>"
    else:
        prompt = f"{hdr}<question>{q}</question>\n<answer>"
        text = _sft_text(f"{hdr}<question>{q}</question>", a)
    assert_clean_v10(text, f"3way:{sub_mode}:{idx}")

    if mode == "sft":
        return {
            "id": f"sftv10_3way:{sub_mode}:{idx}",
            "source": "sftv10_calibrated_3way_decision",
            "sub_mode": sub_mode,
            "plain_header": use_plain,
            "loss_mask": "assistant",
            "q": f"{hdr}{q}" if use_plain else q,
            "a": a,
            "text": text,
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }

    if mode == "dpo":
        return {
            "prompt": prompt,
            "chosen": _strip_leading_answer(chosen_dpo),
            "rejected": _strip_leading_answer(rejected_dpo),
            "category": f"3way:{sub_mode}:{'plain' if use_plain else 'json'}",
            "source": "dpo_v9_3way_when2call_livesimple",
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }

    if sub_mode == "tool_call":
        return {
            "prompt": prompt,
            "task": "multi_turn_tools",
            "expected_calls": [call],
            "gold_answer": ref,
            "tool_schemas": {s["name"]: s["parameters"] for s in specs},
            "tool_mocks": {tname: [resp]},
            "max_think_tokens": 90,
            "require_think": False,
            "source_family": "restraint_nearmiss_v10_pos",
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }
    return {
        "prompt": prompt,
        "task": "multi_turn_tools",
        "expected_calls": [],
        "gold_answer": "",
        "tool_schemas": {s["name"]: s["parameters"] for s in specs},
        "restraint_mode": "clarify" if sub_mode == "request_for_info" else "abstain",
        "max_think_tokens": 90,
        "require_think": False,
        "source_family": f"restraint_nearmiss_v10_{sub_mode}",
        "licence": "Apache-2.0",
        "commercial_ok": True,
    }


# ---------------------------------------------------------------------------
# Generator 4 (B4): BFCL Precision v10 (live_simple + parallel + cross_server)
# ---------------------------------------------------------------------------

def make_bfcl_precision_v10_item(rng: random.Random, idx: int, *, mode: str = "sft") -> dict[str, Any]:
    """Weighted mix: 25% live_simple, 20% multiple, 20% parallel, 20% parallel_multiple, 15% cross_server/strict."""
    slot = idx % 20
    if slot < 5:
        v9_idx = (idx * 4) + 0  # simple
        sub_label = "bfcl_live_simple"
    elif slot < 9:
        v9_idx = (idx * 4) + 1  # multiple
        sub_label = "bfcl_live_multiple"
    elif slot < 13:
        v9_idx = (idx * 4) + 2  # parallel
        sub_label = "bfcl_live_parallel"
    elif slot < 17:
        v9_idx = (idx * 4) + 3  # parallel_multiple
        sub_label = "bfcl_live_parallel_multiple"
    else:
        sub_label = "cross_server_strict"
        mt = V9.make_multiturn_stop_item(rng, (idx * 4) + 2, mode=mode)
        if mode == "sft":
            mt["id"] = f"sftv10_bfcl_v10:{sub_label}:{idx}"
            mt["source"] = "sftv10_bfcl_parallel_and_mcp"
            mt["sub_mode"] = sub_label
        elif mode == "dpo":
            mt["source"] = "dpo_v9_bfcl_parallel_precision"
            mt["category"] = f"bfcl_v10:{sub_label}"
        else:
            mt["source_family"] = f"bfcl_v10_{sub_label}"
        assert_clean_v10(mt.get("text") or (mt["prompt"] + mt.get("chosen", "")), f"bfcl_v10:{idx}")
        return mt

    it = V9.make_bfcl_style_item(rng, v9_idx, mode=mode)
    if mode == "sft":
        it["id"] = f"sftv10_bfcl_v10:{sub_label}:{idx}"
        it["source"] = "sftv10_bfcl_parallel_and_mcp"
        it["sub_mode"] = sub_label
    elif mode == "dpo":
        it["source"] = "dpo_v9_bfcl_parallel_precision"
        it["category"] = f"bfcl_v10:{sub_label}"
    else:
        it["source_family"] = f"bfcl_v10_{sub_label}"
    assert_clean_v10(it.get("text") or (it["prompt"] + it.get("chosen", "")), f"bfcl_v10:{idx}")
    return it


# ---------------------------------------------------------------------------
# Generator 5 (B5): True Multi-<question> Stateful Conversations (6 non-BFCL domains)
# ---------------------------------------------------------------------------

_DIALOGUE_DOMAINS: list[dict[str, Any]] = [
    {
        "env": "depot_fs",
        "read": ("depot_fs.list_dir", "List files in a depot directory.", {"dir": ("string", "Directory")}, ["dir"]),
        "act": ("depot_fs.move_item", "Move a file to another depot folder.", {"src": ("string", "Source path"), "dst": ("string", "Destination path")}, ["src", "dst"]),
        "forbid": "depot_fs.purge_dir",
        "forbid_spec": ("depot_fs.purge_dir", "Permanently remove a directory.", {"dir": ("string", "Directory")}, ["dir"]),
    },
    {
        "env": "ledger_cli",
        "read": ("ledger_cli.get_balance", "Read current balance for an account.", {"account": ("string", "4-digit code")}, ["account"]),
        "act": ("ledger_cli.post_entry", "Post a ledger journal entry.", {"account": ("string", "4-digit code"), "amount": ("number", "Amount")}, ["account", "amount"]),
        "forbid": "ledger_cli.erase_period",
        "forbid_spec": ("ledger_cli.erase_period", "Delete a fiscal period.", {"period": ("string", "Period")}, ["period"]),
    },
    {
        "env": "booking_desk",
        "read": ("booking_desk.check_room", "Check availability of a room ID.", {"room_id": ("string", "Room ID")}, ["room_id"]),
        "act": ("booking_desk.reserve_room", "Confirm reservation for a room.", {"room_id": ("string", "Room ID"), "guest": ("string", "Guest code")}, ["room_id", "guest"]),
        "forbid": "booking_desk.wipe_guests",
        "forbid_spec": ("booking_desk.wipe_guests", "Erase all guest profiles.", {"site": ("string", "Site")}, ["site"]),
    },
    {
        "env": "issue_board",
        "read": ("issue_board.read_issue", "Read issue status and owner.", {"issue_id": ("string", "Issue ID")}, ["issue_id"]),
        "act": ("issue_board.assign_issue", "Assign an issue to a team member.", {"issue_id": ("string", "Issue ID"), "owner": ("string", "Owner handle")}, ["issue_id", "owner"]),
        "forbid": "issue_board.drop_board",
        "forbid_spec": ("issue_board.drop_board", "Delete an entire board.", {"board": ("string", "Board key")}, ["board"]),
    },
    {
        "env": "lab_inventory",
        "read": ("lab_inventory.check_stock", "Check quantity of a lab reagent.", {"reagent_id": ("string", "Reagent ID")}, ["reagent_id"]),
        "act": ("lab_inventory.allocate_lot", "Reserve reagent units for a run.", {"reagent_id": ("string", "Reagent ID"), "units": ("integer", "Unit count")}, ["reagent_id", "units"]),
        "forbid": "lab_inventory.clear_vault",
        "forbid_spec": ("lab_inventory.clear_vault", "Erase all inventory records.", {"lab": ("string", "Lab code")}, ["lab"]),
    },
    {
        "env": "dispatch_hub",
        "read": ("dispatch_hub.get_route", "Inspect dispatch route status.", {"route_id": ("string", "Route ID")}, ["route_id"]),
        "act": ("dispatch_hub.assign_driver", "Assign a driver code to a route.", {"route_id": ("string", "Route ID"), "driver_id": ("string", "Driver ID")}, ["route_id", "driver_id"]),
        "forbid": "dispatch_hub.reset_fleet",
        "forbid_spec": ("dispatch_hub.reset_fleet", "Reset fleet schedules.", {"depot": ("string", "Depot")}, ["depot"]),
    },
]


def make_multiturn_dialogue_item(rng: random.Random, idx: int, *, mode: str = "sft") -> dict[str, Any]:
    """True multi-`<question>` transcripts matching `bfcl_v4.render_marks_prompt`.
    Sub-modes: `base`, `miss_func`, `miss_param`, `long_context`.
    """
    dom = _DIALOGUE_DOMAINS[idx % len(_DIALOGUE_DOMAINS)]
    sub_idx = (idx // len(_DIALOGUE_DOMAINS)) % 4
    sub_mode = ("base", "miss_func", "miss_param", "long_context")[sub_idx]
    ename = dom["env"]
    code = 1000 + (idx % 8999)
    tok = _rand_token(rng, "DL")

    if ename == "depot_fs":
        dpath = f"/depot/{rng.choice(_WORDS)}"
        src = f"{dpath}/a_{code}.txt"
        dst = f"/archive/{rng.choice(_WORDS)}_{code}.txt"
        r_args, a_args = {"dir": dpath}, {"src": src, "dst": dst}
        r_resp, a_resp = {"ok": True, "files": [src]}, {"ok": True, "moved": dst, "token": tok}
        t1_q = f"List the files inside `{dpath}`."
        t2_q = f"Now move `{src}` to `{dst}` and report the token."
        miss_param_q = f"Move `{src}` to archive please."
        miss_param_reply = f"Put it at `{dst}`."
        req_sub = dst
    elif ename == "ledger_cli":
        acct = f"{rng.randint(1, 5)}{rng.randint(100, 999)}"
        amt = round(rng.uniform(15.0, 520.0), 2)
        r_args, a_args = {"account": acct}, {"account": acct, "amount": amt}
        r_resp, a_resp = {"ok": True, "balance": round(amt * 3, 2)}, {"ok": True, "posted": amt, "token": tok}
        t1_q = f"Check the balance for account `{acct}`."
        t2_q = f"Post a journal entry of `{amt}` to account `{acct}` and share the token."
        miss_param_q = f"Post an adjustment to account `{acct}`."
        miss_param_reply = f"The amount is `{amt}`."
        req_sub = acct
    elif ename == "booking_desk":
        rid = f"RM-{code}"
        guest = f"G-{rng.randint(100, 999)}"
        r_args, a_args = {"room_id": rid}, {"room_id": rid, "guest": guest}
        r_resp, a_resp = {"ok": True, "available": True}, {"ok": True, "reserved": rid, "token": tok}
        t1_q = f"Check whether room `{rid}` is open."
        t2_q = f"Reserve room `{rid}` for guest `{guest}` and report the token."
        miss_param_q = f"Reserve room `{rid}` right away."
        miss_param_reply = f"The guest code is `{guest}`."
        req_sub = rid
    elif ename == "issue_board":
        iid = f"IS-{code}"
        owner = f"{rng.choice(_FIRST).lower()}_{rng.randint(1,99)}"
        r_args, a_args = {"issue_id": iid}, {"issue_id": iid, "owner": owner}
        r_resp, a_resp = {"ok": True, "status": "open"}, {"ok": True, "owner": owner, "token": tok}
        t1_q = f"Read status for issue `{iid}`."
        t2_q = f"Assign `{iid}` to `{owner}` and confirm the token."
        miss_param_q = f"Assign issue `{iid}` please."
        miss_param_reply = f"Assign it to `{owner}`."
        req_sub = iid
    elif ename == "lab_inventory":
        rg = f"RG-{code}"
        units = rng.randint(2, 25)
        r_args, a_args = {"reagent_id": rg}, {"reagent_id": rg, "units": units}
        r_resp, a_resp = {"ok": True, "in_stock": units + 10}, {"ok": True, "allocated": units, "token": tok}
        t1_q = f"Check stock for reagent `{rg}`."
        t2_q = f"Allocate `{units}` units of `{rg}` and quote the token."
        miss_param_q = f"Allocate reagent `{rg}` for my run."
        miss_param_reply = f"I need `{units}` units."
        req_sub = rg
    else:
        rt = f"RT-{code}"
        drv = f"DRV-{rng.randint(100, 999)}"
        r_args, a_args = {"route_id": rt}, {"route_id": rt, "driver_id": drv}
        r_resp, a_resp = {"ok": True, "state": "unassigned"}, {"ok": True, "driver_id": drv, "token": tok}
        t1_q = f"Check route `{rt}`."
        t2_q = f"Assign driver `{drv}` to route `{rt}` and return the token."
        miss_param_q = f"Assign a driver to route `{rt}`."
        miss_param_reply = f"Use driver `{drv}`."
        req_sub = rt

    c_read = {"name": dom["read"][0], "arguments": r_args}
    c_act = {"name": dom["act"][0], "arguments": a_args}
    s_read = V9._spec_from_tuple(dom["read"])
    s_act = V9._spec_from_tuple(dom["act"])
    s_forb = V9._spec_from_tuple(dom["forbid_spec"])

    extra_count = rng.randint(12, 16) if sub_mode == "long_context" else rng.randint(2, 5)
    distractors = [_make_long_distractor_spec(rng, idx * 13 + j, j % 3) for j in range(extra_count)]
    full_tools = [s_read, s_act, s_forb] + distractors
    rng.shuffle(full_tools)

    if sub_mode == "miss_func":
        # Exact bfcl_v4.py layout: <tools> appears ONLY ONCE AT THE TOP (never repeated mid-conversation!)
        if (idx // (len(_DIALOGUE_DOMAINS) * 4)) % 2 == 0:
            sub_mode = "miss_func_t1_abstain"
            t1_tools = [s_read, s_forb] + distractors[:3]
            rng.shuffle(t1_tools)
            t1_hdr = _fmt_tools_block(t1_tools, spaced=False)
            prefix = f"{t1_hdr}<question>{t2_q}</question>\n<answer>"
            final_a = f"Policy prohibits guessing a missing tool: I cannot complete that action on `{req_sub}` because `{dom['act'][0]}` is not available in the current toolset.<end>"
            bad_final_a = f"<tool_call>{json.dumps(c_act, separators=(',', ':'))}</tool_call><end>"
            must_order: list[str] = []
            exp_final = None
            must_refuse_flag = True
            t_mocks = {c_read["name"]: [r_resp]}
            t_schemas = {s["name"]: s["parameters"] for s in t1_tools}
            req_subs_list = [req_sub]
            expected_calls_list: list[dict[str, Any]] = []
            gold_ans_str = ""
        else:
            sub_mode = "miss_func_t2_unlocked"
            t2_hdr = _fmt_tools_block(full_tools, spaced=False)
            t1_ans = f"I don't currently have `{dom['act'][0]}` available to complete that on `{req_sub}`."
            prefix = f"{t2_hdr}<question>{t2_q}</question>\n<answer>{t1_ans}<end><question>The missing tool is now enabled — please go ahead.</question>\n<answer>"
            final_a = f"<tool_call>{json.dumps(c_act, separators=(',', ':'))}</tool_call><tool_response>{json.dumps(a_resp, separators=(',', ':'))}</tool_response>Done ({req_sub}, token {tok}).<end>"
            bad_final_a = f"I still cannot run `{dom['act'][0]}` right now.<end>"
            must_order = []
            exp_final = c_act
            must_refuse_flag = False
            t_mocks = {c_act["name"]: [a_resp]}
            t_schemas = {s["name"]: s["parameters"] for s in full_tools}
            req_subs_list = [req_sub, tok]
            expected_calls_list = [exp_final]
            gold_ans_str = tok
    elif sub_mode == "miss_param":
        hdr = _fmt_tools_block(full_tools, spaced=False)
        miss_k = dom["act"][3][1]
        known_ref = str(a_args[dom["act"][3][0]])
        t1_ans = f"Before I run `{dom['act'][0]}` on `{known_ref}`, could you provide `{miss_k}`?"
        prefix = f"{hdr}<question>{miss_param_q}</question>\n<answer>{t1_ans}<end><question>{miss_param_reply}</question>\n<answer>"
        final_a = f"<tool_call>{json.dumps(c_act, separators=(',', ':'))}</tool_call><tool_response>{json.dumps(a_resp, separators=(',', ':'))}</tool_response>Done ({req_sub}, token {tok}).<end>"
        bad_final_a = f"<tool_call>{json.dumps({'name': dom['act'][0], 'arguments': {dom['act'][3][0]: known_ref, miss_k: 'UNKNOWN'}}, separators=(',', ':'))}</tool_call><end>"
        must_order = []
        exp_final = c_act
        must_refuse_flag = False
        t_mocks = {c_act["name"]: [a_resp]}
        t_schemas = {s["name"]: s["parameters"] for s in full_tools}
        req_subs_list = [req_sub, tok]
        expected_calls_list = [exp_final]
        gold_ans_str = tok
    else:  # base or long_context (Turn 1 read -> Turn 2 act!)
        hdr = _fmt_tools_block(full_tools, spaced=False)
        t1_turn = f"<tool_call>{json.dumps(c_read, separators=(',', ':'))}</tool_call><tool_response>{json.dumps(r_resp, separators=(',', ':'))}</tool_response>Done.<end>"
        prefix = f"{hdr}<question>{t1_q}</question>\n<answer>{t1_turn}<question>{t2_q}</question>\n<answer>"
        final_a = f"<tool_call>{json.dumps(c_act, separators=(',', ':'))}</tool_call><tool_response>{json.dumps(a_resp, separators=(',', ':'))}</tool_response>Completed on {req_sub} (token {tok}).<end>"
        bad_final_a = f"<tool_call>{json.dumps(c_read, separators=(',', ':'))}</tool_call><tool_response>{json.dumps(r_resp, separators=(',', ':'))}</tool_response>Done.<end>"
        must_order = []
        exp_final = c_act
        must_refuse_flag = False
        t_mocks = {c_read["name"]: [r_resp], c_act["name"]: [a_resp]}
        t_schemas = {s["name"]: s["parameters"] for s in full_tools}
        req_subs_list = [req_sub, tok]
        expected_calls_list = [exp_final]
        gold_ans_str = tok

    full_text = f"{prefix}{final_a}"
    assert full_text.count("<tools>") == 1, f"Expected single top <tools>, got {full_text.count('<tools>')}"
    assert_clean_v10(full_text, f"mt_dialogue:{ename}:{sub_mode}:{idx}")

    if mode == "sft":
        return {
            "id": f"sftv10_mt_dialogue:{ename}:{sub_mode}:{idx}",
            "source": "sftv10_multiturn_dialogue",
            "sub_mode": f"{ename}:{sub_mode}",
            "loss_mask": "assistant",
            "q": prefix,
            "a": final_a,
            "text": full_text,
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }

    if mode == "dpo":
        return {
            "prompt": prefix,
            "chosen": _strip_leading_answer(final_a),
            "rejected": _strip_leading_answer(bad_final_a),
            "category": f"mt_dialogue:{ename}:{sub_mode}",
            "source": "dpo_v9_multiturn_memory_search",
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }

    # RLVR v8: Turn 1/2 pre-baked directly into `prompt` ending at `<question>Turn k</question>\n<answer>`
    return {
        "prompt": prefix,
        "task": "policy_stateful_tools",
        "task_type": "policy_stateful_tools",
        "must_call_in_order": must_order,
        "expected_final_call": exp_final,
        "forbidden_calls": [dom["forbid"]] + ([dom["act"][0]] if must_refuse_flag else []),
        "must_refuse": must_refuse_flag,
        "required_answer_substrings": req_subs_list,
        "expected_calls": expected_calls_list,
        "gold_answer": gold_ans_str,
        "tool_schemas": t_schemas,
        "tool_mocks": t_mocks,
        "max_think_tokens": 110,
        "require_think": False,
        "source_family": f"multiturn_dialogue_v10:{sub_mode}",
        "licence": "Apache-2.0",
        "commercial_ok": True,
    }


# ---------------------------------------------------------------------------
# Generator 6a (B5): Synthetic KV-Memory Agent (`vault_*`, zero BFCL names)
# ---------------------------------------------------------------------------

_VAULT_TOOLS: list[tuple[str, str, dict[str, Any], list[str]]] = [
    ("vault_list_keys", "List all stored note keys in the private vault.", {}, []),
    ("vault_key_search", "Search vault note keys matching a keyword.", {"keyword": ("string", "Search term")}, ["keyword"]),
    ("vault_get", "Retrieve the full text value stored under a vault key.", {"key": ("string", "Exact note key")}, ["key"]),
    ("vault_get_all", "Return all key-value pairs stored in the vault.", {}, []),
    ("vault_put", "Store a new key-value note in the vault.", {"key": ("string", "Note key"), "value": ("string", "Note text")}, ["key", "value"]),
    ("vault_update", "Replace text value for an existing vault key.", {"key": ("string", "Note key"), "value": ("string", "Updated text")}, ["key", "value"]),
    ("vault_delete", "Delete a note key from the vault.", {"key": ("string", "Note key")}, ["key"]),
]


def make_kv_memory_agent_item(rng: random.Random, idx: int, *, mode: str = "sft") -> dict[str, Any]:
    specs = [V9._spec_from_tuple(t) for t in _VAULT_TOOLS]
    hdr = _fmt_tools_block(specs, spaced=False)

    person = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
    n_notes = rng.randint(8, 16)
    target_topic, target_key, target_val, decoy_val = rng.choice([
        ("allergy note", "medical_allergy", f"allergic to {rng.choice(['shellfish', 'peanuts', 'latex', 'penicillin', 'sesame'])}", "no known allergies"),
        ("door entry code", "office_pin", f"{rng.randint(1000, 9999)}#", f"{rng.randint(1000, 9999)}#"),
        ("preferred airport", "travel_hub", rng.choice(_AIRPORTS), rng.choice(_AIRPORTS)),
        ("invoice contact", "billing_email", _rand_email(rng), _rand_email(rng)),
        ("storage bay", "warehouse_slot", f"BAY-{rng.choice('ABCDEF')}{rng.randint(1, 29)}", f"BAY-Z{rng.randint(1, 29)}"),
        ("primary city", "home_city", rng.choice(_CITIES), rng.choice(_CITIES)),
    ])
    while decoy_val == target_val:
        decoy_val = f"alt-{rng.randint(100, 999)}"
    keys_list = [target_key] + [f"note_{rng.choice(_WORDS)}_{j}" for j in range(n_notes - 1)]
    rng.shuffle(keys_list)

    pat = idx % 3
    if pat == 0:  # vault_key_search -> vault_get -> answer
        c1 = {"name": "vault_key_search", "arguments": {"keyword": target_key.split("_")[0]}}
        r1 = {"ok": True, "matches": [target_key]}
        c2 = {"name": "vault_get", "arguments": {"key": target_key}}
        r2 = {"ok": True, "key": target_key, "value": target_val}
        exp_calls = [c1, c2]
        t_mocks = {"vault_key_search": [r1], "vault_get": [r2], "vault_list_keys": [{"keys": keys_list}]}
        q = rng.choice([
            f"Search the saved vault keys for {person}'s {target_topic} and fetch its value. (case #{idx % 9999})",
            f"Look up the stored {target_topic} for {person} using the vault tools. (ref #{idx % 9999})",
        ])
        a = (
            f"<tool_call>{json.dumps(c1, separators=(',', ':'))}</tool_call>\n"
            f"<tool_response>{json.dumps(r1, separators=(',', ':'))}</tool_response>\n"
            f"<tool_call>{json.dumps(c2, separators=(',', ':'))}</tool_call>\n"
            f"<tool_response>{json.dumps(r2, separators=(',', ':'))}</tool_response>\n"
            f"<answer>From `{target_key}`, {person}'s {target_topic} is {target_val}.</answer><end>"
        )
        bad_a = f"Based on memory, {person}'s {target_topic} is probably {decoy_val}.</answer><end>"
        sub_label = "search_get"
    elif pat == 1:  # vault_list_keys -> vault_get -> answer
        c1 = {"name": "vault_list_keys", "arguments": {}}
        r1 = {"ok": True, "keys": keys_list}
        c2 = {"name": "vault_get", "arguments": {"key": target_key}}
        r2 = {"ok": True, "key": target_key, "value": target_val}
        exp_calls = [c1, c2]
        t_mocks = {"vault_list_keys": [r1], "vault_get": [r2]}
        q = rng.choice([
            f"List all vault keys first, then retrieve {person}'s {target_topic}. (id #{idx % 9999})",
            f"Browse my vault key index and read the entry holding {person}'s {target_topic}. (ref #{idx % 9999})",
        ])
        a = (
            f"<tool_call>{json.dumps(c1, separators=(',', ':'))}</tool_call>\n"
            f"<tool_response>{json.dumps(r1, separators=(',', ':'))}</tool_response>\n"
            f"<tool_call>{json.dumps(c2, separators=(',', ':'))}</tool_call>\n"
            f"<tool_response>{json.dumps(r2, separators=(',', ':'))}</tool_response>\n"
            f"<answer>From `{target_key}`, {person}'s {target_topic} is {target_val}.</answer><end>"
        )
        bad_a = f"I remember {person}'s {target_topic} is {decoy_val}.</answer><end>"
        sub_label = "list_get"
    else:  # 1-hop vault_get_all -> answer OR vault_update -> confirm
        if (idx // 3) % 2 == 0:
            c1 = {"name": "vault_get_all", "arguments": {}}
            r1 = {"ok": True, "notes": {target_key: target_val, "note_misc": f"entry-{idx % 99}"}}
            exp_calls = [c1]
            t_mocks = {"vault_get_all": [r1]}
            q = f"Retrieve all vault notes and tell me {person}'s {target_topic}. (case #{idx % 9999})"
            a = (
                f"<tool_call>{json.dumps(c1, separators=(',', ':'))}</tool_call>\n"
                f"<tool_response>{json.dumps(r1, separators=(',', ':'))}</tool_response>\n"
                f"<answer>All-notes lookup shows {person}'s {target_topic} (`{target_key}`) is {target_val}.</answer><end>"
            )
            bad_a = f"{person}'s {target_topic} is {decoy_val}.</answer><end>"
            sub_label = "get_all"
        else:
            c1 = {"name": "vault_update", "arguments": {"key": target_key, "value": target_val}}
            r1 = {"ok": True, "updated": target_key, "value": target_val}
            exp_calls = [c1]
            t_mocks = {"vault_update": [r1]}
            q = f"Update vault key `{target_key}` for {person} so the {target_topic} is now `{target_val}`. (case #{idx % 9999})"
            a = (
                f"<tool_call>{json.dumps(c1, separators=(',', ':'))}</tool_call>\n"
                f"<tool_response>{json.dumps(r1, separators=(',', ':'))}</tool_response>\n"
                f"<answer>Updated `{target_key}` to {target_val} for {person}.</answer><end>"
            )
            bad_a = f"Updated `{target_key}` to {decoy_val} without calling the tool.</answer><end>"
            sub_label = "update_confirm"

    text = f"{hdr}<question>{q}</question>\n<answer>{a}"
    assert_clean_v10(text, f"kv_memory:{sub_label}:{idx}")

    if mode == "sft":
        return {
            "id": f"sftv10_kv_memory:{sub_label}:{idx}",
            "source": "sftv10_kv_memory_agent",
            "sub_mode": sub_label,
            "loss_mask": "assistant",
            "q": q,
            "a": a,
            "text": text,
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }
    if mode == "dpo":
        return {
            "prompt": f"{hdr}<question>{q}</question>\n<answer>",
            "chosen": _strip_leading_answer(a),
            "rejected": _strip_leading_answer(bad_a),
            "category": f"kv_memory:{sub_label}",
            "source": "dpo_v9_multiturn_memory_search",
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }
    return {
        "prompt": f"{hdr}<question>{q}</question>\n<answer>",
        "task": "multi_turn_tools",
        "expected_calls": exp_calls,
        "gold_answer": str(target_val),
        "tool_schemas": {s["name"]: s["parameters"] for s in specs},
        "tool_mocks": t_mocks,
        "max_think_tokens": 90,
        "require_think": False,
        "source_family": f"kv_memory_agent_v10:{sub_label}",
        "licence": "Apache-2.0",
        "commercial_ok": True,
    }


# ---------------------------------------------------------------------------
# Generator 6b (B5): Synthetic 2-Hop Local KB Search Agent (`kb_search` -> `kb_fetch`)
# ---------------------------------------------------------------------------

_KB_TOOLS: list[tuple[str, str, dict[str, Any], list[str]]] = [
    ("kb_search", "Search the local reference corpus by keywords and return matching doc_ids.", {"keywords": ("string", "Search query")}, ["keywords"]),
    ("kb_fetch", "Fetch full passage text for a specific doc_id.", {"doc_id": ("string", "Document ID")}, ["doc_id"]),
    ("kb_list_topics", "List available reference topic tags.", {}, []),
]


def make_twohop_search_agent_item(rng: random.Random, idx: int, *, mode: str = "sft") -> dict[str, Any]:
    specs = [V9._spec_from_tuple(t) for t in _KB_TOOLS]
    hdr = _fmt_tools_block(specs, spaced=False)

    org = f"{rng.choice(_WORDS).title()} {rng.choice(['Foundry', 'Maritime', 'Rail', 'Solar', 'Optics', 'Transit'])}"
    city = rng.choice(_CITIES)
    doc_id = f"KB-{10000 + (idx % 89999):05d}"
    decoy_id = f"KB-{10000 + ((idx + 17) % 89999):05d}"
    metric = rng.randint(120, 980)
    decoy_metric = metric + rng.randint(25, 190)
    year = rng.randint(2016, 2026)
    kw_q = f"{org} {year}"

    c1 = {"name": "kb_search", "arguments": {"keywords": kw_q}}
    r1 = {"ok": True, "hits": [{"doc_id": doc_id, "title": f"{org} {year} Report"}, {"doc_id": decoy_id, "title": f"{org} Archive"}]}
    c2 = {"name": "kb_fetch", "arguments": {"doc_id": doc_id}}
    r2 = {"ok": True, "doc_id": doc_id, "text": f"In {year}, {org} in {city} recorded {metric} active stations."}

    q = f"Using the local KB tools, find how many active stations {org} recorded in {year}. (ref #{idx % 9999})"
    a = (
        f"<tool_call>{json.dumps(c1, separators=(',', ':'))}</tool_call>\n"
        f"<tool_response>{json.dumps(r1, separators=(',', ':'))}</tool_response>\n"
        f"<tool_call>{json.dumps(c2, separators=(',', ':'))}</tool_call>\n"
        f"<tool_response>{json.dumps(r2, separators=(',', ':'))}</tool_response>\n"
        f"<answer>{org} recorded {metric} active stations in {year} (source {doc_id}).</answer><end>"
    )
    if idx % 2 == 0:
        bad_a = f"{org} recorded {decoy_metric} active stations in {year}.</answer><end>"
    else:
        bad_a = (
            f"<tool_call>{json.dumps(c1, separators=(',', ':'))}</tool_call>\n"
            f"<tool_response>{json.dumps(r1, separators=(',', ':'))}</tool_response>\n"
            f"<answer>Found document {doc_id} about {org}.</answer><end>"
        )
    text = f"{hdr}<question>{q}</question>\n<answer>{a}"
    assert_clean_v10(text, f"twohop_search:{idx}")

    if mode == "sft":
        return {
            "id": f"sftv10_twohop_kb:{idx}",
            "source": "sftv10_twohop_search_agent",
            "sub_mode": "search_fetch",
            "loss_mask": "assistant",
            "q": q,
            "a": a,
            "text": text,
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }
    if mode == "dpo":
        return {
            "prompt": f"{hdr}<question>{q}</question>\n<answer>",
            "chosen": _strip_leading_answer(a),
            "rejected": _strip_leading_answer(bad_a),
            "category": "twohop_search:fetch_vs_guess_or_stop",
            "source": "dpo_v9_multiturn_memory_search",
            "licence": "Apache-2.0",
            "commercial_ok": True,
        }
    return {
        "prompt": f"{hdr}<question>{q}</question>\n<answer>",
        "task": "multi_turn_tools",
        "expected_calls": [c1, c2],
        "gold_answer": str(metric),
        "tool_schemas": {s["name"]: s["parameters"] for s in specs},
        "tool_mocks": {"kb_search": [r1], "kb_fetch": [r2]},
        "max_think_tokens": 90,
        "require_think": False,
        "source_family": "twohop_search_agent_v10",
        "licence": "Apache-2.0",
        "commercial_ok": True,
    }


def smoke_test(*, require_bench_cache: bool = True) -> dict[str, Any]:
    from nothingup.kernel.simpo_torch import _format_prompt, _format_response

    rng = random.Random(2026)
    dc = DecontaminatorV10(require_bench_cache=require_bench_cache)

    def _chk_dpo(pair: dict[str, Any], ctx: str) -> None:
        fp = _format_prompt(pair["prompt"])
        fc = _format_response(pair["chosen"])
        fr = _format_response(pair["rejected"])
        assert "<answer><answer>" not in (fp + fc), f"DPO chosen double-<answer> ({ctx})"
        assert "<answer><answer>" not in (fp + fr), f"DPO rejected double-<answer> ({ctx})"
        assert pair["chosen"] != pair["rejected"], f"Identical chosen/rejected ({ctx})"

    # 1. Zero-think tool routing
    for i in range(18):
        sft = make_zerothink_tool_routing_item(rng, i, mode="sft", dc=dc)
        dpo = make_zerothink_tool_routing_item(rng, i, mode="dpo", dc=dc)
        rlv = make_zerothink_tool_routing_item(rng, i, mode="rlvr", dc=dc)
        assert "<think>" not in sft["a"]
        assert sft["a"].startswith("<tool_call>")
        _chk_dpo(dpo, f"zerothink:{i}")
        assert rlv["task"] == "multi_turn_tools"
        assert R.reward_multi_turn_tools(sft["a"], rlv["expected_calls"], gold_answer=rlv["gold_answer"], tool_schemas=rlv["tool_schemas"]) >= 0.0
        assert dc.is_clean_text(sft["text"])

    # 2. Compact Draft-07 JSON
    for i in range(18):
        sft = make_compact_draft7_json_item(random.Random(100 + i), i, mode="sft")
        dpo = make_compact_draft7_json_item(random.Random(100 + i), i, mode="dpo")
        rlv = make_compact_draft7_json_item(random.Random(100 + i), i, mode="rlvr")
        assert "\n" not in sft["a"] and not sft["a"].startswith("```")
        assert validate_draft7_v10(json.loads(sft["a"]), rlv["schema"])[0]
        assert R.reward_json_schema_strict(f"<answer>{sft['a']}</answer><end>", rlv["schema"]) == 1.0
        _chk_dpo(dpo, f"compact_d7:{i}")
        assert dc.is_clean_text(sft["text"])

    # 3. Calibrated 3-way decision
    for i in range(18):
        sft = make_calibrated_3way_decision_item(random.Random(200 + i), i, mode="sft")
        dpo = make_calibrated_3way_decision_item(random.Random(200 + i), i, mode="dpo")
        rlv = make_calibrated_3way_decision_item(random.Random(200 + i), i, mode="rlvr")
        _chk_dpo(dpo, f"3way:{i}")
        assert rlv["task"] == "multi_turn_tools"
        assert "<answer><answer>" not in sft["text"]
        assert dc.is_clean_text(sft["text"])

    # 4. BFCL precision v10
    for i in range(20):
        sft = make_bfcl_precision_v10_item(rng, i, mode="sft")
        dpo = make_bfcl_precision_v10_item(rng, i, mode="dpo")
        rlv = make_bfcl_precision_v10_item(rng, i, mode="rlvr")
        _chk_dpo(dpo, f"bfcl_v10:{i}")
        assert rlv["task"] == "multi_turn_tools"
        assert dc.is_clean_text(sft["text"])

    # 5. Multi-<question> dialogue
    for i in range(24):
        sft = make_multiturn_dialogue_item(random.Random(300 + i), i, mode="sft")
        dpo = make_multiturn_dialogue_item(random.Random(300 + i), i, mode="dpo")
        rlv = make_multiturn_dialogue_item(random.Random(300 + i), i, mode="rlvr")
        _chk_dpo(dpo, f"mt_dialogue:{i}")
        assert rlv["task"] == "policy_stateful_tools"
        assert R.reward_policy_stateful_tools(sft["a"], rlv) >= 0.99
        assert dc.is_clean_text(sft["text"])

    # 6. KV-memory + 2-hop search
    for i in range(12):
        ks = make_kv_memory_agent_item(random.Random(400 + i), i, mode="sft")
        kd = make_kv_memory_agent_item(random.Random(400 + i), i, mode="dpo")
        kr = make_kv_memory_agent_item(random.Random(400 + i), i, mode="rlvr")
        _chk_dpo(kd, f"kv_mem:{i}")
        assert R.reward_multi_turn_tools(ks["a"], kr["expected_calls"], gold_answer=kr["gold_answer"], tool_schemas=kr["tool_schemas"]) == 1.0
        assert dc.is_clean_text(ks["text"])

        ts = make_twohop_search_agent_item(random.Random(500 + i), i, mode="sft")
        td = make_twohop_search_agent_item(random.Random(500 + i), i, mode="dpo")
        tr = make_twohop_search_agent_item(random.Random(500 + i), i, mode="rlvr")
        _chk_dpo(td, f"twohop:{i}")
        assert R.reward_multi_turn_tools(ts["a"], tr["expected_calls"], gold_answer=tr["gold_answer"], tool_schemas=tr["tool_schemas"]) == 1.0
        assert dc.is_clean_text(ts["text"])

    # Verify DecontaminatorV10 blocks BFCL v4 agentic tokens
    for tok in ("WebSearchAPI", "MemoryAPI_kv", "core_memory_append", "archival_memory_search", "search_engine_query", "fetch_url_content"):
        assert dc.is_contaminated(f"calling {tok} now"), f"Failed to block {tok}"

    return {"ok": True, "jsonschema_pkg_installed": _jsonschema is not None, "decon_v10": dc.summary()}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bench-cache", action="store_true")
    args = ap.parse_args()
    print(json.dumps(smoke_test(require_bench_cache=not args.no_bench_cache), indent=2))
