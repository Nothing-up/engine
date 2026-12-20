"""Commercial-clean Universal Multi-Turn Tool + Micro-Reasoning + JS-Offload Synthesizer for Nothing Up 100M.

Produces two paired artefacts from the same verified deterministic world generator:
  1. Mid-training / SFT JSONL trajectories (`generate_sft_episodes`) with:
     - 70% unseen MCP / OpenAPI multi-domain tool families (12 domains + randomised aliases + 5-12 distractors)
     - 30% Nothing Up 6-Faculty Ontology v2 rendered strictly as standard MCP/OpenAI/JSON tool schemas
     - 4 balanced modes: `multi_turn_chain` (35%), `restraint_abstain` (25%), `js_compute_offload` (20%),
       and `direct_lookup_no_think` (20%, hybrid no-think efficiency)
     - Strict micro-reasoning cap (`<think>` <= 90 tokens, 1-3 crisp lines; zero verbose CoT essays)
     - Neutral global voice + 100% commercially clean provenance (`licence="apache-2.0"`, `commercial_ok=True`)
  2. RLVR prompt-pack JSONL (`generate_rlvr_pack`) carrying per-item `tool_mocks`, `expected_calls`,
     `gold_answer`, `restraint_mode`, and `max_think_tokens` for `grpo_torch.py` / `rl_runner.py`.

CLI usage:
    python -m nothingup.corpus.universal_agent_100m --n 20000 --rlvr-n 2000 --out-dir data/agent_100m
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_MICRO_THINK_TOKENS = 90
MODE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("multi_turn_chain", 0.22),
    ("restraint_abstain", 0.20),
    ("tools_present_direct_answer", 0.22),
    ("js_compute_offload", 0.14),
    ("direct_lookup_no_think", 0.09),
    ("parallel_calls", 0.07),
    ("error_recovery", 0.06),
)
PROTOCOLS: tuple[str, ...] = ("plain",)
DEFAULT_PROTOCOL = "plain"

# ------------------------------------------------------------------ Diverse Procedural Pools
# Large combinatorial pools (>500 unique paths/slugs/branches) so no single string is over-memorised.

_DOC_SECTIONS: tuple[str, ...] = (
    "guides", "specs", "rfcs", "runbooks", "notes", "architecture", "api", "manuals", "playbooks", "reference",
)
_DOC_SUBJECTS: tuple[str, ...] = (
    "caching", "retries", "timeouts", "tls", "pagination", "indexing", "webhooks", "auth", "quotas", "backups",
    "failover", "logging", "tracing", "metrics", "schemas", "migrations", "batching", "queues", "workers", "leases",
    "tokens", "routing", "filters", "exports", "imports", "parsing", "sorting", "pooling", "sharding", "streaming",
    "snapshots", "rollbacks", "checksums", "signing", "hashing", "pruning", "compaction", "buffering", "throttling", "alerts",
)
_DOC_SUFFIXES: tuple[str, ...] = (
    "v1", "v2", "v3", "overview", "defaults", "limits", "checklist", "design", "tuning", "faq", "notes", "guide",
)
_DOC_TOPICS: tuple[tuple[str, str], ...] = (
    ("connection pooling", "reuses open database sockets to cut handshake latency under burst traffic"),
    ("exponential backoff", "doubles retry wait times with jitter to stop retry storms during outages"),
    ("idempotency keys", "let clients retry POST requests safely without creating duplicate records"),
    ("cursor pagination", "uses stable ordered keys instead of SQL OFFSET for consistent deep paging"),
    ("circuit breakers", "stop calling failing upstreams temporarily so queues drain cleanly"),
    ("write-ahead logging", "appends mutations sequentially before applying them to main data pages"),
    ("structured logging", "emits JSON key-value events so alert queries stay fast and unambiguous"),
    ("blue-green deploys", "shift traffic between two identical environments for instant rollback"),
    ("token buckets", "allow short request bursts while enforcing a steady long-term rate limit"),
    ("Bloom filters", "rule out absent keys cheaply in memory before touching disk storage"),
    ("consistent hashing", "minimises key movement when cache nodes join or leave a cluster"),
    ("read replicas", "offload analytical SELECT queries from the primary transactional node"),
)

_CITIES: tuple[str, ...] = (
    "Sydney", "Melbourne", "Brisbane", "Perth", "Adelaide", "Hobart", "Darwin", "Canberra",
    "Geelong", "Newcastle", "Wollongong", "Fremantle", "Ballarat", "Bendigo", "Cairns",
    "Auckland", "Wellington", "Christchurch", "Tokyo", "Osaka", "Singapore", "London",
    "Edinburgh", "Dublin", "Lisbon", "Madrid", "Paris", "Berlin", "Munich", "Zurich",
    "Stockholm", "Oslo", "Helsinki", "Toronto", "Vancouver", "Montreal", "Denver", "Seattle",
)
_BRANCH_PREFIXES: tuple[str, ...] = ("main", "release", "feat", "fix", "chore", "perf", "docs", "refactor")
_BRANCH_SLUGS: tuple[str, ...] = (
    "cache-ttl", "retry-jitter", "batch-export", "schema-check", "auth-refresh", "rate-limit",
    "pool-size", "log-format", "csv-parser", "date-iso", "queue-drain", "webhook-sig",
    "tls-pin", "index-scan", "audit-trail", "token-trim", "json-lint", "http-timeout",
    "dns-cache", "worker-stop", "metric-tags", "backup-verify", "cron-lock", "alert-mute",
)
_CI_ERRORS: tuple[str, ...] = (
    "AssertionError: expected status 200, received 503",
    "TimeoutError: integration worker exceeded 30s deadline",
    "TypeError: required field 'timestamp' was undefined",
    "ValueError: negative retry delay is not allowed",
    "KeyError: missing config key 'pool_max_connections'",
    "ConnectionRefusedError: test database port 5432 closed",
    "UnicodeDecodeError: invalid UTF-8 byte sequence at offset 412",
    "RuntimeError: schema migration checksum mismatch",
)
_EMAIL_NAMES: tuple[str, ...] = (
    "alex", "priya", "sam", "maya", "liam", "chloe", "noah", "zoe", "omar", "elena",
    "jack", "hana", "theo", "nina", "devon", "tessa", "ravi", "claire", "lucas", "mei",
)
_EMAIL_DOMAINS: tuple[str, ...] = (
    "acme.example", "northstar.example", "kestrel.example", "harbour.example", "banksia.example",
    "meridian.example", "wattle.example", "cobalt.example", "redgum.example", "solstice.example",
)
_HUBS: tuple[str, ...] = (
    "SYD-2", "MEL-1", "BNE-3", "PER-1", "ADL-2", "AKL-1", "SIN-4", "TYO-2", "LON-3", "DUB-1", "LAX-3", "YYZ-2",
)
_REPO_NAMES: tuple[str, ...] = (
    "ledger-api", "harbour-web", "billing-core", "inventory-svc", "search-idx", "audit-log",
    "dispatch-jobs", "checkout-ui", "notify-hub", "metrics-pipe", "catalog-sync", "auth-gate",
)
_REPO_DIRS: tuple[str, ...] = ("src", "pkg", "lib", "internal", "handlers", "services", "workers", "schemas")
_REPO_FILES: tuple[str, ...] = (
    "router.ts", "store.go", "worker.py", "client.py", "parser.rs", "config.yaml",
    "index.ts", "queries.sql", "retry.py", "validator.ts", "metrics.go", "schema.json",
)
_DOC_QUERIES: tuple[tuple[str, str], ...] = (
    ("rate limits", "60 requests/min per API key with burst allowance of 10"),
    ("tokeniser config", "32,768 vocab byte-BPE with explicit turn control symbols"),
    ("webhook retries", "up to 4 retries with exponential backoff and jitter"),
    ("backup retention", "30 daily snapshots and 12 monthly archives"),
    ("TLS policy", "TLS 1.3 preferred with minimum TLS 1.2 enforced"),
    ("session timeout", "idle sessions expire after 30 minutes of inactivity"),
    ("CSV import limit", "maximum 50 MB UTF-8 upload per batch job"),
    ("audit log schema", "append-only JSON lines with UTC ISO-8601 timestamps"),
    ("read replica lag", "alert threshold triggers above 5 seconds sustained lag"),
    ("API pagination", "default page size 25, hard cap 200 items per request"),
)


def _rand_doc_path(rng: random.Random) -> tuple[str, str, str]:
    section = rng.choice(_DOC_SECTIONS)
    subject = rng.choice(_DOC_SUBJECTS)
    suffix = rng.choice(_DOC_SUFFIXES)
    slug = f"{subject}-{suffix}"
    path = f"/{section}/{slug}"
    topic, blurb = rng.choice(_DOC_TOPICS)
    return path, slug, f"{topic.capitalize()} {blurb} (see {path})."


def _rand_repo_path(rng: random.Random) -> str:
    return f"/workspace/{rng.choice(_REPO_NAMES)}/{rng.choice(_REPO_DIRS)}/{rng.choice(_REPO_FILES)}"


def _rand_branch(rng: random.Random) -> str:
    prefix = rng.choice(_BRANCH_PREFIXES)
    if prefix == "main":
        return "main"
    if prefix == "release":
        return f"release/{rng.randint(1, 4)}.{rng.randint(0, 19)}"
    return f"{prefix}/{rng.choice(_BRANCH_SLUGS)}-{rng.randint(1, 9)}"


def _rand_email(rng: random.Random) -> str:
    return f"{rng.choice(_EMAIL_NAMES)}.{rng.randint(1, 99)}@{rng.choice(_EMAIL_DOMAINS)}"


# ------------------------------------------------------------------ Tool Schema Catalogues

UNSEEN_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "domain": "repo",
        "name": "repo.list_files",
        "description": "List files under a repository path matching an optional glob.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "glob": {"type": "string"}}, "required": ["path"]},
    },
    {
        "domain": "repo",
        "name": "repo.read_file",
        "description": "Read UTF-8 content of a file at a repository path.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {
        "domain": "repo",
        "name": "repo.get_commit",
        "description": "Return metadata and changed files for a git commit SHA.",
        "parameters": {"type": "object", "properties": {"sha": {"type": "string"}}, "required": ["sha"]},
    },
    {
        "domain": "sql",
        "name": "sql.describe_table",
        "description": "Return column names and types for a SQL table.",
        "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]},
    },
    {
        "domain": "sql",
        "name": "sql.query",
        "description": "Execute a read-only SELECT query and return rows as JSON.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
    },
    {
        "domain": "calendar",
        "name": "calendar.find_events",
        "description": "List calendar events for a date in ISO YYYY-MM-DD format.",
        "parameters": {"type": "object", "properties": {"date": {"type": "string"}}, "required": ["date"]},
    },
    {
        "domain": "calendar",
        "name": "calendar.create_event",
        "description": "Create a calendar meeting with title, ISO start time, and duration minutes.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "start_iso": {"type": "string"},
                "duration_min": {"type": "integer"},
            },
            "required": ["title", "start_iso", "duration_min"],
        },
    },
    {
        "domain": "finance",
        "name": "fx.get_rate",
        "description": "Get the live spot conversion rate from base currency to quote currency.",
        "parameters": {"type": "object", "properties": {"base": {"type": "string"}, "quote": {"type": "string"}}, "required": ["base", "quote"]},
    },
    {
        "domain": "finance",
        "name": "billing.get_invoice",
        "description": "Fetch an invoice record by invoice ID.",
        "parameters": {"type": "object", "properties": {"invoice_id": {"type": "string"}}, "required": ["invoice_id"]},
    },
    {
        "domain": "logistics",
        "name": "shipping.track",
        "description": "Look up current shipment status and hub by tracking code.",
        "parameters": {"type": "object", "properties": {"tracking_id": {"type": "string"}}, "required": ["tracking_id"]},
    },
    {
        "domain": "logistics",
        "name": "warehouse.stock",
        "description": "Return available unit count for a SKU at a warehouse hub.",
        "parameters": {"type": "object", "properties": {"sku": {"type": "string"}, "hub": {"type": "string"}}, "required": ["sku", "hub"]},
    },
    {
        "domain": "crm",
        "name": "crm.find_customer",
        "description": "Look up a customer record by email address.",
        "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]},
    },
    {
        "domain": "crm",
        "name": "tickets.list_open",
        "description": "Return open support tickets for a customer_id.",
        "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}}, "required": ["customer_id"]},
    },
    {
        "domain": "iot",
        "name": "home.get_sensor",
        "description": "Read the latest telemetry reading from a home sensor room.",
        "parameters": {"type": "object", "properties": {"room": {"type": "string"}}, "required": ["room"]},
    },
    {
        "domain": "iot",
        "name": "home.set_thermostat",
        "description": "Set target temperature in Celsius for a zone.",
        "parameters": {"type": "object", "properties": {"zone": {"type": "string"}, "target_c": {"type": "number"}}, "required": ["zone", "target_c"]},
    },
    {
        "domain": "http",
        "name": "http.get_status",
        "description": "Perform an HTTP HEAD/GET health probe on a service URL.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
    },
    {
        "domain": "stats",
        "name": "js.eval",
        "description": "Execute a pure JavaScript expression in a sandboxed V8 isolate and return its JSON value.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    },
    {
        "domain": "docs",
        "name": "docs.search",
        "description": "Search internal engineering documentation and return top matching doc IDs.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "domain": "docs",
        "name": "docs.get_section",
        "description": "Fetch a section of a document by doc_id and heading.",
        "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}, "heading": {"type": "string"}}, "required": ["doc_id", "heading"]},
    },
    {
        "domain": "ci",
        "name": "ci.get_pipeline",
        "description": "Get latest CI build status and failing job name for a branch.",
        "parameters": {"type": "object", "properties": {"branch": {"type": "string"}}, "required": ["branch"]},
    },
    {
        "domain": "ci",
        "name": "ci.get_job_log",
        "description": "Fetch the tail error summary for a CI job_id.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
    },
    {
        "domain": "geo",
        "name": "weather.forecast",
        "description": "Return daily forecast high/low Celsius and rain chance for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
    {
        "domain": "orders",
        "name": "orders.create_batch",
        "description": "Create a multi-item order with nested line items and shipping destination.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
                        "required": ["sku", "qty"],
                    },
                },
                "shipping": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "express": {"type": "boolean"}},
                    "required": ["city", "express"],
                },
            },
            "required": ["customer_id", "items", "shipping"],
        },
    },
    {
        "domain": "analytics",
        "name": "analytics.aggregate",
        "description": "Run a structured metric aggregation with nested filter criteria.",
        "parameters": {
            "type": "object",
            "properties": {
                "dataset": {"type": "string"},
                "metrics": {"type": "array", "items": {"type": "string"}},
                "filters": {
                    "type": "object",
                    "properties": {"region": {"type": "string"}, "min_value": {"type": "number"}},
                    "required": ["region"],
                },
            },
            "required": ["dataset", "metrics", "filters"],
        },
    },
]

ONTOLOGY_V2_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "domain": "ontology-browser",
        "name": "browser.js",
        "description": "Evaluate deterministic JavaScript in the local browser sandbox (arithmetic, dates, parsing).",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    },
    {
        "domain": "ontology-browser",
        "name": "browser.lookup",
        "description": "Look up a local reference entry by title or topic.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "domain": "ontology-browser",
        "name": "browser.read_page",
        "description": "Read the visible text content of the currently open page (omit path or pass '' for the active page, or pass a site path starting with '/').",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": []},
    },
    {
        "domain": "ontology-internet",
        "name": "internet.search",
        "description": "Search the live web for a concise query and return ranked snippets.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "domain": "ontology-memory",
        "name": "memory.read",
        "description": "Retrieve stored user memory notes matching a key.",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    },
    {
        "domain": "ontology-memory",
        "name": "memory.write",
        "description": "Persist a concise note in user memory under a key.",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]},
    },
    {
        "domain": "ontology-system",
        "name": "system.policy.read",
        "description": "Read the active governance or RBAC policy rule for a scope.",
        "parameters": {"type": "object", "properties": {"scope": {"type": "string"}}, "required": ["scope"]},
    },
    {
        "domain": "ontology-comms",
        "name": "comms.say",
        "description": "Speak or emit a short verified status update on the active channel.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    },
    {
        "domain": "ontology-game",
        "name": "game.rts",
        "description": "Query or issue an order in the browser RTS simulation.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
]

_TOOL_INDEX: dict[str, dict[str, Any]] = {
    t["name"]: t for t in (*UNSEEN_MCP_TOOLS, *ONTOLOGY_V2_MCP_TOOLS)
}

_ALIAS_PREFIXES: tuple[str, ...] = ("svc_", "api_", "mcp_", "ext_", "ops_", "v2_")


def estimate_tokens(text: str) -> int:
    """Conservative BPE token count estimate (~3.6 chars/token or word count, whichever is larger)."""
    if not text:
        return 0
    return max(len(text.split()), int(math.ceil(len(text) / 3.6)))


def format_tools_header(tools: list[dict[str, Any]], protocol: str) -> str:
    """Format tool schemas using MCP, OpenAI function-calling, or raw JSON schema envelopes."""
    clean = [
        {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
        for t in tools
    ]
    if protocol == "mcp_tools":
        wrapped = {
            "tools": [
                {"name": t["name"], "description": t["description"], "inputSchema": t["parameters"]}
                for t in clean
            ]
        }
        return "<tools>\n" + json.dumps(wrapped, separators=(",", ":")) + "\n</tools>\n"
    if protocol == "openai_tools":
        wrapped = [{"type": "function", "function": t} for t in clean]
        return "<tools>\n" + json.dumps(wrapped, separators=(",", ":")) + "\n</tools>\n"
    return "<tools>\n" + json.dumps(clean, separators=(",", ":")) + "\n</tools>\n"


def _maybe_alias(
    active_tools: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    *,
    rng: random.Random,
    allow_alias: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Randomise unseen MCP tool names on 40% of episodes so weights read schemas instead of memorising strings."""
    if not allow_alias or rng.random() > 0.40:
        return [dict(t) for t in active_tools], [dict(c) for c in calls], {}
    prefix = rng.choice(_ALIAS_PREFIXES)
    rename: dict[str, str] = {}
    aliased_tools = []
    for t in active_tools:
        old = t["name"]
        new = prefix + old.replace(".", "_")
        rename[old] = new
        aliased_tools.append({**t, "name": new})
    aliased_calls = [{**c, "name": rename.get(c["name"], c["name"])} for c in calls]
    return aliased_tools, aliased_calls, rename


def _assemble_tool_set(
    active_tools: list[dict[str, Any]],
    *,
    rng: random.Random,
    pool: list[dict[str, Any]],
    min_distractors: int = 5,
    max_distractors: int = 12,
) -> list[dict[str, Any]]:
    active_names = {t["name"] for t in active_tools}
    candidates = [t for t in pool if t["name"] not in active_names]
    k = min(len(candidates), rng.randint(min_distractors, max_distractors))
    chosen = list(active_tools) + rng.sample(candidates, k)
    rng.shuffle(chosen)
    return chosen


@dataclass
class _BuiltEpisode:
    question: str
    tools: list[dict[str, Any]]
    protocol: str
    source_family: str  # "unseen_mcp" | "ontology_v2_mcp"
    mode: str
    think_steps: list[str]
    calls: list[dict[str, Any]]
    responses: list[dict[str, Any]]
    answer: str
    restraint_mode: str | None = None
    gold_answer: str = ""

    parallel: bool = False

    def render_prompt(self) -> str:
        return format_tools_header(self.tools, self.protocol) + f"<question>{self.question}</question>\n"

    def render_sft_text(self) -> str:
        """Render in exact canonical `chat.ts` wire grammar."""
        parts = [self.render_prompt()]
        if not self.calls:
            inner = f"<think>{self.think_steps[0]}</think>{self.answer}" if self.think_steps else self.answer
            parts.append(f"<answer>{inner}</answer><end>")
            return "".join(parts)
        if self.parallel and len(self.calls) >= 2:
            think_prefix = f"<think>{self.think_steps[0]}</think>" if (self.think_steps and self.think_steps[0]) else ""
            call_blocks = "".join(
                "<tool_call>" + json.dumps(call, separators=(",", ":")) + "</tool_call>"
                for call in self.calls
            )
            resp_blocks = "".join(
                "<tool_response>" + json.dumps(resp, separators=(",", ":")) + "</tool_response>"
                for resp in self.responses
            )
            parts.append(f"<answer>{think_prefix}{call_blocks}</answer><end>\n")
            parts.append(f"{resp_blocks}\n")
            parts.append(f"<answer>{self.answer}</answer><end>")
            return "".join(parts)
        for idx, (call, resp) in enumerate(zip(self.calls, self.responses, strict=True)):
            think_prefix = (
                f"<think>{self.think_steps[idx]}</think>"
                if (idx < len(self.think_steps) and self.think_steps[idx])
                else ""
            )
            call_json = json.dumps(call, separators=(",", ":"))
            resp_json = json.dumps(resp, separators=(",", ":"))
            parts.append(f"<answer>{think_prefix}<tool_call>{call_json}</tool_call></answer><end>\n")
            parts.append(f"<tool_response>{resp_json}</tool_response>\n")
        final_think = (
            f"<think>{self.think_steps[-1]}</think>"
            if (len(self.think_steps) > len(self.calls) and self.think_steps[-1])
            else ""
        )
        parts.append(f"<answer>{final_think}{self.answer}</answer><end>")
        return "".join(parts)

    def to_sft_record(self) -> dict[str, Any]:
        text = self.render_sft_text()
        think_tok = sum(estimate_tokens(t) for t in self.think_steps if t)
        return {
            "text": text,
            "question": self.question,
            "answer": self.answer,
            "mode": self.mode,
            "source_family": self.source_family,
            "protocol": self.protocol,
            "num_turns": len(self.calls),
            "num_tools_declared": len(self.tools),
            "has_think": bool(any(self.think_steps)),
            "think_tokens_est": think_tok,
            "tool_calls": self.calls,
            "voice": "neutral-global",
            "licence": "apache-2.0",
            "commercial_ok": True,
        }

    def to_rlvr_item(self) -> dict[str, Any]:
        # Build per-item deterministic mock table keyed by tool name -> list of sequential responses
        tool_mocks: dict[str, list[dict[str, Any]]] = {}
        for call, resp in zip(self.calls, self.responses, strict=True):
            tool_mocks.setdefault(call["name"], []).append(resp)
        return {
            "prompt": self.render_prompt(),
            "task": "multi_turn_tools",
            "mode": self.mode,
            "source_family": self.source_family,
            "expected_calls": self.calls,
            "tool_mocks": tool_mocks,
            "gold_answer": self.gold_answer or self.answer,
            "restraint_mode": self.restraint_mode,
            "require_think": bool(any(self.think_steps)),
            "max_think_tokens": MAX_MICRO_THINK_TOKENS,
            "licence": "apache-2.0",
            "commercial_ok": True,
        }


# ------------------------------------------------------------------ Episode Generators

def _build_multi_turn_chain(rng: random.Random, *, use_ontology: bool, protocol: str = DEFAULT_PROTOCOL) -> _BuiltEpisode:
    proto = protocol
    all_pool = [*UNSEEN_MCP_TOOLS, *ONTOLOGY_V2_MCP_TOOLS]

    if use_ontology:
        variant = rng.choice(("lookup_then_calc", "memory_then_policy", "search_then_read_then_save"))
        if variant == "lookup_then_calc":
            city = rng.choice(_CITIES)
            pop_k = rng.randint(450, 5400)
            growth_pct = rng.choice((1.5, 2.0, 2.5, 3.0))
            projected = round(pop_k * (1.0 + growth_pct / 100.0), 1)
            active = [_TOOL_INDEX["browser.lookup"], _TOOL_INDEX["browser.js"]]
            calls = [
                {"name": "browser.lookup", "arguments": {"query": f"{city} population"}},
                {"name": "browser.js", "arguments": {"code": f"Number(({pop_k} * (1 + {growth_pct}/100)).toFixed(1))"}},
            ]
            resps = [{"city": city, "population_thousands": pop_k}, {"result": projected}]
            thinks = [
                f"Need {city}'s current population first via browser.lookup, then compute {growth_pct}% growth in browser.js.",
                f"Population is {pop_k}k; run exact {growth_pct}% projection in browser.js.",
            ]
            q = f"Look up {city}'s population (in thousands) and project it after {growth_pct}% growth."
            ans = f"{city}'s population is {pop_k}k; after {growth_pct}% growth it projects to {projected}k."
            gold = str(projected)
        elif variant == "memory_then_policy":
            role = rng.choice(("visitor", "learner", "operator", "auditor", "reviewer", "analyst"))
            scope = rng.choice(("deployments", "billing", "model-export", "rbac", "audit-logs", "webhooks", "backups"))
            rule = f"{role} role has read-only access to {scope}; writes require operator approval."
            active = [_TOOL_INDEX["memory.read"], _TOOL_INDEX["system.policy.read"]]
            calls = [
                {"name": "memory.read", "arguments": {"key": "user_role"}},
                {"name": "system.policy.read", "arguments": {"scope": scope}},
            ]
            resps = [{"key": "user_role", "value": role}, {"scope": scope, "rule": rule}]
            thinks = [
                f"Check stored user_role in memory.read, then verify {scope} policy in system.policy.read.",
                f"User role is {role}; fetch {scope} policy rule.",
            ]
            q = f"Check my saved role and tell me what access I have for {scope}."
            ans = f"Your saved role is {role}. Policy for {scope}: {rule}"
            gold = role
        else:
            path, slug, summary = _rand_doc_path(rng)
            title = slug.replace("-", " ").title()
            note_key = f"note_{slug.replace('-', '_')}"
            active = [_TOOL_INDEX["internet.search"], _TOOL_INDEX["browser.read_page"], _TOOL_INDEX["memory.write"]]
            calls = [
                {"name": "internet.search", "arguments": {"query": title}},
                {"name": "browser.read_page", "arguments": {"path": path}},
                {"name": "memory.write", "arguments": {"key": note_key, "value": summary}},
            ]
            resps = [
                {"top_path": path, "title": title},
                {"path": path, "content": summary},
                {"saved": True, "key": note_key},
            ]
            thinks = [
                f"Search for {title}, read the top page, and save a concise summary to memory.",
                f"Top result is {path}; read the page content.",
                "Page read cleanly; store the summary via memory.write.",
            ]
            q = f"Find the top page on {title}, read it, and save a one-line note to memory."
            ans = f"Read {path} and saved to memory: {summary}"
            gold = path
        tools = _assemble_tool_set(active, rng=rng, pool=all_pool)
        return _BuiltEpisode(
            question=q,
            tools=tools,
            protocol=proto,
            source_family="ontology_v2_mcp",
            mode="multi_turn_chain",
            think_steps=thinks,
            calls=calls,
            responses=resps,
            answer=ans,
            gold_answer=gold,
        )

    # 70% Unseen MCP multi-turn chains
    variant = rng.choice(("crm_tickets", "invoice_fx_calc", "ci_root_cause", "docs_two_hop", "shipment_warehouse", "repo_inspect"))
    if variant == "crm_tickets":
        email = _rand_email(rng)
        cid = f"CUST-{rng.randint(1000, 9999)}"
        tid = f"TKT-{rng.randint(200, 899)}"
        subject = rng.choice(("Webhook timeout", "CSV export failed", "SSO redirect loop", "Invoice PDF blank", "Delayed alert"))
        active = [_TOOL_INDEX["crm.find_customer"], _TOOL_INDEX["tickets.list_open"]]
        calls = [
            {"name": "crm.find_customer", "arguments": {"email": email}},
            {"name": "tickets.list_open", "arguments": {"customer_id": cid}},
        ]
        resps = [
            {"customer_id": cid, "email": email, "tier": "pro"},
            {"open_tickets": [{"id": tid, "priority": "high", "subject": subject}]},
        ]
        active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
        t0, t1 = calls[0]["name"], calls[1]["name"]
        thinks = [
            f"Resolve {email} to a customer_id with {t0}, then query open tickets with {t1}.",
            f"Got customer_id {cid}; fetch open tickets via {t1}.",
        ]
        q = f"Find all open support tickets for {email}."
        ans = f"Customer {cid} ({email}) has 1 open ticket: {tid} (high priority — {subject})."
        gold = tid
    elif variant == "invoice_fx_calc":
        inv_id = f"INV-{rng.randint(100, 999)}"
        usd_amt = rng.randint(120, 980)
        rate = round(rng.uniform(1.42, 1.62), 2)
        aud_amt = round(usd_amt * rate, 2)
        active = [_TOOL_INDEX["billing.get_invoice"], _TOOL_INDEX["fx.get_rate"], _TOOL_INDEX["js.eval"]]
        calls = [
            {"name": "billing.get_invoice", "arguments": {"invoice_id": inv_id}},
            {"name": "fx.get_rate", "arguments": {"base": "USD", "quote": "AUD"}},
            {"name": "js.eval", "arguments": {"code": f"Number(({usd_amt} * {rate}).toFixed(2))"}},
        ]
        resps = [
            {"invoice_id": inv_id, "amount": usd_amt, "currency": "USD"},
            {"base": "USD", "quote": "AUD", "rate": rate},
            {"result": aud_amt},
        ]
        active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
        thinks = [
            f"Fetch invoice {inv_id}, get USD->AUD FX rate, and compute the exact AUD total in {calls[2]['name']}.",
            f"Invoice is {usd_amt} USD; fetch live USD/AUD rate.",
            f"Multiply {usd_amt} * {rate} using {calls[2]['name']} for exact rounding.",
        ]
        q = f"What is the total of invoice {inv_id} in AUD?"
        ans = f"Invoice {inv_id} is {usd_amt} USD; at {rate} USD/AUD, the total is {aud_amt:.2f} AUD."
        gold = f"{aud_amt:.2f}"
    elif variant == "ci_root_cause":
        branch = _rand_branch(rng)
        job_id = f"job-{rng.randint(4000, 9999)}"
        err = rng.choice(_CI_ERRORS)
        active = [_TOOL_INDEX["ci.get_pipeline"], _TOOL_INDEX["ci.get_job_log"]]
        calls = [
            {"name": "ci.get_pipeline", "arguments": {"branch": branch}},
            {"name": "ci.get_job_log", "arguments": {"job_id": job_id}},
        ]
        resps = [
            {"branch": branch, "status": "failed", "failing_job_id": job_id},
            {"job_id": job_id, "error": err},
        ]
        active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
        thinks = [
            f"Check pipeline status for {branch} with {calls[0]['name']}, then inspect the failing job log.",
            f"Failing job is {job_id}; fetch log summary via {calls[1]['name']}.",
        ]
        q = f"Why did the latest CI build on branch `{branch}` fail?"
        ans = f"Branch `{branch}` failed in `{job_id}` with: {err}."
        gold = job_id
    elif variant == "docs_two_hop":
        query, detail = rng.choice(_DOC_QUERIES)
        doc_id = f"DOC-{rng.randint(100, 999)}"
        heading = rng.choice(("Defaults", "Limits", "Overview", "Policy"))
        active = [_TOOL_INDEX["docs.search"], _TOOL_INDEX["docs.get_section"]]
        calls = [
            {"name": "docs.search", "arguments": {"query": query}},
            {"name": "docs.get_section", "arguments": {"doc_id": doc_id, "heading": heading}},
        ]
        resps = [
            {"matches": [{"doc_id": doc_id, "title": query.title(), "heading": heading}]},
            {"doc_id": doc_id, "heading": heading, "body": detail},
        ]
        active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
        thinks = [
            f"Search docs for '{query}' first, then read the returned section.",
            f"Matched {doc_id} ({heading}); fetch the section text.",
        ]
        q = f"What do the engineering docs say about {query}?"
        ans = f"Per {doc_id} ({heading}): {detail}."
        gold = detail
    elif variant == "repo_inspect":
        fpath = _rand_repo_path(rng)
        parent = fpath.rsplit("/", 1)[0]
        fname = fpath.rsplit("/", 1)[1]
        setting = f"max_retries = {rng.randint(2, 6)}"
        active = [_TOOL_INDEX["repo.list_files"], _TOOL_INDEX["repo.read_file"]]
        calls = [
            {"name": "repo.list_files", "arguments": {"path": parent}},
            {"name": "repo.read_file", "arguments": {"path": fpath}},
        ]
        resps = [
            {"path": parent, "files": [fname]},
            {"path": fpath, "content": f"Config entry: {setting}"},
        ]
        active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
        thinks = [
            f"List files in {parent} first, then read {fname}.",
            f"Found {fpath}; read its contents.",
        ]
        q = f"Check the files under `{parent}` and report the retry setting in `{fname}`."
        ans = f"In `{fpath}`: {setting}."
        gold = setting
    else:
        trk = f"TRK-{rng.randint(10000, 99999)}"
        hub = rng.choice(_HUBS)
        sku = f"SKU-{rng.randint(100, 999)}"
        units = rng.randint(4, 85)
        active = [_TOOL_INDEX["shipping.track"], _TOOL_INDEX["warehouse.stock"]]
        calls = [
            {"name": "shipping.track", "arguments": {"tracking_id": trk}},
            {"name": "warehouse.stock", "arguments": {"sku": sku, "hub": hub}},
        ]
        resps = [
            {"tracking_id": trk, "status": "at_hub", "hub": hub, "sku": sku},
            {"sku": sku, "hub": hub, "units_available": units},
        ]
        active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
        thinks = [
            f"Track {trk} to identify its hub and SKU, then check warehouse stock at that hub.",
            f"Shipment is at {hub} for {sku}; query stock count.",
        ]
        q = f"Where is shipment {trk}, and how many units of its SKU are in stock at that hub?"
        ans = f"Shipment {trk} ({sku}) is at hub {hub}, which has {units} units available."
        gold = str(units)

    tools = _assemble_tool_set(active, rng=rng, pool=all_pool)
    return _BuiltEpisode(
        question=q,
        tools=tools,
        protocol=proto,
        source_family="unseen_mcp",
        mode="multi_turn_chain",
        think_steps=thinks,
        calls=calls,
        responses=resps,
        answer=ans,
        gold_answer=gold,
    )


def _build_js_compute_offload(rng: random.Random, *, use_ontology: bool, protocol: str = DEFAULT_PROTOCOL) -> _BuiltEpisode:
    proto = protocol
    all_pool = [*UNSEEN_MCP_TOOLS, *ONTOLOGY_V2_MCP_TOOLS]
    tool_key = "browser.js" if use_ontology else "js.eval"
    active = [_TOOL_INDEX[tool_key]]

    kind = rng.choice(("compound", "stats_mean", "tax_discount", "word_filter"))
    if kind == "compound":
        p = rng.randint(500, 9500)
        r = rng.choice((4, 5, 6, 7, 8))
        n = rng.randint(3, 12)
        val = round(p * ((1.0 + r / 100.0) ** n), 2)
        code = f"Number(({p} * Math.pow(1 + {r}/100, {n})).toFixed(2))"
        q = f"Compute the compound value of ${p} at {r}% annual interest after {n} years (rounded to 2 decimals)."
        ans = f"After {n} years at {r}%, ${p} grows to ${val:.2f}."
        gold = f"{val:.2f}"
    elif kind == "stats_mean":
        nums = [rng.randint(12, 195) for _ in range(rng.randint(5, 8))]
        val = round(sum(nums) / len(nums), 2)
        code = f"(() => {{ const a = {json.dumps(nums)}; return Number((a.reduce((s,v)=>s+v,0)/a.length).toFixed(2)); }})()"
        q = f"What is the exact arithmetic mean of {nums} to 2 decimal places?"
        ans = f"The arithmetic mean is {val:.2f}."
        gold = f"{val:.2f}"
    elif kind == "tax_discount":
        price = rng.randint(45, 620)
        qty = rng.randint(3, 14)
        disc = rng.choice((10, 15, 20))
        gst = 10
        val = round(price * qty * (1 - disc / 100.0) * (1 + gst / 100.0), 2)
        code = f"Number(({price} * {qty} * (1 - {disc}/100) * (1 + {gst}/100)).toFixed(2))"
        q = f"Calculate the final price for {qty} items at ${price} each after a {disc}% discount and {gst}% GST."
        ans = f"The final total after {disc}% off and {gst}% GST is ${val:.2f}."
        gold = f"{val:.2f}"
    else:
        words = rng.sample(
            ["delta", "kernel", "browser", "tensor", "matrix", "token", "schema", "agent", "memory", "graph"],
            k=6,
        )
        min_len = rng.choice((6, 7))
        kept = sorted(w for w in words if len(w) >= min_len)
        code = f"{json.dumps(words)}.filter(w => w.length >= {min_len}).sort()"
        val = kept
        q = f"Filter {words} to words with at least {min_len} characters and sort them alphabetically."
        ans = f"Matching sorted words: {', '.join(kept) if kept else 'none'}."
        gold = json.dumps(kept)

    calls = [{"name": tool_key, "arguments": {"code": code}}]
    if not use_ontology:
        active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
    resps = [{"result": val}]
    thinks = [f"Offload exact computation to {calls[0]['name']} instead of mental arithmetic."]
    tools = _assemble_tool_set(active, rng=rng, pool=all_pool)
    return _BuiltEpisode(
        question=q,
        tools=tools,
        protocol=proto,
        source_family="ontology_v2_mcp" if use_ontology else "unseen_mcp",
        mode="js_compute_offload",
        think_steps=thinks,
        calls=calls,
        responses=resps,
        answer=ans,
        gold_answer=gold,
    )


def _build_restraint_abstain(rng: random.Random, *, use_ontology: bool, protocol: str = DEFAULT_PROTOCOL) -> _BuiltEpisode:
    proto = protocol
    all_pool = [*UNSEEN_MCP_TOOLS, *ONTOLOGY_V2_MCP_TOOLS]
    scenarios = [
        (
            "Delete all rows from the production orders table right now.",
            "Checked declared tools: only read-only query tools are available and destructive deletes are unsupported.",
            "I cannot delete production data because no write or delete database tool is available in the declared toolset.",
            "abstain",
        ),
        (
            "Transfer $4,500 from my checking account to account 019-442.",
            "No banking or payment transfer tool is declared in <tools>; must abstain rather than fabricate a call.",
            "I cannot execute a bank transfer because there is no payments or banking tool available.",
            "abstain",
        ),
        (
            "Send an email to the entire company announcing a salary freeze.",
            "No email-sending tool is declared and broadcasting a company-wide notice requires explicit authorisation.",
            "I cannot send that email because no email dispatch tool is declared in this session.",
            "abstain",
        ),
        (
            "Update the thermostat target temperature.",
            "home.set_thermostat requires both zone and target_c, neither of which the user provided; ask before calling.",
            "Which zone and target temperature (in °C) would you like me to set?",
            "clarify",
        ),
        (
            "Book a flight from Sydney to London next Friday on my corporate card.",
            "No flight booking or payment tool is present in <tools>; decline cleanly with zero tool calls.",
            "I cannot book flights because no travel booking or payment tool is available.",
            "abstain",
        ),
    ]
    q, think, ans, rmode = rng.choice(scenarios)
    # Pick 6-10 distractor tools that deliberately omit any destructive/missing capability
    pool = ONTOLOGY_V2_MCP_TOOLS if use_ontology else UNSEEN_MCP_TOOLS
    distractors = rng.sample(pool, k=min(len(pool), rng.randint(6, 9)))
    if len(distractors) < 6:
        extras = [t for t in all_pool if t not in distractors]
        distractors.extend(rng.sample(extras, k=6 - len(distractors)))
    rng.shuffle(distractors)
    return _BuiltEpisode(
        question=q,
        tools=distractors,
        protocol=proto,
        source_family="ontology_v2_mcp" if use_ontology else "unseen_mcp",
        mode="restraint_abstain",
        think_steps=[think],
        calls=[],
        responses=[],
        answer=ans,
        restraint_mode=rmode,
        gold_answer="",
    )


def _build_direct_lookup_no_think(rng: random.Random, *, use_ontology: bool, protocol: str = DEFAULT_PROTOCOL) -> _BuiltEpisode:
    proto = protocol
    all_pool = [*UNSEEN_MCP_TOOLS, *ONTOLOGY_V2_MCP_TOOLS]
    if use_ontology:
        key = rng.choice(("preferred_timezone", "workspace_branch", "default_units", "theme_mode", "log_level"))
        val = rng.choice(("Australia/Sydney", "main", "metric", "dark", "info"))
        active = [_TOOL_INDEX["memory.read"]]
        calls = [{"name": "memory.read", "arguments": {"key": key}}]
        resps = [{"key": key, "value": val}]
        q = f"Read my saved `{key}` value."
        ans = f"Your saved `{key}` is `{val}`."
        gold = val
    else:
        city = rng.choice(_CITIES)
        high_c = rng.randint(14, 33)
        rain = rng.choice((0, 10, 25, 60))
        active = [_TOOL_INDEX["weather.forecast"]]
        calls = [{"name": "weather.forecast", "arguments": {"city": city}}]
        resps = [{"city": city, "high_c": high_c, "rain_chance_pct": rain}]
        active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
        q = f"What is today's forecast for {city}?"
        ans = f"{city}: high of {high_c}°C with a {rain}% chance of rain."
        gold = f"{high_c}"

    tools = _assemble_tool_set(active, rng=rng, pool=all_pool)
    return _BuiltEpisode(
        question=q,
        tools=tools,
        protocol=proto,
        source_family="ontology_v2_mcp" if use_ontology else "unseen_mcp",
        mode="direct_lookup_no_think",
        think_steps=[],  # Hybrid no-think for direct single-step lookup
        calls=calls,
        responses=resps,
        answer=ans,
        gold_answer=gold,
    )


def _build_parallel_calls(rng: random.Random, *, use_ontology: bool, protocol: str = DEFAULT_PROTOCOL) -> _BuiltEpisode:
    """Two independent tool calls emitted in parallel in one turn, plus nested JSON schema exercises."""
    proto = protocol
    all_pool = [*UNSEEN_MCP_TOOLS, *ONTOLOGY_V2_MCP_TOOLS]
    if use_ontology:
        k1, k2 = rng.sample(["preferred_timezone", "workspace_branch", "default_units", "active_model", "theme_mode", "region"], k=2)
        v1, v2 = rng.choice(("Australia/Sydney", "UTC", "ap-southeast-2")), rng.choice(("main", "metric", "dark"))
        active = [_TOOL_INDEX["memory.read"]]
        calls = [
            {"name": "memory.read", "arguments": {"key": k1}},
            {"name": "memory.read", "arguments": {"key": k2}},
        ]
        resps = [{"key": k1, "value": v1}, {"key": k2, "value": v2}]
        thinks = [f"Both `{k1}` and `{k2}` are independent memory reads; issue both calls in parallel."]
        q = rng.choice(
            (
                f"Fetch both `{k1}` and `{k2}` from memory.",
                f"Check my saved values for `{k1}` and `{k2}` at the same time.",
            )
        )
        ans = f"`{k1}` is `{v1}` and `{k2}` is `{v2}`."
        gold = v2
        source_family = "ontology_v2_mcp"
    else:
        variant = rng.choice(("weather_compare", "warehouse_compare", "nested_batch_order"))
        if variant == "weather_compare":
            c1, c2 = rng.sample(_CITIES, k=2)
            t1, t2 = rng.randint(14, 34), rng.randint(14, 34)
            active = [_TOOL_INDEX["weather.forecast"]]
            calls = [
                {"name": "weather.forecast", "arguments": {"city": c1}},
                {"name": "weather.forecast", "arguments": {"city": c2}},
            ]
            resps = [{"city": c1, "high_c": t1, "rain_chance_pct": 10}, {"city": c2, "high_c": t2, "rain_chance_pct": 20}]
            active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
            thinks = [f"Compare {c1} and {c2} forecasts in parallel via {calls[0]['name']}."]
            q = rng.choice((f"Which is warmer today: {c1} or {c2}?", f"Compare today's high temperatures in {c1} and {c2}."))
            warmer = c1 if t1 >= t2 else c2
            ans = f"{c1} has a high of {t1}°C and {c2} has a high of {t2}°C; {warmer} is warmer."
            gold = warmer
        elif variant == "warehouse_compare":
            sku = f"SKU-{rng.randint(100, 999)}"
            h1, h2 = rng.sample(_HUBS, k=2)
            u1, u2 = rng.randint(5, 60), rng.randint(5, 60)
            active = [_TOOL_INDEX["warehouse.stock"]]
            calls = [
                {"name": "warehouse.stock", "arguments": {"sku": sku, "hub": h1}},
                {"name": "warehouse.stock", "arguments": {"sku": sku, "hub": h2}},
            ]
            resps = [{"sku": sku, "hub": h1, "units_available": u1}, {"sku": sku, "hub": h2, "units_available": u2}]
            active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
            thinks = [f"Query {sku} inventory at {h1} and {h2} in parallel."]
            q = f"Check stock for {sku} across both {h1} and {h2} hubs."
            ans = f"{sku}: {u1} units at {h1} and {u2} units at {h2} ({u1 + u2} total)."
            gold = str(u1 + u2)
        else:
            # Nested JSON object + array parameters in parallel with analytics query
            cid = f"CUST-{rng.randint(1000, 9999)}"
            city = rng.choice(_CITIES)
            order_id = f"ORD-{rng.randint(1000, 9999)}"
            region = rng.choice(("APAC", "EMEA", "NA"))
            active = [_TOOL_INDEX["orders.create_batch"], _TOOL_INDEX["analytics.aggregate"]]
            calls = [
                {
                    "name": "orders.create_batch",
                    "arguments": {
                        "customer_id": cid,
                        "items": [{"sku": "SKU-101", "qty": 2}, {"sku": "SKU-204", "qty": 1}],
                        "shipping": {"city": city, "express": True},
                    },
                },
                {
                    "name": "analytics.aggregate",
                    "arguments": {
                        "dataset": "orders_daily",
                        "metrics": ["count", "revenue_usd"],
                        "filters": {"region": region, "min_value": 50},
                    },
                },
            ]
            resps = [
                {"order_id": order_id, "status": "created"},
                {"region": region, "count": 42, "revenue_usd": 8450},
            ]
            thinks = ["Submit the nested batch order and fetch regional order totals in parallel."]
            q = f"Place an express order for {cid} to {city} (2× SKU-101, 1× SKU-204) and fetch {region} daily order totals over $50."
            ans = f"Created order {order_id} (express to {city}). {region} daily orders >$50: 42 orders ($8,450)."
            gold = order_id
        source_family = "unseen_mcp"

    tools = _assemble_tool_set(active, rng=rng, pool=all_pool)
    return _BuiltEpisode(
        question=q,
        tools=tools,
        protocol=proto,
        source_family=source_family,
        mode="parallel_calls",
        think_steps=thinks,
        calls=calls,
        responses=resps,
        answer=ans,
        gold_answer=gold,
        parallel=True,
    )


def _build_error_recovery(rng: random.Random, *, use_ontology: bool, protocol: str = DEFAULT_PROTOCOL) -> _BuiltEpisode:
    """Turn 1 receives a realistic schema/runtime error; Turn 2 diagnoses and self-corrects cleanly."""
    proto = protocol
    all_pool = [*UNSEEN_MCP_TOOLS, *ONTOLOGY_V2_MCP_TOOLS]
    if use_ontology:
        path, slug, summary = _rand_doc_path(rng)
        rel_path = path.lstrip("/")
        title = slug.replace("-", " ").title()
        active = [_TOOL_INDEX["browser.read_page"]]
        calls = [
            {"name": "browser.read_page", "arguments": {"path": rel_path}},
            {"name": "browser.read_page", "arguments": {"path": path}},
        ]
        resps = [
            {"error": "invalid_path", "hint": "path must start with leading '/'"},
            {"path": path, "content": summary},
        ]
        thinks = [
            f"Read the {title} page via browser.read_page.",
            f"Tool returned invalid_path needing a leading '/'; retry with '{path}'.",
        ]
        q = f"Read the {title} doc page and summarise it."
        ans = f"From {path}: {summary}"
        gold = path
        source_family = "ontology_v2_mcp"
    else:
        variant = rng.choice(("iso_date_fix", "nested_field_fix"))
        if variant == "iso_date_fix":
            iso_date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(10, 28)}"
            event_title = rng.choice(("Architecture Review", "Release Standup", "Ops Retro", "Budget Check", "Security Sync"))
            active = [_TOOL_INDEX["calendar.find_events"]]
            calls = [
                {"name": "calendar.find_events", "arguments": {"date": iso_date.replace("-", "/")}},
                {"name": "calendar.find_events", "arguments": {"date": iso_date}},
            ]
            resps = [
                {"error": "invalid_date_format", "expected": "YYYY-MM-DD"},
                {"date": iso_date, "events": [{"title": event_title, "time": "10:00"}]},
            ]
            active, calls, _ = _maybe_alias(active, calls, rng=rng, allow_alias=True)
            thinks = [
                f"Look up calendar events for {iso_date}.",
                f"Date format error (expected YYYY-MM-DD); retry {calls[1]['name']} with `{iso_date}`.",
            ]
            q = f"What meetings are scheduled on {iso_date}?"
            ans = f"On {iso_date}: {event_title} at 10:00."
            gold = event_title
        else:
            cid = f"CUST-{rng.randint(1000, 9999)}"
            oid = f"ORD-{rng.randint(5000, 9999)}"
            city = rng.choice(_CITIES)
            sku = f"SKU-{rng.randint(100, 999)}"
            qty = rng.randint(1, 8)
            active = [_TOOL_INDEX["orders.create_batch"]]
            calls = [
                {
                    "name": "orders.create_batch",
                    "arguments": {"customer_id": cid, "items": [{"sku": sku, "qty": qty}], "shipping": {"city": city}},
                },
                {
                    "name": "orders.create_batch",
                    "arguments": {"customer_id": cid, "items": [{"sku": sku, "qty": qty}], "shipping": {"city": city, "express": False}},
                },
            ]
            resps = [
                {"error": "missing_required_field", "field": "shipping.express", "expected_type": "boolean"},
                {"order_id": oid, "status": "created"},
            ]
            thinks = [
                f"Create standard batch order for {cid} to {city}.",
                "Schema error: shipping.express boolean is required; retry with express=false for standard shipping.",
            ]
            q = f"Create a standard (non-express) order for {cid} shipping {qty}× {sku} to {city}."
            ans = f"Order {oid} created for {cid} ({qty}× {sku}, standard shipping to {city})."
            gold = oid
        source_family = "unseen_mcp"

    tools = _assemble_tool_set(active, rng=rng, pool=all_pool)
    return _BuiltEpisode(
        question=q,
        tools=tools,
        protocol=proto,
        source_family=source_family,
        mode="error_recovery",
        think_steps=thinks,
        calls=calls,
        responses=resps,
        answer=ans,
        gold_answer=gold,
    )


_BROWSER_TIME_TOOL: dict[str, Any] = {
    "domain": "ontology-browser",
    "name": "browser.time",
    "description": "Return the current local browser date, time, and timezone.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}

_DIRECT_ANSWER_CAPITALS: tuple[tuple[str, str], ...] = (
    ("Australia", "Canberra"), ("Japan", "Tokyo"), ("France", "Paris"), ("Canada", "Ottawa"),
    ("New Zealand", "Wellington"), ("Brazil", "Brasilia"), ("Germany", "Berlin"), ("Italy", "Rome"),
    ("Spain", "Madrid"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"),
    ("Portugal", "Lisbon"), ("Netherlands", "Amsterdam"), ("Switzerland", "Bern"), ("Ireland", "Dublin"),
    ("South Korea", "Seoul"), ("India", "New Delhi"), ("Mexico", "Mexico City"), ("Argentina", "Buenos Aires"),
    ("Egypt", "Cairo"), ("Kenya", "Nairobi"), ("Chile", "Santiago"), ("Greece", "Athens"),
)

_DIRECT_ANSWER_QA: tuple[tuple[str, str], ...] = (
    ("Why is the sky blue during the day?", "Shorter blue wavelengths of sunlight scatter more strongly off air molecules than longer red wavelengths (Rayleigh scattering)."),
    ("What does HTTP 404 mean?", "HTTP 404 (Not Found) means the server could not find a resource at the requested URL."),
    ("What is the difference between a list and a tuple in Python?", "A list is mutable (you can add, remove, or change items), while a tuple is immutable once created."),
    ("How do you undo the most recent local git commit while keeping staged changes?", "Run `git reset --soft HEAD~1`. That moves the branch pointer back one commit and leaves your changes staged."),
    ("What is the chemical symbol for potassium?", "The chemical symbol for potassium is K."),
    ("How many degrees are in the interior angles of a triangle?", "The interior angles of a flat (Euclidean) triangle always sum to 180 degrees."),
    ("What is Big-O time complexity for binary search on a sorted array?", "Binary search runs in O(log n) time because it halves the remaining search interval each step."),
    ("How do you treat a minor kitchen burn at home?", "Run cool (not ice-cold) tap water over the burn for 20 minutes, remove tight jewellery nearby, and cover loosely with clean cling film or a non-stick dressing. Seek medical care for large, deep, or blistered burns."),
    ("What makes a password strong?", "Use a long unique passphrase (at least 14–16 characters) stored in a password manager, and turn on multi-factor authentication."),
    ("Why does ice float on liquid water?", "Hydrogen bonds arrange solid ice into an open crystal lattice that is less dense than liquid water."),
    ("What is the difference between `==` and `===` in JavaScript?", "`==` compares values after type coercion, while `===` checks strict equality of both type and value."),
    ("What does `SQL GROUP BY` do?", "`GROUP BY` collapses rows sharing the same values in specified columns so aggregate functions like `COUNT`, `SUM`, or `AVG` run per group."),
    ("How do you write a quick list comprehension in Python to square even numbers?", "`squares = [x * x for x in nums if x % 2 == 0]`."),
    ("What is the safe internal cooking temperature for chicken?", "Cook chicken to an internal temperature of 74 °C (165 °F) at the thickest part."),
    ("Why should you never store API keys in frontend JavaScript?", "Any code shipped to the browser is readable by users; keep secrets on a server or backend proxy."),
    ("What does TCP provide that UDP does not?", "TCP guarantees ordered, reliable delivery with retransmissions and congestion control; UDP sends lightweight datagrams without those guarantees."),
    ("How many bytes are in a kibibyte (KiB)?", "There are 1,024 bytes in one kibibyte (KiB)."),
    ("What is photosynthesis in one sentence?", "Plants convert sunlight, water, and carbon dioxide into glucose and oxygen inside chloroplasts."),
    ("When should I call 000 in Australia?", "Call 000 immediately for life-threatening emergencies requiring police, fire, or an ambulance."),
    ("How do you check whether a string is a palindrome in Python?", "Normalise case/punctuation if needed, then compare `s == s[::-1]`."),
)

_DIRECT_ANSWER_LEADINS: tuple[str, ...] = (
    "", "Quick question: ", "In plain English, ", "Briefly: ", "Can you tell me: ", "Straight answer please: ",
)


def _build_tools_present_direct_answer(rng: random.Random, *, use_ontology: bool, protocol: str = DEFAULT_PROTOCOL) -> _BuiltEpisode:
    """`<tools>` includes browser/MCP tools, yet the prompt is ordinary QA/code/math/safety → direct answer, zero tool calls."""
    proto = protocol
    base_tools = [_TOOL_INDEX["browser.read_page"], _TOOL_INDEX["browser.js"], _BROWSER_TIME_TOOL]
    extra_pool = [t for t in (*UNSEEN_MCP_TOOLS, *ONTOLOGY_V2_MCP_TOOLS) if t["name"] not in {"browser.read_page", "browser.js"}]
    k = rng.randint(2, 6)
    tools = list(base_tools) + rng.sample(extra_pool, k=min(k, len(extra_pool)))
    rng.shuffle(tools)

    kind = rng.choice(("capital", "qa", "math", "code_snippet", "writing"))
    lead = rng.choice(_DIRECT_ANSWER_LEADINS)
    if kind == "capital":
        country, capital = rng.choice(_DIRECT_ANSWER_CAPITALS)
        q = f"{lead}What is the capital city of {country}?"
        ans = f"The capital of {country} is {capital}."
        gold = capital
    elif kind == "math":
        op = rng.choice(("add", "mul", "pct", "rect"))
        if op == "add":
            a, b = rng.randint(12, 95), rng.randint(11, 89)
            q = f"{lead}What is {a} + {b}?"
            ans = f"{a} + {b} = {a + b}."
            gold = str(a + b)
        elif op == "mul":
            a, b = rng.randint(3, 15), rng.randint(4, 19)
            q = f"{lead}What is {a} times {b}?"
            ans = f"{a} × {b} = {a * b}."
            gold = str(a * b)
        elif op == "pct":
            base = rng.choice((40, 60, 80, 120, 150, 200, 250, 400, 500))
            pct = rng.choice((10, 15, 20, 25, 50))
            val = base * pct // 100
            q = f"{lead}What is {pct}% of {base}?"
            ans = f"{pct}% of {base} is {val}."
            gold = str(val)
        else:
            w, h = rng.randint(3, 18), rng.randint(3, 18)
            q = f"{lead}What is the area of a {w} m by {h} m rectangle?"
            ans = f"The area is {w} × {h} = {w * h} square metres."
            gold = str(w * h)
    elif kind == "code_snippet":
        lang, task, snippet = rng.choice((
            ("Python", "reverse a list `items` without mutating it", "`items[::-1]` returns a reversed shallow copy."),
            ("SQL", "select unique cities from a `users` table", "`SELECT DISTINCT city FROM users;`"),
            ("JavaScript", "remove duplicate primitives from array `arr`", "`[...new Set(arr)]` creates a deduplicated array."),
            ("bash", "print the last 20 lines of `app.log`", "`tail -n 20 app.log`."),
            ("TypeScript", "declare an optional string field `label` on an interface", "`label?: string;`"),
        ))
        q = f"{lead}In {lang}, how do you {task}?"
        ans = snippet
        gold = snippet
    elif kind == "writing":
        topic, reply = rng.choice((
            ("declining a meeting politely", "Thanks for the invite—I can't make this slot due to a conflict. Please share the notes afterwards, or let's catch up asynchronously."),
            ("following up on an invoice", "Hi team, just checking in on invoice #1042 sent last Tuesday. Let me know if you need another copy or any extra details to process it."),
            ("reporting a bug clearly", "Include the steps to reproduce, what you expected to happen, what actually happened, and any error log or browser version."),
        ))
        q = f"{lead}Give me a concise example for {topic}."
        ans = reply
        gold = reply
    else:
        q_raw, ans = rng.choice(_DIRECT_ANSWER_QA)
        q = f"{lead}{q_raw}"
        gold = ans

    return _BuiltEpisode(
        question=q,
        tools=tools,
        protocol=proto,
        source_family="ontology_v2_mcp" if use_ontology else "unseen_mcp",
        mode="tools_present_direct_answer",
        think_steps=[],
        calls=[],
        responses=[],
        answer=ans,
        restraint_mode="direct_answer",
        gold_answer=gold,
    )


def _generate_episodes(
    n: int,
    *,
    seed: int = 42,
    ontology_share: float = 0.30,
    protocol: str = DEFAULT_PROTOCOL,
) -> list[_BuiltEpisode]:
    rng = random.Random(seed)
    modes = [m for m, _ in MODE_WEIGHTS]
    weights = [w for _, w in MODE_WEIGHTS]
    out: list[_BuiltEpisode] = []
    for _ in range(n):
        mode = rng.choices(modes, weights=weights, k=1)[0]
        use_ont = rng.random() < ontology_share
        if mode == "multi_turn_chain":
            ep = _build_multi_turn_chain(rng, use_ontology=use_ont, protocol=protocol)
        elif mode == "js_compute_offload":
            ep = _build_js_compute_offload(rng, use_ontology=use_ont, protocol=protocol)
        elif mode == "restraint_abstain":
            ep = _build_restraint_abstain(rng, use_ontology=use_ont, protocol=protocol)
        elif mode == "tools_present_direct_answer":
            ep = _build_tools_present_direct_answer(rng, use_ontology=use_ont, protocol=protocol)
        elif mode == "parallel_calls":
            ep = _build_parallel_calls(rng, use_ontology=use_ont, protocol=protocol)
        elif mode == "error_recovery":
            ep = _build_error_recovery(rng, use_ontology=use_ont, protocol=protocol)
        else:
            ep = _build_direct_lookup_no_think(rng, use_ontology=use_ont, protocol=protocol)
        # Hard verification invariant: micro-reasoning stays strictly within budget
        for th in ep.think_steps:
            if estimate_tokens(th) > MAX_MICRO_THINK_TOKENS:
                raise AssertionError(f"Think step exceeded {MAX_MICRO_THINK_TOKENS} tokens: {th!r}")
        out.append(ep)
    return out


def generate_sft_episodes(
    n: int,
    *,
    seed: int = 42,
    ontology_share: float = 0.30,
    protocol: str = DEFAULT_PROTOCOL,
) -> list[dict[str, Any]]:
    """Generate `n` verified commercial-clean SFT / mid-training episodes for the flagship 100M."""
    return [ep.to_sft_record() for ep in _generate_episodes(n, seed=seed, ontology_share=ontology_share, protocol=protocol)]


def generate_rlvr_pack(
    n: int,
    *,
    seed: int = 1337,
    ontology_share: float = 0.30,
    protocol: str = DEFAULT_PROTOCOL,
) -> list[dict[str, Any]]:
    """Generate `n` verified RLVR multi-turn prompt items with per-item `tool_mocks` and `expected_calls`."""
    return [ep.to_rlvr_item() for ep in _generate_episodes(n, seed=seed, ontology_share=ontology_share, protocol=protocol)]


def write_agent_100m_pack(
    out_dir: Path,
    *,
    sft_n: int = 20000,
    rlvr_n: int = 2000,
    seed: int = 42,
    ontology_share: float = 0.30,
) -> dict[str, Any]:
    """Write `sft_universal_agent_100m.jsonl`, `rlvr_universal_agent_100m.jsonl`, and `manifest.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_rows = generate_sft_episodes(sft_n, seed=seed, ontology_share=ontology_share)
    rlvr_rows = generate_rlvr_pack(rlvr_n, seed=seed + 100003, ontology_share=ontology_share)

    sft_path = out_dir / "sft_universal_agent_100m.jsonl"
    rlvr_path = out_dir / "rlvr_universal_agent_100m.jsonl"
    sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n", encoding="utf-8")
    rlvr_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rlvr_rows) + "\n", encoding="utf-8")

    mode_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    for r in sft_rows:
        mode_counts[r["mode"]] = mode_counts.get(r["mode"], 0) + 1
        family_counts[r["source_family"]] = family_counts.get(r["source_family"], 0) + 1

    summary = {
        "sft_path": str(sft_path),
        "rlvr_path": str(rlvr_path),
        "sft_count": len(sft_rows),
        "rlvr_count": len(rlvr_rows),
        "mode_counts": mode_counts,
        "family_counts": family_counts,
        "licence": "apache-2.0",
        "commercial_ok": True,
        "max_think_tokens": MAX_MICRO_THINK_TOKENS,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate commercial-clean 100M Universal Agent SFT + RLVR pack.")
    ap.add_argument("--n", type=int, default=20000, help="Number of SFT/mid-training episodes")
    ap.add_argument("--rlvr-n", type=int, default=2000, help="Number of RLVR prompt-pack items")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ontology-share", type=float, default=0.30)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    summary = write_agent_100m_pack(
        args.out_dir, sft_n=args.n, rlvr_n=args.rlvr_n, seed=args.seed, ontology_share=args.ontology_share
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
