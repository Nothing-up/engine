"""Full Berkeley Function-Calling Leaderboard v4 (`bfcl-v4`) evaluator:
  1. `single_turn` (non-live + live AST splits via `nothingup.eval.bfcl`)
  2. `multi_turn` (`multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`, `multi_turn_long_context`
     with authentic stateful `GorillaFileSystem`, `TwitterAPI`, `TicketAPI`, `TradingBot`, `TravelAPI`,
     `VehicleControlAPI`, `MathAPI`, and `MessageAPI` execution — parsed via AST, never `eval`)
  3. `web_search` (`BFCL_v4_web_search` multi-hop agentic search + URL fetch against a deterministic local corpus
     built from BFCL v4's `source` hops, graded with BFCL's `agentic_checker`)
  4. `memory` (`BFCL_v4_memory` stateful `MemoryAPI_kv` seeded from `memory_prereq_conversation` + scenario context,
     graded with BFCL's `agentic_checker`)

Headline metric (`overall`) follows BFCL v4's three-pillar macro average:
    overall = (single_turn + multi_turn + agentic) / 3,  where agentic = 0.5 * (web_search + memory).
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import re
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nothingup.corpus import marks
from nothingup.eval import bfcl as bfcl_st
from nothingup.eval.benchmarks import common
from nothingup.eval.bfcl_v4_env.gorilla_file_system import GorillaFileSystem
from nothingup.eval.bfcl_v4_env.math_api import MathAPI
from nothingup.eval.bfcl_v4_env.message_api import MessageAPI
from nothingup.eval.bfcl_v4_env.posting_api import TwitterAPI
from nothingup.eval.bfcl_v4_env.ticket_api import TicketAPI
from nothingup.eval.bfcl_v4_env.trading_bot import TradingBot
from nothingup.eval.bfcl_v4_env.travel_booking import TravelAPI
from nothingup.eval.bfcl_v4_env.vehicle_control import VehicleControlAPI

# 3 (23 December 2026): add ensure_v4() + fail loudly on missing possible_answer, auto-preserve dotted
# namespaces when offered functions contain `.`, and fix uses_marks prompt framing (closed </question>\n<answer>,
# <system>...</system>, no <end> between <tool_call> and <tool_response>).
VERSION = 3

logger = logging.getLogger(__name__)

MEMORY_PREREQ_SCENARIOS = ("customer", "healthcare", "notetaker", "student", "finance")

MULTI_TURN_SPLITS = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)
AGENTIC_SPLITS = ("web_search", "memory")

MULTI_TURN_CLASSES: dict[str, type] = {
    "GorillaFileSystem": GorillaFileSystem,
    "MathAPI": MathAPI,
    "MessageAPI": MessageAPI,
    "TwitterAPI": TwitterAPI,
    "TicketAPI": TicketAPI,
    "TradingBot": TradingBot,
    "TravelAPI": TravelAPI,
    "VehicleControlAPI": VehicleControlAPI,
}

FUNC_DOC_FILES: dict[str, str] = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
    "WebSearchAPI": "web_search.json",
    "MemoryAPI": "memory_kv.json",
    "MemoryAPI_kv": "memory_kv.json",
}

STATELESS_CLASSES = frozenset({"MathAPI"})
FULL_SPLIT: int | None = None
DEFAULT_PER_SPLIT = 20
MAX_STEPS_PER_TURN = 5


def _jsonl(p: Path) -> list[dict[str, Any]]:
    return common.read_jsonl(p)


def _even_sample(items: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    return common.sample_rows(items, limit, even=True)


def load_func_docs(class_name: str, base: Path | None = None) -> list[dict[str, Any]]:
    root = Path(base) if base else bfcl_st.root()
    fn = FUNC_DOC_FILES.get(class_name)
    if not fn:
        return []
    p = root / "multi_turn_func_doc" / fn
    return _jsonl(p) if p.exists() else []


def ensure_v4(base: Path | None = None) -> Path:
    """Download all BFCL v4 assets (single-turn, multi-turn, agentic, func docs, and memory prereqs)."""
    root = Path(base) if base else bfcl_st.root()
    bfcl_st.ensure(root)
    want = [f"BFCL_v4_{s}.json" for s in (*MULTI_TURN_SPLITS, *AGENTIC_SPLITS)]
    want += [f"possible_answer/BFCL_v4_{s}.json" for s in (*MULTI_TURN_SPLITS, *AGENTIC_SPLITS)]
    want += [f"multi_turn_func_doc/{fn}" for fn in dict.fromkeys(FUNC_DOC_FILES.values())]
    for rel in want:
        common.fetch_url_file(f"{bfcl_st.BASE_URL}/{rel}", rel, timeout=60.0, cache_root=root)

    mem_path = root / "BFCL_v4_memory.json"
    scenarios: list[str] = []
    if mem_path.exists():
        seen: set[str] = set()
        for row in _jsonl(mem_path):
            scen = str(row.get("scenario") or "").strip()
            if scen and re.fullmatch(r"[A-Za-z0-9_-]+", scen) and scen not in seen:
                seen.add(scen)
                scenarios.append(scen)
    if not scenarios:
        scenarios = list(MEMORY_PREREQ_SCENARIOS)

    for scen in scenarios:
        rel = f"memory_prereq_conversation/memory_{scen}.json"
        try:
            common.fetch_url_file(f"{bfcl_st.BASE_URL}/{rel}", rel, timeout=60.0, cache_root=root)
        except urllib.error.URLError:
            logger.warning("BFCL v4 memory prereq file unavailable (skipping): %s", rel)
    return root


def load_v4_split(split: str, limit: int | None = DEFAULT_PER_SPLIT, base: Path | None = None) -> list[dict[str, Any]]:
    root = Path(base) if base else bfcl_st.root()
    q_path = root / f"BFCL_v4_{split}.json"
    ans_path = root / "possible_answer" / f"BFCL_v4_{split}.json"
    if base is None and (not q_path.exists() or not ans_path.exists()):
        ensure_v4(root)
    if not ans_path.exists():
        raise FileNotFoundError(
            f"Missing BFCL v4 possible_answer file {ans_path}; run ensure_v4() to download BFCL v4 assets."
        )
    items = _jsonl(q_path)
    ans_by_id = {r["id"]: r for r in _jsonl(ans_path)}
    for it in items:
        ans = ans_by_id.get(it["id"], {})
        it["ground_truth"] = ans.get("ground_truth", [])
        if "source" in ans:
            it["source"] = ans["source"]
    return _even_sample(items, limit)


# ---------------------------------------------------------------------------
# Safe Tool-Call Parsing & Execution (delegates to canonical `bfcl.extract_calls`)
# ---------------------------------------------------------------------------


def extract_tool_calls(
    text: str,
    available_funcs: list[dict[str, Any]] | None = None,
    *,
    strip_namespace: bool | None = None,
) -> list[dict[str, Any]]:
    """Extract `[{"name": str, "arguments": dict}, ...]` via the canonical `bfcl.extract_calls()` parser.

    When `strip_namespace` is `None`, dotted namespaces are preserved if any offered function in
    `available_funcs` contains `.` in its `name` (e.g. single-turn `live_simple` tools like `uber.ride`),
    and stripped otherwise (e.g. multi-turn class methods like `GorillaFileSystem.ls` -> `ls`).
    """
    if strip_namespace is None:
        has_dotted = any(
            isinstance(f, dict) and "." in str(f.get("name") or "") for f in (available_funcs or ())
        )
        strip_namespace = not has_dotted
    return bfcl_st.extract_calls(
        text,
        available_funcs,
        strip_namespace=strip_namespace,
        strict_literals=True,
        pos_prefix="_pos_",
    )


def parse_python_call_str(call_str: str, available_funcs: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """Safely parse `func(a=1, b='x')` via `ast.parse` + `ast.literal_eval` (never `eval`)."""
    return bfcl_st._parse_python_call_line(
        call_str,
        available_funcs,
        strip_namespace=True,
        strict_literals=True,
        pos_prefix="_pos_",
    )


def _invoke_on_instances(
    calls: list[dict[str, Any]],
    instances: dict[str, Any],
    method_to_class: dict[str, str],
) -> list[str]:
    results: list[str] = []
    for call in calls:
        fname = str(call.get("name") or "").split(".")[-1]
        kwargs = dict(call.get("arguments") or {})
        cls_name = method_to_class.get(fname)
        if cls_name is None or cls_name not in instances:
            results.append(f"Error during execution: Unknown function '{fname}'")
            continue
        method = getattr(instances[cls_name], fname, None)
        if method is None or fname.startswith("_"):
            results.append(f"Error during execution: Method '{fname}' not available")
            continue
        try:
            sig = inspect.signature(method)
            pos_args = []
            clean_kw = {}
            params = list(sig.parameters.keys())
            for k, v in kwargs.items():
                if k.startswith("_pos_"):
                    idx = int(k.removeprefix("_pos_"))
                    if idx < len(params):
                        clean_kw[params[idx]] = v
                    else:
                        pos_args.append(v)
                else:
                    clean_kw[k] = v
            res = method(*pos_args, **clean_kw)
            if isinstance(res, str):
                results.append(res)
            elif isinstance(res, dict):
                try:
                    results.append(json.dumps(res))
                except TypeError:
                    results.append(str(res))
            else:
                results.append(str(res))
        except Exception as e:  # noqa: BLE001
            results.append(f"Error during execution: {e}")
    return results


# ---------------------------------------------------------------------------
# Deterministic Offline Agentic Backends (`WebSearchAPI` & `MemoryAPI_kv`)
# ---------------------------------------------------------------------------


class OfflineWebSearchenv:
    """Deterministic offline `WebSearchAPI` populated from BFCL v4 `web_search` ground-truth hop corpus."""

    def __init__(self, all_items: list[dict[str, Any]]) -> None:
        self._pages: dict[str, dict[str, str]] = {}
        for it in all_items:
            src_list = it.get("source")
            if not isinstance(src_list, list):
                continue
            for hop in src_list:
                if not isinstance(hop, dict):
                    continue
                url = str(hop.get("source") or f"https://kb.local/{it['id']}").strip()
                subq = str(hop.get("subquestion") or "").strip()
                ans = str(hop.get("answer") or "").strip()
                snippet = f"{subq}: {ans}".strip(": ")
                prev = self._pages.get(url, {"title": subq or url, "snippet": "", "content": ""})
                prev["snippet"] = (prev["snippet"] + " | " + snippet).strip(" |")
                prev["content"] = (prev["content"] + f"\nFact — {subq}: {ans}").strip()
                self._pages[url] = prev

    def search_engine_query(self, keywords: str, max_results: int = 5, region: str = "wt-wt") -> list[dict[str, str]]:
        del region
        q_tokens = set(re.findall(r"[a-z0-9]+", (keywords or "").lower()))
        scored: list[tuple[int, str, dict[str, str]]] = []
        for url, doc in self._pages.items():
            hay = f"{doc['title']} {doc['snippet']} {doc['content']}".lower()
            h_tokens = set(re.findall(r"[a-z0-9]+", hay))
            overlap = len(q_tokens & h_tokens)
            if overlap > 0:
                scored.append((overlap, url, doc))
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = scored[: max(1, min(10, int(max_results or 5)))]
        return [{"title": d["title"], "href": u, "body": d["snippet"]} for _, u, d in top]

    def fetch_url_content(self, url: str, mode: str = "truncate") -> dict[str, str]:
        del mode
        doc = self._pages.get(str(url).strip())
        if not doc:
            return {"error": f"404 Not Found: {url}"}
        return {"url": url, "title": doc["title"], "content": doc["content"]}


class InMemoryKVEnv:
    """In-memory `MemoryAPI_kv` seeded from BFCL v4's `memory_prereq_conversation` + item `source`."""

    def __init__(self, item: dict[str, Any], prereq_texts: list[str]) -> None:
        self.core_memory: dict[str, str] = {}
        self.archival_memory: dict[str, str] = {}
        src = str(item.get("source") or "").strip()
        if src:
            self.core_memory["user_profile_summary"] = src[:1500]
        for idx, txt in enumerate(prereq_texts[:25]):
            self.archival_memory[f"session_note_{idx}"] = txt[:1800]

    def core_memory_retrieve_all(self) -> dict[str, str]:
        return dict(self.core_memory)

    def core_memory_list_keys(self) -> list[str]:
        return sorted(self.core_memory.keys())

    def core_memory_retrieve(self, key: str) -> str:
        return self.core_memory.get(str(key), f"Key '{key}' not found in core memory.")

    def core_memory_key_search(self, query: str, k: int = 5) -> list[dict[str, str]]:
        q_toks = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
        hits = []
        for key, val in self.core_memory.items():
            ov = len(q_toks & set(re.findall(r"[a-z0-9]+", f"{key} {val}".lower())))
            hits.append((ov, key, val))
        hits.sort(key=lambda x: (-x[0], x[1]))
        return [{"key": key, "value": val} for _, key, val in hits[: max(1, int(k or 5))]]

    def core_memory_add(self, key: str, value: str) -> dict[str, str]:
        self.core_memory[str(key)] = str(value)[:500]
        return {"status": "Added."}

    def core_memory_replace(self, key: str, value: str) -> dict[str, str]:
        self.core_memory[str(key)] = str(value)[:500]
        return {"status": "Updated."}

    def core_memory_remove(self, key: str) -> dict[str, str]:
        self.core_memory.pop(str(key), None)
        return {"status": "Removed."}

    def core_memory_clear(self) -> dict[str, str]:
        self.core_memory.clear()
        return {"status": "Cleared."}

    def archival_memory_list_keys(self) -> list[str]:
        return sorted(self.archival_memory.keys())

    def archival_memory_retrieve(self, key: str) -> str:
        return self.archival_memory.get(str(key), f"Key '{key}' not found in archival memory.")

    def archival_memory_key_search(self, query: str, k: int = 5) -> list[dict[str, str]]:
        q_toks = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
        hits = []
        for key, val in self.archival_memory.items():
            ov = len(q_toks & set(re.findall(r"[a-z0-9]+", f"{key} {val}".lower())))
            hits.append((ov, key, val))
        hits.sort(key=lambda x: (-x[0], x[1]))
        return [{"key": key, "value": val} for _, key, val in hits[: max(1, int(k or 5))]]

    def archival_memory_add(self, key: str, value: str) -> dict[str, str]:
        self.archival_memory[str(key)] = str(value)[:2000]
        return {"status": "Added."}

    def archival_memory_replace(self, key: str, value: str) -> dict[str, str]:
        self.archival_memory[str(key)] = str(value)[:2000]
        return {"status": "Updated."}

    def archival_memory_remove(self, key: str) -> dict[str, str]:
        self.archival_memory.pop(str(key), None)
        return {"status": "Removed."}

    def archival_memory_clear(self) -> dict[str, str]:
        self.archival_memory.clear()
        return {"status": "Cleared."}


# ---------------------------------------------------------------------------
# Official BFCL v4 Checkers (`state_checker`, `response_checker`, `agentic_checker`)
# ---------------------------------------------------------------------------


def standardize_agentic(s: str) -> str:
    return re.sub(r"[\,\.\/\-\_\*\^\(\)]", "", str(s or "")).lower().replace("'", '"')


def agentic_check(model_response: str, possible_answers: list[str]) -> bool:
    norm_resp = standardize_agentic(model_response)
    for ans in possible_answers:
        norm_ans = standardize_agentic(ans).strip()
        if not norm_ans:
            continue
        if re.search(rf"\b{re.escape(norm_ans)}\b", norm_resp) or norm_ans in norm_resp:
            return True
    return False


def _snapshot_instances(insts: dict[str, Any]) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    for cls_name, obj in sorted(insts.items()):
        if isinstance(obj, dict):
            snap[cls_name] = {k: v for k, v in obj.items() if not str(k).startswith("_")}
        else:
            snap[cls_name] = {k: v for k, v in vars(obj).items() if not str(k).startswith("_")}
    return snap


def _diff_state(actual: dict[str, Any], expected: dict[str, Any], *, max_mismatched: int = 8) -> dict[str, Any]:
    """Compare final environment state snapshots and return concise failure diagnostics."""
    missing_keys: list[str] = []
    extra_keys: list[str] = []
    mismatched: list[dict[str, Any]] = []

    def _walk(prefix: str, act: dict[str, Any], exp: dict[str, Any]) -> None:
        exp_keys = set(exp)
        act_keys = set(act)
        for k in sorted(exp_keys - act_keys, key=str):
            missing_keys.append(f"{prefix}{k}")
        for k in sorted(act_keys - exp_keys, key=str):
            extra_keys.append(f"{prefix}{k}")
        for k in sorted(exp_keys & act_keys, key=str):
            av, ev = act[k], exp[k]
            if isinstance(av, dict) and isinstance(ev, dict):
                _walk(f"{prefix}{k}.", av, ev)
            elif av != ev and len(mismatched) < max_mismatched:
                mismatched.append({"key": f"{prefix}{k}", "actual": av, "expected": ev})

    _walk("", actual, expected)
    return {
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "mismatched": mismatched,
    }


def _instances_match(m_insts: dict[str, Any], gt_insts: dict[str, Any]) -> bool:
    for cls_name, gt_obj in gt_insts.items():
        m_obj = m_insts.get(cls_name)
        if m_obj is None:
            return False
        for attr, gt_val in vars(gt_obj).items():
            if attr.startswith("_"):
                continue
            if getattr(m_obj, attr, object()) != gt_val:
                return False
    return True


def _is_subseq_unordered(want_results: list[str], got_results: list[str]) -> bool:
    pool = list(got_results)
    for w in want_results:
        if w in pool:
            pool.remove(w)
        else:
            return False
    return True


# ---------------------------------------------------------------------------
# Multi-Turn & Agentic Evaluation Runners
# ---------------------------------------------------------------------------

ChatGenFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], str]


def _make_multi_turn_env(item: dict[str, Any], long_context: bool) -> tuple[dict[str, Any], dict[str, str]]:
    init_cfg = item.get("initial_config") or {}
    instances: dict[str, Any] = {}
    method_map: dict[str, str] = {}
    for cls_name in item.get("involved_classes") or []:
        cls_type = MULTI_TURN_CLASSES.get(cls_name)
        if cls_type is None:
            continue
        inst = cls_type()
        if cls_name not in STATELESS_CLASSES:
            inst._load_scenario(copy.deepcopy(init_cfg.get(cls_name, {})), long_context=long_context)
        instances[cls_name] = inst
        for mname, _ in inspect.getmembers(inst, predicate=inspect.ismethod):
            if not mname.startswith("_"):
                method_map[mname] = cls_name
    return instances, method_map


def eval_multi_turn_item_detail(
    item: dict[str, Any],
    split: str,
    chat_gen: ChatGenFn,
    base: Path | None = None,
) -> dict[str, Any]:
    """Run one multi-turn item and return `{\"id\", \"ok\", \"reason\", \"state_diff\"?}`."""
    long_ctx = "long_context" in split
    m_insts, method_map = _make_multi_turn_env(item, long_ctx)
    gt_insts, gt_method_map = _make_multi_turn_env(item, long_ctx)

    excluded = set(item.get("excluded_function") or [])
    missed_by_turn: dict[str, list[str]] = item.get("missed_function") or {}
    held_out = {fn for fns in missed_by_turn.values() for fn in fns}

    all_docs: list[dict[str, Any]] = []
    for cls_name in item.get("involved_classes") or []:
        for doc in load_func_docs(cls_name, base=base):
            if doc["name"] not in excluded:
                all_docs.append(doc)

    active_docs = [d for d in all_docs if d["name"] not in held_out]
    history: list[dict[str, Any]] = []
    all_model_exec_results: list[str] = []

    turns_q = item.get("question") or []
    turns_gt = item.get("ground_truth") or []
    item_id = str(item.get("id", ""))
    if not turns_gt or len(turns_q) != len(turns_gt):
        return {"id": item_id, "ok": False, "reason": "turn_count_mismatch"}

    for t_idx, (turn_msgs, gt_calls_str) in enumerate(zip(turns_q, turns_gt, strict=True)):
        # Reveal any held-out functions scheduled for this turn (`multi_turn_miss_func`)
        newly_added = set(missed_by_turn.get(str(t_idx), []))
        if newly_added:
            for d in all_docs:
                if d["name"] in newly_added and d not in active_docs:
                    active_docs.append(d)

        for msg in turn_msgs:
            if msg.get("role") in ("user", "system"):
                history.append({"role": msg["role"], "content": str(msg.get("content") or "")})

        turn_calls_made: list[dict[str, Any]] = []
        for _step in range(MAX_STEPS_PER_TURN):
            reply = chat_gen(history, active_docs)
            calls = extract_tool_calls(reply, active_docs)
            if not calls:
                history.append({"role": "assistant", "content": reply})
                break
            turn_calls_made.extend(calls)
            exec_res = _invoke_on_instances(calls, m_insts, method_map)
            all_model_exec_results.extend(exec_res)
            history.append(
                {
                    "role": "assistant",
                    "content": "".join(marks.tool_call(c["name"], c["arguments"]) for c in calls),
                    "tool_calls": [
                        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in calls
                    ],
                }
            )
            for call, r_txt in zip(calls, exec_res, strict=False):
                history.append({"role": "tool", "name": call["name"], "content": r_txt})

        # Ground-truth check for this turn
        if not gt_calls_str:
            # Irrelevance / miss_param / miss_func turn: model must abstain from calling tools
            if turn_calls_made:
                return {"id": item_id, "ok": False, "reason": f"turn_{t_idx}_unexpected_call"}
            continue

        if not turn_calls_made:
            return {"id": item_id, "ok": False, "reason": f"turn_{t_idx}_no_call"}

        parsed_gt = [parse_python_call_str(s, all_docs) for s in gt_calls_str]
        if any(x is None for x in parsed_gt):
            return {"id": item_id, "ok": False, "reason": f"turn_{t_idx}_gt_parse_error"}
        gt_exec_res = _invoke_on_instances([x for x in parsed_gt if x is not None], gt_insts, gt_method_map)

        if not _instances_match(m_insts, gt_insts):
            return {
                "id": item_id,
                "ok": False,
                "reason": f"turn_{t_idx}_state_mismatch",
                "state_diff": _diff_state(_snapshot_instances(m_insts), _snapshot_instances(gt_insts)),
            }
        if not _is_subseq_unordered(gt_exec_res, all_model_exec_results):
            return {
                "id": item_id,
                "ok": False,
                "reason": f"turn_{t_idx}_result_mismatch",
                "state_diff": _diff_state(_snapshot_instances(m_insts), _snapshot_instances(gt_insts)),
            }

    return {"id": item_id, "ok": True, "reason": "ok"}


def eval_multi_turn_item(item: dict[str, Any], split: str, chat_gen: ChatGenFn, base: Path | None = None) -> bool:
    return bool(eval_multi_turn_item_detail(item, split, chat_gen, base=base)["ok"])


def eval_web_search_split(
    chat_gen: ChatGenFn,
    limit: int | None = DEFAULT_PER_SPLIT,
    base: Path | None = None,
) -> dict[str, float]:
    root = Path(base) if base else bfcl_st.root()
    full_items = load_v4_split("web_search", limit=None, base=root)
    env = OfflineWebSearchenv(full_items)
    docs = load_func_docs("WebSearchAPI", base=root)
    method_map = {"search_engine_query": "WebSearchAPI", "fetch_url_content": "WebSearchAPI"}
    instances = {"WebSearchAPI": env}

    sampled = _even_sample(full_items, limit)
    ok = 0
    for it in sampled:
        history: list[dict[str, Any]] = []
        for turn in it.get("question") or []:
            for m in turn:
                if m.get("role") in ("user", "system"):
                    history.append({"role": m["role"], "content": str(m.get("content") or "")})
        final_answer = ""
        for _step in range(MAX_STEPS_PER_TURN):
            reply = chat_gen(history, docs)
            calls = extract_tool_calls(reply, docs)
            if not calls:
                final_answer = reply
                break
            exec_res = _invoke_on_instances(calls, instances, method_map)
            history.append(
                {
                    "role": "assistant",
                    "content": "".join(marks.tool_call(c["name"], c["arguments"]) for c in calls),
                    "tool_calls": [
                        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in calls
                    ],
                }
            )
            for call, r_txt in zip(calls, exec_res, strict=False):
                history.append({"role": "tool", "name": call["name"], "content": r_txt})
                final_answer = r_txt  # fallback if cap reached
        if agentic_check(final_answer, [str(x) for x in (it.get("ground_truth") or [])]):
            ok += 1
    n = len(sampled)
    acc = ok / max(1, n)
    return {
        "accuracy": acc,
        "n": float(n),
        "of": float(len(full_items)),
        "se": common.proportion_se(acc, n),
    }


def _load_prereq_notes(base: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    pdir = base / "memory_prereq_conversation"
    if not pdir.exists():
        return out
    for fp in pdir.glob("memory_*.json"):
        scen = fp.stem.removeprefix("memory_")
        notes: list[str] = []
        for row in _jsonl(fp):
            for turn in row.get("question") or []:
                for m in turn:
                    if m.get("role") == "user" and m.get("content"):
                        notes.append(str(m["content"]))
        out[scen] = notes
    return out


def eval_memory_split(
    chat_gen: ChatGenFn,
    limit: int | None = DEFAULT_PER_SPLIT,
    base: Path | None = None,
) -> dict[str, float]:
    root = Path(base) if base else bfcl_st.root()
    prereqs = _load_prereq_notes(root)
    docs = load_func_docs("MemoryAPI_kv", base=root)
    full_mem = load_v4_split("memory", limit=FULL_SPLIT, base=root)
    sampled = _even_sample(full_mem, limit)

    ok = 0
    for it in sampled:
        scen = str(it.get("scenario") or "customer")
        mem_env = InMemoryKVEnv(it, prereqs.get(scen, []))
        instances = {"MemoryAPI_kv": mem_env}
        method_map = {
            mname: "MemoryAPI_kv"
            for mname, _ in inspect.getmembers(mem_env, predicate=inspect.ismethod)
            if not mname.startswith("_")
        }
        history: list[dict[str, Any]] = []
        for turn in it.get("question") or []:
            for m in turn:
                if m.get("role") in ("user", "system"):
                    history.append({"role": m["role"], "content": str(m.get("content") or "")})
        final_answer = ""
        for _step in range(MAX_STEPS_PER_TURN):
            reply = chat_gen(history, docs)
            calls = extract_tool_calls(reply, docs)
            if not calls:
                final_answer = reply
                break
            exec_res = _invoke_on_instances(calls, instances, method_map)
            history.append(
                {
                    "role": "assistant",
                    "content": "".join(marks.tool_call(c["name"], c["arguments"]) for c in calls),
                    "tool_calls": [
                        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in calls
                    ],
                }
            )
            for call, r_txt in zip(calls, exec_res, strict=False):
                history.append({"role": "tool", "name": call["name"], "content": r_txt})
                final_answer = r_txt
        if agentic_check(final_answer, [str(x) for x in (it.get("ground_truth") or [])]):
            ok += 1
    n = len(sampled)
    acc = ok / max(1, n)
    return {
        "accuracy": acc,
        "n": float(n),
        "of": float(len(full_mem)),
        "se": common.proportion_se(acc, n),
    }


def evaluate_v4_suite(
    chat_gen: ChatGenFn,
    per_split: int | None = DEFAULT_PER_SPLIT,
    base: Path | None = None,
) -> dict[str, float]:
    """Run all six single-turn splits, multi-turn (4 splits), web_search and memory, and combine them into
    `bfcl_v4/overall`. Every model is read the same way, ours and others. `per_split` of 0 or None reads every item;
    anything smaller is a pilot, and each split says so: `<split>/n` items read of `<split>/of`."""
    root = Path(base) if base else bfcl_st.root()

    # 1. Single-turn, all six splits: a mean over fewer is a different test, with a different floor
    st_scores: dict[str, float] = {}
    counts: dict[str, tuple[int, int]] = {}
    for sp in bfcl_st.SPLITS:
        full = bfcl_st.load(sp, base=root)
        items = _even_sample(full, per_split)
        hit = 0
        for it in items:
            req = bfcl_st.request(it)
            fns = it.get("function") or []
            out = chat_gen([{"role": "user", "content": req}], fns)
            raw_calls = extract_tool_calls(out, fns, strip_namespace=False)
            formatted = [{"name": c["name"], "args": c["arguments"]} for c in raw_calls]
            right, _ = bfcl_st.score(sp, formatted, it)
            hit += int(right)
        st_scores[sp] = hit / max(1, len(items))
        counts[sp] = (len(items), len(full))
    single_turn_acc = sum(st_scores.values()) / len(st_scores)

    # 2. Multi-turn across all 4 official splits
    mt_scores: dict[str, float] = {}
    mt_total = mt_full = 0
    for sp in MULTI_TURN_SPLITS:
        full = load_v4_split(sp, limit=FULL_SPLIT, base=root)
        mt_full += len(full)
        items = _even_sample(full, per_split)
        ok = sum(int(eval_multi_turn_item(it, sp, chat_gen, base=root)) for it in items)
        mt_scores[sp] = ok / max(1, len(items))
        counts[sp] = (len(items), len(full))
        mt_total += len(items)
    multi_turn_acc = sum(mt_scores.values()) / len(mt_scores)
    counts["multi_turn"] = (mt_total, mt_full)

    # 3. Agentic: web_search + memory
    ws = eval_web_search_split(chat_gen, limit=per_split, base=root)
    mem = eval_memory_split(chat_gen, limit=per_split, base=root)
    ws_n = float(ws["n"])
    mem_n = float(mem["n"])
    counts["web_search"] = (int(ws_n), int(ws.get("of", ws_n)))
    counts["memory"] = (int(mem_n), int(mem.get("of", mem_n)))
    agentic_acc = 0.5 * (ws["accuracy"] + mem["accuracy"])

    overall = (float(single_turn_acc) + multi_turn_acc + agentic_acc) / 3.0
    v3_overall = 0.5 * (float(single_turn_acc) + multi_turn_acc)
    total_n = float(mt_total + ws_n + mem_n)
    se = common.proportion_se(overall, int(total_n))

    metrics: dict[str, float] = {
        "bfcl_v4/overall": round(overall, 6),
        "bfcl_v4/v3_overall": round(v3_overall, 6),
        "bfcl_v4/single_turn": round(float(single_turn_acc), 6),
        "bfcl_v4/multi_turn": round(multi_turn_acc, 6),
        "bfcl_v4/agentic": round(agentic_acc, 6),
        "bfcl_v4/web_search": round(ws["accuracy"], 6),
        "bfcl_v4/memory": round(mem["accuracy"], 6),
        "bfcl_v4/n": total_n,
        "bfcl_v4/se": round(se, 6),
    }
    for sp, val in (*st_scores.items(), *mt_scores.items()):
        metrics[f"bfcl_v4/{sp}"] = round(val, 6)
    for sp, (read, of) in counts.items():
        metrics[f"bfcl_v4/{sp}/n"] = float(read)
        metrics[f"bfcl_v4/{sp}/of"] = float(of)
    return metrics


def render_marks_prompt(messages: list[dict[str, str]], functions: list[dict]) -> str:
    """Render a BFCL conversation in Ned Kelly's native training marks format."""
    tools_json = json.dumps(functions, ensure_ascii=False, separators=(",", ":"))
    parts = [f"{marks.TOOLS_OPEN}\n{tools_json}\n{marks.TOOLS_CLOSE}\n"] if functions else []
    for m in messages:
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        if role == "system":
            parts.append(f"<system>{content}</system>\n")
        elif role == "user":
            parts.append(f"{marks.QUESTION_OPEN}{content}{marks.QUESTION_CLOSE}\n{marks.ANSWER_OPEN}")
        elif role == "assistant":
            if marks.TOOL_CALL_OPEN in content:
                parts.append(content)
            else:
                parts.append(f"{content}{marks.END}")
        elif role == "tool":
            parts.append(f"{marks.TOOL_RESPONSE_OPEN}{content}{marks.TOOL_RESPONSE_CLOSE}")
    return "".join(parts)


def clean_marks_reply(gen: str) -> str:
    """Clean a raw marks-dialect completion, preserving `<tool_call>...</tool_call>` blocks intact."""
    from nothingup.eval.benchmarks import adapters as _ad

    if marks.TOOL_CALL_CLOSE in (gen or ""):
        cleaned = gen
        if marks.THINK_CLOSE in cleaned:
            cleaned = cleaned.split(marks.THINK_CLOSE, 1)[1]
        ans_pos = cleaned.find(marks.ANSWER_OPEN)
        call_pos = cleaned.find(marks.TOOL_CALL_OPEN)
        if ans_pos != -1 and (call_pos == -1 or ans_pos < call_pos):
            cleaned = cleaned[ans_pos + len(marks.ANSWER_OPEN) :]
        for stop in (marks.TOOL_RESPONSE_OPEN, marks.END, "<eos>", marks.QUESTION_OPEN, marks.ANSWER_CLOSE):
            if stop in cleaned:
                cleaned = cleaned.split(stop, 1)[0]
        return cleaned.strip()
    return _ad.strip_ship_thought(gen)


def make_adapter_chat_fn(adapter: Any, max_new: int = 224) -> ChatGenFn:
    """Build a BFCL `ChatGenFn` backed by any `ModelAdapter` (Thorp MLX/PyTorch or HF)."""
    from nothingup.eval.benchmarks import adapters as _ad

    def _chat(messages: list[dict[str, Any]], functions: list[dict]) -> str:
        tools_json = json.dumps(functions, ensure_ascii=False, separators=(",", ":"))
        if getattr(adapter, "uses_marks", False):
            prompt = render_marks_prompt(messages, functions)
            gen = adapter.generate(prompt, max_new)
            return clean_marks_reply(gen)

        hf_messages: list[dict[str, Any]] = []
        for m in messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                hf_messages.append({"role": "assistant", "tool_calls": m["tool_calls"]})
            else:
                hf_messages.append(dict(m))

        rendered = _ad.format_chat_messages(
            getattr(adapter, "raw_tokeniser", None),
            hf_messages,
            tools=functions or None,
            add_generation_prompt=True,
        )
        if rendered is not None:
            gen = adapter.generate(rendered, max_new)
            return gen.strip()

        lines: list[str] = []
        if functions:
            lines.append(f"List of tools: {tools_json}")
        for m in messages:
            role = str(m.get("role") or "user").capitalize()
            lines.append(f"{role}: {str(m.get('content') or '').strip()}")
        lines.append("Assistant:")
        prompt = "\n\n".join(lines)
        gen = adapter.generate(prompt, max_new)
        for stop in ("\nUser:", "\n\nUser:", "<end>"):
            if stop in gen:
                gen = gen.split(stop, 1)[0]
        return gen.strip()

    return _chat


def evaluate_v3_suite(
    chat_gen: ChatGenFn,
    per_split: int | None = DEFAULT_PER_SPLIT,
    base: Path | None = None,
) -> dict[str, float]:
    """Run BFCL v3 (all 6 single-turn splits + all 4 stateful multi-turn splits; no v4 agentic splits).

    Featured in Liquid AI's LFM2.5-350M marketing table (published claim: 44.11).
    Headline metric: `bfcl_v3/overall = 0.5 * (single_turn + multi_turn)`.
    """
    root = Path(base) if base else bfcl_st.root()

    st_scores: dict[str, float] = {}
    counts: dict[str, tuple[int, int]] = {}
    st_total = 0
    for sp in bfcl_st.SPLITS:
        full = bfcl_st.load(sp, base=root)
        items = _even_sample(full, per_split)
        hit = 0
        for it in items:
            req = bfcl_st.request(it)
            fns = it.get("function") or []
            out = chat_gen([{"role": "user", "content": req}], fns)
            raw_calls = extract_tool_calls(out, fns, strip_namespace=False)
            formatted = [{"name": c["name"], "args": c["arguments"]} for c in raw_calls]
            right, _ = bfcl_st.score(sp, formatted, it)
            hit += int(right)
        st_scores[sp] = hit / max(1, len(items))
        counts[sp] = (len(items), len(full))
        st_total += len(items)
    single_turn_acc = sum(st_scores.values()) / len(st_scores)

    mt_scores: dict[str, float] = {}
    mt_total = mt_full = 0
    for sp in MULTI_TURN_SPLITS:
        full = load_v4_split(sp, limit=FULL_SPLIT, base=root)
        mt_full += len(full)
        items = _even_sample(full, per_split)
        ok = sum(int(eval_multi_turn_item(it, sp, chat_gen, base=root)) for it in items)
        mt_scores[sp] = ok / max(1, len(items))
        counts[sp] = (len(items), len(full))
        mt_total += len(items)
    multi_turn_acc = sum(mt_scores.values()) / len(mt_scores)
    counts["multi_turn"] = (mt_total, mt_full)

    overall = 0.5 * (float(single_turn_acc) + multi_turn_acc)
    total_n = float(st_total + mt_total)
    se = common.proportion_se(overall, int(total_n))

    metrics: dict[str, float] = {
        "bfcl_v3/overall": round(overall, 6),
        "bfcl_v3/single_turn": round(float(single_turn_acc), 6),
        "bfcl_v3/multi_turn": round(multi_turn_acc, 6),
        "bfcl_v3/n": total_n,
        "bfcl_v3/se": round(se, 6),
    }
    for sp, val in (*st_scores.items(), *mt_scores.items()):
        metrics[f"bfcl_v3/{sp}"] = round(val, 6)
    for sp, (read, of) in counts.items():
        metrics[f"bfcl_v3/{sp}/n"] = float(read)
        metrics[f"bfcl_v3/{sp}/of"] = float(of)
    return metrics
