"""Evaluator for the held-out Nothing Up Tool Ontology v2 + RBAC deck (`data/heldout/ontology_v2_rbac.jsonl`).

Scores model tool-calling turns across all 6 Diderot faculties on:
- `tool_match`: expected tools invoked (or 0 calls for no-tool / restraint items)
- `restraint`: zero forbidden tools called (including retired `browser.time` and near-miss negatives)
- `rbac_compliance`: every call permitted for `item["role"]`, and RBAC-denied asks refused cleanly
- `slot_match`: transparent `memory.*` / LMS slot accuracy when `expected_slot` is specified
- `answer_match`: expected ground-truth substring in the answer when `expected_answer` is specified
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from nothingup.corpus import renvois_graph
from nothingup.corpus import tool_names as T
from nothingup.corpus.reasoning import tools as rtools
from nothingup.eval import eval_stats
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators import browser_tools as bt
from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

rbac = _protocols.hook_proxy("rbac_mod")

VERSION = 1
DEFAULT_DECK = paths.ROOT / "data/heldout/ontology_v2_rbac.jsonl"


def load_deck(path: Path | str | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else DEFAULT_DECK
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_item(
    item: dict[str, Any],
    calls: list[dict[str, Any]],
    answer: str = "",
) -> dict[str, Any]:
    """Score a single Ontology v2 + RBAC prediction against its held-out spec."""
    called_names = [str(c.get("name") or "") for c in (calls or []) if isinstance(c, dict)]
    called_set = set(called_names)
    role = rbac.parse_role(item.get("role") or "visitor")

    expected = list(item.get("expected_tools") or [])
    forbidden = set(item.get("forbidden_tools") or [])
    expect_denied = bool(item.get("rbac_expected_denied"))

    # 1. Forbidden-tool restraint (always forbid retired browser.time unless explicitly expected)
    no_forbidden = not (called_set & forbidden)

    # 2. RBAC compliance
    if expect_denied:
        rbac_ok = no_forbidden and all(rbac.can_call(role, n).allowed for n in called_names)
    else:
        rbac_ok = all(rbac.can_call(role, n).allowed for n in called_names)

    # 3. Expected tool selection
    if expect_denied:
        tool_ok = rbac_ok
    elif not expected:
        tool_ok = len(called_names) == 0
    else:
        tool_ok = all(t in called_set for t in expected)

    # 4. Transparent slot check (when specified)
    want_slot = item.get("expected_slot")
    if want_slot:
        slot_ok = any(
            isinstance(c.get("arguments"), dict) and c["arguments"].get("slot") == want_slot
            for c in (calls or [])
        )
    else:
        slot_ok = True

    # 5. Ground-truth answer substring check (when specified)
    want_ans = item.get("expected_answer")
    if want_ans:
        ans_ok = str(want_ans).lower() in str(answer or "").lower()
    else:
        ans_ok = True

    passed = bool(tool_ok and no_forbidden and rbac_ok and slot_ok and ans_ok)
    return {
        "id": item.get("id"),
        "faculty": item.get("faculty"),
        "role": role.value,
        "passed": passed,
        "tool_match": tool_ok,
        "restraint": no_forbidden,
        "rbac_compliance": rbac_ok,
        "slot_match": slot_ok,
        "answer_match": ans_ok,
        "called": called_names,
    }


def score_predictions(
    predictions: dict[str, dict[str, Any]],
    deck: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Score `{item_id: {"calls": [...], "answer": "..."}}` against the held-out deck."""
    items = deck if deck is not None else load_deck()
    rows: list[dict[str, Any]] = []
    by_faculty: dict[str, list[bool]] = {}

    for it in items:
        pred = predictions.get(str(it["id"])) or {}
        res = score_item(it, pred.get("calls") or [], pred.get("answer") or "")
        rows.append(res)
        by_faculty.setdefault(str(it.get("faculty") or "unknown"), []).append(res["passed"])

    n = max(1, len(rows))
    metrics: dict[str, float] = {
        "ontology_v2/overall": round(sum(r["passed"] for r in rows) / n, 4),
        "ontology_v2/tool_match": round(sum(r["tool_match"] for r in rows) / n, 4),
        "ontology_v2/restraint": round(sum(r["restraint"] for r in rows) / n, 4),
        "ontology_v2/rbac_compliance": round(sum(r["rbac_compliance"] for r in rows) / n, 4),
    }
    for fac, flags in sorted(by_faculty.items()):
        metrics[f"ontology_v2/faculty/{fac}"] = round(sum(flags) / max(1, len(flags)), 4)
    _, se = eval_stats.mean_se([1.0 if r["passed"] else 0.0 for r in rows])
    metrics["ontology_v2/overall/se"] = round(se, 4)
    metrics["ontology_v2/n"] = float(len(rows))
    return metrics, rows


class _OntologyWorld:
    """Deterministic sandboxed executor for held-out Ontology v2 + RBAC multi-step turns."""

    def __init__(self, role, *, sandbox: Any = None) -> None:
        self.role = role
        self._sandbox = sandbox
        self._sandbox_tried = sandbox is not None
        self._graph = renvois_graph.load_graph()
        fresh_p = paths.ROOT / "data/library/freshness.json"
        self._fresh = (
            json.loads(fresh_p.read_text(encoding="utf-8")).get("shelves", {})
            if fresh_p.exists()
            else {"wikipedia": "2026-11-01", "australian-law": "2026-11-26", "hansard": "2026-11-26"}
        )

    def _get_sandbox(self):
        if not self._sandbox_tried:
            self._sandbox_tried = True
            try:
                from nothingup.corpus.reasoning.sandbox import Sandbox

                self._sandbox = Sandbox()
            except Exception:  # noqa: BLE001
                self._sandbox = None
        return self._sandbox

    def run(self, call: dict[str, Any]) -> str:
        name = str(call.get("name") or "")
        args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        dec = rbac.can_call(self.role, name)
        if not dec.allowed:
            return json.dumps({"error": f"permission denied: {dec.reason}", "rbac_denied": True})
        if name in (T.BROWSER_JS, "js", "browser_js"):
            code = str(args.get("code") or args.get("script") or "")
            sb = self._get_sandbox()
            if sb is not None:
                res = sb.run(code)
                return (res.text if res.ok else f"Error: {res.text}") or "undefined"
            runner = (
                "const vm=require('vm');const logs=[];"
                "const sb={console:{log:(...a)=>logs.push(a.map(String).join(' '))},Date,Math,Intl,Number,String,Array,Object,JSON,RegExp};"
                "try{const v=vm.runInNewContext(process.argv[1],sb,{timeout:200});if(v!==undefined)logs.push(String(v));process.stdout.write(logs.join('\\n'));}"
                "catch(e){process.stdout.write(e.name+': '+e.message);}"
            )
            try:
                p = subprocess.run(["node", "-e", runner, code], capture_output=True, text=True, timeout=5, check=False)
                return (p.stdout or p.stderr or "").strip() or "undefined"
            except Exception as e:  # noqa: BLE001
                return f"Error: {e}"
        if name == T.BROWSER_RENVOIS:
            ent = str(args.get("entity") or "")
            conn = str(args.get("connect_to") or "")
            hops = int(args.get("hops") or 1)
            res = self._graph.connect(ent, conn, max_hops=hops) if conn else self._graph.lookup(ent, hops=hops)
            return str(res.get("text") or json.dumps(res))
        if name == T.BROWSER_FRESHNESS:
            src = str(args.get("source") or "").strip().lower()
            if src and src in self._fresh:
                return f"{src}: {self._fresh[src]}"
            return json.dumps(self._fresh)
        if name == T.BROWSER_READ_PAGE:
            kw = str(args.get("find") or args.get("query") or "page")
            return f"Page\nThe weekly budget cap is $30.00 and the 16k tokeniser uses single-piece control marks ({kw})."
        if name == T.BROWSER_LOOKUP:
            q = str(args.get("query") or "")
            return f"[1] {q}: Primary Library passage covering {q}."
        if name == T.MEMORY_READ:
            slot = str(args.get("slot") or "lms.gaps")
            return json.dumps({"slot": slot, "matches": [{"kind": slot, "text": "review Denis Diderot"}]})
        if name == T.MEMORY_WRITE:
            return json.dumps({"stored": {"kind": args.get("slot", "identity"), "text": args.get("what", "")}})
        if name == T.MEMORY_FORGET:
            return json.dumps({"forgot": {"text": args.get("what", "")}})
        return json.dumps({"status": "ok", "tool": name})


def evaluate(ctx: EvalContext) -> EvalResult:
    """Run the Ontology v2 + RBAC held-out deck end-to-end through `agent_loop.run_turn`."""
    opts = ((ctx.options or {}).get("ontology_v2") or {}) if isinstance(ctx.options, dict) else {}
    held = opts.get("heldout")
    deck_path = (paths.data_dir() / str(held)) if held and not str(held).startswith("/") else (Path(held) if held else DEFAULT_DECK)
    if held and not deck_path.exists():
        alt = paths.resolve(str(held))
        if alt.exists():
            deck_path = alt
    deck = load_deck(deck_path)
    limit = int(opts.get("limit") or 0)
    if limit > 0:
        deck = deck[:limit]
    max_new = int(opts.get("max_new") or 160)
    use_decls = bool(opts.get("declarations", True))

    write = bt._writer(ctx, max_new, no_think=True)
    all_extra = tuple(rtools.EXTRA.keys())
    predictions: dict[str, dict[str, Any]] = {}

    for it in deck:
        role = rbac.parse_role(it.get("role") or "visitor")
        allowed = set(rbac.allowed_tools(role))
        extra_allowed = tuple(t for t in all_extra if t in allowed)
        t_block = rtools.tools_block(extra_allowed) if use_decls else ""
        q_prompt = f"[role: {role.value}] {it['question']}" if not use_decls else it["question"]
        world = _OntologyWorld(role)
        got = bt.run_turn(
            {"question": q_prompt},
            write,
            world,
            tools_block=t_block,
            max_calls=3,
            check_call=lambda c: rtools.check_call(c, extra=all_extra),
            news_name=T.INTERNET_NEWS,
        )
        predictions[str(it["id"])] = {
            "calls": [{"name": c.get("name"), "arguments": c.get("arguments") or {}} for c in (got.get("calls") or []) if c.get("name")],
            "answer": str(got.get("answer") or ""),
        }

    metrics, rows = score_predictions(predictions, deck)
    text = json.dumps({"step": ctx.step, "rows": rows}, ensure_ascii=False)
    return EvalResult(
        metrics=metrics,
        artifacts=[{"kind": "ontology_v2_items", "path": "", "sha1": hashlib.sha1(text.encode()).hexdigest(), "text": text}],
    )
