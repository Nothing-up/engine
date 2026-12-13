"""Tool-calling generalisation (17 November): the ask against five tools the model never saw in training.

Each held-out item carries five synthetic tools (name, parameters, description) and an ask; the intended tool
is the one whose description matches the ask. The model is asked in the training's turn shape and read for
the call's name and its argument. Two readings: `tool/name` (picked the intended tool among five) and
`tool/exact` (the name and the argument both).

    eval:
      evaluators: [ce_bpb, tools_generalisation]
      options:
        tools_generalisation: {limit: 0, max_new: 48}
"""

from __future__ import annotations

import json
import re

from nothingup.corpus import marks
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy
from nothingup.kernel.paths import resolve

HELD = "lists/ned-kelly-synthetic-tools-heldout-v1.jsonl"
MAX_NEW = 64  # a standard call is a JSON object: the old 48 cut it
CALL = re.compile(r"<call>\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")
BARE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*\([^)]*\))")


def _prompt(item: dict) -> str:
    """The ask in the range's one form (policy `tool_marks`): the tools in `<tools>`, then the question."""
    schemas = [{"name": t["name"], "parameters": t["parameters"], "description": t["description"]}
               for t in item["tools"]]
    return f"{marks.tools_block(schemas)}\nask: {item['ask']}"


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("tools_generalisation") or {}) if isinstance(ctx.options, dict) else {}
    path = resolve(str(opts.get("heldout") or HELD))
    if not path.exists():
        return EvalResult()
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if opts.get("limit"):
        items = items[: int(opts["limit"])]
    tok, model = ctx.tokeniser, ctx.model
    stops = [i for m in ("<end>",) if len(ids := tok.encode(m)) == 1 for i in ids]
    name_right = exact = called = 0
    for it in items:
        ids = [tok.eos_id] + tok.encode(f"<question>{_prompt(it)}")
        out, _ = greedy(model, tok, ids, int(opts.get("max_new") or MAX_NEW), ctx.context, stops)
        text = tok.decode(out)
        # the range's form first (policy `tool_marks`): <tool_call>{"name", "arguments"}</tool_call>.
        # The old dialiects stay readable — <call>name(args) and a bare name(args) — so a pre-standard run's
        # reading can still be re-scored and compared, which is what the baseline is for.
        called_calls = marks.parse_calls(text)
        if called_calls:
            called += 1
            got = called_calls[0]["name"]
            ok_name = got == it["want"]
            name_right += int(ok_name)
            if ok_name:
                want_arg = str(it["call"]).split("(", 1)[1].rstrip(")")
                args = called_calls[0].get("arguments") or {}
                val = str(next(iter(args.values()), "")).strip().strip('"').strip("'")
                exact += int(want_arg.strip().strip('"').strip("'") in val or val in want_arg)
            continue
        m = CALL.search(text) or BARE.search(text)
        if not m:
            continue
        called += 1
        got = m.group(1)
        inside = m.group(2) if m.re is CALL else m.group(1)
        ok_name = got == it["want"]
        name_right += int(ok_name)
        if ok_name:
            want_arg = str(it["call"]).split("(", 1)[1].rstrip(")")
            inner = inside.split(")", 1)[0]
            val = inner.split("=", 1)[1] if "=" in inner else inner
            val = val.strip().strip('"').strip("'")
            exact += int(want_arg.strip().strip('"').strip("'") in val or val in want_arg)
    n = len(items)
    return EvalResult(metrics={
        "tool/name": name_right / max(1, n),
        "tool/exact": exact / max(1, n),
        "tool/called": called / max(1, n),
        "tool/n": float(n),
    })
