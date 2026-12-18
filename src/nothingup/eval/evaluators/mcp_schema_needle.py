"""The right tool out of twenty: the MCP check of the 100M's release gate, as an evaluator (18 December 2026).

Each item offers twenty MCP tools (name, description, inputSchema) and buries one record's ID and shard number in the
notes; the model has to call the tool it is asked for with both copied exactly (`eval/flagship_100m_gate.py` builds and
scores the items). The gate has asked for this reading since it was written, and nothing took it.

Metrics: ``mcp_needle/recall``, ``mcp_needle/recall/n`` and ``mcp_needle/recall/of`` (questions read, of how many) and
``mcp_needle/too_long``. An item that doesn't fit the model's window counts as wrong: a model that can't hold twenty
tools can't work a server that offers them.
"""

from __future__ import annotations

import json

from nothingup.corpus import marks
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy
from nothingup.eval.flagship_100m_gate import build_schema_needle_eval, score_schema_needle_response

VERSION = 1
N_ITEMS = 24
MAX_NEW = 224


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("mcp_schema_needle") or {}) if isinstance(ctx.options, dict) else {}
    limit = int(opts.get("limit") or 0)
    max_new = int(opts.get("max_new") or MAX_NEW)
    tok = ctx.tokeniser
    # a result is the server's to write, so the model's turn ends where one would begin
    stops = [i for m in (marks.TOOL_RESPONSE_OPEN, marks.END) if len(ids := tok.encode(m)) == 1 for i in ids]
    items = build_schema_needle_eval(n_items=N_ITEMS)
    asked = items[:limit] if limit else items
    right = too_long = 0
    rows: list[dict] = []
    for it in asked:
        ids = [tok.eos_id, *tok.encode(it["prompt"])]
        if len(ids) + max_new > ctx.context:
            too_long += 1
            rows.append({"id": it["id"], "right": False, "why": f"{len(ids)} tokens do not fit"})
            continue
        out, _ = greedy(ctx.model, tok, ids, max_new, ctx.context, stops)
        text = tok.decode(out).split(marks.TOOL_RESPONSE_OPEN, 1)[0].split(marks.END, 1)[0]
        verdict = score_schema_needle_response(it, text)
        right += int(verdict["passed"])
        rows.append({"id": it["id"], "right": verdict["passed"], "why": verdict["reason"], "wrote": text[:240]})
    return EvalResult(
        metrics={
            "mcp_needle/recall": right / max(1, len(asked)),
            "mcp_needle/recall/n": float(len(asked)),
            "mcp_needle/recall/of": float(len(items)),
            "mcp_needle/too_long": float(too_long),
        },
        artifacts=[{"kind": "mcp_schema_needle", "path": "", "sha1": "",
                    "text": json.dumps({"step": ctx.step, "items": rows})}],  # fmt: skip
    )
