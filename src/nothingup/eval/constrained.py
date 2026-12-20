"""Grammar-constrained decoding and execution-verified Best-of-N for 70M / 0.5B inference (`thorp/constrained.py`).

Two harness-level inference multipliers for small, fast models (100-300+ tok/s):
1. `RatingGrammarProcessor`: after `<rate>`, masks logits to ONLY the 7 valid AU classification tokens
   (`<G>`, `<PG>`, `<M>`, `<MA15+>`, `<R18+>`, `<X18+>`, `<RC>`), and forces `<end>` right after.
2. `ToolCallGrammarProcessor`: inside `<tool_call>...</tool_call>`, constrains decoding to valid JSON
   prefixes whose `"name"` is one of the allowed browser tools (`news`, `js`, `lookup`, `current_time`,
   `read_page`), eliminating malformed JSON and hallucinated tool names.
3. `best_of_n_js`: samples `N` candidates in one parallel GPU/CPU batch (`B = N`), executes each candidate's
   `js` tool call in the Node sandbox, discards throwing scripts, and selects the execution-verified
   majority-vote winner.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import torch

_RATING_TAGS = ("<G>", "<PG>", "<M>", "<MA15+>", "<R18+>", "<X18+>", "<RC>")
_DEFAULT_TOOLS = ("news", "js", "lookup", "current_time", "read_page")
_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _single_id(tok, piece: str) -> int | None:
    try:
        if hasattr(tok, "sp"):
            tid = int(tok.sp.piece_to_id(piece))
            return tid if tid != int(tok.sp.unk_id()) and tid >= 0 else None
        ids = tok.encode(piece)
        return int(ids[0]) if len(ids) == 1 else None
    except Exception:
        return None


class RatingGrammarProcessor:
    """Logit processor enforcing exact `<rate><LEVEL><end>` output grammar during `batched_generate_torch`."""

    def __init__(self, tok):
        self.tok = tok
        self.rate_id = _single_id(tok, "<rate>")
        self.end_id = _single_id(tok, "<end>")
        self.level_ids = sorted(i for p in _RATING_TAGS if (i := _single_id(tok, p)) is not None)
        self._level_set = set(self.level_ids)

    def __call__(self, step_idx: int, outs: list[list[int]], logits: torch.Tensor) -> torch.Tensor:
        if not self.level_ids:
            return logits
        out = logits.clone()
        neg_inf = float("-inf")
        for b, seq in enumerate(outs):
            if not seq:
                continue
            last = seq[-1]
            if self.rate_id is not None and last == self.rate_id:
                row = torch.full_like(out[b], neg_inf)
                row[self.level_ids] = out[b, self.level_ids]
                out[b] = row
            elif self.end_id is not None and last in self._level_set:
                row = torch.full_like(out[b], neg_inf)
                row[self.end_id] = out[b, self.end_id]
                out[b] = row
        return out


class ToolCallGrammarProcessor:
    """Prefix-valid JSON + allowed tool-name logit mask active inside `<tool_call>...</tool_call>`.

    Outside `<tool_call>` spans, logits pass through untouched (allowing free `<think>` or `<answer>` text).
    Once `<tool_call>` opens, constrains the opening prefix to `{"name":"<allowed>"` and enforces balanced
    JSON braces/validity before allowing `</tool_call>`.
    """

    def __init__(
        self,
        tok,
        tool_names: tuple[str, ...] = _DEFAULT_TOOLS,
        tool_schemas: dict[str, dict] | None = None,
    ):
        self.tok = tok
        self.tool_names = tuple(tool_names)
        self.tool_schemas: dict[str, dict] = dict(tool_schemas) if tool_schemas else {}
        self.open_id = _single_id(tok, "<tool_call>")
        self.close_id = _single_id(tok, "</tool_call>")
        self.allowed_prefixes = [f'{{"name": "{n}", "arguments": {{' for n in self.tool_names] + [
            f'{{"name":"{n}","arguments":{{' for n in self.tool_names
        ]
        # Precompute token text table lazily for fast candidate checks inside <tool_call>
        self._pieces: list[str] | None = None

    def _piece_of(self, tid: int) -> str:
        if hasattr(self.tok, "id_to_piece"):
            return str(self.tok.id_to_piece(tid))
        return str(self.tok.decode([tid]))

    def _inside_tool_body(self, seq: list[int]) -> str | None:
        if self.open_id is None:
            text = self.tok.decode(seq)
            if "<tool_call>" not in text:
                return None
            after = text.rsplit("<tool_call>", 1)[1]
            return None if "</tool_call>" in after else after
        last_open = -1
        for i, t in enumerate(seq):
            if t == self.open_id:
                last_open = i
            elif self.close_id is not None and t == self.close_id:
                last_open = -1
        if last_open < 0:
            return None
        return self.tok.decode(seq[last_open + 1 :])

    @staticmethod
    def _is_complete_valid_call(
        body: str,
        tool_names: tuple[str, ...],
        tool_schemas: dict[str, dict] | None = None,
    ) -> bool:
        try:
            obj = json.loads(body.strip())
        except json.JSONDecodeError:
            return False
        if not (isinstance(obj, dict) and obj.get("name") in tool_names and isinstance(obj.get("arguments"), dict)):
            return False
        if tool_schemas:
            schema = tool_schemas.get(obj["name"])
            if isinstance(schema, dict):
                props = schema.get("properties")
                if isinstance(props, dict) and props:
                    args = obj["arguments"]
                    req = schema.get("required") or []
                    if any(k not in args for k in req if isinstance(k, str)):
                        return False
                    if schema.get("additionalProperties") is not True and any(k not in props for k in args):
                        return False
        return True

    def __call__(self, step_idx: int, outs: list[list[int]], logits: torch.Tensor) -> torch.Tensor:
        out = logits
        cloned = False
        for b, seq in enumerate(outs):
            body = self._inside_tool_body(seq)
            if body is None:
                continue
            if not cloned:
                out = logits.clone()
                cloned = True
            stripped = body.lstrip()
            # If JSON is already complete and valid with an allowed tool name, force </tool_call>
            if self.close_id is not None and self._is_complete_valid_call(stripped, self.tool_names, self.tool_schemas):
                row = torch.full_like(out[b], float("-inf"))
                row[self.close_id] = out[b, self.close_id]
                out[b] = row
                continue
            # Never emit </tool_call> while JSON is incomplete or has an invalid tool name
            if self.close_id is not None:
                out[b, self.close_id] = float("-inf")
            # If still in the opening header before "arguments", restrict top candidates to valid prefixes
            if '"arguments"' not in stripped:
                k = min(64, out.shape[-1])
                top_vals, top_ids = torch.topk(out[b], k=k)
                valid_ids = []
                for tid in top_ids.tolist():
                    cand = (stripped + self.tok.decode([tid])).lstrip()
                    if any(p.startswith(cand) or cand.startswith(p) for p in self.allowed_prefixes):
                        valid_ids.append(tid)
                if valid_ids:
                    row = torch.full_like(out[b], float("-inf"))
                    row[valid_ids] = out[b, valid_ids]
                    out[b] = row
        return out


def _extract_js_code(text: str) -> str | None:
    for m in _TOOL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("name") == "js":
            args = obj.get("arguments") or {}
            if isinstance(args, dict):
                code = args.get("code") or args.get("script")
                if isinstance(code, str) and code.strip():
                    return code
    return None


def _norm_out(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")


def best_of_n_js(
    model,
    tok,
    prompt_ids: list[int],
    *,
    n: int = 4,
    context: int = 1024,
    max_new: int = 160,
    temperature: float = 0.7,
    sandbox=None,
    logit_processor=None,
    seed: int = 0,
    pad_id: int = 0,
) -> dict:
    """Execution-verified Best-of-N decoding for JS-delegated reasoning & tool tasks.

    Generates `N` completions in a single batched forward pass, executes every emitted `js` script in
    `sandbox`, filters out throwing scripts, and chooses the majority-voted execution result (breaking ties
    by valid `<end>` stop + concise length).
    """
    from nothingup.kernel.models import ops

    end_ids = set(tok.encode("<end>")) if hasattr(tok, "encode") else set()
    prompts = [list(prompt_ids) for _ in range(max(1, int(n)))]
    comps, dones = ops.batched_generate_torch(
        model,
        prompts,
        max_new,
        context,
        stop_ids=end_ids,
        temperature=temperature if n > 1 else 0.0,
        seed=seed,
        pad_id=pad_id,
        logit_processor=logit_processor,
    )

    candidates = []
    valid_votes: Counter[str] = Counter()
    for comp, done in zip(comps, dones, strict=True):
        text = tok.decode(comp)
        code = _extract_js_code(text)
        js_ok = False
        js_out = ""
        if code is not None and sandbox is not None:
            res = sandbox.run(code) if hasattr(sandbox, "run") else sandbox(code)
            js_ok = bool(getattr(res, "ok", True))
            js_out = str(getattr(res, "text", res)).strip()
        norm_val = _norm_out(js_out) if js_ok and js_out else ""
        if norm_val:
            valid_votes[norm_val] += 1
        candidates.append(
            {
                "text": text,
                "code": code,
                "js_ok": js_ok,
                "js_output": js_out,
                "norm_output": norm_val,
                "stopped": bool(done),
                "tokens": len(comp),
            }
        )

    if valid_votes:
        top_norm, top_votes = valid_votes.most_common(1)[0]
        matching = [c for c in candidates if c["norm_output"] == top_norm]
        # Tie-break: prefer cleanly stopped candidates, then shortest concise reasoning chain
        matching.sort(key=lambda c: (not c["stopped"], c["tokens"]))
        winner = matching[0]
        return {
            "winner_text": winner["text"],
            "winner_js_output": winner["js_output"],
            "votes": int(top_votes),
            "valid_count": sum(1 for c in candidates if c["js_ok"]),
            "total": len(candidates),
            "candidates": candidates,
        }

    # Fallback when no candidate produced a passing JS execution: prefer cleanly stopped shortest output
    fallback = sorted(candidates, key=lambda c: (not c["stopped"], c["tokens"]))[0]
    return {
        "winner_text": fallback["text"],
        "winner_js_output": "",
        "votes": 0,
        "valid_count": 0,
        "total": len(candidates),
        "candidates": candidates,
    }
