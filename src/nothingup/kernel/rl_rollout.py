"""Multi-turn tool rollouts, per-item mock MCP executors, prompt difficulty queues, and RFT sampling.

Extracted from `nothingup.kernel.grpo_torch` (which re-exports every symbol for backward compatibility).
"""

from __future__ import annotations

import json
from typing import Any, cast

import torch

from nothingup.kernel.models import ops
from nothingup.kernel.rl_rewards import (
    _TOOL_RE,
    _is_js_tool_name,
    validate_tool_call_args,
)


def _supports_incremental_cache(model) -> bool:
    """True whenever the model supports `valid_mask`-aware incremental `forward_step` (including DeltaNet/Mamba2)."""
    import inspect

    layers = getattr(model, "layers", None)
    if layers is None:
        return False
    if hasattr(model, "forward_step") and "valid_mask" in inspect.signature(model.forward_step).parameters:
        return True
    return all(getattr(b, "ssm", None) is None and getattr(b, "delta", None) is None for b in layers)


class DifficultyPromptQueue:
    """Dynamic difficulty-tracked prompt queue (Rocket #2): down-weights solved (`pass_rate==1`) and
    impossible (`pass_rate==0`) prompts so zero-variance groups are refilled with high-signal items."""

    def __init__(self, items: list[dict], *, seed: int = 0) -> None:
        import random

        self.items = list(items)
        self._rng = random.Random(seed)
        self._attempts = [0] * len(self.items)
        self._passes = [0] * len(self.items)

    def record(self, idx: int, group_rewards: list[float], *, pass_threshold: float = 0.5) -> None:
        if 0 <= idx < len(self.items) and group_rewards:
            self._attempts[idx] += len(group_rewards)
            self._passes[idx] += sum(1 for r in group_rewards if r >= pass_threshold)

    def weight(self, idx: int) -> float:
        att = self._attempts[idx]
        if att == 0:
            return 1.0
        pr = self._passes[idx] / att
        if pr <= 0.0 or pr >= 1.0:
            return 0.1  # down-weight saturated / impossible items while keeping occasional exploration
        return 0.5 + 2.0 * pr * (1.0 - pr)  # peaks at pass_rate = 0.5

    def next_indices(self, step: int, k: int) -> list[int]:
        """Every drill once in file order, then by difficulty. Counted from the step, so a resume keeps its place."""
        n = len(self.items)
        if n and step * k < n:
            return [(step * k + i) % n for i in range(k)]
        return self.sample_indices(k)

    def sample_indices(self, k: int) -> list[int]:
        if not self.items:
            return []
        weights = [self.weight(i) for i in range(len(self.items))]
        return self._rng.choices(range(len(self.items)), weights=weights, k=k)


class VerifierRegistry:
    """Parallel async tool/environment verifier pool (Rocket #4).

    Dispatches `"js"`, `"browser.js"`, `"browser_js"`, and pluggable `_OntologyWorld` / custom
    verifiers across a `ThreadPoolExecutor` so rollout scoring never blocks on single-threaded I/O.
    """

    def __init__(self, *, max_workers: int = 8) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self._handlers: dict[str, object] = {}
        self._fallback = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="thorp-verify")

    def register(self, names: str | tuple[str, ...] | list[str], handler) -> None:
        if isinstance(names, str):
            names = (names,)
        for n in names:
            self._handlers[str(n)] = handler

    def set_fallback(self, handler) -> None:
        self._fallback = handler

    def execute_one(self, call_obj: dict) -> str:
        name = str(call_obj.get("name") or "")
        handler = self._handlers.get(name) or self._fallback
        if handler is None:
            return json.dumps({"error": f"unregistered tool: {name!r}"})
        res = handler(call_obj)  # type: ignore[operator]
        return res if isinstance(res, str) else json.dumps(res)

    def execute_batch(self, calls: list[dict]) -> list[str]:
        if not calls:
            return []
        futs = [self._pool.submit(self.execute_one, c) for c in calls]
        return [f.result() for f in futs]

    def close(self) -> None:
        self._pool.shutdown(wait=True)


class PerItemToolExecutor:
    """Stateful per-prompt / per-trajectory mock MCP & live JS sandbox executor for multi-turn GRPO rollouts.

    Each batch item may declare its own `tool_mocks: {tool_name: [resp_0, resp_1, ...]}` so diverse
    unseen MCP tools across prompts in the same GPU batch receive accurate, isolated `<tool_response>`
    payloads. When a call targets `js` / `browser.js` / `js.eval` (or no static mock is present and
    `sandbox` is configured), executes real code in the sandbox.
    """

    def __init__(self, items: list[dict[str, Any]], *, sandbox=None, fallback=None) -> None:
        self.items = items
        self.sandbox = sandbox
        self.fallback = fallback
        self._cursor: dict[tuple[int, str], int] = {}

    def execute_for_prompt(self, prompt_idx: int, call_obj: dict[str, Any], *, traj_idx: int = 0) -> Any:
        name = str(call_obj.get("name") or "")
        item = self.items[prompt_idx] if 0 <= prompt_idx < len(self.items) else {}
        schemas = item.get("tool_schemas") if isinstance(item.get("tool_schemas"), dict) else None
        if schemas and name in schemas and isinstance(schemas[name], dict):
            args = call_obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            problems = validate_tool_call_args(args, schemas[name])
            if problems:
                return {"error": f"the arguments don't fit {name}: {'; '.join(problems)}"}
        mocks = item.get("tool_mocks") if isinstance(item.get("tool_mocks"), dict) else None
        if mocks and name in mocks:
            seq = mocks[name]
            if isinstance(seq, list) and seq:
                key = (traj_idx, name)
                c = self._cursor.get(key, 0)
                self._cursor[key] = c + 1
                return seq[min(c, len(seq) - 1)]
            return seq
        if _is_js_tool_name(name) and self.sandbox is not None:
            args = call_obj.get("arguments") if isinstance(call_obj.get("arguments"), dict) else {}
            code = str(args.get("code") or args.get("script") or "")
            if code.strip():
                res = self.sandbox.run(code) if hasattr(self.sandbox, "run") else self.sandbox(code)
                ok = bool(getattr(res, "ok", True))
                txt = str(getattr(res, "text", res)).strip()
                return {"result": txt} if ok else {"error": txt}
        if callable(self.fallback):
            return self.fallback(call_obj)
        return {"error": f"tool '{name}' is not declared or has no mock handler"}

    def __call__(self, call_obj: dict[str, Any]) -> Any:
        return self.execute_for_prompt(0, call_obj, traj_idx=0)


def multi_turn_rollout_torch(
    model,
    tok,
    prompt_ids: list[list[int]],
    tool_executor,
    *,
    context: int,
    max_new: int = 128,
    max_turns: int = 3,
    temperature: float = 0.8,
    seed: int = 0,
    pad_id: int = 0,
    group_size: int = 1,
    compile_decode: bool = False,
) -> tuple[list[list[int]], list[list[float]], list[bool], list[int]]:
    """Interactive multi-turn tool-calling rollout with environment token masking & incremental KV-cache reuse.

    For each trajectory:
      1. Turn 0 prefills unique prompts once (`group_size=G` prefix-sharing) and generates until `<end>` or `</tool_call>`.
      2. If `</tool_call>` was emitted, parses the JSON call, runs `tool_executor(call_dict)`,
         and injects `<tool_response>{result}</tool_response>` with `mask=0.0` so RL only
         optimises model-generated tokens (`mask=1.0`) and never backprops through tool outputs.
      3. Turn `t + 1` reuses the active trajectories' `ModelCache` (feeding ONLY the newly appended
         `<tool_response>` tokens on attention-only hulls while sequences fit in `context`).

    Returns `(completions, comp_masks, finished, turns_used)`.
    """
    end_ids = set(tok.encode("<end>")) if hasattr(tok, "encode") else set()
    stop_end_id = next(iter(end_ids)) if len(end_ids) == 1 else None
    close_tool_ids = list(tok.encode("</tool_call>")) if hasattr(tok, "encode") else []
    stop_tool_id = close_tool_ids[0] if len(close_tool_ids) == 1 else None
    stop_sequences: tuple[tuple[int, ...], ...] = (
        (tuple(close_tool_ids),) if len(close_tool_ids) > 1 else ()
    )
    stop_ids = {s for s in (stop_end_id, stop_tool_id) if s is not None}

    G = max(1, int(group_size))
    expanded_prompts = [list(p) for p in prompt_ids for _ in range(G)]
    N = len(expanded_prompts)
    cur_prompts = [list(p) for p in expanded_prompts]
    completions: list[list[int]] = [[] for _ in range(N)]
    comp_masks: list[list[float]] = [[] for _ in range(N)]
    finished = [False] * N
    turns_used = [0] * N
    active = list(range(N))
    can_cache = _supports_incremental_cache(model) and hasattr(model, "new_cache")
    cache_state = None
    pending_deltas: list[list[int]] | None = None

    model.eval()
    decode_model = model
    if compile_decode and hasattr(torch, "compile"):
        dev = getattr(model, "device", None)
        if dev is not None and getattr(dev, "type", "") == "cuda":
            try:
                decode_model = torch.compile(model, mode="reduce-overhead")
            except Exception:  # noqa: BLE001 - safe eager fallback when inductor/compile is unavailable
                decode_model = model
    for turn in range(max(1, max_turns)):
        if not active:
            break
        rem_budget = max(1, max_new // max(1, max_turns))
        use_inc = (
            can_cache
            and cache_state is not None
            and pending_deltas is not None
            and all(len(cur_prompts[i]) + rem_budget <= context for i in active)
        )
        if turn == 0:
            res = ops.batched_generate_torch(
                decode_model,
                prompt_ids,
                rem_budget,
                context,
                stop_ids=stop_ids,
                stop_sequences=stop_sequences,
                temperature=temperature,
                seed=seed,
                pad_id=pad_id,
                group_size=G,
                return_state=can_cache,
            )
        elif use_inc:
            assert pending_deltas is not None
            res = ops.batched_generate_torch(
                decode_model,
                pending_deltas,
                rem_budget,
                context,
                stop_ids=stop_ids,
                stop_sequences=stop_sequences,
                temperature=temperature,
                seed=seed + turn * 997,
                pad_id=pad_id,
                cache_state=cache_state,
                return_state=True,
            )
        else:
            batch_prompts = [cur_prompts[i] for i in active]
            res = ops.batched_generate_torch(
                decode_model,
                batch_prompts,
                rem_budget,
                context,
                stop_ids=stop_ids,
                stop_sequences=stop_sequences,
                temperature=temperature,
                seed=seed + turn * 997,
                pad_id=pad_id,
                return_state=can_cache,
            )
        if can_cache:
            gens = res[0]
            turn_state = res[2] if len(res) > 2 else None
        else:
            gens = res[0]
            turn_state = None

        next_active: list[int] = []
        next_local_rows: list[int] = []
        next_deltas: list[list[int]] = []
        for local_row, (idx, gen) in enumerate(zip(active, gens, strict=True)):
            turns_used[idx] += 1
            completions[idx].extend(gen)
            comp_masks[idx].extend([1.0] * len(gen))
            cur_prompts[idx].extend(gen)
            decoded = tok.decode(gen)
            if "<end>" in decoded or (stop_end_id is not None and stop_end_id in gen):
                finished[idx] = True
                continue
            m = _TOOL_RE.search(decoded)
            if m is not None and "</tool_call>" in decoded and turn + 1 < max_turns:
                try:
                    call_obj = json.loads(m.group(1))
                    if hasattr(tool_executor, "execute_for_prompt"):
                        result = tool_executor.execute_for_prompt(idx // G, call_obj, traj_idx=idx)
                    else:
                        result = tool_executor(call_obj)
                except Exception as e:  # noqa: BLE001
                    result = {"error": str(e)}
                resp_text = f"<tool_response>{result if isinstance(result, str) else json.dumps(result)}</tool_response>"
                resp_ids = tok.encode(resp_text)
                completions[idx].extend(resp_ids)
                comp_masks[idx].extend([0.0] * len(resp_ids))  # environment tokens masked out of RL loss!
                cur_prompts[idx].extend(resp_ids)
                next_active.append(idx)
                next_local_rows.append(local_row)
                next_deltas.append(resp_ids)
            else:
                finished[idx] = False

        if can_cache and turn_state is not None and next_local_rows:
            c_obj, vk, cp = cast(tuple[Any, torch.Tensor, torch.Tensor], turn_state)
            sel = torch.tensor(next_local_rows, dtype=torch.long, device=vk.device)
            cache_state = (c_obj.index_select(sel), vk.index_select(0, sel), cp.index_select(0, sel))
            pending_deltas = next_deltas
        else:
            cache_state = None
            pending_deltas = None
        active = next_active

    return completions, comp_masks, finished, turns_used


def rft_sample_and_filter(
    model,
    tok,
    prompt_ids: list[list[int]],
    reward_fn,
    *,
    context: int,
    n_samples: int = 8,
    max_new: int = 128,
    temperature: float = 0.8,
    min_reward: float = 1.0,
    stop_ids: set[int] | tuple[int, ...] = (),
    seed: int = 0,
    pad_id: int = 0,
) -> list[dict]:
    """Rejection-Sampling Fine-Tuning (RFT): sample `n_samples` trajectories per prompt, keep unique passing ones.

    Provides the critical SFT->RL bridge when a 50M/500M model has low initial pass@1: high-temperature
    pass@k trajectories that pass the verifier are collected and deduplicated for assistant-masked SFT.
    """
    model.eval()
    gen_out = ops.batched_generate_torch(
        model,
        prompt_ids,
        max_new,
        context,
        stop_ids=stop_ids,
        temperature=temperature,
        seed=seed,
        pad_id=pad_id,
        group_size=n_samples,
    )
    completions, finished = gen_out[0], gen_out[1]
    accepted: list[dict] = []
    seen_per_prompt: dict[int, set[str]] = {}
    for flat_idx, (comp, done) in enumerate(zip(completions, finished, strict=True)):
        p_idx = flat_idx // n_samples
        score = float(reward_fn(p_idx, comp, done))
        if score < min_reward:
            continue
        text = tok.decode(comp) if hasattr(tok, "decode") else str(comp)
        bucket = seen_per_prompt.setdefault(p_idx, set())
        if text in bucket:
            continue
        bucket.add(text)
        accepted.append(
            {
                "prompt_idx": p_idx,
                "prompt_ids": list(prompt_ids[p_idx]),
                "completion_ids": list(comp),
                "text": text,
                "reward": score,
                "stopped": bool(done),
            }
        )
    return accepted
