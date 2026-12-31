"""The pass trial (26 November): how many windows one forward pass should read on this box.

`optim.micro_batch` was set once for an RTX 4090's memory: the 50m reads one 4,096-piece window a pass, eight passes
a step, with 6.3 GB of the card's 24 GB in use while it trains. More windows a pass may keep the card busier. Run on
the hired box before the voyage (the charter does: `sea_trial.pass_trial`), this times a few steps' forward and
backward at each pass size the step allows, on random tokens, and names the fastest that leaves the card room for
the readings (they peaked at 14.9 GB on the 50m). The charter launches the voyage with it (NOTHINGUP_MICRO_BATCH).
Since the fourth ROI pass (26 November) it also runs before the data cargo and its step rate (`tokens_per_s`) is the
charter's speed gate (`sea_trial.box_trial`): a slow box is released before the upload, not after it.

Training is unchanged by the choice: the batch, the steps, the windows and their order are the spec's, and the
passes are summed in float32 (train_torch.drain_grads), so the gradient is the one-pass gradient up to one bf16
rounding a pass, whatever the number of passes (tests/kernel/test_cards.py).

    python -m thorp.pass_trial data/charter/<rid>.yaml     one JSON line: {"choice": tokens, "results": [...]}
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

# a pass size is kept only if training peaks under this share of the card: the 50m's readings peaked at 14.9 GB with
# training at 6.3, so they want ~9 GB beside it; half of a 24 GB card leaves them that, a pass that might not is never
# worth a voyage lost to an out-of-memory at its first reading
HEADROOM = 0.5
HEADROOM_DEFERRED_LARGE = 0.76  # >=30 GB cards (RTX 5090 / H100): leaves ~8 GB free for AdamW+Muon & Inductor
HEADROOM_EAGER_LARGE = 0.82  # >=30 GB cards in eager VRAM probe mode (leaves ~6.1 GB free on 34 GB RTX 5090)
HEADROOM_EAGER_BORDERLINE = 0.94  # non-OOM eager peaks in (0.82, 0.94] on >=30 GB cards get a compiled rescue check
KEEP_WITHIN = 0.03  # the spec's own pass size is kept unless another is more than 3% faster
STEPS, WARM = 6, 2
EAGER_STEPS, EAGER_WARM = 2, 1
EAGER_MAX_MICRO_STEPS = 4  # peak VRAM stabilizes by micro-step 2; capping avoids 192-pass eager trials


def eager_mode_enabled() -> bool:
    """Whether pass_trial runs in fast eager VRAM sizing mode (default on: ~15s vs 6-9 min compiled)."""
    raw = os.environ.get("NOTHINGUP_PASS_TRIAL_EAGER", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def compile_timing_requested() -> bool:
    """Whether to additionally time the winning micro-batch under torch.compile."""
    raw = os.environ.get("NOTHINGUP_PASS_TRIAL_COMPILE", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def rescue_borderline_enabled() -> bool:
    """Whether eager pass_trial re-checks the largest non-OOM borderline candidate under torch.compile."""
    raw = os.environ.get("NOTHINGUP_PASS_TRIAL_RESCUE_BORDERLINE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def borderline_candidate(
    results: list[dict],
    choice: int | None,
    card_gb: float,
    *,
    defer_generative_evals: bool = False,
    spec_tokens: int | None = None,
) -> int | None:
    """Largest non-OOM candidate above `choice` whose eager peak sits in the borderline rescue band on >=30 GB GPUs.

    When `spec_tokens` was explicitly requested (larger than `choice` and <= `2 * choice`), also rescues it for
    a compiled check if its eager probe exceeded `lo` or hit eager OOM on a >=30 GB card.
    """
    if card_gb < 30.0 or choice is None:
        return None
    eager_cap = headroom_for(card_gb, defer_generative_evals=defer_generative_evals, eager=True)
    lo = card_gb * eager_cap
    hi = card_gb * HEADROOM_EAGER_BORDERLINE
    cands = [
        int(r["tokens"])
        for r in results
        if r.get("ms")
        and r.get("peak_gb") is not None
        and int(r["tokens"]) > int(choice)
        and lo < float(r["peak_gb"]) <= hi
    ]
    if spec_tokens is not None:
        st = int(spec_tokens)
        if int(choice) < st <= 2 * int(choice):
            for r in results:
                if int(r.get("tokens") or 0) != st:
                    continue
                is_oom = bool(r.get("oom")) or (r.get("ms") is None) or (r.get("why") == "out of memory")
                over_lo = (r.get("peak_gb") is not None) and float(r["peak_gb"]) > lo
                if is_oom or over_lo:
                    cands.append(st)
                    break
    return max(cands) if cands else None


def candidates(spec: dict, cards: int = 1) -> list[int]:
    """The pass sizes (tokens) this voyage may take on one card: whole windows that divide the card's share of the
    step, from the spec's own pass size up. A spec with no micro_batch already reads its share in one pass."""
    m, o = spec.get("model") or {}, spec.get("optim") or {}
    if not o.get("micro_batch") or not m.get("context") or not o.get("batch_tokens"):
        return []
    ctx = int(m["context"])
    rows = int(o["batch_tokens"]) // ctx // max(1, cards)
    if rows < 1:
        return []
    least = max(1, int(o["micro_batch"]) // ctx)
    got = [r * ctx for r in range(least, rows + 1) if rows % r == 0]
    to = int((m.get("stretch") or {}).get("to") or 0)
    if to:  # a pass size must also be whole long windows that divide the card's share of them (27 November)
        rows_to = int(o["batch_tokens"]) // to // max(1, cards)
        got = [n for n in got if n % to == 0 and rows_to >= 1 and rows_to % (n // to) == 0]
    return got


def sizes(spec: dict, cards: int = 1) -> list[int]:
    """What the trial times: the candidates, or a spec that reads its share in one pass at that one size, so every box
    is timed for the charter's speed gate (`sea_trial.box_trial`) whether or not it has a pass size to choose."""
    got = candidates(spec, cards)
    if got:
        return got
    m, o = spec.get("model") or {}, spec.get("optim") or {}
    if not m.get("context") or not o.get("batch_tokens"):
        return []
    ctx = int(m["context"])
    rows = int(o["batch_tokens"]) // ctx // max(1, cards)
    return [rows * ctx] if rows >= 1 else []


def step_rate(results: list[dict], choice: int | None, batch_tokens: int) -> float | None:
    """The step's tokens a second at the chosen pass size: the whole batch over one card's forward and backward of its
    share (the cards step together). The optimiser and the data loader are left out, so it reads a little fast."""
    r = next((x for x in results if x.get("tokens") == choice and x.get("ms")), None)
    return round(batch_tokens * 1000.0 / r["ms"], 1) if r else None


def headroom_for(card_gb: float, *, defer_generative_evals: bool = False, eager: bool = False) -> float:
    """VRAM fraction ceiling for a pass size on `card_gb`. Large >=30 GB cards (RTX 5090 / H100) keep ~8-10 GB
    free above peak activations for optimizer states, Inductor, and post-step evals (which run after freeing grads)."""
    if card_gb >= 30.0:
        return HEADROOM_EAGER_LARGE if eager else HEADROOM_DEFERRED_LARGE
    return HEADROOM


def choose(
    results: list[dict],
    spec_tokens: int | None,
    card_gb: float,
    *,
    defer_generative_evals: bool = False,
    eager: bool = False,
) -> int | None:
    """The fastest pass size that fits under HEADROOM of the card; the spec's own when none is KEEP_WITHIN faster."""
    cap = headroom_for(card_gb, defer_generative_evals=defer_generative_evals, eager=eager)
    fits = [r for r in results if r.get("ms") and r["peak_gb"] <= card_gb * cap]
    if not fits:
        ok = [r for r in results if r.get("ms")]
        if ok:
            return min(ok, key=lambda r: r["peak_gb"])["tokens"]
        return spec_tokens
    fastest = min(fits, key=lambda r: r["ms"])
    own = next((r for r in fits if r["tokens"] == spec_tokens), None)
    if own and own["ms"] <= fastest["ms"] * (1 + KEEP_WITHIN):
        return spec_tokens
    return fastest["tokens"]


def time_pass(
    spec: dict,
    tokens: int,
    cards: int = 1,
    steps: int | None = None,
    warm: int | None = None,
    *,
    eager: bool = False,
    max_micro_steps: int | None = None,
) -> dict:
    """One card's forward and backward over its share of a step at `tokens` a pass: the median ms and the peak GB.
    When `eager=True`, skips `torch.compile` and uses short sizing steps (`EAGER_STEPS=2, EAGER_WARM=1`,
    capped at `EAGER_MAX_MICRO_STEPS` micro-steps scaled linearly to full-step `ms`)."""
    import numpy as np
    import torch

    from nothingup.kernel import distributed, execution, train_torch

    if steps is None:
        steps = EAGER_STEPS if eager else STEPS
    if warm is None:
        warm = EAGER_WARM if eager else WARM
    if max_micro_steps is None and eager:
        max_micro_steps = EAGER_MAX_MICRO_STEPS

    m, o = spec["model"], spec["optim"]
    dev = distributed.device_for(distributed.DistContext())
    exec_profile = execution.resolve_execution_profile(spec, world_size=max(1, int(cards)), total_params=0)
    ctx = int(m["context"])
    rows = int(o["batch_tokens"]) // ctx // max(1, cards)
    per_pass = max(1, tokens // ctx)
    n_micro = max(1, rows // per_pass)
    if max_micro_steps is not None and max_micro_steps > 0 and n_micro > int(max_micro_steps):
        run_micro = int(max_micro_steps)
        run_rows = run_micro * per_pass
        scale_ms = float(n_micro) / float(run_micro)
    else:
        run_rows = rows
        scale_ms = 1.0
    vocab = int((spec.get("tokeniser") or {}).get("vocab") or 16384)
    prof_tok = execution._ACTIVE_PROFILE.set(exec_profile)
    try:
        model = train_torch.build_model(spec, vocab, dev)
        model.to(train_torch.compute_dtype(o.get("precision", "bf16")))
        if exec_profile.selective_ckpt == "ffn_only":
            model.grad_checkpoint = False
            if hasattr(model, "grad_checkpoint_mode"):
                model.grad_checkpoint_mode = "ffn_only"
        elif exec_profile.selective_ckpt == "cheap_ops":
            model.grad_checkpoint = True
            if hasattr(model, "grad_checkpoint_mode"):
                model.grad_checkpoint_mode = "selective"
        elif exec_profile.selective_ckpt == "full":
            model.grad_checkpoint = True
            if hasattr(model, "grad_checkpoint_mode"):
                model.grad_checkpoint_mode = "full"
        else:
            ck_on = bool(o.get("grad_checkpoint", False))
            model.grad_checkpoint = ck_on
            if hasattr(model, "grad_checkpoint_mode"):
                model.grad_checkpoint_mode = "full" if ck_on else "off"
        model.train()
        fp8_req = o.get("fp8")
        if not fp8_req and spec.get("phases"):
            first_ph = spec["phases"][0]
            fp8_req = (first_ph.to_raw_dict() if hasattr(first_ph, "to_raw_dict") else dict(first_ph)).get("fp8")
        if fp8_req:  # timed as it will train: an FP8 voyage's pass size and speed are FP8's (26 November)
            from nothingup.kernel import quant_train

            req_name = None if fp8_req == "auto" else quant_train.fp8_recipe(fp8_req)
            if quant_train.fp8_unready(req_name) is None:
                fp8_name = quant_train.select_fp8_recipe(requested=fp8_req, width=int(m["width"]))
                quant_train.enable_fp8(model, recipe=fp8_name)
            elif fp8_req != "auto":
                quant_train.enable_fp8(model, recipe=req_name)
        compile_env = os.environ.get("NOTHINGUP_TORCH_COMPILE")
        if eager:
            want = False
        else:
            want = (compile_env == "1") if compile_env is not None else (dev.type == "cuda")
        fwd = torch.compile(model, mode=os.environ.get("NOTHINGUP_TORCH_COMPILE_MODE") or "default") if want else model
        z = float(o.get("z_loss") or 0.0)
        scale = model.logits_scale() if hasattr(model, "logits_scale") else 1.0
        # the voyage's own head: it takes Liger's kernel itself when the box has it and the run asks (liger.flce)
        head_fn = train_torch.fused_linear_ce_zloss
        use_doc_mask = bool(m.get("doc_mask")) and bool(getattr(model, "doc_mask", False)) and vocab > 2
        doc_eos_id = 1 if use_doc_mask else None
        mtp_depth = int(m.get("mtp") or 0)
        mtp_weight = float(o.get("mtp_weight", 0.3)) if mtp_depth > 0 else 0.0
        use_mtp = mtp_depth > 0 and mtp_weight > 0.0 and hasattr(model, "mtp_loss")
        from nothingup.kernel.models import packing

        def loss_fn(x, y):
            if doc_eos_id is not None:
                x_np = x.detach().cpu().numpy()
                cu_np, max_s, d_np, p_np = packing.cu_seqlens_and_positions_np(x_np, doc_eos_id)
                h = fwd(
                    x,
                    eos_id=doc_eos_id,
                    doc_ids=torch.as_tensor(d_np, device=dev),
                    position_ids=torch.as_tensor(p_np, dtype=torch.long, device=dev),
                    cu_seqlens=torch.as_tensor(cu_np, device=dev),
                    max_seqlen=max_s,
                    return_hidden=True,
                )
            else:
                h = fwd(x, return_hidden=True)
            base, per_window = head_fn(
                h, model.output_weight(), y, z_loss=z, scale=scale, need_per_window=False
            )
            if use_mtp:
                base = base + mtp_weight * model.mtp_loss(h, y)
            return base, per_window, torch.zeros(1, device=dev)

        params = dict(model.named_parameters())
        rng = np.random.default_rng(0)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        times = []
        try:
            for i in range(warm + steps):
                arr = rng.integers(2 if doc_eos_id is not None else 0, vocab, (run_rows, ctx + 1))
                if doc_eos_id is not None and ctx >= 16:
                    stride = max(8, min(512, ctx // 3))
                    arr[:, stride : ctx : stride] = doc_eos_id
                t = torch.as_tensor(arr, dtype=torch.long, device=dev)
                acc: dict = {}
                t0 = time.time()
                train_torch.backward_accumulated(loss_fn, t[:, :-1], t[:, 1:], per_pass, params=params, into=acc)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                if i >= warm:
                    times.append((time.time() - t0) * 1000.0 * scale_ms)
        except torch.OutOfMemoryError:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            return {"tokens": tokens, "ms": None, "peak_gb": None, "why": "out of memory"}
        peak = train_torch.peak_memory_gb(dev)
        return {"tokens": tokens, "ms": statistics.median(times), "peak_gb": peak}
    finally:
        execution._ACTIVE_PROFILE.reset(prof_tok)
        if dev.type == "cuda":
            import gc

            gc.collect()
            torch.cuda.empty_cache()


def card_gb() -> float:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory / 1e9
    return float(os.environ.get("NOTHINGUP_CARD_GB", "24"))


def step_down_sizes(spec: dict, full_tokens: int, cards: int = 1) -> list[int]:
    """Smaller exact-divisor micro-batch sizes to probe when a spec omits optim.micro_batch and 1-pass exceeds VRAM headroom."""
    m = spec.get("model") or {}
    ctx = int(m.get("context") or 0)
    if not ctx or full_tokens <= ctx:
        return []
    to = int((m.get("stretch") or {}).get("to") or 0)
    bt = int((spec.get("optim") or {}).get("batch_tokens") or 0)
    rows_to = (bt // to // max(1, cards)) if (to and bt) else 0
    out: list[int] = []
    n = full_tokens // 2
    while n >= ctx:
        if full_tokens % n == 0 and n % ctx == 0:
            if not to or (n % to == 0 and rows_to >= 1 and rows_to % (n // to) == 0):
                out.append(n)
        if n % 2 != 0:
            break
        n //= 2
    return out


def main(argv: list[str]) -> int:
    from nothingup.kernel import train_mlx as train

    spec = train.load_spec(argv[0])
    eager = eager_mode_enabled()
    want_compile_timing = compile_timing_requested()
    if not eager or want_compile_timing:
        from nothingup.kernel import compile_cache

        compile_cache.load(lambda *_a: None)  # the last box's graphs (NOTHINGUP_COMPILE_CACHE): the spec's own pass size compiles once
    cards = max(1, int(os.environ.get("NOTHINGUP_TRIAL_CARDS") or spec.get("cards") or 1))
    from nothingup.kernel import execution

    defer_gen = execution.resolve_execution_profile(spec, world_size=cards).defer_generative_evals
    cgb = card_gb()
    cap = headroom_for(cgb, defer_generative_evals=defer_gen, eager=eager)
    timed = sizes(spec, cards)
    results = [time_pass(spec, n, cards, eager=eager) for n in timed]
    # When the spec omitted micro_batch (so timed == [per_card_batch_tokens]) and 1-pass OOM'd or exceeded VRAM
    # headroom, step down by halves until a micro-batch fits cleanly with room for optimiser states and autotune.
    if not (spec.get("optim") or {}).get("micro_batch") and len(timed) == 1:
        r0 = results[0]
        if not r0.get("ms") or float(r0.get("peak_gb") or 0.0) > cgb * cap:
            for smaller in step_down_sizes(spec, timed[0], cards):
                res = time_pass(spec, smaller, cards, eager=eager)
                results.append(res)
                if res.get("ms") and float(res.get("peak_gb") or 0.0) <= cgb * cap:
                    break
    choice = choose(
        results,
        (spec.get("optim") or {}).get("micro_batch") or (timed[0] if timed else None),
        cgb,
        defer_generative_evals=defer_gen,
        eager=eager,
    )
    batch_tokens = int((spec.get("optim") or {}).get("batch_tokens") or 0)
    rescued_compiled: dict | None = None
    borderline_checked: dict | None = None
    if eager and rescue_borderline_enabled():
        cand = borderline_candidate(
            results,
            choice,
            cgb,
            defer_generative_evals=defer_gen,
            spec_tokens=(spec.get("optim") or {}).get("micro_batch"),
        )
        if cand is not None:
            from nothingup.kernel import compile_cache

            compile_cache.load(lambda *_a: None)
            checked = time_pass(
                spec,
                int(cand),
                cards,
                steps=EAGER_STEPS,
                warm=EAGER_WARM,
                eager=False,
                max_micro_steps=EAGER_MAX_MICRO_STEPS,
            )
            compiled_cap = headroom_for(cgb, defer_generative_evals=defer_gen, eager=False)
            if checked.get("ms") and float(checked.get("peak_gb") or 0.0) <= cgb * compiled_cap:
                choice = int(cand)
                rescued_compiled = checked
            else:
                borderline_checked = checked
    if eager and not want_compile_timing:
        eager_tps = step_rate(results, choice, batch_tokens)
        payload: dict = {
            "choice": choice,
            "card_gb": round(cgb, 1),
            "eager": True,
            "tokens_per_s": step_rate([rescued_compiled], choice, batch_tokens) if rescued_compiled else None,
            "eager_tokens_per_s": eager_tps,
            "results": results,
        }
        if rescued_compiled is not None:
            payload["rescued_compiled"] = rescued_compiled
        if borderline_checked is not None:
            payload["borderline_checked"] = borderline_checked
        print(json.dumps(payload))
        return 0
    if eager and want_compile_timing and choice is not None:
        compiled = rescued_compiled if (rescued_compiled and rescued_compiled.get("tokens") == choice) else time_pass(spec, int(choice), cards, eager=False)
        tps = step_rate([compiled], choice, batch_tokens)
        payload = {
            "choice": choice,
            "card_gb": round(cgb, 1),
            "eager": True,
            "compiled_choice": compiled,
            "tokens_per_s": tps,
            "results": results,
        }
        if rescued_compiled is not None:
            payload["rescued_compiled"] = rescued_compiled
        if borderline_checked is not None:
            payload["borderline_checked"] = borderline_checked
        print(json.dumps(payload))
        return 0
    tps = step_rate(results, choice, batch_tokens)
    print(json.dumps({"choice": choice, "card_gb": round(cgb, 1), "eager": False, "tokens_per_s": tps, "results": results}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
