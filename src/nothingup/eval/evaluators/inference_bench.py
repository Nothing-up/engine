"""Nothing Up ship evaluator for device inference speed & memory (`inference_bench`)."""

from __future__ import annotations

import os
import time

from nothingup.eval import inference_bench as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.kernel.models import ops

VERSION = core.VERSION


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("inference_bench") or {}) if isinstance(ctx.options, dict) else {}
    prompt_tokens = int(os.environ.get("NOTHINGUP_INFER_PROMPT_TOKENS", opts.get("prompt_tokens", core.DEFAULT_PROMPT_TOKENS)))
    decode_tokens = int(os.environ.get("NOTHINGUP_INFER_DECODE_TOKENS", opts.get("decode_tokens", core.DEFAULT_DECODE_TOKENS)))
    quant = str(os.environ.get("NOTHINGUP_INFER_QUANT", opts.get("quant", "bf16")))
    runs = int(opts.get("runs", 3))
    warmup = int(opts.get("warmup", 1))
    vocab = int(getattr(ctx.tokeniser, "vocab_size", 32000))

    t0 = time.time()
    if ops.is_torch(ctx.model):
        params = list(ctx.model.parameters())
        dev = str(params[0].device).split(":")[0] if params else "cpu"
        dt_str = str(params[0].dtype).replace("torch.", "") if params else "float32"
        res = core.benchmark_torch_model(
            ctx.model,
            model_name=f"{ctx.run_id}:{ctx.step}",
            device=dev,
            dtype_name=dt_str,
            quant=quant,
            prompt_tokens=prompt_tokens,
            decode_tokens=decode_tokens,
            runs=runs,
            warmup_runs=warmup,
            vocab_size=vocab,
            context_limit=ctx.context,
        )
        metrics = dict(res["metrics"])
    else:
        metrics = {}
    metrics["inference/seconds"] = round(time.time() - t0, 2)
    return EvalResult(metrics=metrics)
