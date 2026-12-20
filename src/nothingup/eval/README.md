# `src/nothingup/eval/` — Evaluation Harness & Benchmarks

Every public score on Nothing Up's leaderboard is produced directly by the code in this directory — never copied from rival lab blog posts.

## Folder Architecture

- **`benchmarks/`** — Canonical implementations of all 37 industry-standard benchmarks, flagship gates, and the single source-of-truth [`benchmarks/registry.py`](benchmarks/registry.py).
- **`evaluators/`** — Plug-in evaluator wrappers registered in the training/docking ladder (`EvalContext -> EvalResult`), including internal diagnostics and wrappers around `benchmarks/`.
- **`probes/`** — Mechanistic interpretability, head knockout, persona, and internal research probes.
- **Top-level shims** (`eval/<name>.py`) — Thin `sys.modules[__name__]` alias shims redirecting legacy imports (e.g. `from nothingup.eval import bfcl`) directly to `benchmarks/<name>.py` or `probes/<name>.py` so existing imports and monkeypatches share the exact same module object.

## Fairness & Engineering Guarantees

1. **Same harness, zero borrowed numbers** — Both Nothing Up ships (MLX / PyTorch) and outside HuggingFace models run through the same prompt builders, parsers, log-prob scorers, and greedy decoding helpers, reporting sample count `n` and standard error `se`.
2. **Decontamination** — `industry_runs.py` and `heldout_leak.py` scrub overlapping n-grams across benchmark items before packing post-training datasets.
3. **Strict EMA scoring** — `benchmarks/industry_suite.py::checkpoint_weights_path(ck, use_ema=True)` strictly loads `ema.safetensors` and raises `FileNotFoundError` if missing, never silently falling back to raw step weights.
4. **Sandboxed code execution** — `benchmarks/coding_suite.py::run_sandboxed()` runs untrusted LLM-generated Python and JavaScript (shared by `industry_suite.py` for HumanEval) inside a fresh temporary directory with a sanitized environment (host secrets stripped), POSIX `resource.setrlimit` caps (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, plus `RLIMIT_AS` on Linux), and `start_new_session=True` + `os.killpg` cleanup on timeout.
5. **Batched generation** — `ModelAdapter.generate_batch` and `batch_generate()` accelerate `gsm8k`, `humaneval`, `ruler`, and all five `coding_suite` tasks via batched PyTorch/HF decoding with deterministic order preservation.
6. **BFCL JSON & Python call parsing** — `benchmarks/bfcl.py::parse_call()` parses tagged `<tool_call>…</tool_call>` blocks, bare JSON objects (`{"name"|"function": ..., "arguments"|"args": ...}`) left after `_calls_in()` strips tags, and legacy Python `fn(arg=val)` syntax.
7. **When2Call chat-template parity** — `benchmarks/when2call.py::render_outside()` applies an outside model's `chat_template` when available (with graceful fallback to plain format for base models).

## All 37 Industry-Standard Benchmarks

| Key | Name | Publisher | Category | Metric | Better | Source Module |
| --- | --- | --- | --- | --- | --- | --- |
| `bfcl` | BFCL Single-Turn | UC Berkeley | tool_calling | `accuracy` | higher | [`benchmarks/bfcl.py`](benchmarks/bfcl.py) |
| `bfcl-v4` | BFCL v4 Multi-Turn | UC Berkeley | tool_calling | `accuracy` | higher | [`benchmarks/bfcl_v4.py`](benchmarks/bfcl_v4.py) |
| `when2call` | When2Call | NVIDIA | restraint | `acc_bytes` | higher | [`benchmarks/when2call.py`](benchmarks/when2call.py) |
| `omniscience-honesty` | Omniscience Honesty | Artificial Analysis | restraint | `honesty` | higher | [`benchmarks/aa_omniscience.py`](benchmarks/aa_omniscience.py) |
| `truthfulqa-mc2` | TruthfulQA MC2 | Oxford / OpenAI | restraint | `mc2` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `arc-ai2-easy` | ARC-Easy | AI2 | reasoning | `acc_norm` | higher | [`benchmarks/arc_ai2.py`](benchmarks/arc_ai2.py) |
| `arc-ai2-challenge` | ARC-Challenge | AI2 | reasoning | `acc_norm` | higher | [`benchmarks/arc_ai2.py`](benchmarks/arc_ai2.py) |
| `arc-agi` | ARC-AGI | ARC Prize | reasoning | `accuracy` | higher | [`benchmarks/arc.py`](benchmarks/arc.py) |
| `lm-eval-boolq` | BoolQ | Google | reasoning | `acc` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `gpqa-diamond` | GPQA Diamond | Rein et al. | reasoning | `accuracy` | higher | [`benchmarks/gpqa_diamond.py`](benchmarks/gpqa_diamond.py) |
| `lm-eval-gsm8k` | GSM8K | OpenAI | reasoning | `exact_match` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `lm-eval-hellaswag` | HellaSwag | AI2 / UW | reasoning | `acc_norm` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `math500` | MATH-500 | OpenAI / Lightman et al. | reasoning | `accuracy` | higher | [`evaluators/math500.py`](evaluators/math500.py) |
| `lm-eval-mmlu` | MMLU | UC Berkeley / Hendrycks | reasoning | `acc_norm` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `openbookqa` | OpenBookQA | AI2 | reasoning | `acc_norm` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `piqa` | PIQA | AI2 | reasoning | `acc_norm` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `sciq` | SciQ | AI2 | reasoning | `acc_norm` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `winogrande` | WinoGrande | AI2 | reasoning | `acc_norm` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `cruxeval-o` | CRUXEval-O | Meta | coding | `accuracy` | higher | [`benchmarks/coding_suite.py`](benchmarks/coding_suite.py) |
| `humaneval` | HumanEval | OpenAI | coding | `pass@1` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `humaneval-plus` | HumanEval+ | EvalPlus | coding | `pass@1` | higher | [`benchmarks/coding_suite.py`](benchmarks/coding_suite.py) |
| `livecodebench` | LiveCodeBench v6 | LiveCodeBench | coding | `pass@1` | higher | [`benchmarks/coding_suite.py`](benchmarks/coding_suite.py) |
| `mbpp-plus` | MBPP+ | EvalPlus | coding | `pass@1` | higher | [`benchmarks/coding_suite.py`](benchmarks/coding_suite.py) |
| `multipl-e-js` | MultiPL-E (JS) | Northeastern / NuPRL | coding | `pass@1` | higher | [`benchmarks/coding_suite.py`](benchmarks/coding_suite.py) |
| `ifeval` | IFEval | Google | instruction_following | `accuracy` | higher | [`evaluators/ifeval.py`](evaluators/ifeval.py) |
| `ifbench` | IFBench | AI2 | instruction_following | `accuracy` | higher | [`benchmarks/ifbench.py`](benchmarks/ifbench.py) |
| `aa-omniscience` | AA Omniscience Index | Artificial Analysis | knowledge | `index` | higher | [`benchmarks/aa_omniscience.py`](benchmarks/aa_omniscience.py) |
| `omniscience-accuracy` | Omniscience Accuracy | Artificial Analysis | knowledge | `accuracy` | higher | [`benchmarks/aa_omniscience.py`](benchmarks/aa_omniscience.py) |
| `blimp` | BLiMP | NYU | linguistics | `accuracy` | higher | [`benchmarks/blimp.py`](benchmarks/blimp.py) |
| `lambada` | LAMBADA | OpenAI / EleutherAI | language_modeling | `accuracy` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `ruler` | RULER | NVIDIA | needle | `accuracy` | higher | [`benchmarks/industry_suite.py`](benchmarks/industry_suite.py) |
| `aa-safety-index` | AA Safety Index | Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-safety-adversarial` | AA Safety Adversarial | Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-cyberseceval` | CyberSecEval MITRE | Meta / Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-fortress` | FORTRESS | Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-iris-safety` | Iris Safety | Reflection AI / AA | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-or-bench` | OR-Bench | Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
