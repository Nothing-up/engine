# `src/nothingup/eval/` — Evaluation Harness & Benchmarks

Every public score on Nothing Up's leaderboard is produced directly by the code in this directory — never copied from rival lab blog posts.

## Folder Architecture

- **`benchmarks/`** — Canonical implementations of all 59 industry-standard benchmarks, flagship gates, shared infrastructure, and the single source-of-truth [`benchmarks/registry.py`](benchmarks/registry.py):
  - [`benchmarks/common.py`](benchmarks/common.py) — Shared atomic HF/URL downloads with optional SHA-256 verification, JSONL/Parquet readers, deterministic sampling, and binomial proportion/SE helpers.
  - [`benchmarks/adapters.py`](benchmarks/adapters.py) — Unified `ModelAdapter` dataclass, strict EMA weight resolution, batched generation (`batch_generate`, `batch_generate_chat`), batched next-token matching (`batch_exact_next_match`), shared-prefix grouping, and Thorp MLX/PyTorch + HuggingFace loaders.
  - [`benchmarks/receipts.py`](benchmarks/receipts.py) — Integrity-signed per-item `EvalReceipt` read/write (`receipt_sha256`) and paired exact two-sided McNemar checkpoint comparison (`compare_receipts`).
  - [`benchmarks/dock.py`](benchmarks/dock.py) — Unified resumable CLI (`python -m nothingup.eval.benchmarks.dock`) supporting presets (`mcp-gate`, `fast`, `bucket1`, `bucket2`, `coding`, `safety`, `external-new`, `graphwalks`, `long-context`, `liquid-350m`, `liquid-350m-speed`, `liquid-350m-retrieval`, `all-37`, `all`), `--full`/`--limit`, strict `--ema`, and receipt caching/resumption.
- **`evaluators/`** — Plug-in evaluator wrappers registered in the training/docking ladder (`EvalContext -> EvalResult`), including internal diagnostics and wrappers around `benchmarks/`.
- **`probes/`** — Mechanistic interpretability, head knockout, persona, and internal research probes.
- **Top-level shims** (`eval/<name>.py`) — Thin `sys.modules[__name__]` alias shims redirecting legacy imports (e.g. `from nothingup.eval import bfcl`) directly to `benchmarks/<name>.py` or `probes/<name>.py` so existing imports and monkeypatches share the exact same module object.

## Fairness & Engineering Guarantees

1. **Same harness, zero borrowed numbers** — Both Nothing Up ships (MLX / PyTorch) and outside HuggingFace models run through the same prompt builders, parsers, log-prob scorers, and greedy decoding helpers, reporting sample count `n` and standard error `se`.
2. **Decontamination** — `industry_runs.py` and `heldout_leak.py` scrub overlapping n-grams across benchmark items before packing post-training datasets.
3. **Strict EMA scoring** — `benchmarks/adapters.py::checkpoint_weights_path(ck, use_ema=True)` (re-exported by `benchmarks/industry_suite.py`) strictly loads `ema.safetensors` and raises `FileNotFoundError` if missing, never silently falling back to raw step weights.
4. **Sandboxed code execution** — `benchmarks/coding_suite.py::run_sandboxed()` runs untrusted LLM-generated Python and JavaScript (shared by `industry_suite.py` for HumanEval) inside a fresh temporary directory with a sanitized environment (host secrets stripped), POSIX `resource.setrlimit` caps (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, plus `RLIMIT_AS` on Linux), and `start_new_session=True` + `os.killpg` cleanup on timeout.
5. **Full batching & shared-prefix scoring** — `ModelAdapter` supports `generate_batch`, `generate_chat_batch`, and `exact_next_match_batch` across `gsm8k`, `math500`, `lambada`, `humaneval`, `ruler`, and all five `coding_suite` tasks with deterministic order preservation. `eval_mc` and `score_continuations` group identical prefixes in length-sorted batches to cut padding waste.
6. **Unified BFCL tool-call parsing & state-diff telemetry** — `benchmarks/bfcl.py::extract_calls()` (shared by both `bfcl.parse_call()` and `bfcl_v4.extract_tool_calls()`) strips `</think>`, reads tagged `<tool_call>…</tool_call>` blocks, markdown-fenced JSON, raw/embedded JSON objects/arrays via `json.JSONDecoder().raw_decode`, and safe Python AST calls. `bfcl_v4.py` attaches concise `state_diff` diagnostics on multi-turn failures and emits both `n` and `of` on every split.
7. **Portable safety judge & pinned datasets** — `benchmarks/aa_safety.py` pins PurpleLlama URLs to an explicit commit SHA (`PURPLELLAMA_COMMIT`), exposes `load_judge(model_id, backend="auto")` for both Apple Silicon MLX and CUDA/MPS/CPU PyTorch, and records `judge_model`, `judge_backend`, and `judge_prompt_sha256` on scored summaries.
8. **Signed receipts & exact McNemar diffing** — `benchmarks/receipts.py` writes canonical SHA-256-verified per-item JSON receipts and compares checkpoints with an exact two-sided binomial McNemar p-value (`math.comb`).
9. **When2Call chat-template parity** — `benchmarks/when2call.py::render_outside()` applies an outside model's `chat_template` when available (with graceful fallback to plain format for base models).

## Unified Docking CLI

```bash
python -m nothingup.eval.benchmarks.dock \
  --checkpoint <path> --ema --suite fast --limit 100 --receipts-dir ./eval_receipts
```

Use `--full` to run complete benchmark splits (`limit=None`), `--no-resume` to ignore cached receipts, or `--hf <repo_id>` for outside HuggingFace models.

## All 59 Industry-Standard Benchmarks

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
| `ruler-4k` | RULER 4K Stress (MK-NIAH + VT) | NVIDIA / Nothing Up | needle | `accuracy` | higher | [`benchmarks/ruler_long.py`](benchmarks/ruler_long.py) |
| `ruler-8k` | RULER 8K Stress (MK-NIAH + VT) | NVIDIA / Nothing Up | needle | `accuracy` | higher | [`benchmarks/ruler_long.py`](benchmarks/ruler_long.py) |
| `graphwalks-8k` | GraphWalks 8K (BFS + Parents) | OpenAI | needle | `f1` | higher | [`benchmarks/graphwalks.py`](benchmarks/graphwalks.py) |
| `graphwalks-16k` | GraphWalks 16K (BFS + Parents) | OpenAI | needle | `f1` | higher | [`benchmarks/graphwalks.py`](benchmarks/graphwalks.py) |
| `graphwalks-32k` | GraphWalks 32K (BFS + Parents) | OpenAI | needle | `f1` | higher | [`benchmarks/graphwalks.py`](benchmarks/graphwalks.py) |
| `graphwalks` | GraphWalks (<=128K BFS + Parents) | OpenAI | needle | `f1` | higher | [`benchmarks/graphwalks.py`](benchmarks/graphwalks.py) |
| `livemcpbench` | LiveMCPBench | ICIP / MCP | tool_calling | `accuracy` | higher | [`benchmarks/livemcpbench.py`](benchmarks/livemcpbench.py) |
| `bbh` | BIG-Bench Hard (BBH) | Google / Suzgun et al. | reasoning | `acc_norm` | higher | [`benchmarks/bbh_csqa.py`](benchmarks/bbh_csqa.py) |
| `commonsenseqa` | CommonsenseQA | TAU / AI2 | reasoning | `acc_norm` | higher | [`benchmarks/bbh_csqa.py`](benchmarks/bbh_csqa.py) |
| `jsonschemabench` | JSONSchemaBench | EPFL DLAB | extraction | `compliance` | higher | [`benchmarks/jsonschemabench.py`](benchmarks/jsonschemabench.py) |
| `simpleqa` | SimpleQA | OpenAI | knowledge | `accuracy` | higher | [`benchmarks/simpleqa.py`](benchmarks/simpleqa.py) |
| `aa-safety-index` | AA Safety Index | Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-safety-adversarial` | AA Safety Adversarial | Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-cyberseceval` | CyberSecEval MITRE | Meta / Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-fortress` | FORTRESS | Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-iris-safety` | Iris Safety | Reflection AI / AA | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `aa-or-bench` | OR-Bench | Artificial Analysis | safety | `score` | higher | [`benchmarks/aa_safety.py`](benchmarks/aa_safety.py) |
| `bfcl-v3` | BFCL v3 Single+Multi-Turn | UC Berkeley | tool_calling | `accuracy` | higher | [`benchmarks/bfcl_v4.py`](benchmarks/bfcl_v4.py) |
| `tau2-telecom` | τ²-Bench Telecom | Sierra Research | tool_calling | `pass@1` | higher | [`benchmarks/tau2_bench.py`](benchmarks/tau2_bench.py) |
| `tau2-retail` | τ²-Bench Retail | Sierra Research | tool_calling | `pass@1` | higher | [`benchmarks/tau2_bench.py`](benchmarks/tau2_bench.py) |
| `mmlu-pro` | MMLU-Pro | TIGER-Lab / UW | reasoning | `acc_norm` | higher | [`benchmarks/mmlu_pro.py`](benchmarks/mmlu_pro.py) |
| `multi-if` | Multi-IF (English 3-turn) | Meta | instruction_following | `prompt_strict` | higher | [`benchmarks/multi_if.py`](benchmarks/multi_if.py) |
| `casereportbench` | CaseReportBench | Zhang et al. (CHIL 2025) | extraction | `tsr` | higher | [`benchmarks/casereportbench.py`](benchmarks/casereportbench.py) |
| `inference-prefill` | Prefill Throughput (2K ctx) | Nothing Up / Device Suite | inference | `tok_s` | higher | [`benchmarks/inference_bench.py`](benchmarks/inference_bench.py) |
| `inference-decode` | Decode Throughput (2K ctx) | Nothing Up / Device Suite | inference | `tok_s` | higher | [`benchmarks/inference_bench.py`](benchmarks/inference_bench.py) |
| `inference-memory` | Peak Memory (2K ctx) | Nothing Up / Device Suite | inference | `mb` | lower | [`benchmarks/inference_bench.py`](benchmarks/inference_bench.py) |
| `nanobeir-en` | NanoBEIR English | Liquid AI / BEIR | retrieval | `ndcg@10` | higher | [`benchmarks/retrieval_en.py`](benchmarks/retrieval_en.py) |
| `mkqa-en` | MKQA English | Apple / MTEB | retrieval | `recall@20` | higher | [`benchmarks/retrieval_en.py`](benchmarks/retrieval_en.py) |
