# Nothing Up Engine (`nothingup`)

Open MLX & PyTorch training, evaluation, and unified Factory API engine for [Nothing Up](https://nothingup.org).

`nothingup` is the single backend engine that powers:
- **Web Factory** (`nothingup.org`)
- **Desktop App** (macOS Apple Silicon MLX + Windows/Linux CUDA/PyTorch via [Nothing-up/factory](https://github.com/Nothing-up/factory))
- **Terminal UI** (`nothingup tui` / `nothingup-tui` via [Nothing-up/factory](https://github.com/Nothing-up/factory))

Every client talks to the exact same `/api/factory/*` FastAPI/OpenAPI contract — backed by local SQLite (`factory.sqlite`) in standalone offline mode, or Postgres in cloud mode.

## Quickstart

```bash
# Clone & install (Apple Silicon Mac)
git clone https://github.com/Nothing-up/engine.git
cd engine
uv sync --group mac

# Or Windows / Linux with NVIDIA CUDA
uv sync --group cuda --group hf
```

## CLI (`nothingup` / `nup`)

```bash
# Inspect local Apple Silicon MLX or NVIDIA CUDA hardware ceiling
uv run nothingup hardware

# Run a 20-step local Ned Kelly 7M smoke train (records a local Passport)
uv run nothingup smoke --steps 20

# Start the unified Factory API server (used by Desktop & Web)
uv run nothingup serve --host 127.0.0.1 --port 8787 --local

# Plan a controlled multi-arm experiment
uv run nothingup experiment --axis hull --ship edith-70m --tokens 2B --cap-usd 5

# Preflight & prepare a local Hugging Face LoRA fine-tune
uv run nothingup finetune Qwen/Qwen2.5-0.5B --posture commercial --method lora

# Validate & save a declarative pipeline.yaml dataset
uv run nothingup pipeline lint my-pack.yaml
```

## Architecture

- `nothingup.kernel` — MLX & PyTorch pretraining, `RunSpec` schema (`run.schema.json`), HF LoRA/SFT runner, GRPO/PocketRL, quantisation.
- `nothingup.corpus` — cleaning, byte-BPE / SentencePiece tokenisers, canonical licence-audited JSONL & sharding.
- `nothingup.eval` — benchmark suites, hull comparison, held-out leak checks.
- `nothingup.viable` — `pipeline.yaml`, HF preflight & commercialisation tiers, local SQLite store (`local_desktop`), charter & spec composition.
- `nothingup.factory` — unified FastAPI server (`server.py`), cross-platform hardware & smoke runners (`hardware.py`, `smoke.py`), capability contract (`capabilities.py`), and `FactoryClient` (`client.py`).

## Licence

Apache-2.0 — see [LICENSE](LICENSE).
