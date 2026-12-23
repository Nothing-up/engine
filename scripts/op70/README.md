# Operation 7–0 Tooling Archive (`nothingup-engine/scripts/op70/`)

Version-controlled archive of the scripts that generated, souped, quantized, evaluated, and synced the **Ned Kelly 100M (Operation 7–0)** champion checkpoint.

> **Press Embargo:** Public Hugging Face uploads remain strictly embargoed until **2027-01-06**. These scripts are local/archive tooling only and never push weights to Hugging Face or restart `thorp-coordinator`.

## Champion Provenance

| Property | Value |
|---|---|
| **Checkpoint** | `soup_s6_32_s8s800_68` (`0.32 × Stage 6 SFT Bridge v10 s266 + 0.68 × Stage 8 RLVR v8 Op 7–0 s800`) |
| **SHA-256** | `32e81ee7ae428081191c1099aab04b9734c0ef7e7c9786ec329d86aa243c02ec` |
| **Postgres Variant** | `nothing-up/ned-kelly-100m@c20:op70-soup` (`step = 800`) |
| **WebGPU Q4 Bundle** | `64.80 MB` (`64,796,112` bytes, `mean_kl = 0.111`, `crisis_ok = True`) |
| **Queensberry Record** | **9W – 0D – 0L** across all 9 Harbour Bouts (**36/45 round wins**) |
| **Azure Archive** | `az://thorp-shards/checkpoints/op70-champion-s6_32_s8s800_68/` |

## Scripts

Mirrored verbatim from `charter-v6/`:

- **`v10_sweep_generators.py`** — Decontaminated Operation 7–0 data generators for Stage 6 SFT Bridge v10, Stage 7 KL-DPO v9, and Stage 8 Dr.GRPO RLVR v8.
- **`wise_ft_soup.py`** — Linear WiSE-FT / TIES model souping (`soup`), idempotent alpha-grid builder (`grid`), and deterministic Pareto checkpoint selector (`rank`) covering all 9 Harbour Bouts and 10 Flagship Release-Gate Lanterns.
- **`optimize_webgpu_q4.py`** — Sensitivity-guided mixed-group `f16`-scale `Q4_0` WebGPU exporter keeping total bundle size `<= 68.0 MB` while preserving greedy sanity prompts and crisis safety margins.
- **`sync_op70_flagship_data.py`** — Deterministic sync script reading SHA-256 dock receipts, the WebGPU Q4 report, and optional HF parity JSON to idempotently update Postgres (`fleet.model_variants`, `fleet.scores`), `ned-kelly-checkpoints.json` (fail-closed with `--strict-all-42`), and `flagship-claims.json` (preserving all 9 keyed claims validated by `check-flagship-claims.mjs`).

## Execution

Run the canonical copies from the repository root (with `nothingup-engine/.venv/bin/python`), e.g.:

```bash
nothingup-engine/.venv/bin/python charter-v6/sync_op70_flagship_data.py --dry-run
nothingup-engine/.venv/bin/python charter-v6/wise_ft_soup.py rank --candidate op70=charter-v6/reports/op70-champion-s6_32_s8s800_68-certified
```
