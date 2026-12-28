# Post-333M Factory Upgrade Backlog: Principled LR Discovery, Scaling & Spike Recovery (Hargrave 1B+)

**Owner:** Justin / Nothing Up Engine  
**Target Window:** Immediately after Hargrave 333M bake-off locks the winning hull, before Hargrave `1B` (`3×` ladder step) begins.  
**Context:** During the Hargrave 333M Wave 1 LR micro-checks (`28 Dec 2026`), `LatentMoE` showed a `0.57`-nat spread across `[0.7×, 1.0×, 1.4×]` LR and `mHC + KDA` cleanly absorbed `1.4×` LR without gradient spikes (`grad_norm = 0.378`). Online "LR-free" wrappers (Prodigy, D-Adaptation, Mechanic) confound architecture bake-offs and fight Muon + AdamW hybrids, so our factory roadmap focuses on three high-ROI, scientifically clean upgrades that pair natively with `Muon + rms_match + μP + WSD + EMA`.

---

## 1. Five-Minute Exponential LR Range + `update_ratio` Probe (`lr_probe`)

**Goal:** Bracket the viable peak LR window for any new architecture in ~5 minutes (`~$0.05` on 1× RTX 5090) before running a 3-point micro-check or full voyage.

- **Module:** `src/nothingup/kernel/lr_probe.py` + CLI entry `thorp lr-probe <spec.yaml>`
- **Method:**
  1. Run `150–200` micro-steps on the target hull under the real `Muon + AdamW + FP8` execution profile, sweeping `lr_mult` log-linearly from `0.1×` to `5.0×` of the base spec LR.
  2. Track smoothed loss slope `d(loss)/d(log lr)`, `grad_norm`, and per-subsystem `update_ratio` (`||ΔW|| / ||W||` across `attn`, `mlp`, `moe_router`, `mhc_sinkhorn`, `deltanet_decay`, `embed`).
  3. Stop early if loss diverges (`> 3×` min smoothed loss) or `NaN` triggers.
- **Outputs (JSON receipt):**
  - `lr_steepest_slope`: LR where smoothed loss drops fastest.
  - `lr_update_ratio_sweet_spot`: LR where median hidden-layer `update_ratio` sits in `[1e-3, 3e-3]`.
  - `recommended_sweep`: automatic 3-point bracket `[0.7×, 1.0×, 1.4×]` centered on the probe estimate (preventing wasted sweeps on obviously under-stepped LRs like `0.7×` on `LatentMoE`).
  - `starved_or_hot_subsystems`: any subsystem whose `update_ratio` deviates `> 3×` from the trunk median.

---

## 2. Per-Subsystem LR Multipliers & Depth-Aware Scaling (`CompleteP`)

**Goal:** Guarantee zero-drift LR transfer across the `333M → 1B → 3B → 9B` `3×` scaling ladder even for heterogeneous hulls (`mHC`, `LatentMoE`, `GDN-2`, `PATH/FoX`).

- **Extend `deltanet_decay_lr_scale` pattern in `src/nothingup/kernel/train_torch.py` & `spec.py`:**
  - `optim.moe_router_lr_scale` (default `1.0`): decoupled LR multiplier for MoE gating routers (`router.weight`) already excluded from Muon.
  - `optim.mhc_lr_scale` (default `1.0`): decoupled LR multiplier for `mHC` Sinkhorn/hyper-connection routing weights (also align `mHC` projection dims to multiples of 16 where possible to lift FP8 coverage from `98.6%` → `100%`).
  - `optim.embed_lr_scale` / `optim.head_lr_scale`: explicit AdamW multipliers decoupled from Muon hidden matrices.
- **CompleteP Depth + Width Scaling (`model.mup` extension):**
  - Pair our existing width-invariant `Muon rms_match` + `mup_lr_scales` with depth-aware residual/LR scaling (`1 / L^alpha`, CompleteP) so deepening from `20L` (`333M`) → `28L–32L` (`1B`) → `40L+` (`3B`) preserves per-layer `update_ratio` without re-sweeping.

---

## 3. Dynamic Loss-Spike Rewind & LR Backoff (Production Safety Brake)

**Goal:** Protect multi-day `1B+` voyages from irreversible mid-run divergence without hand intervention (DeepSeek-V3 / Llama-3 production pattern).

- **Location:** `src/nothingup/kernel/train_torch.py` + `RunSpec.optim.spike_guard`
- **Trigger Conditions (configurable in spec, off by default for short bake-offs):**
  - Consecutive `NaN`/`Inf` steps (`>= 3`), OR
  - Smoothed `loss > rolling_ema_loss + 6 * rolling_std` sustained for `>= 8` steps (or `grad_norm > 10×` rolling median sustained for `>= 8` steps).
- **Automated Response:**
  1. Log structured `ALERT spike_backoff` event to Postgres (`fleet.metrics` + `fleet.run_artifacts`).
  2. Reload the last verified local/cloud checkpoint (`step - K`) and skip the offending batch window (`+1` step cursor advance, logged in provenance).
  3. Trim active `lr_scale` by `0.85×` (capped at max `3` automatic backoffs per voyage before halting cleanly for human review).

---

## 4. Companion CUDA Image Hygiene (Next `Dockerfile.cuda` Rebuild)

- Add `pyarrow>=18.0` to `[dependency-groups] cloud` in `pyproject.toml` so `blimp` parquet loading runs natively on remote Vast boxes without falling back to local Mac evaluation.
