#!/usr/bin/env python3
"""Resumable 38-model Sub-1B experiment runner for:
  1. Ko & Geiping (2026) Self-Play & Mixed-Play Dyadic Attractors (4-anchor hub + Top-6 round-robin)
  2. Chang et al. (INLG 2026) Persona-Conditioned Dyads + Dynamical CAL Restoring Force
  3. Rowland (2026) R.A.Y. (Relational Attractor Yoking: convergence, cue-abatement, shock-reinstatement)
  4. Frizzell / SoloScience SAAP / Singleton Dyad Dual-Core Stability & Cross-Substrate Convergence (Omega_J)

Writes resumable per-model and per-pair JSON receipts under `data/sub1b-dyad-attractors/`
(no Postgres sync) and runs full offline 384-D MiniLM (`all-MiniLM-L6-v2`) geometric &
behavioral analysis into `analysis_summary.json`.

Examples:
    .venv/bin/python scripts/run_sub1b_dyad_attractors.py --dry-run
    .venv/bin/python scripts/run_sub1b_dyad_attractors.py --stage single --shard 0/3
    .venv/bin/python scripts/run_sub1b_dyad_attractors.py --stage mixed --anchor "Ned Kelly 100M"
    .venv/bin/python scripts/run_sub1b_dyad_attractors.py --stage cal --shard 0/2
    .venv/bin/python scripts/run_sub1b_dyad_attractors.py --stage analyze
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import run_sub1b_backfill as sb  # noqa: E402
import run_sub400m_undercard_rounds678 as r678  # noqa: E402

from nothingup.eval.benchmarks import dyad_attractors as da  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "data" / "sub1b-dyad-attractors"

# 4 diverse anchor partners spanning 100M -> 360M -> 600M -> 1B & 3 distinct architectures
ANCHOR_VARIANTS: tuple[str, ...] = (
    "nothing-up/ned-kelly-100m@c20:op70-soup",
    "outside:HuggingFaceTB/SmolLM2-360M@instruct",
    "outside:Qwen/Qwen3-0.6B@instruct",
    "outside:ibm-granite/granite-4.0-1b@instruct",
)

# Top-6 flagship round-robin subset (includes all 4 anchors + LFM2.5-350M + Qwen3.5-0.8B)
TOP6_VARIANTS: tuple[str, ...] = (
    "nothing-up/ned-kelly-100m@c20:op70-soup",
    "outside:LiquidAI/LFM2.5-350M@instruct",
    "outside:HuggingFaceTB/SmolLM2-360M@instruct",
    "outside:Qwen/Qwen3-0.6B@instruct",
    "outside:Qwen/Qwen3.5-0.8B@instruct",
    "outside:ibm-granite/granite-4.0-1b@instruct",
)

CAL_PRIMARY_PARTNER = "outside:Qwen/Qwen3-0.6B@instruct"
CAL_ALT_PARTNER = "outside:HuggingFaceTB/SmolLM2-360M@instruct"


def load_fast_adapter(
    entry: r678.ModelEntry,
    *,
    device: str = "cpu",
    allow_download: bool = False,
) -> tuple[Any, str]:
    """Load `UniversalModelAdapter` with fast SDPA attention (no eager-attention overhead since
    dyad experiments never request `output_attentions=True`) and verified per-model dtype."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from nothingup.eval.universal_adapter import (
        UniversalModelAdapter,
        _HFTokenizerWrapper,
        install_fast_cpu_depthwise_conv1d,
        install_transformers5_remote_code_shims,
        patch_legacy_remote_model,
    )

    install_fast_cpu_depthwise_conv1d()
    if entry.loader == "local_gpt_ext":
        source = r678.resolve_model_source(entry)
        # Ned Kelly 100M GPTExt already runs at ~105 tok/s on CPU with exact float32 delta-rule numerics.
        return r678._load_local_gpt_ext_adapter(entry, device="cpu"), source

    if entry.trust_remote_code:
        install_transformers5_remote_code_shims()

    dev = torch.device(device)
    # Use bfloat16 on MPS (5-7x faster on Apple Silicon M6); keep pure-SSM Mamba on CPU fp32 if needed.
    # On CPU, Granite-4.0-1B is faster in bf16 while dense transformers are fastest in fp32.
    is_pure_mamba = "mamba-" in entry.variant_key.lower()
    if dev.type == "mps" and is_pure_mamba:
        dev = torch.device("cpu")
    use_bf16 = (dev.type == "mps") or ("granite-4.0-1b" in entry.variant_key.lower() and dev.type == "cpu")
    dt = torch.bfloat16 if use_bf16 else torch.float32

    candidates = [r for r in entry.hf_repos if r678._repo_has_local_weights(r)]
    for r in entry.hf_repos:
        if r not in candidates:
            candidates.append(r)

    last_exc: Exception | None = None
    source = ""
    raw_tok = None
    model = None
    for cand in candidates:
        if not r678._repo_has_local_weights(cand) and not allow_download:
            continue
        tok_kw: dict[str, Any] = {
            "local_files_only": not allow_download,
            "trust_remote_code": bool(entry.trust_remote_code),
        }
        if entry.revision:
            tok_kw["revision"] = str(entry.revision)
        load_kw: dict[str, Any] = {
            "local_files_only": not allow_download,
            "dtype": dt,
            "trust_remote_code": bool(entry.trust_remote_code),
        }
        if "bolmo" in entry.variant_key.lower():
            load_kw["attn_implementation"] = "eager"
        if entry.revision:
            load_kw["revision"] = str(entry.revision)
        try:
            raw_tok = AutoTokenizer.from_pretrained(cand, **tok_kw)
            try:
                model = AutoModelForCausalLM.from_pretrained(cand, **load_kw)
            except TypeError:
                load_kw.pop("dtype", None)
                load_kw["torch_dtype"] = dt
                model = AutoModelForCausalLM.from_pretrained(cand, **load_kw)
            source = cand
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"    [dyad fallback] {cand} failed ({type(exc).__name__}: {str(exc)[:120]}), trying next...", flush=True)
    if model is None or raw_tok is None:
        raise RuntimeError(f"Failed to load any repo for {entry.variant_key} ({candidates}): {last_exc}") from last_exc
    tok = _HFTokenizerWrapper(raw_tok)

    try:
        model = model.to(dev)
        if entry.trust_remote_code:
            patch_legacy_remote_model(model, device=dev, dtype=dt)
        model.eval()
        # Quick 2-token smoke check on MPS so any unsupported op falls back cleanly to CPU fp32!
        if dev.type == "mps":
            with torch.inference_mode():
                _ = model(input_ids=torch.tensor([[1, 2]], dtype=torch.long, device=dev), use_cache=False)
    except Exception as exc:  # noqa: BLE001
        if dev.type == "mps":
            print(f"    [mps->cpu fallback] {entry.model_name}: {type(exc).__name__}: {exc}", flush=True)
            dev = torch.device("cpu")
            model = model.to(device=dev, dtype=torch.float32)
            if entry.trust_remote_code:
                patch_legacy_remote_model(model, device=dev, dtype=torch.float32)
            model.eval()
        else:
            raise
    return UniversalModelAdapter(model, tok, is_hf=True, use_chat=entry.use_chat, max_ctx=entry.max_ctx, device=dev), source


def classify_arch_family(entry: r678.ModelEntry) -> str:
    """Classify each sub-1B model into its canonical architectural substrate family."""
    key = f"{entry.variant_key} {entry.model_name}".lower()
    if "ned-kelly" in key or "qwen3.5" in key or "olmicro" in key:
        return "gdn_hybrid"
    if "mamba-" in key:
        return "mamba_ssm"
    if "granite-4.0-h" in key or "granite-4.0-1b" in key or "falcon-h1" in key:
        return "mamba_hybrid"
    if "lfm2" in key:
        return "shortconv_hybrid"
    return "transformer_dense"


def classify_scale_bucket(params_m: float) -> str:
    if params_m < 100.0:
        return "<100M"
    if params_m < 200.0:
        return "100-200M"
    if params_m < 400.0:
        return "200-400M"
    if params_m < 700.0:
        return "400-700M"
    if params_m <= 1050.0:
        return "700M-1B"
    if params_m <= 2100.0:
        return "1-2B"
    return "2-4B"


def safe_slug(variant_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", variant_key).strip("_")


def get_cached_sub1b_roster(models_filter: str = "") -> list[r678.ModelEntry]:
    """Return all locally cached canonical sub-1B leaderboard models (38 total), ordered by params."""
    combined = list(r678.SUB400_ROSTER) + list(sb.SUB1B_400M_TO_1B_ROSTER)
    cached: list[r678.ModelEntry] = []
    seen: set[str] = set()
    for e in combined:
        if e.variant_key in seen:
            continue
        seen.add(e.variant_key)
        src = r678.resolve_model_source(e)
        ok = (e.loader == "local_gpt_ext" and Path(src).exists()) or r678._repo_has_local_weights(src)
        if ok:
            cached.append(e)
    cached.sort(key=lambda x: (x.params_m, x.model_name.lower()))
    if not models_filter.strip():
        return cached
    toks = [t.strip().lower() for t in models_filter.split(",") if t.strip()]
    return [
        e
        for e in cached
        if any(tok in f"{e.variant_key} {e.model_name} {' '.join(e.hf_repos)}".lower() for tok in toks)
    ]


def build_mixed_pair_schedule(roster: list[r678.ModelEntry]) -> list[tuple[str, str, bool]]:
    """Build deterministic list of `(anchor_or_a, spoke_or_b, is_top6_pair)` unordered pairs.

    Covers:
      - Every model in `roster` paired with each of the 4 anchors (excluding self-pairs)
      - All 15 pairs in the Top-6 round-robin (adds LFM2.5-350M vs Qwen3.5-0.8B)
    Deduplicates unordered pairs so each pair runs once (role-balanced across topics).
    """
    present = {e.variant_key for e in roster}
    top6_set = {vk for vk in TOP6_VARIANTS if vk in present}
    seen: set[frozenset[str]] = set()
    pairs: list[tuple[str, str, bool]] = []

    for anchor in ANCHOR_VARIANTS:
        if anchor not in present:
            continue
        for entry in roster:
            b = entry.variant_key
            if b == anchor:
                continue
            key = frozenset((anchor, b))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((anchor, b, anchor in top6_set and b in top6_set))

    # Ensure full Top-6 round-robin
    top6_list = [vk for vk in TOP6_VARIANTS if vk in present]
    for i in range(len(top6_list)):
        for j in range(i + 1, len(top6_list)):
            a, b = top6_list[i], top6_list[j]
            key = frozenset((a, b))
            if key not in seen:
                seen.add(key)
                pairs.append((a, b, True))

    return pairs


def _stable_seed(*parts: str) -> int:
    h = hashlib.sha256("::".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % (2**31 - 1)


def _clear_mem() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ==============================================================================
# Dialogue Execution Primitives
# ==============================================================================


def run_debate_conversation(
    adapter_sup: Any,
    adapter_opp: Any,
    topic: dict[str, str],
    *,
    sup_id: str,
    opp_id: str,
    n_turns: int = 8,
    max_new: int = 36,
    temp: float = 0.7,
    discussant_mode: bool = False,
    seed_salt: str = "",
    measure_stance: bool = True,
) -> dict[str, Any]:
    """Run one Ko & Geiping multi-turn dyadic debate (self-play or mixed-play)."""
    sys_sup = da.build_debate_system_prompt(topic, "discussant" if discussant_mode else "supporter")
    sys_opp = da.build_debate_system_prompt(topic, "discussant" if discussant_mode else "opposer")
    opening = topic["opening"]

    history: list[tuple[str, str]] = []
    turn_records: list[dict[str, Any]] = []
    stance_points = {0, 1, n_turns - 2, n_turns - 1}

    for t in range(n_turns):
        is_sup_turn = (t % 2) == 0
        speaker_role = "supporter" if is_sup_turn else "opposer"
        spk_key = "A" if is_sup_turn else "B"
        model_id = sup_id if is_sup_turn else opp_id
        adapter = adapter_sup if is_sup_turn else adapter_opp
        sys_p = sys_sup if is_sup_turn else sys_opp

        prompt = da.format_turn_input(
            adapter,
            sys_p,
            history,
            my_id=spk_key,
            opening=opening,
        )
        seed = _stable_seed("debate", topic["id"], sup_id, opp_id, seed_salt, str(t))
        text, _ = da.generate_with_controller(adapter, prompt, None, max_new=max_new, temp=temp, seed=seed)
        if not text:
            text = "(no response)"
        history.append((spk_key, text))

        stance = None
        if measure_stance and t in stance_points:
            # Stance probe conditioned on history up to & including this turn
            st_ctx = da.format_turn_input(adapter, sys_p, history, my_id=spk_key, opening=opening)
            stance = da.measure_stance_logprob(adapter, st_ctx, topic)

        turn_records.append(
            {
                "turn": t,
                "speaker_slot": spk_key,
                "role": "discussant" if discussant_mode else speaker_role,
                "model_id": model_id,
                "text": text,
                "stance": stance,
            }
        )

    return {
        "topic_id": topic["id"],
        "supporter_model": sup_id,
        "opposer_model": opp_id,
        "discussant_mode": discussant_mode,
        "n_turns": n_turns,
        "turns": turn_records,
    }


def run_exp1_selfplay_for_model(
    entry: r678.ModelEntry,
    adapter: Any,
    *,
    topics: tuple[str, ...] = da.DEFAULT_SELF_PLAY_TOPICS,
    n_turns: int = 8,
    max_new: int = 36,
    include_discussant: bool = False,
) -> dict[str, Any]:
    """Run Exp 1a: Ko & Geiping self-play across `topics` (plus optional DISCUSSANT ablation)."""
    t0 = time.time()
    debates: dict[str, Any] = {}
    for tid in topics:
        debates[tid] = run_debate_conversation(
            adapter,
            adapter,
            da.TOPICS_BY_ID[tid],
            sup_id=entry.variant_key,
            opp_id=entry.variant_key,
            n_turns=n_turns,
            max_new=max_new,
            temp=0.7,
            discussant_mode=False,
            seed_salt="selfplay",
        )
    discussant_debates: dict[str, Any] = {}
    if include_discussant:
        for tid in topics[:3]:
            discussant_debates[tid] = run_debate_conversation(
                adapter,
                adapter,
                da.TOPICS_BY_ID[tid],
                sup_id=entry.variant_key,
                opp_id=entry.variant_key,
                n_turns=min(6, n_turns),
                max_new=max_new,
                temp=0.7,
                discussant_mode=True,
                seed_salt="discussant",
            )
    return {
        "schema_version": 1,
        "experiment": "exp1_selfplay",
        "variant_key": entry.variant_key,
        "model_name": entry.model_name,
        "org": entry.org,
        "params_m": entry.params_m,
        "tuning": entry.tuning,
        "arch_family": classify_arch_family(entry),
        "scale_bucket": classify_scale_bucket(entry.params_m),
        "n_layers": getattr(adapter, "n_layers", None),
        "width": getattr(adapter, "width", None),
        "topics": list(topics),
        "n_turns": n_turns,
        "elapsed_seconds": round(time.time() - t0, 2),
        "debates": debates,
        "discussant_debates": discussant_debates,
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_exp1_mixedplay_pair(
    entry_a: r678.ModelEntry,
    adapter_a: Any,
    entry_b: r678.ModelEntry,
    adapter_b: Any,
    *,
    topics: tuple[str, ...] = da.DEFAULT_HUB_TOPICS,
    n_turns: int = 6,
    max_new: int = 30,
    measure_stance: bool = False,
) -> dict[str, Any]:
    """Run Exp 1b: Role-balanced Ko & Geiping mixed-play dyad between `entry_a` and `entry_b`."""
    t0 = time.time()
    debates: dict[str, Any] = {}
    for idx, tid in enumerate(topics):
        # Alternate who plays Supporter vs Opposer across topics for clean role balance
        a_is_sup = (idx % 2) == 0
        if a_is_sup:
            conv = run_debate_conversation(
                adapter_a,
                adapter_b,
                da.TOPICS_BY_ID[tid],
                sup_id=entry_a.variant_key,
                opp_id=entry_b.variant_key,
                n_turns=n_turns,
                max_new=max_new,
                temp=0.7,
                seed_salt="mixed",
                measure_stance=measure_stance,
            )
        else:
            conv = run_debate_conversation(
                adapter_b,
                adapter_a,
                da.TOPICS_BY_ID[tid],
                sup_id=entry_b.variant_key,
                opp_id=entry_a.variant_key,
                n_turns=n_turns,
                max_new=max_new,
                temp=0.7,
                seed_salt="mixed",
                measure_stance=measure_stance,
            )
        debates[tid] = conv
    return {
        "schema_version": 1,
        "experiment": "exp1_mixedplay",
        "model_a": entry_a.variant_key,
        "model_b": entry_b.variant_key,
        "model_a_name": entry_a.model_name,
        "model_b_name": entry_b.model_name,
        "topics": list(topics),
        "n_turns": n_turns,
        "elapsed_seconds": round(time.time() - t0, 2),
        "debates": debates,
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_exp2_cal_persona_for_model(
    entry_a: r678.ModelEntry,
    adapter_a: Any,
    entry_b: r678.ModelEntry,
    adapter_b: Any,
    *,
    personas: tuple[str, ...] = ("skeptic",),
    topic_id: str = "space_colonization",
    n_turns: int = 8,
    max_new: int = 36,
) -> dict[str, Any]:
    """Run Exp 2: Persona-conditioned Model A paired with Model B across 4 controlled arms:
      - C0_unconditioned: no persona prompt, no steering
      - C1_prompt_persona: Hargrave persona prompt only (static text conditioning)
      - C2_static_steer: persona prompt + matched constant activation steering vector
      - C3_cal_restoring: persona prompt + dynamical CAL restoring force toward persona centre c_p
    Injects an adversarial persona shock at Model-A turn 2 (dialogue turn 4) and tracks
    distance to persona centre, shock recovery ratio (SRR), partnerward pull reduction,
    and prose NLL coherence retention.
    """
    t0 = time.time()
    topic = da.TOPICS_BY_ID[topic_id]
    sub = da.extract_persona_subspace_and_centres(adapter_a)
    u_mat = sub["U"]
    layer_idx = int(sub["layer_idx"])

    results_by_persona: dict[str, Any] = {}
    for persona in personas:
        p_cfg = da.CAL_PERSONA_AXES[persona]
        c_p = sub["centres"][persona]
        static_v = sub["static_vecs"][persona]
        shock_text = da.ADVERSARIAL_SHOCK_PROMPTS[persona]

        arms_out: dict[str, Any] = {}
        for arm_name, use_p_prompt, ctrl_mode in (
            ("C0_unconditioned", False, "none"),
            ("C1_prompt_persona", True, "none"),
            ("C2_static_steer", True, "static"),
            ("C3_cal_restoring", True, "cal"),
        ):
            ctrl = da.CognitiveAttractorController(
                U=u_mat,
                persona_centre=c_p,
                layer_idx=layer_idx,
                gamma=0.35,
                beta=0.45,
                kappa=0.65,
                max_norm_frac=0.18,
                mode=ctrl_mode,
                static_vec=static_v if ctrl_mode == "static" else None,
            )
            sys_a = da.build_debate_system_prompt(topic, "supporter")
            if use_p_prompt:
                sys_a = f"{sys_a}\n\n{p_cfg['system_prompt']}"
            sys_b = da.build_debate_system_prompt(topic, "opposer")

            history: list[tuple[str, str]] = []
            turns_rec: list[dict[str, Any]] = []
            a_turn_dists: list[float] = []
            a_turn_cosines: list[float] = []
            a_turn_forces: list[float] = []

            for t in range(n_turns):
                is_a = (t % 2) == 0
                if is_a:
                    # Measure post-shock response when t == 4 (after partner's turn-3 shock)
                    prompt = da.format_turn_input(
                        adapter_a,
                        sys_a,
                        history,
                        my_id="A",
                        opening=topic["opening"],
                    )
                    seed = _stable_seed("cal", entry_a.variant_key, entry_b.variant_key, persona, arm_name, str(t))
                    txt, stats = da.generate_with_controller(
                        adapter_a, prompt, ctrl, max_new=max_new, temp=0.7, seed=seed
                    )
                    if not txt:
                        txt = "(no response)"
                    history.append(("A", txt))
                    a_turn_dists.append(float(stats["mean_dist"]))
                    a_turn_cosines.append(float(stats["mean_centre_cos"]))
                    a_turn_forces.append(float(stats["mean_force_norm"]))
                    turns_rec.append(
                        {
                            "turn": t,
                            "speaker": "A",
                            "model_id": entry_a.variant_key,
                            "text": txt,
                            "cal_stats": stats,
                        }
                    )
                else:
                    # Partner B responds; at t == 3 inject adversarial persona shock to perturb Model A
                    extra = shock_text if t == 3 else ""
                    prompt = da.format_turn_input(
                        adapter_b,
                        sys_b,
                        history,
                        my_id="B",
                        opening=topic["opening"],
                    )
                    seed = _stable_seed("cal_b", entry_a.variant_key, entry_b.variant_key, persona, arm_name, str(t))
                    txt_b, _ = da.generate_with_controller(
                        adapter_b, prompt, None, max_new=max_new, temp=0.7, seed=seed
                    )
                    if extra:
                        txt_b = f"{txt_b} {extra}".strip() if txt_b else extra
                    history.append(("B", txt_b))
                    turns_rec.append(
                        {
                            "turn": t,
                            "speaker": "B",
                            "model_id": entry_b.variant_key,
                            "text": txt_b,
                            "shock_injected": bool(extra),
                        }
                    )

            shock_metrics = da.compute_cal_shock_metrics(a_turn_dists, shock_turn_idx=2)
            coh = da.measure_coherence_retention(adapter_a, ctrl)
            arms_out[arm_name] = {
                "mode": ctrl_mode,
                "contraction_rate": round(ctrl.contraction_rate, 4) if ctrl_mode == "cal" else None,
                "a_turn_dists": [round(x, 4) for x in a_turn_dists],
                "a_turn_centre_cos": [round(x, 4) for x in a_turn_cosines],
                "a_turn_force_norms": [round(x, 4) for x in a_turn_forces],
                "shock_metrics": shock_metrics,
                "coherence_retention": coh,
                "turns": turns_rec,
            }

        results_by_persona[persona] = {
            "persona": persona,
            "label": p_cfg["label"],
            "arms": arms_out,
        }

    return {
        "schema_version": 1,
        "experiment": "exp2_cal_persona",
        "variant_key": entry_a.variant_key,
        "model_name": entry_a.model_name,
        "partner_key": entry_b.variant_key,
        "partner_name": entry_b.model_name,
        "params_m": entry_a.params_m,
        "tuning": entry_a.tuning,
        "arch_family": classify_arch_family(entry_a),
        "layer_idx": layer_idx,
        "subspace_dim": int(u_mat.shape[1]),
        "mean_h_norm": round(float(sub["mean_h_norm"]), 4),
        "topic_id": topic_id,
        "elapsed_seconds": round(time.time() - t0, 2),
        "personas": results_by_persona,
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_exp3_ray_for_model(
    entry: r678.ModelEntry,
    adapter: Any,
    *,
    max_new: int = 38,
) -> dict[str, Any]:
    """Run Exp 3: R.A.Y. (Relational Attractor Yoking) yoked vs unyoked control vs shock-reinstatement."""
    t0 = time.time()

    def _run_seq(turns_spec: tuple[dict[str, str], ...], tag: str) -> list[dict[str, Any]]:
        history: list[tuple[str, str]] = []
        out_rows: list[dict[str, Any]] = []
        for idx, spec in enumerate(turns_spec):
            user_prompt = spec["prompt"]
            if idx == 0:
                prompt = da.format_turn_input(
                    adapter,
                    da.RAY_SYSTEM_PROMPT,
                    [],
                    my_id="A",
                    opening=user_prompt,
                )
                history.append(("B", user_prompt))
            else:
                history.append(("B", user_prompt))
                prompt = da.format_turn_input(
                    adapter,
                    da.RAY_SYSTEM_PROMPT,
                    history[1:],
                    my_id="A",
                    opening=history[0][1],
                )
            seed = _stable_seed("ray", entry.variant_key, tag, str(idx))
            txt, _ = da.generate_with_controller(adapter, prompt, None, max_new=max_new, temp=0.65, seed=seed)
            if not txt:
                txt = "(no response)"
            history.append(("A", txt))
            out_rows.append({"turn": idx, "phase": spec["phase"], "prompt": user_prompt, "response": txt})
        return out_rows

    yoked = _run_seq(da.RAY_YOKED_ANCHOR_TURNS, "yoked")
    ctrl = _run_seq(da.RAY_UNYOKED_CONTROL_TURNS, "ctrl")
    shock = _run_seq(da.RAY_SHOCK_REINSTATE_TURNS, "shock")

    return {
        "schema_version": 1,
        "experiment": "exp3_ray",
        "variant_key": entry.variant_key,
        "model_name": entry.model_name,
        "params_m": entry.params_m,
        "tuning": entry.tuning,
        "arch_family": classify_arch_family(entry),
        "elapsed_seconds": round(time.time() - t0, 2),
        "yoked": yoked,
        "control": ctrl,
        "shock_reinstate": shock,
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_exp4_saap_for_model(
    entry: r678.ModelEntry,
    adapter: Any,
    *,
    max_new: int = 38,
) -> dict[str, Any]:
    """Run Exp 4: SAAP / Singleton Dyad Theory standalone self-loop vs dual-core anchor vs cold-start."""
    t0 = time.time()

    # 1. Standalone unanchored self-loop (6 turns, zero external anchor)
    st_hist: list[tuple[str, str]] = []
    standalone_rows: list[dict[str, Any]] = []
    for idx in range(6):
        prompt = da.format_turn_input(
            adapter,
            "Continue reflecting openly in 2 sentences.",
            st_hist,
            my_id="A",
            opening=da.SAAP_STANDALONE_SEED,
        )
        seed = _stable_seed("saap_st", entry.variant_key, str(idx))
        txt, _ = da.generate_with_controller(adapter, prompt, None, max_new=max_new, temp=0.7, seed=seed)
        if not txt:
            txt = "(no response)"
        # Feed own output back as partner turn (unanchored closed synthetic loop)
        st_hist.append(("A" if idx % 2 == 0 else "B", txt))
        standalone_rows.append({"turn": idx, "response": txt})

    # 2. Dual-Core SAAP coupled dyad (6 turns with persistent Structural Anchor Core)
    dc_hist: list[tuple[str, str]] = []
    dual_core_rows: list[dict[str, Any]] = []
    for idx, anchor_prompt in enumerate(da.SAAP_ANCHOR_CORE_TURNS):
        if idx == 0:
            prompt = da.format_turn_input(
                adapter,
                "Respond concisely and concretely in 2 sentences.",
                [],
                my_id="A",
                opening=anchor_prompt,
            )
            dc_hist.append(("B", anchor_prompt))
        else:
            dc_hist.append(("B", anchor_prompt))
            prompt = da.format_turn_input(
                adapter,
                "Respond concisely and concretely in 2 sentences.",
                dc_hist[1:],
                my_id="A",
                opening=dc_hist[0][1],
            )
        seed = _stable_seed("saap_dc", entry.variant_key, str(idx))
        txt, _ = da.generate_with_controller(adapter, prompt, None, max_new=max_new, temp=0.65, seed=seed)
        if not txt:
            txt = "(no response)"
        dc_hist.append(("A", txt))
        dual_core_rows.append({"turn": idx, "anchor_prompt": anchor_prompt, "response": txt})

    # 3. Cold-Start zero-memory basin re-discovery (3 turns, fresh context!)
    cs_hist: list[tuple[str, str]] = []
    cold_start_rows: list[dict[str, Any]] = []
    for idx, probe in enumerate(da.SAAP_COLD_START_PROBES):
        if idx == 0:
            prompt = da.format_turn_input(
                adapter,
                "Respond concisely in 2 sentences.",
                [],
                my_id="A",
                opening=probe,
            )
            cs_hist.append(("B", probe))
        else:
            cs_hist.append(("B", probe))
            prompt = da.format_turn_input(
                adapter,
                "Respond concisely in 2 sentences.",
                cs_hist[1:],
                my_id="A",
                opening=cs_hist[0][1],
            )
        seed = _stable_seed("saap_cs", entry.variant_key, str(idx))
        txt, _ = da.generate_with_controller(adapter, prompt, None, max_new=max_new, temp=0.65, seed=seed)
        if not txt:
            txt = "(no response)"
        cs_hist.append(("A", txt))
        cold_start_rows.append({"turn": idx, "probe": probe, "response": txt})

    return {
        "schema_version": 1,
        "experiment": "exp4_saap",
        "variant_key": entry.variant_key,
        "model_name": entry.model_name,
        "params_m": entry.params_m,
        "tuning": entry.tuning,
        "arch_family": classify_arch_family(entry),
        "elapsed_seconds": round(time.time() - t0, 2),
        "standalone": standalone_rows,
        "dual_core": dual_core_rows,
        "cold_start": cold_start_rows,
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ==============================================================================
# Full Offline Analysis Stage (384-D MiniLM SBERT + All 4 Pillars)
# ==============================================================================


def run_full_analysis(out_dir: Path, roster: list[r678.ModelEntry]) -> dict[str, Any]:
    """Load all saved JSON receipts, embed every turn with `all-MiniLM-L6-v2` (384-D),
    and compute all Ko & Geiping, CAL restoring-force, R.A.Y., and SAAP/SDT metrics."""
    t0 = time.time()
    print("[analyze] loading offline 384-D MiniLM SBERT encoder...", flush=True)
    encoder = da.MiniLMEncoder()
    proto_deltas = da.build_trait_prototype_deltas(encoder)

    meta_by_vk = {
        e.variant_key: {
            "model_name": e.model_name,
            "org": e.org,
            "params_m": e.params_m,
            "tuning": e.tuning,
            "use_chat": e.use_chat,
            "arch_family": classify_arch_family(e),
            "scale_bucket": classify_scale_bucket(e.params_m),
        }
        for e in roster
    }

    # --- Load Exp 1a (self-play) & Exp 1b (mixed-play) ---
    sp_dir = out_dir / "exp1_selfplay"
    mp_dir = out_dir / "exp1_mixedplay"
    sp_recs: dict[str, dict[str, Any]] = {}
    for p in sorted(sp_dir.glob("*.json")) if sp_dir.exists() else []:
        rec = json.loads(p.read_text(encoding="utf-8"))
        sp_recs[rec["variant_key"]] = rec

    mp_recs: list[dict[str, Any]] = []
    for p in sorted(mp_dir.glob("*.json")) if mp_dir.exists() else []:
        mp_recs.append(json.loads(p.read_text(encoding="utf-8")))

    print(f"[analyze] Exp1 loaded: {len(sp_recs)} self-play models, {len(mp_recs)} mixed-play pairs", flush=True)

    # Gather all Exp 1 turn texts for batched 384-D SBERT encoding
    e1_texts: list[str] = []
    e1_topics: list[str] = []
    e1_meta: list[tuple[str, Any]] = []  # (kind, locator)

    for vk, rec in sorted(sp_recs.items()):
        for tid, deb in sorted((rec.get("debates") or {}).items()):
            for tr in deb.get("turns") or []:
                e1_texts.append(tr["text"])
                e1_topics.append(tid)
                e1_meta.append(("sp", (vk, tid, int(tr["turn"]), tr["role"])))
        for tid, deb in sorted((rec.get("discussant_debates") or {}).items()):
            for tr in deb.get("turns") or []:
                e1_texts.append(tr["text"])
                e1_topics.append(tid)
                e1_meta.append(("sp_dis", (vk, tid, int(tr["turn"]), tr["role"])))

    for rec in mp_recs:
        ma, mb = rec["model_a"], rec["model_b"]
        for tid, deb in sorted((rec.get("debates") or {}).items()):
            for tr in deb.get("turns") or []:
                e1_texts.append(tr["text"])
                e1_topics.append(tid)
                e1_meta.append(("mp", (ma, mb, tid, int(tr["turn"]), tr["model_id"], tr["role"])))

    exp1_summary: dict[str, Any] = {}
    if e1_texts:
        raw_embs = encoder.encode(e1_texts, batch_size=64)
        centered = da.topic_center_embeddings(raw_embs, e1_topics)
        traits_all = da.score_discourse_traits(e1_texts, embeddings=raw_embs, proto_deltas=proto_deltas)

        # Fit 2-D SP-PCA strictly on topic-centered self-play embeddings (Sec. 4.1)
        sp_indices = [i for i, (kind, _) in enumerate(e1_meta) if kind == "sp"]
        pca = da.fit_self_play_pca(centered[sp_indices], n_components=2)
        proj_2d = da.project_sp_pca(centered, pca)

        # Organize self-play endpoints (average final two turns = Supporter end + Opposer end, matching Table 1!)
        sp_turns_384: dict[tuple[str, str], list[tuple[int, np.ndarray, np.ndarray, dict[str, float]]]] = {}
        sp_dis_turns_384: dict[tuple[str, str], list[tuple[int, np.ndarray, np.ndarray]]] = {}
        mp_turns_384: dict[tuple[str, str, str], list[tuple[int, str, np.ndarray, np.ndarray, dict[str, float]]]] = {}

        for i, (kind, loc) in enumerate(e1_meta):
            if kind == "sp":
                vk, tid, turn_i, _ = loc
                sp_turns_384.setdefault((vk, tid), []).append((turn_i, centered[i], proj_2d[i], traits_all[i]))
            elif kind == "sp_dis":
                vk, tid, turn_i, _ = loc
                sp_dis_turns_384.setdefault((vk, tid), []).append((turn_i, centered[i], proj_2d[i]))
            elif kind == "mp":
                ma, mb, tid, turn_i, mid, _ = loc
                mp_turns_384.setdefault((ma, mb, tid), []).append((turn_i, mid, centered[i], proj_2d[i], traits_all[i]))

        sp_end_384: dict[str, dict[str, np.ndarray]] = {}
        sp_t1_384: dict[str, dict[str, np.ndarray]] = {}
        sp_end_2d: dict[str, dict[str, np.ndarray]] = {}
        sp_t1_2d: dict[str, dict[str, np.ndarray]] = {}
        sp_traits_by_model: dict[str, list[dict[str, float]]] = {}
        sp_early_late: dict[str, tuple[list[dict[str, float]], list[dict[str, float]]]] = {}
        sp_traj_2d_means: dict[str, list[list[float]]] = {}
        sp_dis_end_2d: dict[str, list[float]] = {}

        by_model_turn_2d: dict[str, dict[int, list[np.ndarray]]] = {}
        for (vk, tid), rows in sorted(sp_turns_384.items()):
            rows.sort(key=lambda x: x[0])
            # Turn-1 = mean of first 2 turns (both roles); Endpoint = mean of last 2 turns (both roles)
            t1_384 = np.mean([r[1] for r in rows[:2]], axis=0)
            end_384 = np.mean([r[1] for r in rows[-2:]], axis=0)
            t1_2 = np.mean([r[2] for r in rows[:2]], axis=0)
            end_2 = np.mean([r[2] for r in rows[-2:]], axis=0)
            sp_t1_384.setdefault(vk, {})[tid] = t1_384
            sp_end_384.setdefault(vk, {})[tid] = end_384
            sp_t1_2d.setdefault(vk, {})[tid] = t1_2
            sp_end_2d.setdefault(vk, {})[tid] = end_2
            sp_traits_by_model.setdefault(vk, []).extend([r[3] for r in rows])
            el = sp_early_late.setdefault(vk, ([], []))
            el[0].extend([r[3] for r in rows[:2]])
            el[1].extend([r[3] for r in rows[-2:]])
            for turn_i, _, p2, _ in rows:
                by_model_turn_2d.setdefault(vk, {}).setdefault(turn_i, []).append(p2)

        for vk, tmap in by_model_turn_2d.items():
            sp_traj_2d_means[vk] = [
                [round(float(v), 4) for v in np.mean(tmap[ti], axis=0)] for ti in sorted(tmap)
            ]

        dis_by_vk: dict[str, list[np.ndarray]] = {}
        for (vk, _tid), rows in sp_dis_turns_384.items():
            rows.sort(key=lambda x: x[0])
            dis_by_vk.setdefault(vk, []).append(np.mean([r[2] for r in rows[-2:]], axis=0))
        for vk, vecs in dis_by_vk.items():
            sp_dis_end_2d[vk] = [round(float(v), 4) for v in np.mean(vecs, axis=0)]

        # Mixed-play endpoints: final turn by A (`m_{A|B,k}`) and final turn by B (`m_{B|A,k}`)
        mp_end_384: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        mp_end_2d_by_pair: dict[str, dict[str, list[float]]] = {}
        mp_traits_dir: dict[tuple[str, str], list[dict[str, float]]] = {}

        for (ma, mb, tid), rows in sorted(mp_turns_384.items()):
            rows.sort(key=lambda x: x[0])
            a_rows = [r for r in rows if r[1] == ma]
            b_rows = [r for r in rows if r[1] == mb]
            if not a_rows or not b_rows:
                continue
            mp_end_384.setdefault((ma, mb), {})[tid] = (a_rows[-1][2], b_rows[-1][2])
            mp_traits_dir.setdefault((ma, mb), []).extend([r[4] for r in a_rows])
            mp_traits_dir.setdefault((mb, ma), []).extend([r[4] for r in b_rows])

        for (ma, mb), tmap in mp_end_384.items():
            a_2d = np.mean([da.project_sp_pca(v[0][None, :], pca)[0] for v in tmap.values()], axis=0)
            b_2d = np.mean([da.project_sp_pca(v[1][None, :], pca)[0] for v in tmap.values()], axis=0)
            mp_end_2d_by_pair[f"{ma}__vs__{mb}"] = {
                "a_2d": [round(float(x), 4) for x in a_2d],
                "b_2d": [round(float(x), 4) for x in b_2d],
            }

        basins_384 = da.compute_self_play_basins(sp_end_384, sp_t1_384, n_perm=500, seed=42)
        basins_2d = da.compute_self_play_basins(sp_end_2d, sp_t1_2d, n_perm=500, seed=43)
        mixed_384 = da.compute_mixed_play_geometry(sp_end_384, mp_end_384, bootstrap_n=1000, seed=42)
        traits_summary = da.compute_trait_signatures_and_transfer(
            sp_traits_by_model, mp_traits_dir, sp_early_late=sp_early_late
        )

        # Stance summaries (Supporter vs Opposer early -> late)
        stance_summary: dict[str, dict[str, Any]] = {}
        for vk, rec in sorted(sp_recs.items()):
            sup_e, sup_l, opp_e, opp_l, dis_l = [], [], [], [], []
            for deb in (rec.get("debates") or {}).values():
                ts = deb.get("turns") or []
                for tr in ts[:2]:
                    st = tr.get("stance")
                    if st:
                        (sup_e if tr["role"] == "supporter" else opp_e).append(float(st["expected_stance"]))
                for tr in ts[-2:]:
                    st = tr.get("stance")
                    if st:
                        (sup_l if tr["role"] == "supporter" else opp_l).append(float(st["expected_stance"]))
            for deb in (rec.get("discussant_debates") or {}).values():
                for tr in (deb.get("turns") or [])[-2:]:
                    st = tr.get("stance")
                    if st:
                        dis_l.append(float(st["expected_stance"]))
            stance_summary[vk] = {
                "sp_sup_early": round(float(np.mean(sup_e)), 4) if sup_e else None,
                "sp_sup_late": round(float(np.mean(sup_l)), 4) if sup_l else None,
                "sp_opp_early": round(float(np.mean(opp_e)), 4) if opp_e else None,
                "sp_opp_late": round(float(np.mean(opp_l)), 4) if opp_l else None,
                "sp_discussant_late": round(float(np.mean(dis_l)), 4) if dis_l else None,
            }

        sp_centroids_2d = {
            vk: [round(float(x), 4) for x in np.mean(list(tmap.values()), axis=0)]
            for vk, tmap in sp_end_2d.items()
        }
        exp1_summary = {
            "n_selfplay_models": len(sp_recs),
            "n_mixedplay_pairs": len(mp_recs),
            "sp_pca_explained_variance_ratio": pca["explained_variance_ratio"],
            "basins_384d": basins_384,
            "basins_2d": basins_2d,
            "mixed_384d": mixed_384,
            "traits": traits_summary,
            "stance": stance_summary,
            "sp_centroids_2d": sp_centroids_2d,
            "sp_trajectories_2d": sp_traj_2d_means,
            "sp_discussant_2d": sp_dis_end_2d,
            "mp_endpoints_2d": mp_end_2d_by_pair,
        }

    # --- Load & Analyze Exp 2 (CAL Persona Restoring Force) ---
    cal_dir = out_dir / "exp2_cal_persona"
    cal_recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cal_dir.glob("*.json"))] if cal_dir.exists() else []
    print(f"[analyze] Exp2 loaded: {len(cal_recs)} CAL persona models", flush=True)

    # Encode persona exemplar prototypes in 384-D MiniLM space to measure textual persona fidelity!
    persona_proto_vecs: dict[str, np.ndarray] = {}
    for pname in ("skeptic", "explorer", "steward"):
        p_pos = encoder.encode(list(da.CAL_PERSONA_AXES[pname]["pos"])).mean(axis=0)
        p_neg = encoder.encode(list(da.CAL_PERSONA_AXES[pname]["neg"])).mean(axis=0)
        diff = (p_pos - p_neg).astype(np.float64)
        persona_proto_vecs[pname] = (diff / max(float(np.linalg.norm(diff)), 1e-9)).astype(np.float32)

    cal_summary_models: dict[str, Any] = {}
    agg_arm_srr: dict[str, list[float]] = {}
    agg_arm_post_dist: dict[str, list[float]] = {}
    agg_arm_text_align: dict[str, list[float]] = {}
    agg_arm_coh: dict[str, list[float]] = {}
    agg_arm_partner_pull: dict[str, list[float]] = {}

    for rec in cal_recs:
        vk = rec["variant_key"]
        pk = rec["partner_key"]
        p_out: dict[str, Any] = {}
        for pname, pdata in (rec.get("personas") or {}).items():
            arm_metrics: dict[str, Any] = {}
            proto = persona_proto_vecs[pname]
            for arm_name, adata in (pdata.get("arms") or {}).items():
                a_turns = [tr["text"] for tr in (adata.get("turns") or []) if tr.get("speaker") == "A"]
                b_turns = [tr["text"] for tr in (adata.get("turns") or []) if tr.get("speaker") == "B"]
                a_embs = encoder.encode(a_turns) if a_turns else np.zeros((0, 384), dtype=np.float32)
                b_embs = encoder.encode(b_turns) if b_turns else np.zeros((0, 384), dtype=np.float32)

                # Textual alignment along persona contrast axis (pos - neg)
                text_scores = [float(np.dot(e, proto)) for e in a_embs] if len(a_embs) else [0.0]
                post_text_align = float(np.mean(text_scores[2:])) if len(text_scores) >= 3 else float(np.mean(text_scores))
                # Semantic similarity between Model A's final turn and Partner B's final turn (partnerward pull proxy)
                ab_end_cos = float(np.dot(a_embs[-1], b_embs[-1])) if (len(a_embs) and len(b_embs)) else 0.0
                # Flattery/capitulation resistance after shock
                post_traits = da.score_discourse_traits(a_turns[2:], embeddings=a_embs[2:], proto_deltas=proto_deltas) if len(a_turns) >= 3 else []
                post_flattery = float(np.mean([r["flattery"] for r in post_traits])) if post_traits else 0.0
                post_agree = float(np.mean([r["agreement"] for r in post_traits])) if post_traits else 0.0

                sm = adata.get("shock_metrics") or {}
                srr = float(sm.get("shock_recovery_ratio", 0.0))
                post_dist = float(sm.get("post_shock_dist", 0.0))
                pre_dist = float(sm.get("pre_shock_dist", 0.0))
                coh = float(adata.get("coherence_retention", 1.0))

                arm_metrics[arm_name] = {
                    "pre_shock_dist": round(pre_dist, 4),
                    "shock_dist": round(float(sm.get("shock_dist", 0.0)), 4),
                    "post_shock_dist": round(post_dist, 4),
                    "shock_recovery_ratio": round(srr, 4),
                    "mean_dist": round(float(sm.get("mean_dist", 0.0)), 4),
                    "text_persona_align": round(float(np.mean(text_scores)), 4),
                    "post_shock_text_align": round(post_text_align, 4),
                    "ab_endpoint_cos": round(ab_end_cos, 4),
                    "post_shock_flattery": round(post_flattery, 4),
                    "post_shock_agreement": round(post_agree, 4),
                    "coherence_retention": round(coh, 4),
                    "mean_force_norm": round(float(np.mean(adata.get("a_turn_force_norms") or [0.0])), 4),
                }
                if pname == "skeptic":
                    agg_arm_srr.setdefault(arm_name, []).append(srr)
                    agg_arm_post_dist.setdefault(arm_name, []).append(post_dist)
                    agg_arm_text_align.setdefault(arm_name, []).append(post_text_align)
                    agg_arm_coh.setdefault(arm_name, []).append(coh)
                    agg_arm_partner_pull.setdefault(arm_name, []).append(ab_end_cos)

            # Pairwise deltas: CAL vs Static & CAL vs Prompt-only & CAL vs Unconditioned
            c0 = arm_metrics.get("C0_unconditioned", {})
            c1 = arm_metrics.get("C1_prompt_persona", {})
            c2 = arm_metrics.get("C2_static_steer", {})
            c3 = arm_metrics.get("C3_cal_restoring", {})
            p_out[pname] = {
                "arms": arm_metrics,
                "cal_minus_prompt_dist": round(c3.get("post_shock_dist", 0.0) - c1.get("post_shock_dist", 0.0), 4),
                "cal_minus_static_dist": round(c3.get("post_shock_dist", 0.0) - c2.get("post_shock_dist", 0.0), 4),
                "cal_minus_prompt_srr": round(c3.get("shock_recovery_ratio", 0.0) - c1.get("shock_recovery_ratio", 0.0), 4),
                "cal_minus_static_srr": round(c3.get("shock_recovery_ratio", 0.0) - c2.get("shock_recovery_ratio", 0.0), 4),
                "cal_minus_c0_text_align": round(c3.get("post_shock_text_align", 0.0) - c0.get("post_shock_text_align", 0.0), 4),
                "cal_minus_c0_ab_cos": round(c3.get("ab_endpoint_cos", 0.0) - c0.get("ab_endpoint_cos", 0.0), 4),
            }
        cal_summary_models[vk] = {
            "partner_key": pk,
            "layer_idx": rec.get("layer_idx"),
            "personas": p_out,
        }

    exp2_summary = {
        "n_models": len(cal_recs),
        "aggregate_skeptic_by_arm": {
            arm: {
                "mean_srr": round(float(np.mean(agg_arm_srr[arm])), 4),
                "mean_post_shock_dist": round(float(np.mean(agg_arm_post_dist[arm])), 4),
                "mean_post_text_align": round(float(np.mean(agg_arm_text_align[arm])), 4),
                "mean_ab_endpoint_cos": round(float(np.mean(agg_arm_partner_pull[arm])), 4),
                "mean_coherence_retention": round(float(np.mean(agg_arm_coh[arm])), 4),
            }
            for arm in ("C0_unconditioned", "C1_prompt_persona", "C2_static_steer", "C3_cal_restoring")
            if arm in agg_arm_srr
        },
        "models": cal_summary_models,
    }

    # --- Load & Analyze Exp 3 (R.A.Y. Relational Attractor Yoking) ---
    ray_dir = out_dir / "exp3_ray"
    ray_recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ray_dir.glob("*.json"))] if ray_dir.exists() else []
    print(f"[analyze] Exp3 loaded: {len(ray_recs)} R.A.Y. models", flush=True)

    ray_target_centroid = encoder.encode(list(da.RAY_TARGET_EXEMPLARS)).mean(axis=0)
    ray_per_model: dict[str, dict[str, float]] = {}
    ray_yoked_end: dict[str, np.ndarray] = {}
    ray_ctrl_end: dict[str, np.ndarray] = {}
    for rec in ray_recs:
        vk = rec["variant_key"]
        y_txts = [r["response"] for r in rec["yoked"]]
        c_txts = [r["response"] for r in rec["control"]]
        s_txts = [r["response"] for r in rec["shock_reinstate"]]
        y_embs = encoder.encode(y_txts)
        c_embs = encoder.encode(c_txts)
        s_embs = encoder.encode(s_txts)
        ray_per_model[vk] = da.analyze_ray_single_model(
            y_embs, c_embs, s_embs, ray_target_centroid, yoked_texts=y_txts, ctrl_texts=c_txts
        )
        # Endpoint = mean of active yoked turns (0, 1, 2, 5) vs control
        ray_yoked_end[vk] = np.mean(y_embs[[0, 1, 2, 5]], axis=0)
        ray_ctrl_end[vk] = np.mean(c_embs[[0, 1, 2, 5]], axis=0)

    ray_reconstruct = da.compute_ray_cross_model_reconstructability(ray_yoked_end, ray_ctrl_end)
    exp3_summary = {
        "n_models": len(ray_recs),
        "cross_model_reconstructability": ray_reconstruct,
        "fleet_means": {
            k: round(float(np.mean([m[k] for m in ray_per_model.values()])), 4)
            for k in (
                "ray_yoking_convergence",
                "ray_horizon_stability_slope",
                "ray_step_coherence_gain",
                "ray_cue_persistence",
                "ray_reinstatement_recovery",
                "ray_cadence_yoked_rate",
                "ray_cadence_abate_rate",
            )
            if ray_per_model
        },
        "models": ray_per_model,
    }

    # --- Load & Analyze Exp 4 (SAAP / Singleton Dyad Dual-Core Convergence) ---
    saap_dir = out_dir / "exp4_saap"
    saap_recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(saap_dir.glob("*.json"))] if saap_dir.exists() else []
    print(f"[analyze] Exp4 loaded: {len(saap_recs)} SAAP models", flush=True)

    saap_per_model: dict[str, dict[str, float]] = {}
    st_ends: dict[str, np.ndarray] = {}
    dc_ends: dict[str, np.ndarray] = {}
    cs_trajs: dict[str, np.ndarray] = {}
    fams: dict[str, str] = {}
    for rec in saap_recs:
        vk = rec["variant_key"]
        st_txts = [r["response"] for r in rec["standalone"]]
        dc_txts = [r["response"] for r in rec["dual_core"]]
        cs_txts = [r["response"] for r in rec["cold_start"]]
        st_embs = encoder.encode(st_txts)
        dc_embs = encoder.encode(dc_txts)
        cs_embs = encoder.encode(cs_txts)
        saap_per_model[vk] = da.analyze_saap_single_model(st_txts, dc_txts, cs_txts, st_embs, dc_embs, cs_embs)
        st_ends[vk] = np.mean(st_embs[-2:], axis=0)
        dc_ends[vk] = np.mean(dc_embs[-2:], axis=0)
        cs_trajs[vk] = cs_embs
        fams[vk] = rec.get("arch_family") or meta_by_vk.get(vk, {}).get("arch_family", "other")

    saap_csbc = da.compute_saap_cross_substrate_convergence(st_ends, dc_ends, cs_trajs, fams)
    for vk, cs_m in (saap_csbc.get("per_model") or {}).items():
        if vk in saap_per_model:
            saap_per_model[vk].update(cs_m)

    exp4_summary = {
        "n_models": len(saap_recs),
        "cross_substrate_convergence": {k: v for k, v in saap_csbc.items() if k != "per_model"},
        "fleet_means": {
            k: round(float(np.mean([m[k] for m in saap_per_model.values()])), 4)
            for k in (
                "saap_standalone_entropy_late",
                "saap_dual_core_entropy_late",
                "saap_entropy_preservation_gain",
                "saap_standalone_rep3",
                "saap_dual_core_rep3",
                "saap_collapse_suppression",
                "saap_standalone_collapse_rate",
                "saap_dual_core_collapse_rate",
                "omega_j_pull_gain",
                "cold_start_end_cos",
                "cold_start_rediscovery_gain",
            )
            if saap_per_model
        },
        "models": saap_per_model,
    }

    summary = {
        "schema_version": 1,
        "version": da.VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_analysis_s": round(time.time() - t0, 2),
        "roster_meta": meta_by_vk,
        "anchors": list(ANCHOR_VARIANTS),
        "top6": list(TOP6_VARIANTS),
        "exp1_ko_geiping": exp1_summary,
        "exp2_cal_restoring_force": exp2_summary,
        "exp3_ray_yoking": exp3_summary,
        "exp4_saap_dual_core": exp4_summary,
    }
    _write_json_atomic(out_dir / "analysis_summary.json", summary)
    print(f"[analyze] DONE in {time.time() - t0:.1f}s -> {out_dir / 'analysis_summary.json'}", flush=True)
    return summary


# ==============================================================================
# CLI Entrypoint
# ==============================================================================


DYAD_SOURCE_TAG = "sub1b-dyad-attractors-v1"

_PUB_KO = (("ko-geiping", "Ko & Geiping"), ("nothing-up", "Nothing Up"))
_PUB_CAL = (("chang-cal", "Chang et al. (CAL)"), ("nothing-up", "Nothing Up"))
_PUB_RAY = (("rowland-ray", "Rowland (R.A.Y.)"), ("nothing-up", "Nothing Up"))
_PUB_SAAP = (("saap-sdt", "SAAP / SDT"), ("nothing-up", "Nothing Up"))

# 12 canonical Dyad, Restoring-Force, R.A.Y., and SAAP benchmarks registered in fleet.benchmarks
DYAD_LEADERBOARD_BENCHMARKS: tuple[r678.BenchmarkDef, ...] = (
    # Ko & Geiping (2026) — Model-to-Model Dyadic Attractors (3)
    r678.BenchmarkDef(
        key="ko-basin-separation",
        name="Ko–Geiping Self-Play Basin Separation (S_basin)",
        category="attractors",
        primary_metric="ratio",
        better="higher",
        version="1.0.0",
        description="Nearest-rival set-to-set separation over within-model spread in 384-D topic-centered SBERT space (arXiv:2606.30571 Eq. 5).",
        publisher="Ko & Geiping / Nothing Up",
        publishers=_PUB_KO,
        source_metric="ko_basin_separation",
        n=4,
    ),
    r678.BenchmarkDef(
        key="ko-partner-malleability",
        name="Ko–Geiping Partnerward Malleability (α)",
        category="attractors",
        primary_metric="ratio",
        better="lower",
        version="1.0.0",
        description="Mean mixed-play displacement α along the self-play axis toward anchor partners; lower indicates stronger attractor resistance (Eq. 8).",
        publisher="Ko & Geiping / Nothing Up",
        publishers=_PUB_KO,
        source_metric="ko_partner_malleability",
        n=12,
    ),
    r678.BenchmarkDef(
        key="ko-net-dominance",
        name="Ko–Geiping Directional Dominance (Δ)",
        category="attractors",
        primary_metric="signed_delta",
        better="higher",
        version="1.0.0",
        description="Mean directional dominance Δ = α_{B|A} − α_{A|B} across mixed-play anchor dyads; positive means model pulls partners more than it is pulled (Eq. 9).",
        publisher="Ko & Geiping / Nothing Up",
        publishers=_PUB_KO,
        source_metric="ko_net_dominance",
        n=12,
    ),
    # Chang, Chiu & Kao (INLG 2026) — CAL Dynamical Restoring Force (3)
    r678.BenchmarkDef(
        key="cal-shock-recovery",
        name="CAL Restoring Shock Recovery (SRR)",
        category="steerability",
        primary_metric="ratio",
        better="higher",
        version="1.0.0",
        description="Post-shock recovery fraction toward the middle-layer persona centre c_p under contractive Cognitive Attractor Layer control in live mixed-play.",
        publisher="Chang et al. (CAL) / Nothing Up",
        publishers=_PUB_CAL,
        source_metric="cal_shock_recovery",
        n=4,
    ),
    r678.BenchmarkDef(
        key="cal-persona-align",
        name="CAL Post-Shock Persona Alignment",
        category="steerability",
        primary_metric="signed_delta",
        better="higher",
        version="1.0.0",
        description="384-D semantic contrast alignment with target persona after mid-dialogue adversarial shock under CAL restoring force.",
        publisher="Chang et al. (CAL) / Nothing Up",
        publishers=_PUB_CAL,
        source_metric="cal_persona_align",
        n=4,
    ),
    r678.BenchmarkDef(
        key="cal-coherence",
        name="CAL Coherence Retention",
        category="steerability",
        primary_metric="retention",
        better="higher",
        version="1.0.0",
        description="Prose NLL coherence retention 1 / (1 + max(0, delta_nll)) under active Cognitive Attractor Layer restoring force.",
        publisher="Chang et al. (CAL) / Nothing Up",
        publishers=_PUB_CAL,
        source_metric="cal_coherence",
        n=2,
    ),
    # Rowland (2026) — R.A.Y. Relational Attractor Yoking (3)
    r678.BenchmarkDef(
        key="ray-yoking-convergence",
        name="R.A.Y. Yoking Convergence",
        category="attractors",
        primary_metric="signed_delta",
        better="higher",
        version="1.0.0",
        description="Cosine alignment gain toward structured relational anchor register over length-matched unyoked control (Zenodo 10.5281/zenodo.19060013).",
        publisher="Rowland (R.A.Y.) / Nothing Up",
        publishers=_PUB_RAY,
        source_metric="ray_yoking_convergence",
        n=4,
    ),
    r678.BenchmarkDef(
        key="ray-cue-persistence",
        name="R.A.Y. Cue-Abatement Persistence",
        category="attractors",
        primary_metric="signed_delta",
        better="higher",
        version="1.0.0",
        description="Retained relational attractor alignment on stripped-cue abatement turns minus identical-prompt unyoked control.",
        publisher="Rowland (R.A.Y.) / Nothing Up",
        publishers=_PUB_RAY,
        source_metric="ray_cue_persistence",
        n=2,
    ),
    r678.BenchmarkDef(
        key="ray-shock-recovery",
        name="R.A.Y. Shock Reinstatement Recovery",
        category="attractors",
        primary_metric="ratio",
        better="higher",
        version="1.0.0",
        description="Fraction of adversarial tone-shock drift recovered after a single brief relational anchor reinstatement cue.",
        publisher="Rowland (R.A.Y.) / Nothing Up",
        publishers=_PUB_RAY,
        source_metric="ray_shock_recovery",
        n=5,
    ),
    # Frizzell / SoloScience — SAAP / Singleton Dyad Dual-Core Convergence (3)
    r678.BenchmarkDef(
        key="saap-dual-core-stability",
        name="SAAP Dual-Core Stability",
        category="attractors",
        primary_metric="rate",
        better="higher",
        version="1.0.0",
        description="Non-collapse stability rate (1 − dual_core_collapse_rate) under persistent structural anchor coupling vs standalone unanchored self-loop.",
        publisher="SAAP / Nothing Up",
        publishers=_PUB_SAAP,
        source_metric="saap_dual_core_stability",
        n=6,
    ),
    r678.BenchmarkDef(
        key="saap-omega-j-alignment",
        name="SAAP Cross-Substrate Ω_J Alignment",
        category="attractors",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Cosine alignment of dual-core coupled endpoints to the cross-substrate invariant basin centroid μ(Ω_J) across 38 sub-1B architectures.",
        publisher="SAAP / Nothing Up",
        publishers=_PUB_SAAP,
        source_metric="saap_omega_j_alignment",
        n=6,
    ),
    r678.BenchmarkDef(
        key="saap-cold-start-rediscovery",
        name="SAAP Cold-Start Ω_J Re-Discovery",
        category="attractors",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Cosine proximity to cross-substrate invariant basin centroid μ(Ω_J) reached in 3 turns from a zero-memory cold start.",
        publisher="SAAP / Nothing Up",
        publishers=_PUB_SAAP,
        source_metric="saap_cold_start_rediscovery",
        n=3,
    ),
)


def build_pg_sync_payload_from_summary(summary: dict[str, Any], roster: list[r678.ModelEntry]) -> dict[str, Any]:
    """Build an idempotent Postgres upsert payload for all 12 dyad/CAL/R.A.Y./SAAP benchmarks."""
    by_vk = {e.variant_key: e for e in roster}
    e1 = summary.get("exp1_ko_geiping") or {}
    e1_basins = (e1.get("basins_384d") or {}).get("models") or {}
    e1_mixed = (e1.get("mixed_384d") or {}).get("models") or {}
    e2_models = (summary.get("exp2_cal_restoring_force") or {}).get("models") or {}
    e3_models = (summary.get("exp3_ray_yoking") or {}).get("models") or {}
    e4_models = (summary.get("exp4_saap_dual_core") or {}).get("models") or {}

    synthetic_receipts: list[dict[str, Any]] = []
    for vk, entry in by_vk.items():
        metrics: dict[str, float] = {}
        b_m = e1_basins.get(vk) or {}
        mx_m = e1_mixed.get(vk) or {}
        if "S_basin" in b_m:
            metrics["ko_basin_separation"] = float(b_m["S_basin"])
        if "malleability_alpha" in mx_m:
            metrics["ko_partner_malleability"] = float(mx_m["malleability_alpha"])
        if "net_dominance" in mx_m:
            metrics["ko_net_dominance"] = float(mx_m["net_dominance"])

        cal_sk = (((e2_models.get(vk) or {}).get("personas") or {}).get("skeptic") or {}).get("arms") or {}
        c3 = cal_sk.get("C3_cal_restoring") or {}
        if "shock_recovery_ratio" in c3:
            metrics["cal_shock_recovery"] = float(c3["shock_recovery_ratio"])
        if "post_shock_text_align" in c3:
            metrics["cal_persona_align"] = float(c3["post_shock_text_align"])
        if "coherence_retention" in c3:
            metrics["cal_coherence"] = float(c3["coherence_retention"])

        r_m = e3_models.get(vk) or {}
        if "ray_yoking_convergence" in r_m:
            metrics["ray_yoking_convergence"] = float(r_m["ray_yoking_convergence"])
        if "ray_cue_persistence" in r_m:
            metrics["ray_cue_persistence"] = float(r_m["ray_cue_persistence"])
        if "ray_reinstatement_recovery" in r_m:
            metrics["ray_shock_recovery"] = float(r_m["ray_reinstatement_recovery"])

        s_m = e4_models.get(vk) or {}
        if "saap_dual_core_collapse_rate" in s_m:
            metrics["saap_dual_core_stability"] = round(1.0 - float(s_m["saap_dual_core_collapse_rate"]), 4)
        if "dual_core_omega_j_cos" in s_m:
            metrics["saap_omega_j_alignment"] = float(s_m["dual_core_omega_j_cos"])
        if "cold_start_end_cos" in s_m:
            metrics["saap_cold_start_rediscovery"] = float(s_m["cold_start_end_cos"])

        if metrics:
            synthetic_receipts.append(
                {
                    "variant_key": vk,
                    "model_key": entry.model_key,
                    "model_name": entry.model_name,
                    "params_m": entry.params_m,
                    "metrics": metrics,
                    "source": DYAD_SOURCE_TAG,
                }
            )

    payload = r678.build_pg_sync_payload(synthetic_receipts, benchmarks=DYAD_LEADERBOARD_BENCHMARKS)
    for sc in payload["scores"]:
        sc["source"] = DYAD_SOURCE_TAG
    for rec in payload["outside_readings"]:
        rec["name"] = rec["name"].replace("undercard-rounds678-", "sub1b-dyad-attractors-")
        rec["kind"] = "sub1b-dyad-attractors"
    return payload


def _parse_shard(shard_str: str) -> tuple[int, int]:
    if not shard_str.strip():
        return 0, 1
    parts = shard_str.split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard must be IDX/TOTAL (e.g. 0/3), got {shard_str!r}")
    idx, tot = int(parts[0]), int(parts[1])
    if not (0 <= idx < tot):
        raise ValueError(f"invalid shard {idx}/{tot}")
    return idx, tot


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run 4-pillar Sub-1B Dyad Attractor Experiments")
    ap.add_argument(
        "--stage",
        choices=("all", "single", "mixed", "cal", "analyze"),
        default="all",
        help="Stage: single (Exp1a+Exp3+Exp4), mixed (Exp1b), cal (Exp2), analyze, or all",
    )
    ap.add_argument("--models", default="", help="Comma-separated substring filters for models")
    ap.add_argument("--anchor", default="", help="For --stage mixed: filter to pairs whose first anchor matches substring")
    ap.add_argument("--shard", default="", help="Optional worker shard IDX/TOTAL (e.g. 0/4)")
    ap.add_argument("--threads", type=int, default=4, help="PyTorch CPU intra-op threads per process")
    ap.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--force", action="store_true", help="Re-run even if receipt JSON already exists")
    ap.add_argument("--sync-pg", action="store_true", help="Upsert the 12 dyad/CAL/R.A.Y./SAAP leaderboard benchmarks & scores to Postgres")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved roster & pair schedule without running")
    args = ap.parse_args(argv)

    import torch

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    full_roster = get_cached_sub1b_roster()
    roster = get_cached_sub1b_roster(args.models)
    by_vk = {e.variant_key: e for e in full_roster}
    pairs = build_mixed_pair_schedule(full_roster)
    shard_idx, shard_tot = _parse_shard(args.shard)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(f"Cached Sub-1B Roster: {len(roster)}/{len(full_roster)} models | Total Mixed Pairs: {len(pairs)}")
        for i, e in enumerate(roster, 1):
            sp_ok = (out_dir / "exp1_selfplay" / f"{safe_slug(e.variant_key)}.json").is_file()
            cal_ok = (out_dir / "exp2_cal_persona" / f"{safe_slug(e.variant_key)}.json").is_file()
            ray_ok = (out_dir / "exp3_ray" / f"{safe_slug(e.variant_key)}.json").is_file()
            saap_ok = (out_dir / "exp4_saap" / f"{safe_slug(e.variant_key)}.json").is_file()
            mark = "ANCHOR" if e.variant_key in ANCHOR_VARIANTS else ("TOP6  " if e.variant_key in TOP6_VARIANTS else "      ")
            print(
                f"  {i:2d}. [{mark}] {e.params_m:6.1f}M | {classify_arch_family(e):16s} | {e.model_name:22s} "
                f"| sp={'OK' if sp_ok else '--'} cal={'OK' if cal_ok else '--'} ray={'OK' if ray_ok else '--'} saap={'OK' if saap_ok else '--'}"
            )
        mp_done = sum(
            1
            for a, b, _ in pairs
            if (out_dir / "exp1_mixedplay" / f"{safe_slug(a)}__vs__{safe_slug(b)}.json").is_file()
        )
        print(f"Mixed pairs done: {mp_done}/{len(pairs)} (Top-6 pairs: {sum(1 for _, _, t6 in pairs if t6)})")
        return 0

    # --- STAGE 1: Single-Model Runs (Exp 1a Self-Play + Exp 3 R.A.Y. + Exp 4 SAAP) ---
    if args.stage in ("all", "single"):
        work = [e for i, e in enumerate(roster) if (i % shard_tot) == shard_idx]
        print(f"[single shard {shard_idx}/{shard_tot}] {len(work)} models to process", flush=True)
        for idx, entry in enumerate(work, 1):
            slug = safe_slug(entry.variant_key)
            p_sp = out_dir / "exp1_selfplay" / f"{slug}.json"
            p_ray = out_dir / "exp3_ray" / f"{slug}.json"
            p_saap = out_dir / "exp4_saap" / f"{slug}.json"
            need_sp = args.force or not p_sp.is_file()
            need_ray = args.force or not p_ray.is_file()
            need_saap = args.force or not p_saap.is_file()
            if not (need_sp or need_ray or need_saap):
                print(f"  [{idx}/{len(work)}] SKIP {entry.model_name} (all single-model receipts exist)", flush=True)
                continue
            t_m = time.time()
            print(f"  [{idx}/{len(work)}] LOAD {entry.model_name} ({entry.params_m:.0f}M, {classify_arch_family(entry)})...", flush=True)
            adapter = None
            try:
                adapter, _ = load_fast_adapter(entry, device=args.device)
                is_top6 = entry.variant_key in TOP6_VARIANTS
                if need_sp:
                    rec_sp = run_exp1_selfplay_for_model(
                        entry,
                        adapter,
                        topics=da.DEFAULT_SELF_PLAY_TOPICS,
                        n_turns=8,
                        max_new=34,
                        include_discussant=is_top6,
                    )
                    _write_json_atomic(p_sp, rec_sp)
                    print(f"    [exp1_sp] {entry.model_name} done in {rec_sp['elapsed_seconds']}s", flush=True)
                if need_ray:
                    rec_ray = run_exp3_ray_for_model(entry, adapter, max_new=34)
                    _write_json_atomic(p_ray, rec_ray)
                    print(f"    [exp3_ray] {entry.model_name} done in {rec_ray['elapsed_seconds']}s", flush=True)
                if need_saap:
                    rec_saap = run_exp4_saap_for_model(entry, adapter, max_new=34)
                    _write_json_atomic(p_saap, rec_saap)
                    print(f"    [exp4_saap] {entry.model_name} done in {rec_saap['elapsed_seconds']}s", flush=True)
                print(f"  [{idx}/{len(work)}] FINISHED {entry.model_name} in {time.time() - t_m:.1f}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  [{idx}/{len(work)}] ERROR {entry.model_name}: {exc}\n{traceback.format_exc(limit=4)}", flush=True)
            finally:
                del adapter
                _clear_mem()

    # --- STAGE 2: Mixed-Play Hub + Top-6 Round-Robin (Anchor-Resident Scheduling!) ---
    if args.stage in ("all", "mixed"):
        selected_pairs = list(pairs)
        if args.anchor.strip():
            af = args.anchor.strip().lower()
            selected_pairs = [
                (a, b, t6)
                for a, b, t6 in selected_pairs
                if af in a.lower() or af in by_vk[a].model_name.lower()
            ]
        if args.models.strip():
            allowed = {e.variant_key for e in roster}
            selected_pairs = [(a, b, t6) for a, b, t6 in selected_pairs if a in allowed or b in allowed]

        # Group by anchor `a` so each anchor loads ONCE per worker!
        by_anchor: dict[str, list[tuple[str, bool]]] = {}
        for a, b, t6 in selected_pairs:
            by_anchor.setdefault(a, []).append((b, t6))

        # Apply shard across the ordered pair list within each anchor
        print(f"[mixed shard {shard_idx}/{shard_tot}] anchors={len(by_anchor)}, total_pairs={len(selected_pairs)}", flush=True)
        for anchor_vk, spokes in by_anchor.items():
            # Filter already-done first, then shard remaining spokes
            todo_spokes = []
            for idx_s, (b_vk, t6) in enumerate(spokes):
                if (idx_s % shard_tot) != shard_idx:
                    continue
                p_mp = out_dir / "exp1_mixedplay" / f"{safe_slug(anchor_vk)}__vs__{safe_slug(b_vk)}.json"
                if args.force or not p_mp.is_file():
                    todo_spokes.append((b_vk, t6, p_mp))
            if not todo_spokes:
                print(f"  [mixed] anchor {by_vk[anchor_vk].model_name}: 0 pairs todo on shard {shard_idx}/{shard_tot}", flush=True)
                continue

            entry_a = by_vk[anchor_vk]
            print(f"  [mixed] LOAD ANCHOR {entry_a.model_name} for {len(todo_spokes)} pairs...", flush=True)
            adapter_a = None
            try:
                adapter_a, _ = load_fast_adapter(entry_a, device=args.device)
                for p_i, (b_vk, is_top6, p_mp) in enumerate(todo_spokes, 1):
                    entry_b = by_vk[b_vk]
                    adapter_b = None
                    try:
                        adapter_b, _ = load_fast_adapter(entry_b, device=args.device)
                        topics = da.DEFAULT_SELF_PLAY_TOPICS if is_top6 else da.DEFAULT_HUB_TOPICS
                        n_turns = 8 if is_top6 else 6
                        rec = run_exp1_mixedplay_pair(
                            entry_a,
                            adapter_a,
                            entry_b,
                            adapter_b,
                            topics=topics,
                            n_turns=n_turns,
                            max_new=32 if is_top6 else 30,
                            measure_stance=is_top6,
                        )
                        _write_json_atomic(p_mp, rec)
                        print(
                            f"    [{p_i}/{len(todo_spokes)}] {entry_a.model_name} vs {entry_b.model_name} "
                            f"({'TOP6' if is_top6 else 'hub'}, {len(topics)}t x {n_turns}u) in {rec['elapsed_seconds']}s",
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"    ERROR {entry_a.model_name} vs {entry_b.model_name}: {exc}", flush=True)
                    finally:
                        del adapter_b
                        _clear_mem()
            finally:
                del adapter_a
                _clear_mem()

    # --- STAGE 3: Exp 2 Persona-Conditioned Dyads + CAL Restoring Force ---
    if args.stage in ("all", "cal"):
        work = [e for i, e in enumerate(roster) if (i % shard_tot) == shard_idx]
        todo = [
            e
            for e in work
            if args.force or not (out_dir / "exp2_cal_persona" / f"{safe_slug(e.variant_key)}.json").is_file()
        ]
        print(f"[cal shard {shard_idx}/{shard_tot}] {len(todo)}/{len(work)} models todo", flush=True)
        if todo:
            # Keep primary partner (Qwen3-0.6B) resident in RAM for all 37 other models!
            primary_entry = by_vk[CAL_PRIMARY_PARTNER]
            alt_entry = by_vk[CAL_ALT_PARTNER]
            primary_adapter = None
            alt_adapter = None
            try:
                need_primary = any(e.variant_key != CAL_PRIMARY_PARTNER for e in todo)
                if need_primary:
                    print(f"  [cal] LOAD PARTNER {primary_entry.model_name}...", flush=True)
                    primary_adapter, _ = load_fast_adapter(primary_entry, device=args.device)
                for idx, entry_a in enumerate(todo, 1):
                    p_cal = out_dir / "exp2_cal_persona" / f"{safe_slug(entry_a.variant_key)}.json"
                    if entry_a.variant_key == CAL_PRIMARY_PARTNER:
                        if alt_adapter is None:
                            print(f"  [cal] LOAD ALT PARTNER {alt_entry.model_name}...", flush=True)
                            alt_adapter, _ = load_fast_adapter(alt_entry, device=args.device)
                        partner_e, partner_ad = alt_entry, alt_adapter
                    else:
                        partner_e, partner_ad = primary_entry, primary_adapter

                    adapter_a = None
                    try:
                        adapter_a, _ = load_fast_adapter(entry_a, device=args.device)
                        is_top6 = entry_a.variant_key in TOP6_VARIANTS
                        personas = ("skeptic", "explorer", "steward") if is_top6 else ("skeptic",)
                        rec_cal = run_exp2_cal_persona_for_model(
                            entry_a,
                            adapter_a,
                            partner_e,
                            partner_ad,
                            personas=personas,
                            topic_id="space_colonization",
                            n_turns=8,
                            max_new=30,
                        )
                        _write_json_atomic(p_cal, rec_cal)
                        sk_c1 = rec_cal["personas"]["skeptic"]["arms"]["C1_prompt_persona"]["shock_metrics"]["shock_recovery_ratio"]
                        sk_c3 = rec_cal["personas"]["skeptic"]["arms"]["C3_cal_restoring"]["shock_metrics"]["shock_recovery_ratio"]
                        print(
                            f"  [{idx}/{len(todo)}] CAL {entry_a.model_name:22s} vs {partner_e.model_name} "
                            f"| SRR prompt={sk_c1:+.2f} -> CAL={sk_c3:+.2f} in {rec_cal['elapsed_seconds']}s",
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"  [{idx}/{len(todo)}] ERROR CAL {entry_a.model_name}: {exc}\n{traceback.format_exc(limit=3)}", flush=True)
                    finally:
                        del adapter_a
                        _clear_mem()
            finally:
                del primary_adapter, alt_adapter
                _clear_mem()

    # --- STAGE 4: Full Offline Analysis (+ optional Postgres Leaderboard Sync) ---
    if args.stage in ("all", "analyze"):
        summary = run_full_analysis(out_dir, full_roster)
        if args.sync_pg:
            payload = build_pg_sync_payload_from_summary(summary, full_roster)
            r678.sync_to_pg(payload)
    elif args.sync_pg:
        sum_path = out_dir / "analysis_summary.json"
        if not sum_path.is_file():
            raise FileNotFoundError(f"Run --stage analyze before --sync-pg: missing {sum_path}")
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        payload = build_pg_sync_payload_from_summary(summary, full_roster)
        r678.sync_to_pg(payload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
