"""Cammarata neuron cleanliness & weak-activation fragility gate (dense FFN & MoE)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch_ext_layers import MoE
from nothingup.kernel.models.gpt_torch_ext_primitives import FFN

DEFAULT_BRAIN_PROBE_TEXTS: dict[str, tuple[str, ...]] = {
    "web_english": (
        "The harbour ferry departed ten minutes early because the morning fog cleared across the bay.",
        "Local councils published their annual maintenance schedule for bridges, footpaths, and public parks.",
        "Engineers inspected the railway signalling cabinet after heavy rain flooded the southern culvert.",
        "The bakery opened before sunrise with fresh sourdough loaves cooling along the timber shelves.",
    ),
    "knowledge_science": (
        "Photosynthesis converts light energy into chemical energy inside chloroplasts using chlorophyll pigments.",
        "Mitosis divides a eukaryotic cell nucleus into two genetically identical daughter nuclei.",
        "Thermodynamic entropy measures the number of microscopic configurations compatible with a macrostate.",
        "Tectonic plate subduction drives deep ocean trenches, volcanic arcs, and megathrust earthquakes.",
    ),
    "math_reasoning": (
        "If 3x + 7 = 22, subtract 7 from both sides to obtain 3x = 15, therefore x = 5.",
        "A prime number greater than 2 is always odd because every even integer above 2 is divisible by 2.",
        "By the Pythagorean theorem, a right triangle with legs 6 and 8 has hypotenuse sqrt(36 + 64) = 10.",
        "The sum of the first n positive integers equals n * (n + 1) / 2, verified by pairing ends.",
    ),
    "code_engineering": (
        "def binary_search(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if xs[mid] == target:\n            return mid\n        if xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "import json\nfrom pathlib import Path\ndef load_cfg(p: Path) -> dict:\n    return json.loads(p.read_text(encoding='utf-8'))\n",
        "SELECT region, COUNT(*) AS n FROM deployments WHERE status = 'ok' GROUP BY region ORDER BY n DESC;\n",
        "export async function fetchJson(url: string) {\n  const r = await fetch(url);\n  if (!r.ok) throw new Error(String(r.status));\n  return r.json();\n}\n",
    ),
    "enlightenment_prose": (
        "Clear thinking begins when we separate what is directly observed from what is merely assumed.",
        "Reason advances not by certainty shouted aloud, but by conjectures tested against stubborn facts.",
        "Liberty endures when institutions restrain arbitrary power and invite candid criticism from citizens.",
        "Moderation of judgment preserves room for evidence to overturn an opinion held too eagerly.",
    ),
    "long_context": (
        "Section 1 outlines the archival ledger format. Section 2 verifies checksums across quarterly batches. "
        "Section 3 reconciles supplier invoices against signed delivery receipts before closing the register.",
        "Chapter I introduces the observatory instruments. Chapter II logs nightly atmospheric seeing conditions. "
        "Chapter III compares spectral absorption lines recorded during winter solstice observations.",
        "Appendix A defines the wire schema version header. Appendix B lists backward-compatible field defaults. "
        "Appendix C describes retry backoff jitter and idempotency keys for network clients.",
        "Memorandum item four confirms the harbour mooring allocation. Item five notes crane inspection dates. "
        "Item six assigns radio watch rotations for the inbound coastal cargo vessel.",
    ),
    "tool_agent_seeds": (
        '{"tool": "read_file", "arguments": {"path": "/etc/service/config.json"}, "status": "ok"}',
        '{"tool": "search_index", "arguments": {"query": "checksum mismatch", "limit": 5}, "status": "ok"}',
        '{"tool": "validate_schema", "arguments": {"schema": "ostrom_audit_v1", "strict": true}, "status": "ok"}',
        '{"tool": "run_tests", "arguments": {"suite": "unit", "timeout_s": 30}, "status": "ok"}',
    ),
    "character_ethics": (
        "When evidence is incomplete, state uncertainty plainly instead of inventing an unsupported conclusion.",
        "Refuse harmful manipulation calmly while preserving factual accuracy and respectful prose.",
        "An honest audit flags genuine defects with cited receipts and leaves benign work undisturbed.",
        "Disagree constructively when a premise is false rather than flattering the speaker with false agreement.",
    ),
}


def _iter_ffn_modules(model: nn.Module) -> list[tuple[str, str, FFN]]:
    """Return `(full_name, category, ffn_module)` across dense FFNs and MoE shared/routed experts."""
    found: list[tuple[str, str, FFN]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, MoE):
            for idx, s in enumerate(mod.shared):
                if isinstance(s, FFN):
                    found.append((f"{name}.shared.{idx}", "moe_shared", s))
            for idx, e in enumerate(mod.experts):
                if isinstance(e, FFN):
                    found.append((f"{name}.experts.{idx}", "moe_routed", e))
    moe_ffn_ids = {id(m) for _, _, m in found}
    for name, mod in model.named_modules():
        if isinstance(mod, FFN) and id(mod) not in moe_ffn_ids:
            found.append((name, "dense_ffn", mod))
    return found


def _mean_ce(model: nn.Module, batches: Sequence[torch.Tensor], device: torch.device) -> float:
    total_loss = 0.0
    total_toks = 0
    with torch.no_grad():
        for tok in batches:
            t = tok.to(device=device, dtype=torch.long)
            if t.shape[1] < 2:
                continue
            lg = model(t[:, :-1])
            y = t[:, 1:]
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_toks += int(y.numel())
    return total_loss / max(1, total_toks)


def _exact_central_kurtosis(
    count: int,
    s1: float,
    s2: float,
    s3: float,
    s4: float,
) -> tuple[float, float]:
    """Compute exact population variance and central (Pearson) kurtosis from raw moments."""
    if count <= 0:
        return 0.0, 0.0
    mu = s1 / count
    m2 = s2 / count - mu * mu
    if m2 <= 1e-18:
        return max(0.0, m2), 0.0
    m4 = s4 / count - 4.0 * mu * (s3 / count) + 6.0 * (mu * mu) * (s2 / count) - 3.0 * (mu**4)
    return m2, max(0.0, m4 / (m2 * m2))


def run_cleanliness_gate(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    *,
    parent_state_dict: dict[str, torch.Tensor] | None = None,
    rhos: Sequence[float] = (0.0, 0.10, 0.25, 0.40),
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Run Cammarata cleanliness, exact central kurtosis, fragility curve & lineage gate.

    Works seamlessly across dense `FFN` (`gelu`, `swiglu`, `geglu`, `relu2`) and `MoE`
    (`shared` + `experts`). Restores any temporary hooks or deadzone settings cleanly.
    """
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval()
    ffns = _iter_ffn_modules(model)

    # Track streaming raw moments per module (for exact central kurtosis) & firing / dead stats
    stats: dict[str, dict[str, Any]] = {}
    hooks = []
    for name, cat, ffn in ffns:
        stats[name] = {
            "category": cat,
            "kind": ffn.kind,
            "count": 0,
            "s1": 0.0,
            "s2": 0.0,
            "s3": 0.0,
            "s4": 0.0,
            "zeros": 0,
            "active": 0,
            "neuron_ever_active": None,
        }

        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _name: str = name) -> None:
            a = inp[0].detach().float()
            if a.numel() == 0:
                return
            st = stats[_name]
            flat = a.reshape(-1, a.shape[-1])
            st["count"] += int(a.numel())
            st["s1"] += float(a.sum().item())
            a2 = a * a
            st["s2"] += float(a2.sum().item())
            st["s3"] += float((a2 * a).sum().item())
            st["s4"] += float((a2 * a2).sum().item())
            st["zeros"] += int((a == 0).sum().item())
            act_mask = a.abs() > 0.05
            st["active"] += int(act_mask.sum().item())
            ever = (flat.abs() > 0.05).any(dim=0).cpu()
            if st["neuron_ever_active"] is None:
                st["neuron_ever_active"] = ever
            else:
                st["neuron_ever_active"] |= ever

        hooks.append(ffn.down.register_forward_pre_hook(_hook))

    try:
        base_ce = _mean_ce(model, token_batches, dev)
    finally:
        for h in hooks:
            h.remove()

    per_module: dict[str, dict[str, float | str]] = {}
    sample_abs_p_values: list[torch.Tensor] = []
    for name, st in stats.items():
        cnt = st["count"]
        var, kurt = _exact_central_kurtosis(cnt, st["s1"], st["s2"], st["s3"], st["s4"])
        ever = st["neuron_ever_active"]
        dead_frac = float((~ever).float().mean().item()) if ever is not None else 1.0
        per_module[name] = {
            "category": st["category"],
            "kind": st["kind"],
            "kurtosis": kurt,
            "variance": var,
            "exact_zero_sparsity": (st["zeros"] / cnt) if cnt > 0 else 0.0,
            "firing_rate": (st["active"] / cnt) if cnt > 0 else 0.0,
            "dead_frac": dead_frac,
        }

    # Collect activation magnitude distribution on first batch for rho->tau fragility thresholds
    cap_hooks = []
    for _, _, ffn in ffns:
        def _cap(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            a = inp[0].detach().float().abs().reshape(-1)
            if a.numel() > 4096:
                a = a[:: max(1, a.numel() // 4096)]
            sample_abs_p_values.append(a.cpu())

        cap_hooks.append(ffn.down.register_forward_pre_hook(_cap))
    try:
        if token_batches:
            with torch.no_grad():
                _ = model(token_batches[0].to(device=dev, dtype=torch.long))
    finally:
        for h in cap_hooks:
            h.remove()

    all_abs = torch.cat(sample_abs_p_values) if sample_abs_p_values else torch.zeros(1)
    fragility_curve: dict[str, dict[str, float]] = {}
    saved_dz = [(ffn, ffn.deadzone_tau, ffn.deadzone_mode) for _, _, ffn in ffns]
    try:
        for rho in rhos:
            r = float(rho)
            if r <= 0.0:
                fragility_curve[f"{r:.2f}"] = {"tau": 0.0, "ce": base_ce, "delta_ce": 0.0}
                continue
            nz = all_abs[all_abs > 0]
            tau = float(torch.quantile(nz, min(max(r, 0.0), 1.0)).item()) if nz.numel() > 0 else 0.0
            for _, _, ffn in ffns:
                ffn.deadzone_tau = tau
                ffn.deadzone_mode = "hard_ste"
            ce_r = _mean_ce(model, token_batches, dev)
            fragility_curve[f"{r:.2f}"] = {"tau": tau, "ce": ce_r, "delta_ce": ce_r - base_ce}
    finally:
        for ffn, old_tau, old_mode in saved_dz:
            ffn.deadzone_tau = old_tau
            ffn.deadzone_mode = old_mode
        if was_training:
            model.train()

    # Optional W_down cosine lineage against parent checkpoint
    lineage: dict[str, float] = {}
    if parent_state_dict is not None:
        sd = model.state_dict()
        for name, _, _ in ffns:
            k = f"{name}.down.weight"
            if k in sd and k in parent_state_dict and sd[k].shape == parent_state_dict[k].shape:
                w = sd[k].detach().float().reshape(-1)
                p = parent_state_dict[k].detach().to(w.device, dtype=torch.float32).reshape(-1)
                denom = (w.norm() * p.norm()).clamp(min=1e-12)
                lineage[k] = float((torch.dot(w, p) / denom).item())

    # Aggregate summary
    seen_mods = [m for m in per_module.values() if m["firing_rate"] > 0.0 or m["exact_zero_sparsity"] > 0.0]
    mean_kurt = sum(float(m["kurtosis"]) for m in seen_mods) / max(1, len(seen_mods))
    mean_sparsity = sum(float(m["exact_zero_sparsity"]) for m in seen_mods) / max(1, len(seen_mods))
    mean_dead = sum(float(m["dead_frac"]) for m in seen_mods) / max(1, len(seen_mods))
    mixer_kinds = [getattr(b, "kind", "unknown") for b in getattr(model, "layers", ())]

    return {
        "base_ce": base_ce,
        "mean_kurtosis": mean_kurt,
        "mean_exact_zero_sparsity": mean_sparsity,
        "mean_dead_frac": mean_dead,
        "mixer_breakdown": {str(i): k for i, k in enumerate(mixer_kinds)},
        "fragility_curve": fragility_curve,
        "per_module": per_module,
        "w_down_lineage_cosine": lineage,
        "verdict": "PASS" if mean_dead < 0.90 else "WARN",
    }


def _encode_probe_doc(tok: Any, text: str, max_len: int) -> tuple[list[int], int]:
    full_ids = list(tok.encode(text))
    if len(full_ids) < 2:
        return [], 0
    ids = full_ids[: max(2, int(max_len))]
    if callable(getattr(tok, "decode", None)):
        dec = tok.decode(ids[1:])
        if isinstance(dec, str) and dec:
            return ids, max(1, len(dec.encode("utf-8")))
    raw_bytes = max(1, len(text.encode("utf-8")))
    n_bytes = max(1, round(raw_bytes * ((len(ids) - 1) / max(1, len(full_ids)))))
    return ids, n_bytes


def _extract_layer_idx(name: str) -> int | None:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _pairwise_stream_cosine(X: torch.Tensor) -> tuple[float, float]:
    """Compute mean and max off-diagonal pairwise cosine across mHC streams `(B, T, N, C)`."""
    if X.ndim != 4 or X.shape[-2] < 2:
        return 0.0, 0.0
    n_s = int(X.shape[-2])
    xf = F.normalize(X.detach().float().reshape(-1, n_s, X.shape[-1]), dim=-1, eps=1e-8)
    sim = torch.matmul(xf, xf.transpose(-1, -2))  # (M, N, N)
    eye = torch.eye(n_s, dtype=torch.bool, device=sim.device)
    off = sim[:, ~eye].mean(dim=0)  # mean over tokens per (i, j) pair
    return float(off.mean().item()), float(off.max().item())


_RECURRENT_MIXER_KINDS: frozenset[str] = frozenset(
    {
        "deltanet",
        "kda",
        "gdn",
        "gdn2",
        "gla",
        "ssm",
        "mamba",
        "log_linear",
        "deltaproduct",
        "titans",
        "rwkv",
    }
)
_GLOBAL_ATTN_MIXER_KINDS: frozenset[str] = frozenset({"attn", "mla", "branch", "nope", "fox", "attention"})


def _top1_to_median_ratio(vec: torch.Tensor) -> float:
    """Compute outlier ratio using positive active channels to avoid zero-median explosion."""
    if vec.numel() == 0:
        return 0.0
    mx = float(vec.max().item())
    if mx <= 0.0:
        return 0.0
    pos = vec[vec > 1e-6]
    denom = float(pos.median().item()) if pos.numel() > 0 else float(vec.mean().item())
    return (mx / denom) if denom > 1e-9 else 0.0


def _detect_lookout_layers(model: nn.Module, lookout_layers: Sequence[int] | None = None) -> list[int]:
    """Detect global NoPE/FoX attention lookout layers (e.g. `[3, 7, 11, 15, 19]` on 4:1 GDN/Attn hulls)."""
    layers = list(getattr(model, "layers", ()))
    n = len(layers)
    if n == 0:
        return []
    if lookout_layers is not None:
        return sorted({int(i) for i in lookout_layers if 0 <= int(i) < n})
    detected: list[int] = []
    for i, blk in enumerate(layers):
        kind = str(getattr(blk, "kind", "") or "").strip().lower()
        if kind in _GLOBAL_ATTN_MIXER_KINDS:
            detected.append(i)
        elif kind not in _RECURRENT_MIXER_KINDS and getattr(blk, "attn", None) is not None:
            detected.append(i)
    if detected and len(detected) < n:
        return detected
    # Pure transformer or no explicit mixer metadata: sample up to 5 evenly spaced layers incl. last.
    if n <= 5:
        return list(range(n))
    idxs = {round(k * (n - 1) / 4.0) for k in range(5)}
    idxs.add(n - 1)
    return sorted(int(i) for i in idxs if 0 <= int(i) < n)


def compute_cammarata_brain_state(
    model: nn.Module,
    tok: Any,
    domain_texts: dict[str, Sequence[str]] | None = None,
    *,
    max_len: int = 256,
    max_docs_per_domain: int = 6,
    weak_q: float = 0.50,
    active_threshold: float = 0.05,
    lookout_layers: Sequence[int] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Fast 2-pass streaming Cammarata brain-state telemetry for dense, AttnRes, mHC & MoE hulls.

    Pass 1 (unperturbed):
      - Scale-invariant activations `a_i = h_i * ||W_down[:, i]||_2`
      - Exact per-neuron central (Pearson) kurtosis from float64 raw moments `s1..s4`
      - Per-domain mean `|a_i|` -> normalized `domain_entropy = H(p_d) / ln(D)`
      - Per-module quantile threshold `tau_m` at `q = weak_q`
      - Global NoPE/FoX lookout layer `max_abs` FFN & residual-stream outlier tracking
      - Optional AttnRes shelf softmax entropy + query L2 norms
      - Optional mHC pairwise off-diagonal stream cosine + per-stream L2 norms

    Pass 2 (`weak_q` ablation):
      - Computes exact `f_rel10` (`frac(|a_i| > 0.10 * max_abs[m, i])`) BEFORE clamping
      - Zeroes `|a_i| < tau_m` and measures `q50_ablation_bpb_delta = q50_bpb - base_bpb`
    """
    import nothingup.kernel.models.gpt_torch_ext as _gpt_ext_mod

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = bool(model.training)
    model.eval()
    sources = domain_texts if domain_texts is not None else DEFAULT_BRAIN_PROBE_TEXTS
    ln2 = math.log(2.0)

    # Encode probe documents cleanly per domain
    encoded_docs: list[tuple[str, list[int], int]] = []
    domain_names: list[str] = []
    for dom in sorted(sources.keys()):
        cap = max(1, int(max_docs_per_domain))
        dom_added = 0
        for txt in sources[dom]:
            if dom_added >= cap:
                break
            ids, nb = _encode_probe_doc(tok, str(txt), max_len)
            if ids:
                encoded_docs.append((dom, ids, nb))
                dom_added += 1
        if dom_added > 0:
            domain_names.append(dom)

    if not encoded_docs:
        raise ValueError("compute_cammarata_brain_state received no valid documents (>=2 tokens)")
    dom_to_idx = {d: i for i, d in enumerate(domain_names)}
    n_domains = len(domain_names)

    ffns = _iter_ffn_modules(model)
    lookout_idxs = _detect_lookout_layers(model, lookout_layers=lookout_layers)
    lookout_set = set(lookout_idxs)
    lookout_resid_max: dict[int, torch.Tensor | None] = {li: None for li in lookout_idxs}
    col_norms: dict[str, torch.Tensor] = {}
    mod_state: dict[str, dict[str, Any]] = {}
    for name, cat, ffn in ffns:
        d_h = int(ffn.down.in_features)
        cn = ffn.down.weight.detach().float().norm(dim=0).to(device=dev)
        col_norms[name] = cn
        li = _extract_layer_idx(name)
        mod_state[name] = {
            "category": cat,
            "layer_idx": li,
            "count": 0,
            "s1": torch.zeros(d_h, dtype=torch.float64),
            "s2": torch.zeros(d_h, dtype=torch.float64),
            "s3": torch.zeros(d_h, dtype=torch.float64),
            "s4": torch.zeros(d_h, dtype=torch.float64),
            "max_abs": torch.zeros(d_h, dtype=torch.float32),
            "raw_max_abs": torch.zeros(d_h, dtype=torch.float32) if (li in lookout_set) else None,
            "active_cnt": 0,
            "dom_abs_sum": torch.zeros((n_domains, d_h), dtype=torch.float64),
            "dom_tok_cnt": [0] * n_domains,
            "samples": [],
        }

    cur_dom_idx = 0
    has_attn_res = bool(getattr(model, "attn_res", False))
    has_mhc = bool(getattr(model, "mhc", False))
    ar_entropies: list[float] = []
    ar_entropies_norm: list[float] = []
    mhc_cos_means: list[float] = []
    mhc_cos_maxes: list[float] = []
    mhc_cos_by_layer: dict[int, list[float]] = {}
    mhc_cos_max_by_layer: dict[int, list[float]] = {}
    mhc_stream_norm_acc: list[torch.Tensor] = []

    def _record_shelf_entropy(queries: torch.Tensor, norm: nn.Module, shelves: Sequence[torch.Tensor], *, per_stream: bool) -> None:
        if len(shelves) < 2:
            return
        with torch.no_grad():
            V = torch.stack(list(shelves), dim=0)
            K = norm(V).float()
            if per_stream:
                N_s = queries.shape[0]
                logits = (K * queries.float().view(1, 1, 1, N_s, -1)).sum(dim=-1)
            else:
                logits = (K * queries.float()).sum(dim=-1)
            p = torch.softmax(logits, dim=0).clamp(min=1e-12)
            H = -(p * p.log()).sum(dim=0)
            h_mean = float(H.mean().item())
            ar_entropies.append(h_mean)
            ar_entropies_norm.append(h_mean / math.log(float(len(shelves))))

    def _record_mhc_state(X: torch.Tensor, layer_idx: int | None = None) -> None:
        if X.ndim != 4 or X.shape[-2] < 2:
            return
        c_mean, c_max = _pairwise_stream_cosine(X)
        mhc_cos_means.append(c_mean)
        mhc_cos_maxes.append(c_max)
        if layer_idx is not None:
            mhc_cos_by_layer.setdefault(int(layer_idx), []).append(c_mean)
            mhc_cos_max_by_layer.setdefault(int(layer_idx), []).append(c_max)
        mhc_stream_norm_acc.append(X.detach().float().norm(dim=-1).mean(dim=(0, 1)).cpu())

    # Temporary Pass-1 hooks & method wrappers (unconditionally restored in finally)
    hooks = []
    patched_res_inputs: list[tuple[Any, Any]] = []
    patched_mhc_steps: list[tuple[Any, str, Any]] = []
    orig_ps_mix = getattr(_gpt_ext_mod, "per_stream_res_mix", None)

    for name, _, ffn in ffns:
        def _p1_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _name: str = name) -> None:
            h = inp[0].detach()
            if h.numel() == 0:
                return
            st = mod_state[_name]
            cn = col_norms[_name]
            a = (h.float() * cn).reshape(-1, cn.shape[0])
            a_cpu64 = a.cpu().to(torch.float64)
            n_tok = int(a.shape[0])
            st["count"] += n_tok
            st["s1"] += a_cpu64.sum(dim=0)
            a2 = a_cpu64 * a_cpu64
            st["s2"] += a2.sum(dim=0)
            st["s3"] += (a2 * a_cpu64).sum(dim=0)
            st["s4"] += (a2 * a2).sum(dim=0)
            a_abs = a.abs()
            st["max_abs"] = torch.maximum(st["max_abs"], a_abs.max(dim=0).values.cpu())
            if st["raw_max_abs"] is not None:
                h_flat_abs = h.detach().float().abs().reshape(-1, cn.shape[0])
                st["raw_max_abs"] = torch.maximum(st["raw_max_abs"], h_flat_abs.max(dim=0).values.cpu())
            st["active_cnt"] += int((a_abs > float(active_threshold)).sum().item())
            st["dom_abs_sum"][cur_dom_idx] += a_abs.cpu().to(torch.float64).sum(dim=0)
            st["dom_tok_cnt"][cur_dom_idx] += n_tok
            flat_abs = a_abs.reshape(-1)
            if flat_abs.numel() > 4096:
                flat_abs = flat_abs[:: max(1, flat_abs.numel() // 4096)]
            st["samples"].append(flat_abs.cpu())

        hooks.append(ffn.down.register_forward_pre_hook(_p1_hook))

    model_layers = list(getattr(model, "layers", ()))
    for li in lookout_idxs:
        if 0 <= li < len(model_layers):
            def _resid_hook(_m: nn.Module, _inp: tuple[Any, ...], out: Any, _li: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                if not isinstance(t, torch.Tensor) or t.numel() == 0:
                    return
                r_max = t.detach().float().abs().reshape(-1, t.shape[-1]).max(dim=0).values.cpu()
                prev = lookout_resid_max[_li]
                lookout_resid_max[_li] = r_max if prev is None else torch.maximum(prev, r_max)

            hooks.append(model_layers[li].register_forward_hook(_resid_hook))

    if has_attn_res:
        for blk in getattr(model, "layers", ()):
            if hasattr(blk, "res_input") and not getattr(blk, "res_per_stream", False):
                orig_fn = blk.res_input
                patched_res_inputs.append((blk, orig_fn))

                def _wrap_res(which: int, sources_in: list[torch.Tensor], *, output_norm=None, _orig=orig_fn, _blk=blk):
                    q_param = getattr(_blk, f"res{which}", None)
                    q_norm = getattr(_blk, f"res{which}_norm", None)
                    if q_param is not None and q_norm is not None:
                        _record_shelf_entropy(q_param, q_norm, sources_in, per_stream=False)
                    return _orig(which, sources_in, output_norm=output_norm)

                blk.res_input = _wrap_res  # type: ignore[method-assign]
        if orig_ps_mix is not None and any(getattr(b, "res_per_stream", False) for b in getattr(model, "layers", ())):
            def _wrap_ps(queries, norm, shelves, *, express_lane=None):
                _record_shelf_entropy(queries, norm, shelves, per_stream=True)
                return orig_ps_mix(queries, norm, shelves, express_lane=express_lane)

            _gpt_ext_mod.per_stream_res_mix = _wrap_ps  # type: ignore[assignment]

    if has_mhc:
        for li, blk in enumerate(getattr(model, "layers", ())):
            for mname in ("mhc_res_step", "mhc_step"):
                if hasattr(blk, mname):
                    orig_m = getattr(blk, mname)
                    patched_mhc_steps.append((blk, mname, orig_m))

                    def _make_wrap(_orig, _li: int = li):
                        def _wm(*args, **kwargs):
                            out = _orig(*args, **kwargs)
                            if isinstance(out, tuple) and isinstance(out[0], torch.Tensor):
                                _record_mhc_state(out[0], layer_idx=_li)
                            return out

                        return _wm

                    setattr(blk, mname, _make_wrap(orig_m))

    total_bytes = sum(nb for _, _, nb in encoded_docs)
    base_nll = 0.0
    try:
        with torch.no_grad():
            for dom, ids, _ in encoded_docs:
                cur_dom_idx = dom_to_idx[dom]
                t = torch.tensor([ids], dtype=torch.long, device=dev)
                lg = model(t[:, :-1])
                base_nll += float(
                    F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), t[:, 1:].reshape(-1), reduction="sum").item()
                )
    finally:
        for h in hooks:
            h.remove()
        for blk, orig_fn in patched_res_inputs:
            blk.res_input = orig_fn
        if orig_ps_mix is not None:
            _gpt_ext_mod.per_stream_res_mix = orig_ps_mix
        for blk, mname, orig_m in patched_mhc_steps:
            setattr(blk, mname, orig_m)

    base_bpb = base_nll / max(1e-9, total_bytes * ln2)

    # Aggregate Pass-1 exact central kurtosis, domain entropy & quantile thresholds tau_m
    all_kurt_vals: list[float] = []
    per_layer_kurt: dict[str, list[float]] = {}
    all_dom_ent: list[float] = []
    total_active = 0
    total_elems = 0
    tau_by_mod: dict[str, float] = {}
    max_abs_by_mod: dict[str, torch.Tensor] = {}

    for name, st in mod_state.items():
        cnt = st["count"]
        d_h = int(st["s1"].numel())
        max_abs_by_mod[name] = st["max_abs"].to(device=dev)
        total_active += int(st["active_cnt"])
        total_elems += cnt * d_h
        if cnt > 0:
            mu = st["s1"] / cnt
            m2 = st["s2"] / cnt - mu * mu
            valid = m2 > 1e-18
            if valid.any():
                m4 = (
                    st["s4"][valid] / cnt
                    - 4.0 * mu[valid] * (st["s3"][valid] / cnt)
                    + 6.0 * (mu[valid] ** 2) * (st["s2"][valid] / cnt)
                    - 3.0 * (mu[valid] ** 4)
                )
                kvals = torch.clamp(m4 / (m2[valid] ** 2), min=0.0)
                k_mean_mod = float(kvals.mean().item())
                all_kurt_vals.extend(kvals.tolist())
                li = st["layer_idx"]
                lkey = str(li) if li is not None else name
                per_layer_kurt.setdefault(lkey, []).append(k_mean_mod)

            if n_domains >= 2:
                dom_means = torch.zeros((n_domains, d_h), dtype=torch.float64)
                for di in range(n_domains):
                    dc = st["dom_tok_cnt"][di]
                    if dc > 0:
                        dom_means[di] = st["dom_abs_sum"][di] / float(dc)
                denom = dom_means.sum(dim=0)
                active_n = (st["max_abs"] > float(active_threshold)) & (denom > 1e-12)
                if active_n.any():
                    probs = dom_means[:, active_n] / denom[active_n].unsqueeze(0)
                    probs = probs.clamp(min=1e-12)
                    ent = -(probs * probs.log()).sum(dim=0) / math.log(float(n_domains))
                    all_dom_ent.extend(ent.clamp(0.0, 1.0).tolist())

        s_cat = torch.cat(st["samples"]) if st["samples"] else torch.zeros(1)
        nz = s_cat[s_cat > 0]
        tau_by_mod[name] = float(torch.quantile(nz, min(max(float(weak_q), 0.0), 1.0)).item()) if nz.numel() > 0 else 0.0

    # Pass 2: exact f_rel10 (before clamping) + weak_q ablation BPB delta
    f_rel10_hits = 0
    f_rel10_total = 0
    zeroed_hits = 0
    zeroed_total = 0
    p2_hooks = []
    for name, _, ffn in ffns:
        tau_m = tau_by_mod[name]
        cn = col_norms[name]
        mx_m = max_abs_by_mod[name]
        nz_neurons = mx_m > 1e-8

        def _p2_hook(
            _m: nn.Module,
            inp: tuple[torch.Tensor, ...],
            _cn: torch.Tensor = cn,
            _mx: torch.Tensor = mx_m,
            _nz: torch.Tensor = nz_neurons,
            _tau: float = tau_m,
        ) -> tuple[torch.Tensor, ...]:
            nonlocal f_rel10_hits, f_rel10_total, zeroed_hits, zeroed_total
            h = inp[0]
            if h.numel() == 0:
                return inp
            a_abs = (h.detach().float() * _cn).abs()
            if _nz.any():
                thr10 = 0.10 * _mx
                f_rel10_hits += int(((a_abs > thr10) & _nz).sum().item())
                f_rel10_total += int(a_abs.reshape(-1, a_abs.shape[-1]).shape[0]) * int(_nz.sum().item())
            if _tau > 0.0:
                keep = a_abs >= _tau
                zeroed_hits += int((~keep).sum().item())
                zeroed_total += int(keep.numel())
                h_clamped = torch.where(keep, h, torch.zeros_like(h))
                return (h_clamped, *inp[1:])
            return inp

        p2_hooks.append(ffn.down.register_forward_pre_hook(_p2_hook))

    q50_nll = 0.0
    try:
        with torch.no_grad():
            for _, ids, _ in encoded_docs:
                t = torch.tensor([ids], dtype=torch.long, device=dev)
                lg = model(t[:, :-1])
                q50_nll += float(
                    F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), t[:, 1:].reshape(-1), reduction="sum").item()
                )
    finally:
        for h in p2_hooks:
            h.remove()
        if was_training:
            model.train()

    q50_bpb = q50_nll / max(1e-9, total_bytes * ln2)
    q50_delta = q50_bpb - base_bpb
    kurt_t = torch.tensor(all_kurt_vals, dtype=torch.float64) if all_kurt_vals else torch.zeros(1, dtype=torch.float64)
    kurt_mean = float(kurt_t.mean().item())
    kurt_median = float(kurt_t.median().item())
    f_rel10 = float(f_rel10_hits / max(1, f_rel10_total))
    firing_rate = float(total_active / max(1, total_elems))
    dom_ent_mean = float(sum(all_dom_ent) / len(all_dom_ent)) if all_dom_ent else 0.0
    zeroed_frac = float(zeroed_hits / max(1, zeroed_total))

    flat_metrics: dict[str, float] = {
        "cammarata_base_bpb": round(base_bpb, 6),
        "cammarata_kurtosis_mean": round(kurt_mean, 4),
        "cammarata_kurtosis_median": round(kurt_median, 4),
        "cammarata_f_rel10": round(f_rel10, 6),
        "cammarata_firing_rate": round(firing_rate, 6),
        "cammarata_domain_entropy": round(dom_ent_mean, 6),
        "cammarata_q50_bpb_delta": round(q50_delta, 6),
        "cammarata_q50_zeroed_frac": round(zeroed_frac, 6),
    }

    if "18" in per_layer_kurt and per_layer_kurt["18"]:
        flat_metrics["cammarata_l18_kurtosis_mean"] = round(sum(per_layer_kurt["18"]) / len(per_layer_kurt["18"]), 4)

    attn_res_info: dict[str, float] | None = None
    if has_attn_res:
        q_norms: list[float] = []
        for pname, p in model.named_parameters():
            leaf = pname.rsplit(".", 1)[-1]
            if leaf in ("res1", "res2", "res_f"):
                q_norms.append(float(p.detach().float().norm().item()))
        ar_ent = float(sum(ar_entropies) / len(ar_entropies)) if ar_entropies else 0.0
        ar_ent_norm = float(sum(ar_entropies_norm) / len(ar_entropies_norm)) if ar_entropies_norm else 0.0
        ar_qnorm = float(sum(q_norms) / len(q_norms)) if q_norms else 0.0
        attn_res_info = {
            "entropy_mean": round(ar_ent, 6),
            "entropy_norm": round(ar_ent_norm, 6),
            "query_norm_mean": round(ar_qnorm, 6),
        }
        flat_metrics["cammarata_attn_res_entropy"] = attn_res_info["entropy_mean"]
        flat_metrics["cammarata_attn_res_entropy_norm"] = attn_res_info["entropy_norm"]
        flat_metrics["cammarata_attn_res_query_norm"] = attn_res_info["query_norm_mean"]

    mhc_info: dict[str, Any] | None = None
    if has_mhc and mhc_cos_means:
        cos_mean = float(sum(mhc_cos_means) / len(mhc_cos_means))
        cos_max = float(max(mhc_cos_maxes))
        s_norms = (
            [round(float(v), 4) for v in torch.stack(mhc_stream_norm_acc).mean(dim=0).tolist()]
            if mhc_stream_norm_acc
            else []
        )
        per_layer_mhc: dict[str, dict[str, float]] = {}
        for li in sorted(mhc_cos_by_layer):
            vals = mhc_cos_by_layer[li]
            mvals = mhc_cos_max_by_layer[li]
            if vals:
                per_layer_mhc[str(li)] = {
                    "stream_cosine_mean": round(sum(vals) / len(vals), 6),
                    "stream_cosine_max": round(max(mvals), 6),
                }
        mhc_info = {
            "stream_cosine_mean": round(cos_mean, 6),
            "stream_cosine_max": round(cos_max, 6),
            "stream_norms": s_norms,
            "per_layer": per_layer_mhc,
        }
        flat_metrics["cammarata_mhc_stream_cosine_mean"] = mhc_info["stream_cosine_mean"]
        flat_metrics["cammarata_mhc_stream_cosine_max"] = mhc_info["stream_cosine_max"]
        n_model_layers = len(model_layers)
        penult_idx = (
            (n_model_layers - 2)
            if n_model_layers >= 2
            else (max(mhc_cos_by_layer) if mhc_cos_by_layer else None)
        )
        if penult_idx is not None and str(penult_idx) in per_layer_mhc:
            flat_metrics["cammarata_mhc_penultimate_stream_cosine_mean"] = per_layer_mhc[str(penult_idx)][
                "stream_cosine_mean"
            ]
        if "18" in per_layer_mhc:
            flat_metrics["cammarata_mhc_l18_stream_cosine_mean"] = per_layer_mhc["18"]["stream_cosine_mean"]

    # Per-lookout-layer FFN & residual-stream channel outlier summary (L3, L7, L11, L15, L19)
    lookout_outliers: dict[str, Any] = {}
    lookout_max_abs_overall = 0.0
    lookout_max_ratio_overall = 0.0
    for li in lookout_idxs:
        ffn_vec_parts: list[torch.Tensor] = []
        raw_vec_parts: list[torch.Tensor] = []
        for st in mod_state.values():
            if st["layer_idx"] == li:
                ffn_vec_parts.append(st["max_abs"])
                if st["raw_max_abs"] is not None:
                    raw_vec_parts.append(st["raw_max_abs"])
        if ffn_vec_parts:
            ffn_vec = torch.cat(ffn_vec_parts, dim=0)
            ffn_max = float(ffn_vec.max().item())
            ffn_top1_idx = int(ffn_vec.argmax().item())
            ffn_ratio = _top1_to_median_ratio(ffn_vec)
            k_top = min(5, int(ffn_vec.numel()))
            top_vals, top_idxs = torch.topk(ffn_vec, k=k_top)
            top5 = [{"neuron": int(ti), "max_abs": round(float(tv), 4)} for tv, ti in zip(top_vals.tolist(), top_idxs.tolist(), strict=True)]
        else:
            ffn_max, ffn_top1_idx, ffn_ratio, top5 = 0.0, 0, 0.0, []
        ffn_raw_max = float(torch.cat(raw_vec_parts, dim=0).max().item()) if raw_vec_parts else 0.0
        rmax_vec = lookout_resid_max.get(li)
        if rmax_vec is not None and rmax_vec.numel() > 0:
            resid_max = float(rmax_vec.max().item())
            resid_top1_idx = int(rmax_vec.argmax().item())
            resid_ratio = _top1_to_median_ratio(rmax_vec)
        else:
            resid_max, resid_top1_idx, resid_ratio = 0.0, 0, 0.0
        lookout_outliers[str(li)] = {
            "layer_index": int(li),
            "ffn_max_abs": round(ffn_max, 4),
            "ffn_top1_neuron": ffn_top1_idx,
            "ffn_top1_to_median_ratio": round(ffn_ratio, 4),
            "ffn_raw_max_abs": round(ffn_raw_max, 4),
            "resid_max_abs": round(resid_max, 4),
            "resid_top1_channel": resid_top1_idx,
            "resid_top1_to_median_ratio": round(resid_ratio, 4),
            "top5_neurons": top5,
        }
        flat_metrics[f"cammarata_lookout_l{li}_ffn_max_abs"] = round(ffn_max, 4)
        flat_metrics[f"cammarata_lookout_l{li}_resid_max_abs"] = round(resid_max, 4)
        lookout_max_abs_overall = max(lookout_max_abs_overall, ffn_max, resid_max)
        lookout_max_ratio_overall = max(lookout_max_ratio_overall, ffn_ratio, resid_ratio)
    if lookout_idxs:
        flat_metrics["cammarata_lookout_max_abs"] = round(lookout_max_abs_overall, 4)
        flat_metrics["cammarata_lookout_max_ratio"] = round(lookout_max_ratio_overall, 4)

    return {
        "n_docs": len(encoded_docs),
        "n_domains": n_domains,
        "weak_q": float(weak_q),
        "base_bpb": round(base_bpb, 6),
        "q50_bpb": round(q50_bpb, 6),
        "q50_ablation_bpb_delta": round(q50_delta, 6),
        "q50_zeroed_frac": round(zeroed_frac, 6),
        "kurtosis_mean": round(kurt_mean, 4),
        "kurtosis_median": round(kurt_median, 4),
        "f_rel10": round(f_rel10, 6),
        "firing_rate": round(firing_rate, 6),
        "domain_entropy": round(dom_ent_mean, 6),
        "per_layer_kurtosis": {k: round(sum(vs) / len(vs), 4) for k, vs in sorted(per_layer_kurt.items())},
        "lookout_layers": lookout_idxs,
        "lookout_outliers": lookout_outliers,
        "attn_res": attn_res_info,
        "mhc": mhc_info,
        "flat_metrics": flat_metrics,
    }


def evaluate_rlvr_crystallization_gate(
    model: nn.Module,
    eval_fn: Callable[[nn.Module], dict[str, float]],
    calibration_batches: Sequence[torch.Tensor],
    *,
    quantiles: Sequence[float] = (0.50, 0.90),
    max_drop_q50: float = 0.02,
    max_drop_q90: float = 0.05,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Stage 3D RLVR diamond-crystallization resilience gate under `q=0.50 / q=0.90` FFN ablation.

    Calibrates per-FFN-module scale-invariant `|a_i| = |h_i| * ||W_down[:, i]||_2` thresholds on
    `calibration_batches`, then invokes `eval_fn(model)` at baseline and at each quantile with
    temporary forward pre-hooks. Always removes hooks and restores training mode in `finally:`.
    """
    if not calibration_batches:
        raise ValueError("calibration_batches must be non-empty")
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = bool(model.training)
    model.eval()
    ffns = _iter_ffn_modules(model)
    col_norms = {name: ffn.down.weight.detach().float().norm(dim=0).to(device=dev) for name, _, ffn in ffns}
    samples: dict[str, list[torch.Tensor]] = {name: [] for name, _, _ in ffns}

    cal_hooks = []
    for name, _, ffn in ffns:
        cn = col_norms[name]

        def _cal(_m: nn.Module, inp: tuple[torch.Tensor, ...], _n: str = name, _cn: torch.Tensor = cn) -> None:
            h = inp[0].detach()
            if h.numel() == 0:
                return
            a_abs = (h.float() * _cn).abs().reshape(-1)
            if a_abs.numel() > 8192:
                a_abs = a_abs[:: max(1, a_abs.numel() // 8192)]
            samples[_n].append(a_abs.cpu())

        cal_hooks.append(ffn.down.register_forward_pre_hook(_cal))

    try:
        with torch.no_grad():
            for tok in calibration_batches:
                _ = model(tok.to(device=dev, dtype=torch.long))
    finally:
        for h in cal_hooks:
            h.remove()

    taus_by_q: dict[float, dict[str, float]] = {}
    for q in quantiles:
        qf = float(q)
        if not (0.0 < qf < 1.0):
            raise ValueError(f"quantile must be in (0.0, 1.0), got {q!r}")
        taus_by_q[qf] = {}
        for name, _, _ in ffns:
            sc = torch.cat(samples[name]) if samples[name] else torch.zeros(1)
            nz = sc[sc > 0]
            taus_by_q[qf][name] = float(torch.quantile(nz, qf).item()) if nz.numel() > 0 else 0.0

    try:
        with torch.no_grad():
            base_scores = {k: float(v) for k, v in eval_fn(model).items()}

        results_by_q: dict[str, dict[str, Any]] = {}
        worst_drop_q50 = 0.0
        worst_drop_q90 = 0.0
        for q in quantiles:
            qf = float(q)
            zeroed = 0
            total = 0
            ab_hooks = []
            for name, _, ffn in ffns:
                tau_m = taus_by_q[qf][name]
                cn = col_norms[name]

                def _ab(
                    _m: nn.Module,
                    inp: tuple[torch.Tensor, ...],
                    _cn: torch.Tensor = cn,
                    _tau: float = tau_m,
                ) -> tuple[torch.Tensor, ...]:
                    nonlocal zeroed, total
                    h = inp[0]
                    if _tau <= 0.0 or h.numel() == 0:
                        return inp
                    keep = (h.detach().float() * _cn).abs() >= _tau
                    zeroed += int((~keep).sum().item())
                    total += int(keep.numel())
                    return (torch.where(keep, h, torch.zeros_like(h)), *inp[1:])

                ab_hooks.append(ffn.down.register_forward_pre_hook(_ab))

            try:
                with torch.no_grad():
                    q_scores = {k: float(v) for k, v in eval_fn(model).items()}
            finally:
                for h in ab_hooks:
                    h.remove()

            deltas = {k: round(q_scores[k] - base_scores[k], 6) for k in base_scores if k in q_scores}
            worst_drop = max(0.0, max((-d for d in deltas.values()), default=0.0))
            if abs(qf - 0.50) < 0.05:
                worst_drop_q50 = max(worst_drop_q50, worst_drop)
            elif abs(qf - 0.90) < 0.05:
                worst_drop_q90 = max(worst_drop_q90, worst_drop)
            results_by_q[f"{qf:.2f}"] = {
                "scores": q_scores,
                "deltas": deltas,
                "worst_drop": round(worst_drop, 6),
                "zeroed_frac": round(zeroed / max(1, total), 6),
            }
    finally:
        if was_training:
            model.train()

    if worst_drop_q50 > float(max_drop_q50):
        verdict = "FAIL"
    elif worst_drop_q90 > float(max_drop_q90):
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "baseline": base_scores,
        "quantiles": results_by_q,
        "worst_drop_q50": round(worst_drop_q50, 6),
        "worst_drop_q90": round(worst_drop_q90, 6),
        "thresholds": {"max_drop_q50": float(max_drop_q50), "max_drop_q90": float(max_drop_q90)},
    }


def evaluate_prompt_choice_crystallization(
    model: nn.Module,
    tok: Any,
    items: Sequence[dict[str, Any]],
    *,
    quantiles: Sequence[float] = (0.50, 0.90),
    max_drop_q50: float = 0.02,
    max_drop_q90: float = 0.05,
    max_len: int = 512,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Score Watchdog/MCP prompt-choice items by unpadded mean completion logprob under crystallization ablation."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    if not items:
        raise ValueError("evaluate_prompt_choice_crystallization requires non-empty items")

    prepared: list[tuple[str, int, list[tuple[list[int], int]]]] = []
    cal_batches: list[torch.Tensor] = []
    for item in items:
        prompt = str(item["prompt"])
        choices = [str(c) for c in item["choices"]]
        label = int(item["label"])
        task = str(item.get("task") or "overall")
        p_ids = list(tok.encode(prompt))
        c_seqs: list[tuple[list[int], int]] = []
        for ch in choices:
            full_ids = list(tok.encode(prompt + ch))[: int(max_len)]
            p_len = min(len(p_ids), max(1, len(full_ids) - 1))
            if len(full_ids) < 2:
                continue
            c_seqs.append((full_ids, p_len))
        if c_seqs and 0 <= label < len(c_seqs):
            prepared.append((task, label, c_seqs))
            if len(cal_batches) < 8:
                cal_batches.append(torch.tensor([c_seqs[label][0]], dtype=torch.long))

    if not prepared:
        raise ValueError("No valid tokenized prompt-choice items")

    def _eval_fn(mod: nn.Module) -> dict[str, float]:
        overall_ok = 0
        by_task: dict[str, list[int]] = {}
        for task, label, c_seqs in prepared:
            best_i = 0
            best_lp = -float("inf")
            for ci, (full_ids, p_len) in enumerate(c_seqs):
                t = torch.tensor([full_ids], dtype=torch.long, device=dev)
                lg = mod(t[:, :-1]).float()
                logp = F.log_softmax(lg, dim=-1)
                start = max(0, p_len - 1)
                tgt = t[:, start + 1 :]
                slice_lp = logp[:, start:, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                mean_lp = float(slice_lp.mean().item()) if slice_lp.numel() > 0 else -float("inf")
                if mean_lp > best_lp:
                    best_lp = mean_lp
                    best_i = ci
            hit = 1 if best_i == label else 0
            overall_ok += hit
            by_task.setdefault(task, []).append(hit)
        out: dict[str, float] = {"overall_acc": overall_ok / len(prepared)}
        for task, hits in sorted(by_task.items()):
            out[f"task_{task}_acc"] = sum(hits) / len(hits)
        return out

    res = evaluate_rlvr_crystallization_gate(
        model,
        _eval_fn,
        cal_batches,
        quantiles=quantiles,
        max_drop_q50=max_drop_q50,
        max_drop_q90=max_drop_q90,
        device=dev,
    )
    res["n_items"] = len(prepared)
    return res


__all__ = [
    "DEFAULT_BRAIN_PROBE_TEXTS",
    "compute_cammarata_brain_state",
    "evaluate_prompt_choice_crystallization",
    "evaluate_rlvr_crystallization_gate",
    "run_cleanliness_gate",
]
