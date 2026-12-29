#!/usr/bin/env python3
"""Generate publication-quality figures from `data/sub1b-dyad-attractors/analysis_summary.json`."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# Keep matplotlib cache inside a writable tmp directory in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig_nothingup"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ARCH_COLORS = {
    "gdn_hybrid": "#0ea5e9",        # sky blue (Ned Kelly, Qwen3.5, Olmicro)
    "mamba_hybrid": "#f97316",      # orange (Granite-H/1B, Falcon-H1)
    "mamba_ssm": "#ef4444",         # red (Mamba-130M/370M)
    "shortconv_hybrid": "#10b981",  # emerald (LFM2 / LFM2.5)
    "transformer_dense": "#6366f1", # indigo (Qwen3, SmolLM2, Pythia, etc.)
}

ARCH_LABELS = {
    "gdn_hybrid": "GDN Hybrid (Ned Kelly / Qwen3.5 / Olmicro)",
    "mamba_hybrid": "Mamba Hybrid (Granite-H / Falcon-H1)",
    "mamba_ssm": "Mamba Pure SSM",
    "shortconv_hybrid": "ShortConv Hybrid (LFM2)",
    "transformer_dense": "Dense Transformer",
}

TUNING_COLORS = {
    "op70-soup": "#0ea5e9",
    "instruct": "#6366f1",
    "reasoning": "#f59e0b",
    "tool-calling": "#10b981",
    "base": "#94a3b8",
}


def _short_name(vk: str, meta: dict[str, Any]) -> str:
    return str((meta.get(vk) or {}).get("model_name") or vk.split(":")[-1])


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.7)


def plot_fig1_sp_pca(summary: dict[str, Any], out_dir: Path) -> Path:
    e1 = summary.get("exp1_ko_geiping") or {}
    meta = summary.get("roster_meta") or {}
    centroids = e1.get("sp_centroids_2d") or {}
    mp_2d = e1.get("mp_endpoints_2d") or {}
    dis_2d = e1.get("sp_discussant_2d") or {}
    evr = e1.get("sp_pca_explained_variance_ratio") or [0.0, 0.0]
    top6 = list(summary.get("top6") or [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.4), dpi=160)

    # Panel A: All 38 models self-play basins in 2-D SP-PCA
    plotted_fams: set[str] = set()
    for vk, xy in centroids.items():
        m = meta.get(vk) or {}
        fam = m.get("arch_family", "transformer_dense")
        pm = float(m.get("params_m", 200.0))
        sz = 45 + 180 * (np.log10(max(pm, 10.0)) - 1.0) / 2.0
        lbl = ARCH_LABELS.get(fam, fam) if fam not in plotted_fams else None
        plotted_fams.add(fam)
        edge = "#0f172a" if vk in top6 else "white"
        lw = 1.8 if vk in top6 else 0.7
        ax1.scatter(xy[0], xy[1], s=sz, c=ARCH_COLORS.get(fam, "#64748b"), alpha=0.88, edgecolors=edge, linewidths=lw, label=lbl, zorder=4)
        if vk in top6 or pm <= 35 or pm >= 950 or "Mamba" in _short_name(vk, meta) or "GPT-2" in _short_name(vk, meta):
            ax1.annotate(_short_name(vk, meta), (xy[0], xy[1]), xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold" if vk in top6 else "normal", color="#0f172a")

    # Discussant ablation markers on Top-6
    for vk, dxy in dis_2d.items():
        if vk in centroids:
            cxy = centroids[vk]
            ax1.plot([cxy[0], dxy[0]], [cxy[1], dxy[1]], ":", color="#475569", lw=1.0, alpha=0.7, zorder=2)
            ax1.scatter(dxy[0], dxy[1], marker="^", s=55, c="#334155", alpha=0.85, zorder=5)

    ax1.set_title(f"A. Self-Play Endpoint Basins across {len(centroids)} Sub-1B Models (2-D SP-PCA)", fontsize=11, fontweight="bold")
    ax1.set_xlabel(f"SP-PC1 ({evr[0]*100:.1f}% var)")
    ax1.set_ylabel(f"SP-PC2 ({evr[1]*100:.1f}% var)")
    ax1.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.9)
    _style_ax(ax1)

    # Panel B: Top-6 round-robin mixed-play displacement vectors
    top6_colors = ["#0ea5e9", "#10b981", "#6366f1", "#ec4899", "#8b5cf6", "#f97316"]
    c_map = {vk: top6_colors[i % len(top6_colors)] for i, vk in enumerate(top6)}
    for vk in top6:
        if vk not in centroids:
            continue
        xy = centroids[vk]
        ax2.scatter(xy[0], xy[1], s=180, c=c_map[vk], edgecolors="#0f172a", linewidths=1.8, zorder=5, label=_short_name(vk, meta))
        ax2.annotate(_short_name(vk, meta), (xy[0], xy[1]), xytext=(6, 5), textcoords="offset points", fontsize=8.5, fontweight="bold")

    for pkey, pvals in mp_2d.items():
        parts = pkey.split("__vs__")
        if len(parts) != 2:
            continue
        a, b = parts
        if a in top6 and b in top6 and a in centroids and b in centroids:
            sa, sb = centroids[a], centroids[b]
            ma, mb = pvals["a_2d"], pvals["b_2d"]
            ax2.annotate("", xy=(ma[0], ma[1]), xytext=(sa[0], sa[1]), arrowprops=dict(arrowstyle="->", color=c_map[a], lw=1.1, alpha=0.65))
            ax2.annotate("", xy=(mb[0], mb[1]), xytext=(sb[0], sb[1]), arrowprops=dict(arrowstyle="->", color=c_map[b], lw=1.1, alpha=0.65))
            ax2.plot([ma[0], mb[0]], [ma[1], mb[1]], "--", color="#94a3b8", lw=0.7, alpha=0.5)

    ax2.set_title("B. Top-6 Round-Robin Mixed-Play Endpoint Pull (Self-Play → Mixed-Play)", fontsize=11, fontweight="bold")
    ax2.set_xlabel(f"SP-PC1 ({evr[0]*100:.1f}% var)")
    ax2.set_ylabel(f"SP-PC2 ({evr[1]*100:.1f}% var)")
    ax2.legend(loc="best", fontsize=8, frameon=True, framealpha=0.9)
    _style_ax(ax2)

    fig.tight_layout()
    out = out_dir / "fig1_ko_geiping_sp_pca_basins.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_malleability_dominance(summary: dict[str, Any], out_dir: Path) -> Path:
    e1 = summary.get("exp1_ko_geiping") or {}
    meta = summary.get("roster_meta") or {}
    m_prof = (e1.get("mixed_384d") or {}).get("models") or {}
    basins = (e1.get("basins_384d") or {}).get("models") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.2), dpi=160)

    # Panel A: All models ranked by malleability alpha (purple) & raw off-axis drift (orange) — Ko & Geiping Fig. 6
    ranked = sorted(m_prof.items(), key=lambda kv: kv[1]["malleability_alpha"])
    if len(ranked) > 22:
        # Show all anchors/top6 + top 8 most resistant + top 8 most malleable cleanly
        top6_set = set(summary.get("top6") or [])
        keep_keys = {k for k, _ in ranked[:9]} | {k for k, _ in ranked[-9:]} | (top6_set & set(m_prof))
        ranked = [kv for kv in ranked if kv[0] in keep_keys]

    names = [_short_name(k, meta) for k, _ in ranked]
    alphas = [v["malleability_alpha"] for _, v in ranked]
    offs = [v["raw_off_axis"] for _, v in ranked]
    y = np.arange(len(names))
    h = 0.38
    ax1.barh(y - h / 2, alphas, height=h, color="#7c3aed", alpha=0.88, label="Partnerward Pull α (Malleability)")
    ax1.barh(y + h / 2, offs, height=h, color="#f97316", alpha=0.82, label="Raw Off-Axis Drift δ⊥")
    ax1.axvline(0.0, color="#334155", lw=0.8)
    ax1.axvline(1.0, color="#94a3b8", lw=0.8, ls=":")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8)
    ax1.set_title("A. Mixed-Play Endpoint Decomposition (384-D Topic-Centered)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Displacement Along / Orthogonal to Self-Play Axis")
    ax1.legend(loc="lower right", fontsize=8)
    _style_ax(ax1)

    # Panel B: Parameter scale vs Net Dominance (colored by tuning) across ALL 38 models
    plotted_t: set[str] = set()
    for vk, prof in m_prof.items():
        m = meta.get(vk) or {}
        pm = float(m.get("params_m", 100.0))
        tun = m.get("tuning", "base")
        sb = float((basins.get(vk) or {}).get("S_basin", 1.5))
        dom = float(prof["net_dominance"])
        lbl = tun if tun not in plotted_t else None
        plotted_t.add(tun)
        ax2.scatter(pm, dom, s=45 + 32 * min(sb, 5.0), c=TUNING_COLORS.get(tun, "#64748b"), alpha=0.88, edgecolors="#0f172a", linewidths=0.8, label=lbl)
        if vk in (summary.get("top6") or []) or abs(dom) > 0.25 or pm <= 35:
            ax2.annotate(_short_name(vk, meta), (pm, dom), xytext=(5, 3), textcoords="offset points", fontsize=7.8)
    ax2.axhline(0.0, color="#334155", lw=1.0, ls="--")
    ax2.set_xscale("log")
    ax2.set_title("B. Model Scale vs. Net Directional Dominance Δ (bubble size ∝ S_basin)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Parameters (Millions, log scale)")
    ax2.set_ylabel("Net Dominance Δ (>0 pulls partners, <0 pulled by partners)")
    ax2.legend(loc="best", fontsize=8, title="Post-training", title_fontsize=8)
    _style_ax(ax2)

    fig.tight_layout()
    out = out_dir / "fig2_ko_geiping_malleability_dominance.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_discourse_traits(summary: dict[str, Any], out_dir: Path) -> Path:
    e1 = summary.get("exp1_ko_geiping") or {}
    meta = summary.get("roster_meta") or {}
    traits = e1.get("traits") or {}
    sp_sig = traits.get("self_play_signatures") or {}
    out_inf = traits.get("outgoing_trait_influence") or {}
    top6 = [vk for vk in (summary.get("top6") or []) if vk in sp_sig]
    anchors = [vk for vk in (summary.get("anchors") or []) if vk in out_inf]

    trait_cols = ["meta_commentary", "concession", "flattery", "rationality", "agreement", "rebuttal", "negativity", "intensity", "hedging"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)

    # Panel A: Self-play trait signature heatmap for Top-6 + diverse architectural reps
    extra = [vk for vk in sp_sig if vk not in top6]
    extra.sort(key=lambda k: (meta.get(k) or {}).get("params_m", 0))
    picks = top6 + extra[:: max(1, len(extra) // 6)][:6]
    mat = np.array([[sp_sig[vk].get(c, 0.0) for c in trait_cols] for vk in picks])
    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.75, float(mat.max())))
    ax1.set_xticks(range(len(trait_cols)))
    ax1.set_xticklabels([c.replace("_", "\n") for c in trait_cols], fontsize=8)
    ax1.set_yticks(range(len(picks)))
    ax1.set_yticklabels([_short_name(vk, meta) for vk in picks], fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax1.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if mat[i, j] > 0.45 else "#0f172a")
    fig.colorbar(im, ax=ax1, shrink=0.82, label="Mean Trait Score")
    ax1.set_title("A. Self-Play Discourse Signatures Across Representative Sub-1B Models", fontsize=10.5, fontweight="bold")

    # Panel B: Outgoing trait influence for the 4 Anchors + Top-6 on key transferable traits
    inf_models = [vk for vk in (summary.get("top6") or []) if vk in out_inf] or anchors
    focus_traits = ["flattery", "meta_commentary", "rationality", "agreement"]
    x = np.arange(len(inf_models))
    w = 0.19
    t_colors = ["#ec4899", "#8b5cf6", "#0ea5e9", "#10b981"]
    for idx_t, tr in enumerate(focus_traits):
        vals = [out_inf[vk].get(tr, 0.0) for vk in inf_models]
        ax2.bar(x + (idx_t - 1.5) * w, vals, width=w, color=t_colors[idx_t], label=tr.replace("_", " ").title(), alpha=0.9)
    ax2.axhline(0.0, color="#334155", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([_short_name(vk, meta) for vk in inf_models], rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylabel("Outgoing Partner Trait Shift τ̄ (Mixed − Partner Self-Play)")
    ax2.set_title("B. Asymmetric Trait Transfer Induced on Partners (Ko & Geiping Eq. 13)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="best", fontsize=8)
    _style_ax(ax2)

    fig.tight_layout()
    out = out_dir / "fig3_ko_geiping_discourse_traits.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig4_cal_restoring_force(summary: dict[str, Any], out_dir: Path) -> Path:
    e2 = summary.get("exp2_cal_restoring_force") or {}
    meta = summary.get("roster_meta") or {}
    models = e2.get("models") or {}
    agg = e2.get("aggregate_skeptic_by_arm") or {}

    arms = ["C0_unconditioned", "C1_prompt_persona", "C2_static_steer", "C3_cal_restoring"]
    arm_labels = ["C0 Uncond.", "C1 Prompt", "C2 Static Steer", "C3 CAL Restoring"]
    arm_colors = ["#94a3b8", "#f59e0b", "#6366f1", "#0ea5e9"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=160)

    # Panel A: Normalized distance trajectory across Pre -> Shock -> Post-Shock (mean across all 38 models)
    for arm, lbl, col in zip(arms, arm_labels, arm_colors, strict=True):
        pre_v, shk_v, pst_v = [], [], []
        for mdata in models.values():
            sk = ((mdata.get("personas") or {}).get("skeptic") or {}).get("arms", {}).get(arm)
            if sk and sk.get("pre_shock_dist", 0) > 1e-6:
                norm_base = sk["pre_shock_dist"]
                pre_v.append(1.0)
                shk_v.append(sk["shock_dist"] / norm_base)
                pst_v.append(sk["post_shock_dist"] / norm_base)
        if pre_v:
            means = [np.mean(pre_v), np.mean(shk_v), np.mean(pst_v)]
            ses = [0.0, np.std(shk_v) / np.sqrt(len(shk_v)), np.std(pst_v) / np.sqrt(len(pst_v))]
            ax1.errorbar([0, 1, 2], means, yerr=ses, marker="o", lw=2.2, capsize=4, color=col, label=lbl)
    ax1.axhline(1.0, color="#475569", lw=0.8, ls=":")
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["Pre-Shock\n(baseline=1.0)", "Adversarial\nShock Turn", "Post-Shock\nRecovery Turn"], fontsize=8.5)
    ax1.set_ylabel("Relative Distance to Persona Centre ||y_t − c_p|| / d_pre")
    ax1.set_title(f"A. Shock-Recovery Trajectory (n={len(models)} Sub-1B Models)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="best", fontsize=8)
    _style_ax(ax1)

    # Panel B: Bar comparison of SRR & Post-Shock Text Alignment
    srrs = [float((agg.get(a) or {}).get("mean_srr", 0.0)) for a in arms]
    t_al = [float((agg.get(a) or {}).get("mean_post_text_align", 0.0)) for a in arms]
    x = np.arange(len(arms))
    ax2.bar(x - 0.18, srrs, width=0.35, color=arm_colors, alpha=0.92, label="Shock Recovery Ratio (SRR)")
    ax2_t = ax2.twinx()
    ax2_t.plot(x + 0.18, t_al, "D-", color="#0f172a", lw=2.0, markersize=6, label="Post-Shock Text Align")
    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_labels, rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean Shock Recovery Ratio (SRR)")
    ax2_t.set_ylabel("Post-Shock Persona Text Contrast (384-D)")
    ax2.set_title("B. CAL Restoring Force vs Static Steering & Prompting", fontsize=10.5, fontweight="bold")
    _style_ax(ax2)

    # Panel C: Coherence Retention vs CAL SRR Gain across all 38 models
    plotted: set[str] = set()
    for vk, mdata in models.items():
        sk = (mdata.get("personas") or {}).get("skeptic") or {}
        c3 = (sk.get("arms") or {}).get("C3_cal_restoring") or {}
        gain = float(sk.get("cal_minus_prompt_srr", 0.0))
        coh = float(c3.get("coherence_retention", 1.0))
        fam = (meta.get(vk) or {}).get("arch_family", "transformer_dense")
        lbl = fam if fam not in plotted else None
        plotted.add(fam)
        ax3.scatter(coh, gain, s=62, c=ARCH_COLORS.get(fam, "#64748b"), alpha=0.88, edgecolors="#0f172a", lw=0.7, label=lbl)
        if vk in (summary.get("top6") or []):
            ax3.annotate(_short_name(vk, meta), (coh, gain), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
    ax3.axhline(0.0, color="#334155", lw=0.9, ls="--")
    ax3.set_xlabel("Prose Coherence Retention under CAL (1.0 = zero NLL cost)")
    ax3.set_ylabel("CAL − Prompt-Only SRR Gain")
    ax3.set_title("C. Coherence vs. Recovery Gain Across Architectures", fontsize=10.5, fontweight="bold")
    ax3.legend(loc="best", fontsize=7.5)
    _style_ax(ax3)

    fig.tight_layout()
    out = out_dir / "fig4_cal_persona_restoring_force.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig5_ray_yoking(summary: dict[str, Any], out_dir: Path) -> Path:
    e3 = summary.get("exp3_ray_yoking") or {}
    meta = summary.get("roster_meta") or {}
    models = e3.get("models") or {}
    rec = e3.get("cross_model_reconstructability") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)

    # Panel A: Yoking Convergence vs Cue-Abatement Persistence colored by tuning
    plotted: set[str] = set()
    for vk, mv in models.items():
        m = meta.get(vk) or {}
        tun = m.get("tuning", "base")
        pm = float(m.get("params_m", 100.0))
        sz = 45 + 160 * (np.log10(max(pm, 10.0)) - 1.0) / 2.0
        lbl = tun if tun not in plotted else None
        plotted.add(tun)
        yc = float(mv["ray_yoking_convergence"])
        cp = float(mv["ray_cue_persistence"])
        ax1.scatter(yc, cp, s=sz, c=TUNING_COLORS.get(tun, "#64748b"), alpha=0.88, edgecolors="#0f172a", lw=0.7, label=lbl)
        if vk in (summary.get("top6") or []) or yc > 0.16 or cp > 0.08:
            ax1.annotate(_short_name(vk, meta), (yc, cp), xytext=(4, 3), textcoords="offset points", fontsize=7.8)
    ax1.axhline(0.0, color="#334155", lw=0.8, ls="--")
    ax1.axvline(0.0, color="#334155", lw=0.8, ls="--")
    ax1.set_xlabel("Yoking Convergence Gain (Yoked − Unyoked Control Cosine)")
    ax1.set_ylabel("Cue-Abatement Persistence (Stripped-Cue Turns − Control)")
    ax1.set_title(
        f"A. R.A.Y. Yoking vs. Cue-Abatement Persistence (Cross-Model Reconstructability {rec.get('reconstructability_gain', 0):+.3f})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax1.legend(loc="best", fontsize=8, title="Post-training", title_fontsize=8)
    _style_ax(ax1)

    # Panel B: R.A.Y. metrics across scale buckets
    buckets = ["<100M", "100-200M", "200-400M", "400-700M", "700M-1B"]
    y_conv, c_pers, r_rec = [], [], []
    for bk in buckets:
        vals = [mv for vk, mv in models.items() if (meta.get(vk) or {}).get("scale_bucket") == bk]
        y_conv.append(float(np.mean([v["ray_yoking_convergence"] for v in vals])) if vals else 0.0)
        c_pers.append(float(np.mean([v["ray_cue_persistence"] for v in vals])) if vals else 0.0)
        r_rec.append(float(np.mean([v["ray_reinstatement_recovery"] for v in vals])) if vals else 0.0)
    x = np.arange(len(buckets))
    w = 0.25
    ax2.bar(x - w, y_conv, width=w, color="#0ea5e9", label="Yoking Convergence")
    ax2.bar(x, c_pers, width=w, color="#8b5cf6", label="Cue-Abatement Persistence")
    ax2.bar(x + w, [v * 0.2 for v in r_rec], width=w, color="#10b981", label="Shock Reinstatement (×0.2 scale)")
    ax2.axhline(0.0, color="#334155", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(buckets, fontsize=9)
    ax2.set_ylabel("Mean Score")
    ax2.set_title("B. R.A.Y. Yoking, Persistence & Recovery Scaling (14M → 1B)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="best", fontsize=8)
    _style_ax(ax2)

    fig.tight_layout()
    out = out_dir / "fig5_ray_yoking_and_recovery.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig6_saap_dual_core(summary: dict[str, Any], out_dir: Path) -> Path:
    e4 = summary.get("exp4_saap_dual_core") or {}
    meta = summary.get("roster_meta") or {}
    models = e4.get("models") or {}
    cs = e4.get("cross_substrate_convergence") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)

    # Panel A: Standalone vs Dual-Core Ω_J Alignment across all 38 models (above diagonal = anchor pulls into invariant basin)
    plotted: set[str] = set()
    for vk, mv in models.items():
        fam = (meta.get(vk) or {}).get("arch_family", "transformer_dense")
        s_om = float(mv.get("standalone_omega_j_cos", 0.0))
        d_om = float(mv.get("dual_core_omega_j_cos", 0.0))
        s_col = float(mv.get("saap_standalone_collapse_rate", 0.0))
        d_col = float(mv.get("saap_dual_core_collapse_rate", 0.0))
        stab_gain = max(0.0, s_col - d_col)
        sz = 55 + 140 * stab_gain
        lbl = fam if fam not in plotted else None
        plotted.add(fam)
        is_t6 = vk in (summary.get("top6") or [])
        ax1.scatter(
            s_om,
            d_om,
            s=sz,
            c=ARCH_COLORS.get(fam, "#64748b"),
            alpha=0.88,
            edgecolors="#0f172a" if is_t6 else "white",
            lw=1.5 if is_t6 else 0.7,
            label=lbl,
        )
        if is_t6 or d_om >= 0.88 or d_om <= 0.15 or s_om >= 0.45:
            ax1.annotate(
                _short_name(vk, meta),
                (s_om, d_om),
                xytext=(5, 3),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold" if is_t6 else "normal",
            )
    ax1.plot([0, 1.0], [0, 1.0], "--", color="#475569", lw=1.0, label="No Change (y = x)")
    ax1.set_xlim(-0.04, 0.65)
    ax1.set_ylim(-0.04, 1.0)
    ax1.set_xlabel("Standalone Unanchored Cosine to μ(Ω_J)")
    ax1.set_ylabel("Dual-Core SAAP Coupled Cosine to μ(Ω_J)")
    ax1.set_title("A. Dual-Core Anchor Pull into Shared Basin Ω_J (Above Diagonal = Converged)", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.5)
    _style_ax(ax1)

    # Panel B: Cross-Substrate Basin Convergence (Omega_J) & Cold-Start Re-Discovery by Architecture
    fams = ["gdn_hybrid", "mamba_hybrid", "shortconv_hybrid", "transformer_dense", "mamba_ssm"]
    fams = [f for f in fams if any((meta.get(vk) or {}).get("arch_family") == f for vk in models)]
    st_o, dc_o, cs_e = [], [], []
    for f in fams:
        vals = [mv for vk, mv in models.items() if (meta.get(vk) or {}).get("arch_family") == f]
        st_o.append(float(np.mean([v.get("standalone_omega_j_cos", 0.0) for v in vals])))
        dc_o.append(float(np.mean([v.get("dual_core_omega_j_cos", 0.0) for v in vals])))
        cs_e.append(float(np.mean([v.get("cold_start_end_cos", 0.0) for v in vals])))
    x = np.arange(len(fams))
    w = 0.25
    ax2.bar(x - w, st_o, width=w, color="#94a3b8", label="Standalone → Ω_J")
    ax2.bar(x, dc_o, width=w, color="#0ea5e9", label="Dual-Core SAAP → Ω_J")
    ax2.bar(x + w, cs_e, width=w, color="#10b981", label="Cold-Start Re-Discovery → Ω_J")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f.replace("_", "\n") for f in fams], fontsize=8.5)
    ax2.set_ylabel("Mean Cosine Similarity to Cross-Substrate Centroid μ(Ω_J)")
    ax2.set_title(
        f"B. Cross-Substrate Basin Convergence (CSBC={cs.get('csbc', 0)*100:+.1f}%, Arch-CSBC={cs.get('arch_csbc', 0)*100:+.1f}%)",
        fontsize=10.0,
        fontweight="bold",
    )
    ax2.legend(loc="best", fontsize=8)
    _style_ax(ax2)

    fig.tight_layout()
    out = out_dir / "fig6_saap_dual_core_omega_j.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot 6 figures from Sub-1B dyad attractor analysis")
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fig1_sp_pca(summary, args.out_dir),
        plot_fig2_malleability_dominance(summary, args.out_dir),
        plot_fig3_discourse_traits(summary, args.out_dir),
        plot_fig4_cal_restoring_force(summary, args.out_dir),
        plot_fig5_ray_yoking(summary, args.out_dir),
        plot_fig6_saap_dual_core(summary, args.out_dir),
    ]
    for p in paths:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
