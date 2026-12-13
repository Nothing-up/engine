"""Falcon-H1-Tiny-R-90M cut down to a 21m, the reasoner's arm A (20 November 2026)

Justin: "the 21m is our attempt at the smallest reasoner ... copy whatever else we can from falcon tii 90m", "it
should be the r variant", "Yes, start building". The plan is ships/plans/21m-reasoner-arms-2026-11-20.md §2: start from
the teacher's own weights, so its reasoning wiring is inherited rather than relearned, then heal the cut by copying the
teacher's next-token distributions (`thorp.falcon_heal`, on a hired box).

The cut, every choice measured on our own reasoning text (OpenMathReasoning, FineMath, TinyGSM questions):

- **depth**: each layer is knocked out alone (the block skipped) and the cross-entropy rise read; the `layers` that
  cost most are kept, in their order;
- **width**: the residual stream projected onto its `hidden` leading directions (the stream's covariance at every kept
  block's input and the output), with each norm's gain folded into the matrices that read after it and the tied head
  turned inside the subspace until the final gain is diagonal: compact.narrow_weights's arithmetic, extended to
  Falcon-H1's names and its Mamba half (`mamba.in_proj` reads the stream like q/k/v, `mamba.out_proj` writes it like
  o_proj);
- **attention**: of the two key/value groups a layer, the one whose four query heads carry the most knockout in the
  head reading (s4 `wiring-tiiuae--Falcon-H1-Tiny-R-90M`) stays with its four heads;
- **Mamba**: the `mamba_heads` heads a layer whose output carries the most energy into `out_proj`; `in_proj`'s z, x and
  dt rows, the conv's x channels, A_log, D and dt_bias are cut to them; B and C (one group) stay whole;
- **feed-forward**: the `intermediate` neurons a layer with the most energy into `down_proj`.

Falcon-H1's multipliers are all 1.0 here bar the embedding's and the head's, which are scalars and stay; `mup_vector`
is rebuilt from the config when the cut is loaded. The result is a Hugging Face directory (config.json,
model.safetensors, the tokeniser) that `transformers` loads as FalconH1ForCausalLM, and cut.json saying what was kept.

    PYTHONPATH=backend backend/.venv/bin/python -m thorp.falcon_cut --out data/compact/falcon-r-21m-cut \\
        [--hidden 256 --layers 16 --mamba-heads 12 --intermediate 384]
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping
from pathlib import Path

import numpy as np

TEACHER = "tiiuae/Falcon-H1-Tiny-R-90M"


def texts(n: int = 48, seed: int = 20) -> list[str]:
    """Reasoning text to measure the cut on: OpenMathReasoning and FineMath volumes, and TinyGSM questions."""
    from nothingup.kernel import paths

    rng = random.Random(seed)
    out = []
    for src in ("openmathreasoning", "finemath"):
        vols = sorted(paths.texts_dir(src).glob(f"{src}-*.txt"))
        for p in rng.sample(vols, min(3, len(vols))):
            t = p.read_text(encoding="utf-8", errors="replace")
            for _ in range(n // 6):
                i = rng.randrange(max(1, len(t) - 4000))
                out.append(t[i : i + 3000])
    tg = paths.data_dir() / "reasoning" / "tinygsm-js-v1" / "traces.jsonl"
    if tg.exists():
        with tg.open() as f:
            qs = [json.loads(next(f))["question"] for _ in range(200)]
        out += ["\n\n".join(rng.sample(qs, 12)) for _ in range(n // 4)]
    return out


def windows(tok, docs: list[str], length: int = 512):
    import torch

    rows = []
    for d in docs:
        ids = tok(d, add_special_tokens=False)["input_ids"]
        if len(ids) >= length:
            rows.append(ids[:length])
    return torch.tensor(rows)


def ce(model, x, bs: int = 8) -> float:
    import torch

    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            b = x[i : i + bs]
            logits = model(b).logits[:, :-1].float()
            l = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), reduction="sum")
            tot, n = tot + float(l), n + b[:, 1:].numel()
    return tot / n


def layer_knockouts(model, x) -> list[float]:
    """The cross-entropy rise when each block alone is skipped (its output is its input)."""
    base = ce(model, x)
    out = []
    layers = model.model.layers
    for i, layer in enumerate(layers):
        orig = layer.forward
        # a decoder layer returns (hidden_states,): skipped, it hands its input on unchanged
        layer.forward = lambda *a, **k: ((a[0] if a else k["hidden_states"]),)  # noqa: E731
        try:
            out.append(ce(model, x) - base)
        finally:
            layer.forward = orig
        print(f"  layer {i:2d} knocked out: +{out[-1]:.4f} nats", flush=True)
    return out


def energies(model, x, kept: list[int]) -> dict:
    """At each kept layer: the residual stream's covariance at its input (and at the output), the Mamba output's
    energy a head into out_proj, and the feed-forward's a neuron into down_proj."""
    import torch

    cfg = model.config
    H = cfg.hidden_size
    cov = torch.zeros(H, H, dtype=torch.float64)
    mamba = {i: torch.zeros(cfg.mamba_n_heads, dtype=torch.float64) for i in kept}
    ffn = {i: torch.zeros(cfg.intermediate_size, dtype=torch.float64) for i in kept}
    hooks = []

    def stream(_m, args, kwargs=None):
        # each position's direction as the next block reads it, after its norm: unit root-mean-square. Raw energy
        # would let the deep layers' large activations outvote the first ones, whose token embeddings Falcon scales
        # by 0.034 (20 November: a cut keeping 99.7% of the raw energy read 8.9 nats a piece, the teacher 0.97)
        h = (args[0] if args else (kwargs or {})["hidden_states"]).detach().double().reshape(-1, H)
        h = h / h.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-9)
        cov.add_(h.T @ h)

    for i in kept:
        layer = model.model.layers[i]
        hooks.append(layer.register_forward_pre_hook(lambda m, a, k: stream(m, a, k), with_kwargs=True))

        def m_hook(_m, args, i=i):
            y = args[0].detach().double()
            e = y.pow(2).reshape(-1, cfg.mamba_n_heads, cfg.mamba_d_head).sum(dim=(0, 2))
            w = _m.weight.detach().double().pow(2).reshape(H, cfg.mamba_n_heads, cfg.mamba_d_head).sum(dim=(0, 2))
            mamba[i].add_(e * w)

        def f_hook(_m, args, i=i):
            y = args[0].detach().double()
            e = y.pow(2).reshape(-1, y.shape[-1]).sum(0)
            ffn[i].add_(e * _m.weight.detach().double().pow(2).sum(0))

        hooks.append(layer.mamba.out_proj.register_forward_pre_hook(m_hook))
        hooks.append(layer.feed_forward.down_proj.register_forward_pre_hook(f_hook))
    hooks.append(model.model.final_layernorm.register_forward_pre_hook(lambda m, a, k: stream(m, a, k), with_kwargs=True))
    with torch.no_grad():
        for b in range(0, len(x), 8):
            model(x[b : b + 8])
    for h in hooks:
        h.remove()
    return {"cov": cov.numpy(), "mamba": {i: v.numpy() for i, v in mamba.items()}, "ffn": {i: v.numpy() for i, v in ffn.items()}}


def head_scores(n_layers: int, n_heads: int) -> dict[int, list[float]]:
    """Each attention head's knockout in R-90M's wiring reading (0 where the reading has none)."""
    from nothingup.kernel import protocols

    readings = protocols.require_hook("readings_mod")()
    r = readings.get("wiring-" + TEACHER.replace("/", "--")) or {"heads": []}
    out = {li: [0.0] * n_heads for li in range(n_layers)}
    for h in r["heads"]:
        out[int(h["layer"])][int(h["head"])] = max(0.0, float(h.get("knockout_pts") or 0.0))
    return out


def cut(weights: dict, cfg: dict, kept: list[int], basis: np.ndarray, kv_keep: Mapping[int, int | list[int]],
        mamba_keep: dict[int, list[int]], ffn_keep: dict[int, list[int]]) -> dict:
    """The cut's weights, Hugging Face names, layers renumbered. `basis` (H, h) orthonormal columns."""
    big, small = basis.shape
    c = float(np.sqrt(big / small))
    final = weights["model.final_layernorm.weight"].astype(np.float64)
    vals, turn = np.linalg.eigh(basis.T @ (final[:, None] * basis))  # tied head: the final gain made diagonal
    basis, final_gain = basis @ turn, c * vals
    p = basis.astype(np.float32)
    nh, kvh, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    per_kv = nh // kvh
    dssm, md, ds = cfg["mamba_d_ssm"], cfg["mamba_d_head"], cfg["mamba_d_state"] * cfg["mamba_n_groups"]
    out = {"model.embed_tokens.weight": weights["model.embed_tokens.weight"] @ p,
           "model.final_layernorm.weight": final_gain.astype(np.float32)}  # fmt: skip
    for new, old in enumerate(kept):
        pre, to = f"model.layers.{old}.", f"model.layers.{new}."
        w = {k[len(pre):]: v for k, v in weights.items() if k.startswith(pre)}
        g_in = w["input_layernorm.weight"].astype(np.float32)
        g_ff = w["pre_ff_layernorm.weight"].astype(np.float32)
        read_in = lambda m, g_in=g_in: c * ((m * g_in[None, :]) @ p)  # noqa: E731
        raw_kv = kv_keep[old]
        groups: list[int] = raw_kv if isinstance(raw_kv, list) else [raw_kv]
        qh = [g * per_kv + j for g in groups for j in range(per_kv)]
        qrows = np.concatenate([np.arange(h * hd, (h + 1) * hd) for h in qh])
        kvrows = np.concatenate([np.arange(g * hd, (g + 1) * hd) for g in groups])
        out[to + "self_attn.q_proj.weight"] = read_in(w["self_attn.q_proj.weight"][qrows])
        out[to + "self_attn.k_proj.weight"] = read_in(w["self_attn.k_proj.weight"][kvrows])
        out[to + "self_attn.v_proj.weight"] = read_in(w["self_attn.v_proj.weight"][kvrows])
        out[to + "self_attn.o_proj.weight"] = p.T @ w["self_attn.o_proj.weight"][:, qrows]
        mk = sorted(mamba_keep[old])
        hrows = np.concatenate([np.arange(h * md, (h + 1) * md) for h in mk])
        in_rows = np.concatenate([hrows, dssm + hrows, 2 * dssm + np.arange(2 * ds), 2 * dssm + 2 * ds + np.array(mk)])
        out[to + "mamba.in_proj.weight"] = read_in(w["mamba.in_proj.weight"][in_rows])
        conv = np.concatenate([hrows, dssm + np.arange(2 * ds)])
        out[to + "mamba.conv1d.weight"] = w["mamba.conv1d.weight"][conv]
        if "mamba.conv1d.bias" in w:
            out[to + "mamba.conv1d.bias"] = w["mamba.conv1d.bias"][conv]
        for k in ("mamba.A_log", "mamba.D", "mamba.dt_bias"):
            out[to + k] = w[k][mk]
        out[to + "mamba.out_proj.weight"] = p.T @ w["mamba.out_proj.weight"][:, hrows]
        fk = sorted(ffn_keep[old])
        out[to + "feed_forward.gate_proj.weight"] = c * ((w["feed_forward.gate_proj.weight"][fk] * g_ff[None, :]) @ p)
        out[to + "feed_forward.up_proj.weight"] = c * ((w["feed_forward.up_proj.weight"][fk] * g_ff[None, :]) @ p)
        out[to + "feed_forward.down_proj.weight"] = p.T @ w["feed_forward.down_proj.weight"][:, fk]
        out[to + "input_layernorm.weight"] = np.ones(small, np.float32)
        out[to + "pre_ff_layernorm.weight"] = np.ones(small, np.float32)
        left = set(w) - {k[len(to):] for k in out if k.startswith(to)}
        if left:
            raise ValueError(f"layer {old}: weights the cut does not know how to carry: {sorted(left)}")
    return out


def main(argv=None) -> int:
    import torch
    from safetensors.numpy import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--mamba-heads", type=int, default=12)
    ap.add_argument("--intermediate", type=int, default=384)
    ap.add_argument("--windows", type=int, default=48)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TEACHER)
    model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.float32).eval()
    cfg = model.config.to_dict()
    x = windows(tok, texts(a.windows))
    held, x = x[: max(4, len(x) // 6)], x[max(4, len(x) // 6) :]
    print(f"{len(x)} windows to measure on, {len(held)} held out; teacher {ce(model, held):.4f} nats a piece", flush=True)
    ko = layer_knockouts(model, x)
    kept = sorted(sorted(range(len(ko)), key=lambda i: -ko[i])[: a.layers])
    e = energies(model, x, kept)
    vals, vecs = np.linalg.eigh(e["cov"])
    order = np.argsort(vals)[::-1]
    basis = vecs[:, order[: a.hidden]]
    kept_energy = float(vals[order[: a.hidden]].sum() / vals.sum())
    hs = head_scores(cfg["num_hidden_layers"], cfg["num_attention_heads"])
    per_kv = cfg["num_attention_heads"] // cfg["num_key_value_heads"]
    kv_keep = {i: int(np.argmax([sum(hs[i][g * per_kv : (g + 1) * per_kv]) for g in range(cfg["num_key_value_heads"])]))
               for i in kept}  # fmt: skip
    mamba_keep = {i: [int(h) for h in np.argsort(e["mamba"][i])[::-1][: a.mamba_heads]] for i in kept}
    ffn_keep = {i: [int(n) for n in np.argsort(e["ffn"][i])[::-1][: a.intermediate]] for i in kept}
    weights = {k: v.detach().float().numpy() for k, v in model.state_dict().items() if "mup_vector" not in k}
    new = cut(weights, cfg, kept, basis, kv_keep, mamba_keep, ffn_keep)
    ncfg = {**cfg, "hidden_size": a.hidden, "num_hidden_layers": len(kept), "num_attention_heads": per_kv,
            "num_key_value_heads": 1, "mamba_n_heads": a.mamba_heads, "mamba_d_ssm": a.mamba_heads * cfg["mamba_d_head"],
            "intermediate_size": a.intermediate}  # fmt: skip
    for k in ("_name_or_path", "transformers_version", "torch_dtype", "dtype"):
        ncfg.pop(k, None)
    ncfg["architectures"] = ["FalconH1ForCausalLM"]
    (out / "config.json").write_text(json.dumps(ncfg, indent=1))
    save_file({k: np.ascontiguousarray(v.astype(np.float32)) for k, v in new.items()}, str(out / "model.safetensors"))
    tok.save_pretrained(out)
    student = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    n = sum(p.numel() for p in student.parameters())
    s_ce = ce(student, held)
    report = {"teacher": TEACHER, "params": n, "hidden": a.hidden, "layers_kept": kept, "layer_knockout_nats": ko,
              "stream_energy_kept": kept_energy, "kv_group_kept": kv_keep, "mamba_heads_kept": mamba_keep,
              "ffn_kept": a.intermediate, "held_out_nats": {"teacher": ce(model, held), "cut_unhealed": s_ce},
              "windows": {"measure": len(x), "held": len(held), "length": int(x.shape[1])}}  # fmt: skip
    (out / "cut.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("params", "layers_kept", "stream_energy_kept", "held_out_nats")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
