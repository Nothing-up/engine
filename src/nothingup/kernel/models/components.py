"""The component catalogue's model switches that are not in the old hull (14 November 2026, ships/plans/charter-as-base.md §4).

A spec's `model:` block may name them; `registry.hull_switches` carries the ones it names into `GPTConfig.ext` (a JSON
string, so the config stays hashable) and `registry.build` makes a `gpt_ext.GPTExt` when there is any, or when the
feed-forward is one of the new kinds or the positions are `alibi` or `nope`. A spec that names none builds the old
`gpt_mlx.GPT`, module for module. This file imports no array library: the catalogue, the gate and the tests read it too.

Each switch is off by default, and a value equal to the off value is dropped, so naming it as off changes nothing
(not even the spec's own build):

    head_dim        the width of one head, decoupled from width over heads
    ffn_ratio       the feed-forward's hidden width as a multiple of the width
    norm_place      pre (the hull's), post, sandwich
    rope_base       the rotary base (10000)
    embeddings      tied (the hull's) or untied
    embed_dim       a factorised embedding: a table this wide, projected up to the width
    unet_skips      early layers' outputs added to late layers' inputs
    attn_res        {block}: block attention residuals (Moonshot 2026): each sublayer reads a learned mix of the
                    embedding, each finished block of `block` layers and the current block's running sum, instead of
                    one residual stream. Not with unet_skips, share, loop or a norm_place other than pre. CUDA only
    share           {every: n}: each block is used n times in a row, its weights shared
    window          sliding-window attention
    mixer           attention (the hull's), mamba2, deltanet, kda, parallel, branch or mla, for every layer
    layout          one entry a layer: attn, ssm, deltanet, parallel, mla, ffn_only (overrides mixer)
    ffn_layout      one feed-forward kind a layer: gelu, swiglu, relu2, geglu, moe, none (overrides feed_forward); with
                    `layout` it is the layer-by-slot grid the Charters tab edits (a row is a layer, a column a slot)
    moe             {experts, top_k, shared_experts?, aux_weight?, capacity?, dispatch?} for feed_forward: moe; dispatch
                    is auto (default: grouped when experts > top_k and no capacity cap, else dense), dense (every expert
                    reads every piece) or grouped (CUDA: each expert reads its own; the Mac computes it dense, the same
                    sums); scores softmax or sigmoid, balance loss or bias (a per-expert
                    routing bias stepped by bias_rate, no loss: Wang et al. 2024) or quantile (the bias set each step from
                    where each expert's cut-off falls, counted in quantile_bins bins: Su; Kimi K3); latent (LatentMoE: the
                    routed experts at a narrower width, behind one shared way down and up; latent_norm an RMSNorm
                    before the way up), expert (gelu, swiglu or relu2) and expert_hidden, all CUDA only
    mamba           {heads?, d_state, d_conv?, expand?, chunk?} for the Mamba-2 mixer
    deltanet        {heads?, head_dim?, d_conv?, chunk?} for the Gated DeltaNet mixer
    attn_gate       none (off), softplus or sigmoid: a learned gate on the attention output, one a channel, before the
                    output projection. softplus (K2-Horizon §2.3) starts as the base, softplus(0; ln 2) = 1; sigmoid
                    (gated MLA: Instella, Kimi K3) starts at one half, so it does not. sigmoid is CUDA only
    mla             {kv_rank?, q_rank?, rope_dim?} for the mla mixer, multi-head latent attention (DeepSeek-V2): each
                    piece is cached as a note kv_rank wide (4 x head size) and one RoPE key rope_dim wide (half the
                    head size); q_rank squeezes the queries too (unset or 0: no squeeze). Not with kv_heads, qk_norm or
                    value_residual; positions rope. CUDA only
    sparse_attn     {top_k, kind?, index_heads?, index_dim?, block?, kl_weight?}: sparse attention on the attn and mla
                    layers: a cheap scorer, learning from its own KL to the attention, picks which earlier pieces a
                    query reads. kind token (DeepSeek-V3.2: the top_k pieces, index_heads heads of index_dim) or block
                    (MiniMax: each key/value group's top_k blocks of `block` pieces, its own block always; not with a
                    window or mla). A phase's `sparse: off | warm | on` sets it (warm: full attention, the scorer alone
                    learns). Saves nothing until the context is long. CUDA only
    attn_sink       false (off), true, or a start value: one learned number a query head, an extra column in the
                    attention scores that is never masked and is dropped after the softmax, so a head may attend to
                    nothing (gpt-oss). true starts it at 0 (a new ship); a negative start (-4) barely moves a docked
                    one. A layer may name its own (a layout entry, or `sink` / `sink=-4` in a pattern). CUDA only
"""

from __future__ import annotations

import json
from typing import Any

LAYER_TYPES = ("attn", "ssm", "deltanet", "kda", "gdn2", "log_linear", "deltaproduct", "titans", "parallel", "branch", "mla", "ffn_only")
# the token mixers by their names in a spec (the catalogue's) and by the model's own
MIXER_NAMES = {
    "attention": "attn",
    "attn": "attn",
    "mamba2": "ssm",
    "ssm": "ssm",
    "deltanet": "deltanet",
    "kda": "kda",
    "gdn2": "gdn2",
    "log_linear": "log_linear",
    "log_linear_gdn": "log_linear",
    "deltaproduct": "deltaproduct",
    "titans": "titans",
    "parallel": "parallel",
    "branch": "branch",
    "mla": "mla",
    "none": "ffn_only",
    "ffn_only": "ffn_only",
}
LAYER_KEYS = ("mixer", "feed_forward", "window", "positions", "head_dim", "moe", "mamba", "deltanet", "gdn2",
              "log_linear", "deltaproduct", "titans", "branches", "attn_sink", "attn_forget_gate", "attn_forget_bias",
              "diff_attn", "diff_attn_lambda_init")
NEW_FEED_FORWARD = ("geglu", "moe", "none")
FFN_KINDS = ("gelu", "swiglu", "relu2", "geglu", "moe", "none")
NEW_POSITIONS = ("alibi", "nope", "path")
OFF = {
    "norm_place": "pre",
    "embeddings": "tied",
    "unet_skips": False,
    "mixer": "attention",
    "attn_gate": "none",
    "attn_forget_gate": False,
    "attn_forget_bias": False,
    "diff_attn": False,
    "attn_sink": False,
    "doc_mask": False,
    "mup": False,
    "mup_base_width": 64,
    "mtp": 0,
}

# key -> (kind, allowed or (min, max))
SWITCHES: dict[str, tuple[str, object]] = {
    "head_dim": ("int", (4, 512)),
    "ffn_ratio": ("float", (0.5, 16.0)),
    "norm_place": ("enum", ("pre", "post", "sandwich")),
    "rope_base": ("float", (100.0, 1e8)),
    "embeddings": ("enum", ("tied", "untied")),
    "embed_dim": ("int", (4, 4096)),
    "unet_skips": ("bool", (False, True)),
    "attn_res": ("dict", {"block": "int", "per_stream": "bool?", "express_lane": "int?"}),
    "mhc": ("dict", {"streams": "int?", "sinkhorn_iters": "int?", "dynamic": "bool?"}),
    "share": ("dict", {"every": "int"}),
    "window": ("int", (1, 65536)),
    "mixer": ("enum", ("attention", "mamba2", "deltanet", "kda", "gdn2", "log_linear", "log_linear_gdn", "deltaproduct", "titans", "parallel", "branch", "mla")),
    "layout": ("layout", None),
    "pattern": ("pattern", None),
    "ffn_layout": ("list", FFN_KINDS),
    "moe": ("dict", {"experts": "int", "top_k": "int", "shared_experts": "int?", "aux_weight": "float?", "capacity": "float?",
                     "dispatch": "auto|dense|grouped?", "scores": "softmax|sigmoid?", "balance": "loss|bias|quantile?",
                     "bias_rate": "float?", "quantile_bins": "int?", "latent": "int?", "latent_norm": "bool?",
                     "expert": "gelu|swiglu|relu2?", "expert_hidden": "int?"}),
    "mamba": ("dict", {"heads": "int?", "d_state": "int?", "d_conv": "int?", "expand": "int?", "chunk": "int?"}),
    "deltanet": ("dict", {"heads": "int?", "head_dim": "int?", "d_conv": "int?", "chunk": "int?", "allow_neg_eigval": "bool?"}),
    "gdn2": ("dict", {"heads": "int?", "head_dim": "int?", "d_conv": "int?", "chunk": "int?", "allow_neg_eigval": "bool?"}),
    "log_linear": ("dict", {"heads": "int?", "kv_heads": "int?", "head_dim": "int?", "d_conv": "int?", "max_levels": "int?"}),
    "deltaproduct": (
        "dict",
        {
            "heads": "int?",
            "head_dim": "int?",
            "n_householder": "int?",
            "d_conv": "int?",
            "allow_neg_eigval": "bool?",
        },
    ),
    "titans": (
        "dict",
        {
            "heads": "int?",
            "head_dim": "int?",
            "mem_hidden": "int?",
            "d_conv": "int?",
            "chunk_size": "int?",
        },
    ),
    "attn_gate": ("enum", ("none", "softplus", "sigmoid")),
    "attn_forget_gate": ("bool", (False, True)),
    "attn_forget_bias": ("forget_bias", {"min_half_life": "float?", "max_half_life": "float?"}),
    "diff_attn": ("bool", (False, True)),
    "diff_attn_lambda_init": ("float", (0.0, 1.0)),
    "mla": ("dict", {"kv_rank": "int?", "q_rank": "int?", "rope_dim": "int?"}),
    "sparse_attn": ("dict", {"top_k": "int", "kind": "token|block?", "index_heads": "int?", "index_dim": "int?",
                             "block": "int?", "kl_weight": "float?"}),
    "attn_sink": ("sink", (-20.0, 20.0)),
    "doc_mask": ("bool", (False, True)),
    "mup": ("bool", (False, True)),
    "mup_base_width": ("int", (16, 2048)),
    "mtp": ("int", (0, 4)),
    "engram": (
        "dict",
        {
            "layers": "int_list",
            "table_size": "int",
            "ngram_orders": "int_list?",
            "num_heads": "int?",
            "embed_dim": "int?",
            "conv_kernel": "int?",
        },
    ),
    "mor": (
        "dict",
        {
            "prelude": "int",
            "core": "int",
            "coda": "int",
            "max_loops": "int",
            "router": "token|fixed?",
            "capacity": "float?",
            "ponder_weight": "float?",
            "input_inject": "bool?",
        },
    ),
    "vision": (
        "dict",
        {
            "encoder": "str?",
            "hidden_size": "int?",
            "patch_size": "int?",
            "image_size": "int?",
            "projector": "mlp2x_gelu|mlp2x_swiglu|linear|perceiver?",
            "freeze_encoder": "bool?",
            "sentinel_token": "str?",
        },
    ),
    "audio": (
        "dict",
        {
            "encoder": "str?",
            "hidden_size": "int?",
            "sample_rate": "int?",
            "projector": "mlp2x_gelu|linear|discrete_codec?",
            "freeze_encoder": "bool?",
            "sentinel_token": "str?",
        },
    ),
}


# Settings in a block that may be named as zero, where zero means something (3 December): quantile_bins 0 is the exact
# quantile, aux_weight 0 is no balancing loss, q_rank 0 is no squeeze on the queries. Every other number in a block must be positive.
ZERO_OK: frozenset[tuple[str, str]] = frozenset(
    {
        ("moe", "quantile_bins"),
        ("moe", "aux_weight"),
        ("mla", "q_rank"),
        ("engram", "conv_kernel"),
        ("attn_res", "express_lane"),
        ("mor", "prelude"),
        ("mor", "coda"),
        ("mor", "ponder_weight"),
    }
)


def _check_mor(v: dict) -> None:
    core = int(v["core"])
    max_loops = int(v["max_loops"])
    if core < 1:
        raise ValueError(f"model.mor.core ({core}) must be >= 1")
    if not (1 <= max_loops <= 8):
        raise ValueError(f"model.mor.max_loops ({max_loops}) must be in [1, 8]")
    if "capacity" in v and not (0.0 < float(v["capacity"]) <= 1.0):
        raise ValueError(f"model.mor.capacity ({v['capacity']}) must be in (0.0, 1.0]")
    if "ponder_weight" in v and float(v["ponder_weight"]) < 0.0:
        raise ValueError(f"model.mor.ponder_weight ({v['ponder_weight']}) must be >= 0.0")


def _check_engram(v: dict) -> None:
    layers = [int(li) for li in v["layers"]]
    if any(li < 0 for li in layers):
        raise ValueError(f"model.engram.layers entries must be >= 0, got {layers!r}")
    if len(set(layers)) != len(layers):
        raise ValueError(f"model.engram.layers must not contain duplicates, got {layers!r}")
    if "ngram_orders" in v:
        orders = [int(o) for o in v["ngram_orders"]]
        if any(o < 2 or o > 4 for o in orders):
            raise ValueError(f"model.engram.ngram_orders entries must be in [2, 4], got {orders!r}")
        if len(set(orders)) != len(orders):
            raise ValueError(f"model.engram.ngram_orders must not contain duplicates, got {orders!r}")
    if "conv_kernel" in v and int(v["conv_kernel"]) == 1:
        raise ValueError("model.engram.conv_kernel must be 0 (off) or >= 2, not 1")


def _check_moe(v: dict) -> None:
    """The cross-checks `gpt_torch_ext.MoE` makes when it is built, made here when the spec is read, so a charter is
    refused when it is asked for and not on a hired box (3 December)."""
    experts, top_k = int(v["experts"]), int(v["top_k"])
    if top_k > experts:
        raise ValueError(f"model.moe.top_k ({top_k}) is more than its experts ({experts})")
    if v.get("balance") == "quantile" and top_k >= experts:
        raise ValueError("model.moe.balance: quantile needs top_k below experts (each piece's cut-off is its "
                         "top_k + 1-th expert)")
    if v.get("quantile_bins") == 1:
        raise ValueError("model.moe.quantile_bins must be 0 (exact) or at least 2, not 1")


def _entry(v, where: str) -> dict:
    """One layer's entry: a mixer's name, or a block of {mixer, feed_forward, window, positions, moe, mamba, deltanet}."""
    if isinstance(v, str):
        v = {"mixer": v}
    if not isinstance(v, dict):
        raise ValueError(f"{where} must be a mixer's name or a block of settings, not {v!r}")
    bad = [k for k in v if k not in LAYER_KEYS]
    if bad:
        raise ValueError(f"{where} has no setting {', '.join(bad)} (a layer has {', '.join(LAYER_KEYS)})")
    out: dict[str, Any] = dict(v)
    if "mixer" in out:
        if out["mixer"] not in MIXER_NAMES:
            raise ValueError(f"{where}: mixer must be one of {sorted(set(MIXER_NAMES) - {'attn', 'ssm', 'ffn_only'})}, not {out['mixer']!r}")
        out["mixer"] = MIXER_NAMES[out["mixer"]]
    if "feed_forward" in out and out["feed_forward"] not in FFN_KINDS:
        raise ValueError(f"{where}: feed_forward must be one of {list(FFN_KINDS)}, not {out['feed_forward']!r}")
    if "positions" in out and out["positions"] not in ("nope", "rope", "path"):
        raise ValueError(f"{where}: a layer's positions are nope, rope or path, not {out['positions']!r}")
    if "window" in out and not (isinstance(out["window"], int) and not isinstance(out["window"], bool) and out["window"] >= 1):
        raise ValueError(f"{where}: window must be a whole number of 1 or more")
    if "head_dim" in out and not (
        isinstance(out["head_dim"], int) and not isinstance(out["head_dim"], bool) and 4 <= out["head_dim"] <= 512
    ):
        raise ValueError(f"{where}: head_dim must be an integer between 4 and 512, not {out['head_dim']!r}")
    if "deltanet" in out:
        out["deltanet"] = _check("deltanet", out["deltanet"])
    if "gdn2" in out:
        out["gdn2"] = _check("gdn2", out["gdn2"])
    if "log_linear" in out:
        out["log_linear"] = _check("log_linear", out["log_linear"])
    if "deltaproduct" in out:
        out["deltaproduct"] = _check("deltaproduct", out["deltaproduct"])
    if "titans" in out:
        out["titans"] = _check("titans", out["titans"])
    if "mamba" in out:
        out["mamba"] = _check("mamba", out["mamba"])
    if "moe" in out:
        out["moe"] = _check("moe", out["moe"])
    if "branches" in out and not (isinstance(out["branches"], int) and not isinstance(out["branches"], bool) and out["branches"] >= 2):
        raise ValueError(f"{where}: branches must be a whole number of 2 or more")
    if "attn_sink" in out:  # a layer's own sink, false included (a layer without one under a hull-wide sink)
        out["attn_sink"] = _check("attn_sink", out["attn_sink"])
    if "attn_forget_gate" in out:
        out["attn_forget_gate"] = _check("attn_forget_gate", out["attn_forget_gate"])
    if "attn_forget_bias" in out:
        out["attn_forget_bias"] = _check("attn_forget_bias", out["attn_forget_bias"])
    if "diff_attn" in out:
        out["diff_attn"] = _check("diff_attn", out["diff_attn"])
    if "diff_attn_lambda_init" in out:
        out["diff_attn_lambda_init"] = _check("diff_attn_lambda_init", out["diff_attn_lambda_init"])
    return out


def _range(key: str, n: int) -> list[int]:
    """A layer or a range of layers by their 0-based numbers: "4", "0-3"."""
    try:
        a, _, b = str(key).partition("-")
        lo, hi = int(a), int(b) if b else int(a)
    except ValueError as e:
        raise ValueError(f"model.layout: {key!r} is not a layer or a range such as '0-3'") from e
    if not (0 <= lo <= hi < n):
        raise ValueError(f"model.layout: {key!r} is outside the {n} layers (0 to {n - 1})")
    return list(range(lo, hi + 1))


def parse_pattern_dsl(expr: str) -> list[dict]:
    """Parse concise Block-Pattern DSL strings into normalized layer entry dicts.

    Examples:
      - `"4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)"`
      - `"3x(mamba2) + 1x(attn:rope)"`
      - `"3x(attn:window=512,rope) + 1x(attn:nope)"`
    """
    import re

    text = expr.strip()
    if not text:
        raise ValueError("model.pattern DSL string is empty")
    entries: list[dict] = []
    for raw_part in text.split("+"):
        part = raw_part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(?:(\d+)\s*[xX\*]\s*)?\(([^)]+)\)", part)
        if m:
            count = int(m.group(1) or 1)
            body = m.group(2).strip()
        else:
            m2 = re.fullmatch(r"(?:(\d+)\s*[xX\*]\s*)?([a-zA-Z0-9_:=,-]+)", part)
            if not m2:
                raise ValueError(f"model.pattern DSL syntax error in {part!r}")
            count = int(m2.group(1) or 1)
            body = m2.group(2).strip()
        if count < 1:
            raise ValueError(f"model.pattern repeat count must be >= 1 in {part!r}")
        mixer_raw, _, opts_raw = body.partition(":")
        mixer_key = mixer_raw.strip().lower()
        if mixer_key not in MIXER_NAMES:
            raise ValueError(f"model.pattern unknown mixer {mixer_key!r} in {part!r}")
        entry: dict = {"mixer": MIXER_NAMES[mixer_key]}
        if opts_raw.strip():
            for tok in opts_raw.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "=" in tok:
                    k, v = (s.strip() for s in tok.split("=", 1))
                    kl = k.lower()
                    if kl in ("hd", "head_dim"):
                        hd = int(v)
                        entry["head_dim"] = hd
                        if entry["mixer"] in ("deltanet", "kda"):
                            entry.setdefault("deltanet", {})["head_dim"] = hd
                        elif entry["mixer"] == "gdn2":
                            entry.setdefault("gdn2", {})["head_dim"] = hd
                        elif entry["mixer"] == "log_linear":
                            entry.setdefault("log_linear", {})["head_dim"] = hd
                    elif kl == "window":
                        entry["window"] = int(v)
                    elif kl == "positions":
                        entry["positions"] = v.lower()
                    elif kl == "branches":
                        entry["branches"] = int(v)
                    elif kl in ("ffn", "feed_forward"):
                        entry["feed_forward"] = v.lower()
                    elif kl == "sink":
                        entry["attn_sink"] = float(v)
                    elif kl == "allow_neg_eigval":
                        flag = v.lower() in ("1", "true", "yes")
                        if entry["mixer"] == "gdn2":
                            entry.setdefault("gdn2", {})["allow_neg_eigval"] = flag
                        else:
                            entry.setdefault("deltanet", {})["allow_neg_eigval"] = flag
                    else:
                        raise ValueError(f"model.pattern unknown option {tok!r} in {part!r}")
                else:
                    tl = tok.lower()
                    if tl in ("neg_eigval", "allow_neg_eigval"):
                        if entry["mixer"] == "gdn2":
                            entry.setdefault("gdn2", {})["allow_neg_eigval"] = True
                        else:
                            entry.setdefault("deltanet", {})["allow_neg_eigval"] = True
                    elif tl in ("nope", "rope", "path"):
                        entry["positions"] = tl
                    elif tl in ("fox", "forget_gate"):
                        entry["attn_forget_gate"] = True
                    elif tl == "sink":
                        entry["attn_sink"] = True
                    else:
                        raise ValueError(f"model.pattern unknown flag {tok!r} in {part!r}")
        norm = _entry(entry, f"model.pattern({part})")
        for _ in range(count):
            entries.append(dict(norm))
    if not entries:
        raise ValueError(f"model.pattern DSL produced no layers: {expr!r}")
    return entries


def _check(key: str, v):
    kind, allowed = SWITCHES[key]
    if kind == "layout":  # a list of layers (names or blocks), or a block of layers and ranges
        if isinstance(v, list):
            if not v:
                raise ValueError("model.layout is empty")
            return [_entry(x, f"model.layout[{i}]") for i, x in enumerate(v)]
        if isinstance(v, dict):
            return {str(k): _entry(x, f"model.layout[{k!r}]") for k, x in v.items()}
        raise ValueError(f"model.layout must be a list of layers or a block of layers and ranges, not {v!r}")
    if kind == "pattern":  # a run of layers repeated over the stack, or a concise DSL string
        if isinstance(v, str):
            return parse_pattern_dsl(v)
        if not isinstance(v, list) or not v:
            raise ValueError("model.pattern must be a DSL string or a non-empty list of layers to repeat")
        return [_entry(x, f"model.pattern[{i}]") for i, x in enumerate(v)]
    if kind in ("int", "float"):
        ok = isinstance(v, int | float) and not isinstance(v, bool) and (kind == "float" or float(v).is_integer())
        if not ok or not (allowed[0] <= v <= allowed[1]):  # type: ignore[index]
            raise ValueError(f"model.{key} must be a {kind} between {allowed[0]} and {allowed[1]}, not {v!r}")  # type: ignore[index]
        return int(v) if kind == "int" else float(v)
    if kind == "enum":
        if v not in allowed:  # type: ignore[operator]
            raise ValueError(f"model.{key} must be one of {list(allowed)}, not {v!r}")  # type: ignore[arg-type]
        return v
    if kind == "sink":  # true, false, or a start value; 0 is true (0 == False would read as off and be dropped)
        if isinstance(v, bool):
            return v
        if not isinstance(v, int | float) or not (allowed[0] <= v <= allowed[1]):  # type: ignore[index]
            raise ValueError(f"model.{key} must be true, false or a start value between {allowed[0]} and {allowed[1]}, "  # type: ignore[index]
                             f"not {v!r}")
        return True if v == 0 else float(v)
    if kind == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"model.{key} must be true or false, not {v!r}")
        return v
    if kind == "forget_bias":
        if isinstance(v, bool):
            return v
        if not isinstance(v, dict):
            raise ValueError(
                f"model.{key} must be true, false or a dict with optional min_half_life/max_half_life, not {v!r}"
            )
        unknown = [k for k in v if k not in ("min_half_life", "max_half_life")]
        if unknown:
            raise ValueError(
                f"model.{key} has no setting {', '.join(unknown)} (it has min_half_life, max_half_life)"
            )
        out_fb: dict[str, float] = {}
        for k, x in v.items():
            if not isinstance(x, int | float) or isinstance(x, bool) or x <= 0:
                raise ValueError(f"model.{key}.{k} must be a positive number, not {x!r}")
            out_fb[k] = float(x)
        min_hl = out_fb.get("min_half_life", 16.0)
        max_hl = out_fb.get("max_half_life", 4096.0)
        if min_hl > max_hl:
            raise ValueError(
                f"model.{key}: min_half_life ({min_hl}) must be <= max_half_life ({max_hl})"
            )
        return out_fb
    if kind == "list":
        if not isinstance(v, list) or not v or any(x not in allowed for x in v):  # type: ignore[operator]
            raise ValueError(f"model.{key} must be a list of {list(allowed)}, not {v!r}")  # type: ignore[arg-type]
        return list(v)
    if kind == "dict":
        spec: dict = allowed  # type: ignore[assignment]
        if not isinstance(v, dict):
            raise ValueError(f"model.{key} must be a block of settings, not {v!r}")
        unknown = [k for k in v if k not in spec]
        if unknown:
            raise ValueError(f"model.{key} has no setting {', '.join(unknown)} (it has {', '.join(spec)})")
        need = [k for k, t in spec.items() if not t.endswith("?") and k not in v]
        if need:
            raise ValueError(f"model.{key} needs {', '.join(need)}")
        for k, x in v.items():
            t = str(spec[k])
            if t.startswith("bool"):
                if not isinstance(x, bool):
                    raise ValueError(f"model.{key}.{k} must be a boolean, not {x!r}")
            elif t.startswith("int_list"):
                if (
                    not isinstance(x, list)
                    or not x
                    or any(not isinstance(item, int) or isinstance(item, bool) for item in x)
                ):
                    raise ValueError(f"model.{key}.{k} must be a non-empty list of integers, not {x!r}")
            elif t.startswith("str"):
                if not isinstance(x, str) or not x.strip():
                    raise ValueError(f"model.{key}.{k} must be a non-empty string, not {x!r}")
            elif "|" in t:  # one of a few names: "dense|grouped?"
                names = t.rstrip("?").split("|")
                if x not in names:
                    raise ValueError(f"model.{key}.{k} must be one of {names}, not {x!r}")
            elif not isinstance(x, int | float) or isinstance(x, bool) or x < 0 or (x == 0 and (key, k) not in ZERO_OK):
                zero = "zero or a positive number" if (key, k) in ZERO_OK else "a positive number"
                raise ValueError(f"model.{key}.{k} must be {zero}, not {x!r}")
            elif t.startswith("int") and not float(x).is_integer():
                raise ValueError(f"model.{key}.{k} must be a whole number, not {x!r}")
        if key == "moe":
            _check_moe(v)
        elif key == "engram":
            _check_engram(v)
        elif key == "mor":
            _check_mor(v)
        return dict(v)
    raise AssertionError(kind)


def ext_switches(model_spec: dict) -> dict:
    """The extended switches a spec's `model:` block names, checked, and without those at their off value."""
    out = {}
    for k in SWITCHES:
        if k not in model_spec or model_spec[k] is None:
            continue
        v = _check(k, model_spec[k])
        if k in OFF and v == OFF[k]:
            continue
        out[k] = v
    # relations between them
    if out.get("share") and out.get("layout"):
        raise ValueError("model.share and model.layout cannot be combined: a layout names each layer, a share repeats blocks")
    lay = out.get("layout")
    if isinstance(lay, list) and all(e.get("mixer") == "ffn_only" for e in lay):
        raise ValueError("model.layout needs at least one layer that mixes")
    # a layer with no mixer and no feed-forward would do nothing (17 November: the check in layer_plan catches it
    # when a model is built; `hull_switches` is what a caller asks first, so it must catch it here too)
    if isinstance(lay, list):
        ffl = out.get("ffn_layout")
        default_ffn = model_spec.get("feed_forward") or "gelu"
        for i, entry in enumerate(lay):
            mixer = entry.get("mixer") if isinstance(entry, dict) else entry
            ffn = None
            if isinstance(ffl, list) and i < len(ffl):
                ffn = ffl[i].get("feed_forward") if isinstance(ffl[i], dict) else ffl[i]
            if mixer == "ffn_only" and (ffn or default_ffn) == "none":
                raise ValueError(f"model.layout layer {i} is ffn_only with no feed-forward: the layer would do nothing")
    if out.get("share") and (out.get("ffn_layout") or out.get("pattern")):
        raise ValueError("model.share cannot be combined with a layout, a pattern or an ffn_layout")
    if out.get("attn_res"):  # (3 December) the first version's limits; loop is a hull switch, checked when built
        clash = [k for k in ("unet_skips", "share") if out.get(k)] + (["norm_place"] if out.get("norm_place") else [])
        if clash:
            raise ValueError(f"model.attn_res cannot be combined with {', '.join(clash)} (not in its first version)")
        ar_cfg = out["attn_res"]
        if ar_cfg.get("per_stream") and "mhc" not in out:
            raise ValueError("model.attn_res.per_stream requires model.mhc")
        if "express_lane" in ar_cfg:
            if not ar_cfg.get("per_stream"):
                raise ValueError("model.attn_res.express_lane requires model.attn_res.per_stream: true")
            n_streams = int((out.get("mhc") or {}).get("streams") or 4)
            lane = int(ar_cfg["express_lane"])
            if not (0 <= lane < n_streams):
                raise ValueError(
                    f"model.attn_res.express_lane ({lane}) must be in [0, {n_streams - 1}] for mhc.streams={n_streams}"
                )
    if "mhc" in out:  # DeepSeek manifold-constrained hyper-connections
        mhc_cfg = out["mhc"]
        if "streams" in mhc_cfg and not (1 <= int(mhc_cfg["streams"]) <= 8):
            raise ValueError(f"model.mhc.streams must be between 1 and 8, not {mhc_cfg['streams']!r}")
        clash = [k for k in ("unet_skips", "share") if out.get(k)] + (
            ["norm_place"] if out.get("norm_place") else []
        )
        if clash:
            raise ValueError(f"model.mhc cannot be combined with {', '.join(clash)} (not in its first version)")
    if uses_mla(out):  # (3 December, step 7 of the CUDA plan) the first version's limits, when the spec is read
        clash = [k for k, on in (("kv_heads", model_spec.get("kv_heads") not in (None, 0, model_spec.get("heads"))),
                                 ("qk_norm", bool(model_spec.get("qk_norm"))),
                                 ("value_residual", bool(model_spec.get("value_residual"))),
                                 ("attn_forget_gate", bool(out.get("attn_forget_gate")))) if on]  # fmt: skip
        if clash:
            raise ValueError(f"mixer mla cannot be combined with {', '.join(clash)} (not in its first version)")
        if model_spec.get("positions") not in (None, "rope"):
            raise ValueError("mixer mla carries position in a RoPE part of each key: positions must be rope")
        if int((out.get("mla") or {}).get("rope_dim") or 2) % 2:
            raise ValueError("model.mla.rope_dim must be even (RoPE turns pairs)")
    lay_entries = [
        *(out.get("pattern") or []),
        *(out["layout"] if isinstance(out.get("layout"), list) else (out.get("layout") or {}).values()),
    ]
    if any(
        isinstance(e, dict) and e.get("mixer") == "mla" and e.get("attn_forget_gate")
        for e in lay_entries
    ):
        raise ValueError("mixer mla cannot be combined with attn_forget_gate (not in its first version)")
    sp = out.get("sparse_attn")
    if sp:  # (3 December, step 8 of the CUDA plan) the first version's limits
        if sp.get("kind") == "block":
            clash = [k for k, on in (("window", bool(out.get("window"))), ("mla", uses_mla(out)),
                                     ("index_heads", "index_heads" in sp)) if on]  # fmt: skip
            if clash:
                raise ValueError(f"model.sparse_attn kind block cannot be combined with {', '.join(clash)} (a block "
                                 "scorer is one a key/value group, on plain attention, without a window)")
        lay = out.get("layout")
        kinds = {out.get("mixer", "attention"), *(e.get("mixer") for e in [*(out.get("pattern") or []),
                 *(lay if isinstance(lay, list) else (lay or {}).values())] if isinstance(e, dict))}  # fmt: skip
        if not kinds & {"attention", "attn", "mla", None}:
            raise ValueError("model.sparse_attn sits on attention or mla layers, and this hull has none")
    if out.get("layout") and out.get("pattern"):
        raise ValueError("model.layout and model.pattern cannot both be given: a pattern repeats, a layout names the layers")
    if isinstance(out.get("layout"), list) and isinstance(out.get("ffn_layout"), list) and len(out["layout"]) != len(out["ffn_layout"]):
        raise ValueError(f"model.layout names {len(out['layout'])} layers and model.ffn_layout {len(out['ffn_layout'])}: one entry a layer in each")
    if out.get("mor"):
        clash = [k for k in ("unet_skips", "share") if out.get(k)]
        if model_spec.get("loop") and int(model_spec["loop"]) > 1:
            clash.append("loop")
        if clash:
            raise ValueError(f"model.mor cannot be combined with {', '.join(clash)}")
        if model_spec.get("layers"):
            mc = out["mor"]
            total_l = int(mc["prelude"]) + int(mc["core"]) + int(mc["coda"])
            n_layers = int(model_spec["layers"])
            if total_l != n_layers:
                raise ValueError(
                    f"model.mor prelude ({mc['prelude']}) + core ({mc['core']}) + coda ({mc['coda']}) "
                    f"!= layers ({n_layers})"
                )
    if out.get("engram") and model_spec.get("layers"):
        n_layers = int(model_spec["layers"])
        bad = [li for li in out["engram"]["layers"] if not (0 <= int(li) < n_layers)]
        if bad:
            raise ValueError(f"model.engram.layers {bad} outside the {n_layers} layers (0 to {n_layers - 1})")
    if out.get("embed_dim") and model_spec.get("width") and out["embed_dim"] >= int(model_spec["width"]):
        raise ValueError("model.embed_dim is the factorised table's width: it must be smaller than the width")
    return out


def uses_mla(ext: dict) -> bool:
    """Whether any layer of these checked switches is latent attention: the mixer, a layout or a pattern."""
    lay = ext.get("layout")
    entries = [*(ext.get("pattern") or []), *(lay if isinstance(lay, list) else (lay or {}).values())]
    return ext.get("mixer") == "mla" or any(e.get("mixer") == "mla" for e in entries if isinstance(e, dict))


def uses_mhc(ext: dict) -> bool:
    """Whether these checked switches enable DeepSeek manifold-constrained hyper-connections (`mhc`)."""
    return "mhc" in ext and ext.get("mhc") is not None


def _uses_mixer_in_spec(model_spec: dict, mixer_names: tuple[str, ...]) -> bool:
    from types import SimpleNamespace

    from nothingup.kernel.models import registry

    m = model_spec or {}
    ext = ext_switches(m)
    lay = ext.get("layout")
    entries = [*(ext.get("pattern") or []), *(lay if isinstance(lay, list) else (lay or {}).values())]
    preset = m.get("preset")
    layers = (
        len(lay)
        if isinstance(lay, list) and lay
        else m.get("layers") or ((registry.PRESETS.get(preset) or {}).get("layers") if isinstance(preset, str) else None)
    )
    if layers:
        cfg = SimpleNamespace(layers=int(layers), feed_forward=m.get("feed_forward", "gelu"))
        return any(e.get("kind") in mixer_names for e in layer_plan(cfg, ext))
    base = MIXER_NAMES.get(ext.get("mixer", "attention"), "attn")
    return base in mixer_names or any(
        isinstance(e, dict) and MIXER_NAMES.get(str(e.get("mixer", ""))) in mixer_names for e in entries
    )


def uses_gdn2(model_spec: dict) -> bool:
    """Whether any layer of this hull runs a Gated DeltaNet-2 (`gdn2`) mixer, read from the spec without building the model."""
    return _uses_mixer_in_spec(model_spec, ("gdn2",))


def uses_log_linear(model_spec: dict) -> bool:
    """Whether any layer of this hull runs a Log-Linear GDN (`log_linear`) mixer, read from the spec without building the model."""
    return _uses_mixer_in_spec(model_spec, ("log_linear",))


def uses_path_attn(model_spec: dict) -> bool:
    """Whether any layer of this hull uses PaTH positions (`positions: path`), read from the spec without building the model."""
    m = model_spec or {}
    if m.get("positions") == "path":
        return True
    ext = ext_switches(m)
    lay = ext.get("layout")
    entries = [*(ext.get("pattern") or []), *(lay if isinstance(lay, list) else (lay or {}).values())]
    return any(isinstance(e, dict) and e.get("positions") == "path" for e in entries)


def encode(ext: dict) -> str:
    return json.dumps(ext, sort_keys=True, separators=(",", ":")) if ext else ""


def decode(s: str) -> dict:
    return json.loads(s) if s else {}


def is_extended(cfg) -> bool:
    """True when this config needs the extended model: any extended switch, a new feed-forward or a new kind of positions."""
    return bool(getattr(cfg, "ext", "")) or getattr(cfg, "feed_forward", "gelu") in NEW_FEED_FORWARD or getattr(cfg, "positions", "") in NEW_POSITIONS


def layer_plan(cfg, ext: dict) -> list[dict]:
    """What each layer is (Justin, 14 November: "specify at which layer token mixer and channel mixers occur"): for every layer a block
    {kind (attn, ssm, deltanet, kda, parallel, ffn_only), ffn, window, positions, moe, mamba, deltanet}. Every layer starts as the model's
    `mixer` and `feed_forward` (the defaults); the ffn_layout list, then a pattern (repeated over the layers) or the layout (a list, one
    entry a layer, or a block of layers and ranges: "0-3", "4") override them, later entries over earlier ones. A layer that would do
    nothing (no mixer and no feed-forward) is refused. `model.loop` repeats the plan: the layout describes one pass."""
    n = cfg.layers
    ff = getattr(cfg, "feed_forward", "gelu")
    base = {"kind": MIXER_NAMES[ext.get("mixer", "attention")], "ffn": ff}
    plan = [dict(base) for _ in range(n)]
    if "ffn_layout" in ext:
        if len(ext["ffn_layout"]) != n:
            raise ValueError(f"model.ffn_layout names {len(ext['ffn_layout'])} layers; the model has {n}")
        for i, f in enumerate(ext["ffn_layout"]):
            plan[i]["ffn"] = f

    def put(i: int, e: dict) -> None:
        e = dict(e)
        if "mixer" in e:
            plan[i]["kind"] = e.pop("mixer")
        if "feed_forward" in e:
            plan[i]["ffn"] = e.pop("feed_forward")
        plan[i].update(e)

    if "pattern" in ext:
        for i in range(n):
            put(i, ext["pattern"][i % len(ext["pattern"])])
    lay = ext.get("layout")
    if isinstance(lay, list):
        if len(lay) != n:
            raise ValueError(f"model.layout names {len(lay)} layers; the model has {n}")
        for i, e in enumerate(lay):
            put(i, e)
    elif isinstance(lay, dict):
        for k, e in lay.items():
            for i in _range(k, n):
                put(i, e)
    for i, b in enumerate(plan):
        if b["kind"] == "ffn_only" and b["ffn"] == "none":
            raise ValueError(f"layer {i} has no token mixer and no feed-forward: it would do nothing")
    if all(b["kind"] == "ffn_only" for b in plan):
        raise ValueError("model.layout needs at least one layer that mixes")
    return plan


def attention_positions(cfg, ext: dict) -> list[int]:
    """The places in the stack that have attention, as the head tools number them (the plan repeated `loop` times)."""
    plan = layer_plan(cfg, ext)
    loop = int(getattr(cfg, "loop", 1) or 1)
    return [i for i in range(len(plan) * loop) if plan[i % len(plan)]["kind"] in ("attn", "parallel", "branch", "mla")]


def uses_mamba(model_spec: dict) -> bool:
    """Whether any layer of this hull runs a Mamba-2 mixer (alone or beside attention, `parallel`), read from the spec
    without building the model (26 November: the charter syncs the `mamba` group and runs the kernel check only then)."""
    from types import SimpleNamespace

    from nothingup.kernel.models import registry

    m = model_spec or {}
    preset = m.get("preset")
    layers = m.get("layers") or ((registry.PRESETS.get(preset) or {}).get("layers") if isinstance(preset, str) else None)
    if not layers:
        return False
    cfg = SimpleNamespace(layers=int(layers), feed_forward=m.get("feed_forward", "gelu"))
    return any(e.get("kind") in ("ssm", "parallel") for e in layer_plan(cfg, ext_switches(m)))


def uses_deltanet(model_spec: dict) -> bool:
    """Whether any layer of this hull runs a Gated DeltaNet / KDA mixer, read from the spec without building the model."""
    from types import SimpleNamespace

    from nothingup.kernel.models import registry

    m = model_spec or {}
    preset = m.get("preset")
    layers = m.get("layers") or ((registry.PRESETS.get(preset) or {}).get("layers") if isinstance(preset, str) else None)
    if not layers:
        return False
    cfg = SimpleNamespace(layers=int(layers), feed_forward=m.get("feed_forward", "gelu"))
    return any(e.get("kind") in ("deltanet", "kda") for e in layer_plan(cfg, ext_switches(m)))

