"""Model presets and the family map. Preset names live here and nowhere else in the package."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GPTConfig:
    layers: int
    width: int
    heads: int
    vocab: int = 16384
    context: int = 1024
    # how the model knows where a piece is (2026-11-07, the two-fact problem's round 2): "learned"
    # (an embedding per position, added to the piece's) or "rope" (rotary positions, applied to the
    # queries and keys, so attention sees how far apart two pieces are: the relative skill a Nevermore
    # needs)
    positions: str = "learned"
    # grouped-query attention (9 November, Kipling's question): fewer K/V heads than query heads, each
    # K/V shared by a group of queries. 0 = one K/V per head (ordinary multi-head attention).
    kv_heads: int = 0
    # The 300k juice experiments (14 November, Justin: "can we run some experiments to juice the 300k to the gills",
    # then "Cool do it all"). Each is a switch a spec may name in `model:`; the defaults are the hull every ship has
    # always been built with (HULL below), so a spec that names none of them builds the same model it always did
    # (and its run id, a hash of the spec, does not move):
    #   loop: the stack of layers run this many times over, the same weights each pass: depth without parameters
    #     (Saunshi et al. 2025, looped models on reasoning; MobileLLM-LS's repeated blocks)
    #   feed_forward: "gelu" (plain, 4x), "swiglu" (gated, its hidden width cut to keep the parameters) or "relu2"
    #     (squared ReLU at 4x; Primer)
    #   norm: "layernorm" or "rmsnorm"
    #   qk_norm: an RMSNorm on each head's queries and keys before the dot product (stable at a higher rate)
    #   value_residual: every layer after the first mixes the first layer's values into its own, half and half to
    #     begin with, by a weight it learns (ResFormer)
    loop: int = 1
    feed_forward: str = "gelu"
    norm: str = "layernorm"
    qk_norm: bool = False
    value_residual: bool = False
    # the parts the old hull does not have (thorp/models/components.py, 14 November, the charter's component catalogue): the
    # extended switches a spec names, as JSON; "" builds the old model
    ext: str = ""


PRESETS: dict[str, dict] = {
    # 1m, the pilot (2026-11-07; renamed from "the proxy" at 09:00): a fast outer loop for data
    # questions, used only where it ranks shelves the way 9m does (DECISIONS.md, "The 1m proxy")
    # 300k, the keel (renamed from "the seedling" at 09:00): two layers of two 32-wide heads, the same
    # head size as 1m and 9m, so its heads can be carried up whole
    # the widths are multiples of 32 (18 November, policy `quantisable`): MLX quantises a Linear by a group of 32,
    # 64 or 128 along its last dimension, and a width of 48, 80, 120 or 304 divides by none of them, so four of the
    # seven sizes were unsqueezable by accident. The ladder keeps its depth; the width steps to the nearest multiple.
    # the layer counts keep each class's parameter budget at the new width: a width step that kept the old depth
    # would have made a 300k of 426k and a 1m of 1.5m (18 November, the same error the deep hull made at 7 x 64)
    # "400k" is the 300k by the name it is shown by (21 November, Justin: "Rename it 400k"): the same hull, sorted first
    "400k": dict(layers=3, width=64, heads=2),
    "300k": dict(layers=3, width=64, heads=2),  # 278,528 against the class's 264,192 (105%)
    # 1m is retired (21 November, Justin: "let's also retire the 1m entirely"): it stays here so its specs and bases
    # still render their own shapes, as the 100m's and the 350m's do
    "1m": dict(layers=8, width=96, heads=4),  # 1,081,344 against 1,085,440 (100%); retired
    # the 9m is the 6m (21 November, Justin: "rename the 9m the 6m"): its hull is 8 x 192 with a 2,048-piece tokeniser
    # and one shared table, 5,793,248 parameters as measured (the old name came from the first build, 6 x 192 with a
    # 16,384-piece vocabulary and separate input and output tables, about 9M). "9m" stays so every old spec, base and
    # run renders its own shape; "6m" is the hull the size sails now (thorp/models/sizes.py: the name shown, the key kept)
    # "6m" and "7m" sit before "9m": the order is the ladder's (lanes.above_the_mac, the purser), and all three are one
    # size. It was shown as the 6m, then the 7m the same afternoon, when the rung's next model took an 8,192-piece table
    # (6,972,896 parameters); both names stay, since specs were written under each
    "6m": dict(layers=8, width=192, heads=4),  # the flagship's hull: 5,793,248 with its 2,048-piece tied table
    "7m": dict(layers=8, width=192, heads=4),  # the same hull: 6,972,896 with an 8,192-piece tied table
    "9m": dict(layers=16, width=128, heads=8),  # 3,407,872 against 3,356,160 (102%); the size's key, kept
    "21m": dict(layers=24, width=192, heads=8),  # 192: already quantisable at 32 and 64; retired (21 November, folded into the 50m)
    # "70m" sits before "50m", as "7m" does before "9m": the two are one size (thorp/models/sizes.py). It is the hull
    # the size sails from charter version 22: 66,640,960 with its Mamba branch and a tied 16,384-piece table (26 November)
    "70m": dict(layers=8, width=640, heads=8),
    "50m": dict(layers=32, width=320, heads=8),  # 39,978,880 against the class's 40,462,592 (99%)
    # 125m is retired (21 November, the ladder is 400k/7m/50m/0.5B; Ned Kelly finishes at 7m). It was the Ned Kelly
    # flagship (19 November): 16 x 768, twelve heads of 64 sharing four K/V heads, a SwiGLU of 2,048 and a tied
    # 32,768-piece vocabulary is 125,856,512. It stays here so its specs and bases still render their own shapes.
    "125m": dict(layers=16, width=768, heads=12),
    # 100m, 250m and 350m are retired as classes (18 November the 100m and the 350m, 21 November the 250m): they stay
    # here so the specs and bases of the retired classes still render their own shapes
    "100m": dict(layers=12, width=768, heads=12),  # retired
    "250m": dict(layers=20, width=1024, heads=16),  # 253,755,392: the reasoning rung, width divides by 32; retired (21 November)
    # 300m: Fred Emery's rung until 10 December, when the 300m retired and Fred Emery became the 500m (decision 605).
    # It stays here, as the 100m, 250m and 350m do, so the 300m's specs still render their own shapes. 20 x 1024.
    "300m": dict(layers=20, width=1024, heads=8),
    "350m": dict(layers=24, width=1024, heads=16),  # retired
    # 333m, Ostrom 333M (named for Nobel laureate Elinor Ostrom) sub-400M flagship hull on Nothing Up's 3x scaling
    # ladder (103M -> 333M -> 1B -> 3B -> 9B): 20 x 1024 (4:1 = 16 linear + 4 lookouts), 8 query heads (head_dim=128),
    # ffn=3200 -> 329.3M deploy / 331.4M w/ MTP-1, 100% 128-aligned Tensor Core GEMMs, ~205 MB INT4-g64 WebGPU footprint,
    # 1.25x faster than 25L. Legacy alias `hargrave-333m` preserved for existing DB rows/charters.
    "333m": dict(layers=20, width=1024, heads=8),
    "ostrom-333m": dict(layers=20, width=1024, heads=8),
    "hargrave-333m": dict(layers=20, width=1024, heads=8),
    # 400m, Ostrom 400M archived 25L x 1024w hull (kept for spec backward compatibility; legacy alias `hargrave-400m`)
    "400m": dict(layers=25, width=1024, heads=8),
    "ostrom-400m": dict(layers=25, width=1024, heads=8),
    "hargrave-400m": dict(layers=25, width=1024, heads=8),
    # 500m (0.5B), Fred Emery, the first public flagship competing with Qwen3-0.6B / Gemma 3 (decisions 562, 605;
    # its hull screen is make_500m_hull_screen.py): 24 x 1280, 16 query heads
    # (head_dim=80 or 128 with GQA kv_heads=4), tied 49,152-65,536 vocab -> ~495-525M params, all dims mult of 128
    "500m": dict(layers=24, width=1280, heads=16),
    "0.5B": dict(layers=24, width=1280, heads=16),
    # 1B (On-premise class), 3B (Cloud class), & 7B starter hulls: all dims exact multiples of 128 for FP8 Tensor Cores
    "1b": dict(layers=24, width=1792, heads=14),
    "3b": dict(layers=30, width=2560, heads=20),
    "7b": dict(layers=40, width=3584, heads=28),
}


# What every hull is built with and no spec can change (12 November, Justin: "resolve this", of a charter with no row
# for any of it). Both kernels build exactly this (gpt_mlx.py, gpt_torch.py), and tests/viable/test_hull_fixed.py builds a
# small ship in each and checks the words against the weights. The master charter reads its rows from here
# (thorp/launch.py), so a part given a switch later (the gated feed-forward layer, say) moves to GPTConfig and its row
# to the spec's own value.
HULL: dict[str, str] = {
    "feed_forward": "plain: GELU at 4x the width",
    "norm": "before each sublayer: LayerNorm",
    "embeddings": "tied: one table reads the pieces and writes them",
    "biases": "none",
}


class _Ladder(Sequence):
    """The ladder: every size, smallest first, read from Postgres (`fleet.sizes`, thorp/ship_store.py), not
    written here. Each is a dict: preset, name, role (and job, the same), overview, kind, vocab, where,
    status, scored and metrics. Read on first use and kept for the process."""

    def _rows(self) -> list[dict]:
        from nothingup.kernel import protocols

        fn = protocols.get_hook("ship_store_sizes")
        return fn() if fn is not None else []

    def __getitem__(self, i):
        return self._rows()[i]

    def __len__(self) -> int:
        return len(self._rows())

    def __iter__(self):
        return iter(self._rows())


LADDER = _Ladder()


def _gpt_mlx(cfg: GPTConfig):
    from nothingup.kernel.models import components

    if components.is_extended(cfg):  # a part the old hull does not have: the extended model (14 November)
        from nothingup.kernel.models.gpt_ext import GPTExt

        return GPTExt(cfg)
    from nothingup.kernel.models.gpt_mlx import GPT

    return GPT(cfg)


def switched(cfg: GPTConfig) -> bool:
    """Whether any hull switch (HULL_SWITCHES) is off its default: the config is not the old hull."""
    return any(getattr(cfg, k) != getattr(GPTConfig, k) for k in HULL_SWITCHES)


def _gpt_torch(cfg: GPTConfig):
    from nothingup.kernel.models import components

    # 16 November: the extended hull, as far as the 21m 0.1 charter needs it. 18 November: and for ANY hull switch, not
    # only the ext ones: the plain torch GPT refuses qk_norm, rmsnorm, swiglu, relu2, loop and value_residual, so a spec
    # naming one of them alone died in its constructor while GPTExt (which builds the first four and refuses the last
    # two by name) was reachable only through an ext key.
    if components.is_extended(cfg) or switched(cfg):
        from nothingup.kernel.models.gpt_torch_ext import GPTExt

        return GPTExt(cfg)
    from nothingup.kernel.models.gpt_torch import GPT

    return GPT(cfg)


FAMILIES = {"gpt": _gpt_mlx}
TORCH_FAMILIES = {"gpt": _gpt_torch}  # the same models in PyTorch (CUDA), thorp/models/backend.py

# The cores `model.core` may name (`thorp/models/energy.py`, `thorp/models/recur.py`). A core is not a family: it is
# built instead of the feed-forward stack, and it has no text head, so the fleet's own loop cannot drive it. Its voyage
# is its arm harness -- `scripts/train_recurrent_arc.py` or `scripts/train_energy_arc.py` -- and `train.build_model`
# refuses a spec that names one rather than building a GPT and silently ignoring the switch (18 November: a switch
# that is not wired looks exactly like a switch that does nothing).
CORES = ("hierarchical-recurrent", "energy-recurrent")


def build_core(core: str, *, config: dict | None = None):
    """Build a core named by `model.core`. `config` is the core's own switches, from the spec's `model.core_settings`
    or its default; a core the catalogue knows and this function does not is an error, not a GPT."""
    cfg = config or {}
    if core == "hierarchical-recurrent":
        from nothingup.kernel.models import recur

        return recur.build(recur.RecurrentConfig(**{k: v for k, v in cfg.items() if k in recur.RecurrentConfig.__dataclass_fields__}))
    if core == "energy-recurrent":
        from nothingup.kernel.models import energy

        return energy.build(energy.EnergyConfig(**{k: v for k, v in cfg.items() if k in energy.EnergyConfig.__dataclass_fields__}))
    raise KeyError(f"unknown model core {core!r}; known: {sorted(CORES)}")


HULL_SWITCHES = {  # the switches a spec's `model:` may name, and the values each may take (GPTConfig, 14 November)
    "loop": None,  # a whole number, 1 or more
    "feed_forward": ("gelu", "swiglu", "relu2", "geglu", "moe", "none"),
    "norm": ("layernorm", "rmsnorm"),
    "qk_norm": (False, True),
    "value_residual": (False, True),
}


def hull_switches(model_spec: dict) -> dict:
    """The hull switches a spec's `model:` block names, checked: only those it names, so a spec without them
    builds today's hull. An unknown value is an error, not a silent default."""
    from nothingup.kernel.models import components

    out = {}
    if model_spec.get("ext"):  # already checked: config() passes build()'s switches through again
        out["ext"] = model_spec["ext"]
    elif (ext := components.ext_switches(model_spec)):
        out["ext"] = components.encode(ext)
    for k, allowed in HULL_SWITCHES.items():
        if k not in model_spec or model_spec[k] is None:
            continue
        v = model_spec[k]
        if k == "loop":
            if int(v) < 1:
                raise ValueError(f"model.loop must be 1 or more, not {v!r}")
            v = int(v)
        elif allowed is not None and v not in allowed:
            raise ValueError(f"model.{k} must be one of {list(allowed)}, not {v!r}")
        out[k] = v
    return out


def config(
    preset: str,
    vocab: int,
    context: int,
    positions: str = "learned",
    kv_heads: int = 0,
    layers: int | None = None,
    width: int | None = None,
    heads: int | None = None,
    **switches,
) -> GPTConfig:
    """A preset, optionally overridden by a checkpoint's own shape.

    Old checkpoints were built before the deep ladder changed the presets (a 300k was 2 layers
    of 64, now 6 of 48). A rescore must read the checkpoint's shape, not today's preset: the
    overrides keep an old voyage measurable without rewriting its weights. `switches` are the hull
    switches (hull_switches), absent for every ship built before 14 November.
    """
    base = PRESETS.get(preset) or PRESETS.get(str(preset).split("-")[0])
    if base is None:
        raise KeyError(f"unknown preset {preset!r}; known: {sorted(PRESETS)}")
    if positions not in ("learned", "rope", "alibi", "nope", "path"):
        raise KeyError(f"unknown positions {positions!r}; known: learned, rope, alibi, nope, path")
    shape = dict(base)
    if layers is not None:
        shape["layers"] = int(layers)
    if width is not None:
        shape["width"] = int(width)
    if heads is not None:
        shape["heads"] = int(heads)
    extra = {"kv_heads": int(kv_heads)} if kv_heads else {}
    return GPTConfig(**{**shape, "vocab": vocab, "context": context, "positions": positions, **extra,
                        **hull_switches(switches)})


def build(
    family: str, preset: str, vocab: int, context: int, positions: str = "learned",
    backend: str = "mlx", kv_heads: int = 0,
    layers: int | None = None, width: int | None = None, heads: int | None = None,
    **switches,
):
    families = TORCH_FAMILIES if backend == "torch" else FAMILIES
    if family not in families:
        raise KeyError(f"unknown model family {family!r} for {backend}; known: {sorted(families)}")
    return families[family](config(preset, vocab, context, positions, kv_heads, layers, width, heads, **switches))


def count_spec_params(spec: dict, vocab: int | None = None) -> dict[str, int]:
    """Count exact parameters for a spec on PyTorch's `meta` device (zero RAM, instant even for 0.5B+)."""
    import torch

    m = spec["model"]
    v = int(vocab or (spec.get("tokeniser") or {}).get("vocab") or 16384)
    with torch.device("meta"):
        model = build(
            m.get("family", "gpt"),
            m["preset"],
            v,
            int(m.get("context", 1024)),
            m.get("positions", "learned"),
            backend="torch",
            kv_heads=int(m.get("kv_heads") or 0),
            layers=m.get("layers"),
            width=m.get("width"),
            heads=m.get("heads"),
            **hull_switches(m),
        )
        return model.parameter_counts()


def equal_param_check(arms: dict[str, int], control: str, *, tolerance: float = 0.10) -> list[dict]:
    """Check each arm's counted parameters against `control` under the equal-parameter rule (within `tolerance`)."""
    if control not in arms:
        raise KeyError(f"control arm {control!r} not in {sorted(arms)}")
    base = int(arms[control])
    rows = []
    for name, n in arms.items():
        diff = (int(n) - base) / max(1, base)
        rows.append(
            {
                "arm": name,
                "params": int(n),
                "delta_pct": round(diff * 100.0, 2),
                "equal_param": abs(diff) <= tolerance,
            }
        )
    return rows

# Other people's ships, for the shape table only (9 November, Justin: "add qwen 4B, Phi 4 mini and llama 3.2 3B"): the
# depth and width a model that chains was built with. They are not Nothing Up presets — nothing trains or sails them — they
# are here so a Nothing Up shape can be read beside them, layer for layer.
FOREIGN = {
    "qwen3-4b": dict(layers=36, width=2560, heads=32, vocab=151936, params=4_000_000_000, lab="Qwen3 4B"),
    "phi-4-mini": dict(layers=32, width=3072, heads=24, vocab=200064, params=3_800_000_000, lab="Phi-4-mini 3.8B"),
    "llama-3.2-3b": dict(layers=28, width=3072, heads=24, vocab=128256, params=3_200_000_000, lab="Llama 3.2 3B"),    # Qwen3.8 27B: the local 4-bit checkpoint (mlx-community/Qwen3.8-27B-4bit), 64 layers, 24 query heads
    # sharing 4 KV heads — a 6:1 grouping, the extreme end of the GQA question (9 November, Justin: "the
    # actual 27b don't i have it locally")
    "qwen3-8-27b": dict(layers=64, width=5120, heads=24, vocab=248320, params=27_000_000_000, lab="Qwen3.8 27B"),
    # Gemma 3 4B (text-only): the local 4-bit checkpoint (mlx-community/gemma-3-text-4b-pt-4bit), 34 layers,
    # 8 query heads sharing 4 KV heads — a 2:1 grouping, the conservative end of the GQA question
    "gemma-3-4b": dict(layers=34, width=2560, heads=8, vocab=262208, params=4_000_000_000, lab="Gemma 3 4B"),}
