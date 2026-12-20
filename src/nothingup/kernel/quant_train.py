"""FP8 H100 linear training (`torchao`) + QAT (Quantization-Aware Training) int4/int8 cooldown (`thorp/quant_train.py`).

- `enable_fp8(model, recipe)`: converts 2-D `nn.Linear` layers to FP8 on H100/Ada GPUs via `torchao.float8`
  when installed (~30-40% faster 500M training with near-identical loss). `fp8_recipe(optim.fp8)` names the scaling:
  `rowwise` (the default since 27 November), `tensorwise`, `rowwise_with_gw_hp`, or `mxfp8` (Blackwell cards only).
- `enable_qat(model, bits=4, group_size=32)`: attaches a non-invasive pre-forward straight-through-estimator
  (STE) fake group-quantization hook on all 2-D `nn.Linear` weights inside `layers.*` (Gemma 3 QAT style)
  for the final 2-5% of WSD cooldown. Because it uses a forward pre-hook rather than replacing `nn.Linear`,
  **`state_dict()` parameter names and shapes remain 100% unchanged** and checkpoints stay seamlessly portable!
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn


def fake_quantize_group(w: torch.Tensor, bits: int = 4, group_size: int = 32) -> torch.Tensor:
    """Symmetric group-wise fake quantization with Straight-Through Estimator (STE) gradient."""
    if w.ndim != 2 or w.shape[-1] % group_size != 0:
        return w
    qmax = (1 << (bits - 1)) - 1  # 7 for int4, 127 for int8
    orig_shape = w.shape
    g = w.float().reshape(-1, group_size)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
    q = torch.clamp(torch.round(g / scale), -qmax, qmax) * scale
    q = q.reshape(orig_shape).to(w.dtype)
    # Straight-Through Estimator: forward uses quantized weight, backward passes gradient straight to fp32 weight
    return w + (q - w).detach()


class _Unsqueeze:
    """A handle that takes the device format off the embedding table again (disable_qat calls .remove())."""

    def __init__(self, tok):
        self.tok = tok

    def remove(self) -> None:
        self.tok.squeeze = None


def enable_qat(model: nn.Module, *, bits: int = 4, group_size: int = 32, scheme: str | None = None,
               embeddings: bool = False) -> list:
    """Attach STE fake-quantization hooks to every 2-D `nn.Linear` inside `layers.*`.

    `scheme` (job 5 of the phone-chips plan, 26 November) names a device format in `thorp.device.schemes`
    ("litert-wo8", "coreai-w4b32"): each weight is rounded on the very grid the device build will put it on, in
    place of the symmetric `bits` / `group_size` groups. `embeddings` rounds the tied embedding table too, in both
    its uses (the lookup and the LM head): with a scheme on that scheme's grid, else with the same group-wise
    STE fake quantisation as the linears. With 8k to 16k pieces it is a fifth of a small model's weights.

    Returns the list of hook handles (pass to `disable_qat(handles)` to remove cleanly).
    """
    schemes = None
    if scheme is not None:
        from nothingup.kernel.device import schemes as _schemes

        schemes = _schemes
        if scheme not in schemes.SCHEMES:
            raise ValueError(f"optim.qat.scheme {scheme!r}: one of {sorted(schemes.SCHEMES)}")
    handles = []
    for name, mod in model.named_modules():
        if not name.startswith("layers.") or not isinstance(mod, nn.Linear):
            continue
        if scheme is None and mod.weight.shape[-1] % group_size != 0:
            continue
        if scheme is not None and schemes is not None and not schemes.fits(mod.weight, scheme):
            continue

        def _pre_hook(m: nn.Linear, _inputs, _bits=bits, _gs=group_size, _scheme=scheme, _schemes=schemes):
            m._qat_orig_weight = m.weight  # type: ignore[attr-defined]
            # Swap tensor data view via functional override without mutating Parameter registration
            w = m._qat_orig_weight
            m._parameters["weight"] = (  # type: ignore[assignment]
                _schemes.fake(w, _scheme) if (_scheme is not None and _schemes is not None) else fake_quantize_group(w, bits=_bits, group_size=_gs)
            )

        def _post_hook(m: nn.Linear, _inputs, _output):
            if hasattr(m, "_qat_orig_weight"):
                m._parameters["weight"] = m._qat_orig_weight  # type: ignore[attr-defined]
                delattr(m, "_qat_orig_weight")

        # what this hook rounds to, so `qat_state` reads QAT off the live model and not off the spec
        _pre_hook.qat = {"bits": bits, "group_size": group_size, "scheme": scheme, "embeddings": embeddings}  # type: ignore[attr-defined]
        handles.append(mod.register_forward_pre_hook(_pre_hook))
        handles.append(mod.register_forward_hook(_post_hook))
    tok = getattr(model, "tok", None)
    if embeddings and tok is not None and hasattr(tok, "table"):
        if scheme is None and tok.weight.shape[-1] % group_size != 0:
            pass  # the table is left alone and `qat_state` names it in `missing`, as it does a skipped linear
        elif scheme is not None:
            tok.squeeze = scheme
        else:
            def _embedding_rounder(w, _bits=bits, _gs=group_size):
                return fake_quantize_group(w, bits=_bits, group_size=_gs)

            # the tied table's own rounder (TiedEmbedding.table applies it to the lookup and the LM head)
            _embedding_rounder.qat = {"bits": bits, "group_size": group_size, "scheme": None, "embeddings": True}  # type: ignore[attr-defined]
            tok.squeeze = _embedding_rounder
        handles.append(_Unsqueeze(tok))
    return handles


def qat_state(model: nn.Module) -> dict:
    """The QAT actually attached: how many of the layers' linears round, to what, and which do not."""
    found, missing, settings = 0, [], []
    for name, mod in getattr(model, "named_modules", lambda: [])():
        if not name.startswith("layers.") or not isinstance(mod, nn.Linear):
            continue
        tags = [t for h in mod._forward_pre_hooks.values() if (t := getattr(h, "qat", None))]
        if not tags:
            missing.append(name)
            continue
        found += 1
        settings += [t for t in tags if t not in settings]
    one = settings[0] if len(settings) == 1 else {}
    embeddings = bool(one.get("embeddings"))
    tok = getattr(model, "tok", None)
    table_rounder = getattr(tok, "squeeze", None) if tok is not None else None
    embeddings_rounded = bool(embeddings and table_rounder is not None)
    if embeddings and not embeddings_rounded:
        missing.append("tok.weight")
    return {
        "enabled": found > 0,
        "bits": one.get("bits"),
        "group_size": one.get("group_size"),
        "scheme": one.get("scheme"),
        "embeddings": one.get("embeddings"),
        "embeddings_rounded": embeddings_rounded,
        "layers": found,
        "missing": missing[:8] if found else [],
    }


def disable_qat(handles: list) -> None:
    for h in handles:
        h.remove()


def fp8_eligible(mod: nn.Module, fqn: str) -> bool:
    """A layer's linear FP8 can take: inside `layers.`, both sides a multiple of 16 (the FP8 matmul's rule). The 50m's
    default feed-forward is 1,707 wide (8/3 x 640) and so is left in bf16: 29% of a layer's matmul weights convert,
    76% at `model.ffn_ratio` 2.7 (1,728), 26 November."""
    return isinstance(mod, nn.Linear) and fqn.startswith("layers.") and mod.in_features % 16 == 0 and mod.out_features % 16 == 0


def fp8_coverage(model: nn.Module) -> tuple[int, int, float]:
    """(linears FP8 would convert, linears inside `layers.`, the share of their weights converted)."""
    lin = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith("layers.")]
    ok = [(n, m) for n, m in lin if fp8_eligible(m, n)]
    total = sum(m.weight.numel() for _, m in lin) or 1
    return len(ok), len(lin), sum(m.weight.numel() for _, m in ok) / total


FP8_RECIPE_ENV = "NOTHINGUP_FP8_RECIPE"
FP8_DEFAULT_RECIPE = "rowwise"
# torchao.float8's recipes (Float8LinearConfig.from_recipe_name), and MXFP8 (torchao's prototype training config:
# block-scaled FP8, whose matmul only a card of compute capability 10.0, Blackwell, has; an H100 is 9.0)
FP8_RECIPES = ("auto", "rowwise", "tensorwise", "rowwise_with_gw_hp", "mxfp8")


def fp8_recipe(spec_val) -> str | None:
    """The FP8 recipe `optim.fp8` asks for (27 November): None when it is off; `true` is NOTHINGUP_FP8_RECIPE on this
    machine, else row-wise scaling (a scale a row, the recipe torchao recommends for training; until this date `true`
    built torchao's default config, which is tensor-wise: one scale a matrix); a string names the recipe itself."""
    if not spec_val:
        return None
    name = (os.environ.get(FP8_RECIPE_ENV) or FP8_DEFAULT_RECIPE) if spec_val is True else str(spec_val)
    name = name.strip().lower()
    if name not in FP8_RECIPES:
        raise ValueError(f"optim.fp8 {name!r}: one of {', '.join(FP8_RECIPES)} (or true: {FP8_RECIPE_ENV}, else {FP8_DEFAULT_RECIPE})")
    return name


def is_rocm() -> bool:
    """True when PyTorch is running on AMD ROCm / HIP (e.g. Pawsey Setonix AMD Instinct MI250X)."""
    return bool(getattr(getattr(torch, "version", None), "hip", None))


def rocm_arch(device_index: int = 0) -> str:
    """Return the AMD GCN/CDNA architecture string (e.g. `'gfx90a:sramecc+:xnack-'` on MI250X), or `''`."""
    if not is_rocm() or not torch.cuda.is_available():
        return ""
    try:
        props = torch.cuda.get_device_properties(device_index)
        return str(getattr(props, "gcnArchName", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def fp8_unready(recipe: str | None = None) -> str | None:
    """Why this machine cannot train in FP8, or None when it can: a CUDA card of compute capability 8.9 or more (Ada,
    Hopper; an A100 is 8.0 and has no FP8 matmul) or AMD CDNA3+ (`gfx942` MI300X; MI250X `gfx90a` reports capability
    9.0 under HIP but has no FP8 matrix cores), plus `torchao` installed (the `fp8` dependency group). The `mxfp8`
    recipe needs NVIDIA compute capability 10.0 (Blackwell)."""
    if not torch.cuda.is_available():
        return "no CUDA card"
    if is_rocm():
        if recipe == "mxfp8":
            return "AMD ROCm does not support NVIDIA Blackwell MXFP8"
        arch = rocm_arch().split(":", 1)[0].strip().lower()
        if not arch.startswith(("gfx94", "gfx95")):
            return f"AMD ROCm card ({arch or 'CDNA2 / MI250X'}) has no FP8 matmul; train in bf16"
    else:
        cc = torch.cuda.get_device_capability()
        need = (10, 0) if recipe == "mxfp8" else (8, 9)
        if cc < need:
            return f"the card is compute capability {cc[0]}.{cc[1]}; {'MXFP8' if recipe == 'mxfp8' else 'FP8'} needs {need[0]}.{need[1]} or more"
    try:
        import torchao.float8  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as e:
        return f"torchao is not installed ({e}): `uv sync --group torch --group fp8`"
    return None


def fp8_config(recipe: str | None):
    """torchao's Float8LinearConfig for a recipe; a torchao too old to know recipes by name gets its default config
    (tensor-wise) for `rowwise` and `tensorwise`, and refuses the rest."""
    from torchao.float8 import Float8LinearConfig  # type: ignore[import-not-found]

    name = recipe or FP8_DEFAULT_RECIPE
    make = getattr(Float8LinearConfig, "from_recipe_name", None)
    if make is None:
        if name not in ("rowwise", "tensorwise"):
            raise RuntimeError(f"optim.fp8: this torchao has no recipe {name!r} (Float8LinearConfig.from_recipe_name is missing)")
        return Float8LinearConfig()
    return make(name)


def _enable_mxfp8(model: nn.Module) -> None:
    """Dense MXFP8 training via torchao.prototype.mx_formats (Blackwell SM 10.0+; unrehearsed on GPU)."""
    try:
        from torchao.prototype.mx_formats import MXLinearConfig  # type: ignore[import-not-found]
        from torchao.quantization import quantize_  # type: ignore[import-not-found]
    except ImportError as e:
        raise RuntimeError(f"optim.fp8: this torchao has no dense MXFP8 training ({e})") from e
    cfg = (
        MXLinearConfig.from_recipe_name("mxfp8_cublas")
        if hasattr(MXLinearConfig, "from_recipe_name")
        else MXLinearConfig()
    )
    quantize_(model, config=cfg, filter_fn=fp8_eligible)


def enable_fp8(model: nn.Module, recipe: str | None = None) -> tuple[int, int, float]:
    """Convert the eligible linears to `torchao` FP8 training under `recipe` (`fp8_recipe`; None is the default,
    row-wise); returns `fp8_coverage`. Raises RuntimeError (with `fp8_unready`'s reason) rather than training on in
    bf16: until 26 November it returned False and the voyage sailed on unconverted, since torchao was never installed
    on a box."""
    recipe = recipe or fp8_recipe(True)
    why = fp8_unready(recipe)
    if why:
        raise RuntimeError(f"optim.fp8: {why}")
    cover = fp8_coverage(model)
    if recipe == "mxfp8":
        _enable_mxfp8(model)
        return cover
    from torchao.float8 import convert_to_float8_training  # type: ignore[import-not-found]

    convert_to_float8_training(model, config=fp8_config(recipe), module_filter_fn=fp8_eligible)
    return cover


def disable_fp8(model: nn.Module) -> int:
    """Revert any `Float8Linear` / `MXLinear` modules inside `layers.*` back to plain `nn.Linear` for
    clean BF16 WSD cooldown stages, preserving the exact `nn.Parameter` instances (`weight`, `bias`) so
    optimizer `params` / `master` / ZeRO-1 references remain valid without re-binding."""
    restored = 0
    for name, parent in list(model.named_modules()):
        if not (name == "layers" or name.startswith("layers.")):
            continue
        for child_name, child in list(parent.named_children()):
            fqn = f"{name}.{child_name}" if name else child_name
            if not fqn.startswith("layers."):
                continue
            if type(child) is nn.Linear or not isinstance(child, nn.Linear):
                continue
            plain = nn.Linear(
                child.in_features,
                child.out_features,
                bias=(child.bias is not None),
                device=child.weight.device,
                dtype=child.weight.dtype,
            )
            plain.weight = child.weight
            if child.bias is not None:
                plain.bias = child.bias
            setattr(parent, child_name, plain)
            restored += 1
    return restored


def select_fp8_recipe(
    model: nn.Module | None = None,
    *,
    requested: str | bool = "auto",
    width: int = 1024,
    log=None,
) -> str:
    """Auto-select `mxfp8` vs. `rowwise` on consumer Blackwell `SM 12.0` (`cc == (12, 0)`) (Phase 6.2).

    Consumer `SM 12.0` (RTX 5090) uses different block-scaled MMA instructions than datacenter `SM 10.0`.
    When `requested` is `"auto"` (or `"mxfp8"` on `SM 12.0`), benchmarks 5 micro-steps of `mxfp8` vs.
    `rowwise` inside a `layers.0` ModuleDict wrapper (so `fp8_eligible` converts the layer!), checks
    gradient finiteness, and falls back to `"rowwise"` if `mxfp8` is unsupported or slower.
    Under distributed training, only Rank 0 benchmarks and broadcasts the chosen recipe to all ranks.
    """
    import time

    req = "auto" if requested == "auto" else fp8_recipe(requested)
    if req not in ("auto", "mxfp8"):
        return req or FP8_DEFAULT_RECIPE
    if not torch.cuda.is_available():
        return "rowwise"
    cc = torch.cuda.get_device_capability()
    if cc < (10, 0):
        return "rowwise"
    if req == "mxfp8" and cc != (12, 0):
        return "mxfp8"

    dist_mod = getattr(torch, "distributed", None)
    is_dist = bool(dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized())
    is_main = (not is_dist) or (dist_mod is not None and dist_mod.get_rank() == 0)

    def _bench(recipe_name: str) -> float | None:
        try:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            w = max(16, (int(width) // 16) * 16)
            layers_list = nn.ModuleList([nn.Linear(w, w, bias=False, device=dev, dtype=torch.bfloat16)])
            wrapper = nn.ModuleDict({"layers": layers_list})
            n_fp8, _, _ = enable_fp8(wrapper, recipe=recipe_name)
            if n_fp8 != 1:
                raise RuntimeError(f"select_fp8_recipe: expected 1 converted linear under {recipe_name}, got {n_fp8}")
            lin = layers_list[0]
            assert isinstance(lin, nn.Linear)
            x = torch.randn(2, 2048, w, device=dev, dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2):
                y = lin(x)
                y.float().pow(2).mean().backward()
                wrapper.zero_grad(set_to_none=True)
                x.grad = None
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(5):
                y = lin(x)
                loss = y.float().pow(2).mean()
                loss.backward()
                if not torch.isfinite(loss) or (lin.weight.grad is not None and not torch.isfinite(lin.weight.grad).all()):
                    return None
                wrapper.zero_grad(set_to_none=True)
                x.grad = None
            torch.cuda.synchronize(dev)
            return time.perf_counter() - t0
        except Exception:  # noqa: BLE001 - unsupported kernel on this SM/torchao build
            return None

    chosen = "rowwise"
    t_row: float | None = None
    t_mx: float | None = None
    if is_main:
        t_row = _bench("rowwise")
        t_mx = _bench("mxfp8")
        chosen = "mxfp8" if (t_mx is not None and (t_row is None or t_mx < t_row)) else "rowwise"
    if is_dist and dist_mod is not None:
        box_obj = [chosen]
        dist_mod.broadcast_object_list(box_obj, src=0)
        chosen = str(box_obj[0])
    if log is not None and is_main:
        log(f"quant_train: SM {cc[0]}.{cc[1]} FP8 auto-select chose {chosen!r} (mxfp8={t_mx}, rowwise={t_row})")
    return chosen
