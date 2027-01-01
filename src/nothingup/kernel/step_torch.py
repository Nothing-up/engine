"""PyTorch training step, optimizer, checkpoint, loss, and seeding helpers extracted from `train_torch.py`."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, cast

try:
    import resource
except ImportError:  # Windows lacks the POSIX resource module
    resource = None  # type: ignore[assignment]

import numpy as np
import torch
import torch.nn.functional as F

from nothingup.kernel import object_store, protocols
from nothingup.kernel import train_common as T
from nothingup.kernel.models import registry
from nothingup.kernel.spec import (
    BACKEND_VALUE_CONSTRAINTS as _BACKEND_VALUE_CONSTRAINTS,
)
from nothingup.kernel.spec import (
    MUON_NAMES,
    MUON_REQUIRED,
    RunSpec,
    UnsupportedSpec,
    format_validation_error,
    known_paths,
)

tokmod = protocols.hook_proxy("tokeniser_mod")
_ledger = protocols.hook_proxy("ledger_mod")


def reader(*a, **k):
    return _ledger.reader(*a, **k)


HONOURED = known_paths("torch") - frozenset(T.NOT_HASHED)
OPAQUE = frozenset({
    "tokeniser", "departures", "eval.options", "post", "mix", "data.stages[].mix", "corpus",
    "model.layout", "model.pattern", "model.ffn_layout", "model.mamba", "model.deltanet", "model.share",
})
UNSUPPORTED: dict[str, tuple[str, tuple]] = _BACKEND_VALUE_CONSTRAINTS["torch"]


def align_loss_torch(pats: dict, slots: list[tuple[int, int]], idx, w):
    """thorp/align.py `align_loss` in torch: the mean over the slots of each student head's cross-entropy from its
    target rows. `pats` {(layer, head): (B, T, T)} from forward_attending, `idx`/`w` (B, P, T, k)."""
    return align_head_losses(pats, slots, idx, w).mean()


def align_head_losses(pats: dict, slots: list[tuple[int, int]], idx, w) -> torch.Tensor:
    """Each slot's own distance from its teacher rows, (n,): what `align_loss_torch` averages, kept apart so the
    pull can weigh each head (thorp/align_adapt.py, 21 November)."""
    out = []
    for p, (li, hi) in enumerate(slots):
        P = pats[(li, hi)].float()
        g = torch.gather(P, -1, idx[:, p].long())
        wp = w[:, p]
        ce = -(wp * torch.log(g + 1e-9)).sum(dim=-1)
        has = (wp.sum(dim=-1) > 0).float()
        out.append((ce * has).sum() / torch.clamp(has.sum(), min=1.0))
    return torch.stack(out)


def _strip_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj]
    return obj


def refuse_unsupported(spec: dict | RunSpec) -> None:
    """Validate `spec` against `RunSpec` and `check_backend('torch')`, raising `UnsupportedSpec`."""
    from pydantic import ValidationError

    if isinstance(spec, RunSpec):
        spec.check_backend("torch")
        return
    raw = _strip_none(spec)
    try:
        parsed = RunSpec.from_dict(raw)
    except ValidationError as e:
        from nothingup.kernel import run_schema

        # Only an already-sailed run may keep the historical incomplete Muon block. A new run
        # with the same bytes is refused so the trainer cannot silently build AdamW instead.
        if not run_schema.legacy_muon_only(raw) or not T.legacy_resume_allowed(spec):
            raise UnsupportedSpec(
                f"the torch loop cannot honour {spec.get('name') or 'this spec'}: {format_validation_error(e)}"
            ) from e
        parsed = RunSpec.from_dict(raw, allow_legacy_muon=True)
        warnings.warn(
            f"run {parsed.run_id} is already in the ledger: allowing its legacy incomplete optim.muon block "
            "for this resume only (the torch loop will keep using AdamW as it did).",
            RuntimeWarning,
            stacklevel=2,
        )
    parsed.check_backend("torch")


# ---------------------------------------------------------------- the device


def device() -> torch.device:
    """NOTHINGUP_DEVICE when set (cuda, cuda:1, cpu, mps), else the first CUDA GPU, else the CPU."""
    want = os.environ.get("NOTHINGUP_DEVICE")
    if want:
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_dtype(precision: str) -> torch.dtype:
    return torch.bfloat16 if precision == "bf16" else torch.float32


def hardware(dev: torch.device) -> str:
    """train.hardware (the Mac's profile; 'unknown' elsewhere) and the torch device the voyage ran on."""
    where = torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev.type
    hip_ver = getattr(getattr(torch, "version", None), "hip", None)
    if dev.type == "cuda" and hip_ver:
        where = f"{where} (ROCm {hip_ver})"
    return f"{T.hardware()} · torch {torch.__version__} on {where}"


def peak_memory_gb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated(dev) / 1e9
    if resource is None:
        return 0.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return rss / 1e9 if sys.platform == "darwin" else rss * 1024 / 1e9


# ---------------------------------------------------------------- models and checkpoints


def ce_chunked(logits: torch.Tensor, y: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Cross-entropy over token chunks, on the logits' own dtype: the same per-token losses, far less memory."""
    B, T, V = logits.shape
    flat, tgt = logits.reshape(B * T, V), y.reshape(B * T)
    parts = [
        F.cross_entropy(flat[i : i + chunk].float(), tgt[i : i + chunk], reduction="none")
        for i in range(0, B * T, chunk)
    ]
    return torch.cat(parts).reshape(B, T)


def fused_linear_ce_zloss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    y: torch.Tensor,
    *,
    z_loss: float = 0.0,
    scale: float = 1.0,
    loss_mask: torch.Tensor | None = None,
    chunk: int | None = None,
    need_per_window: bool = True,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-materialization chunked Linear + Cross-Entropy + z-loss with native `ignore_index=-100` support.

    Supports both Liger FLCE (including assistant-masked SFT via `ignore_index=-100`!) and the
    chunked PyTorch fallback without ever allocating full `(B*T, V)` logits.
    """
    B, T, C = hidden.shape
    y_eff = torch.where(loss_mask > 0, y, ignore_index) if loss_mask is not None else y
    if not need_per_window:
        from nothingup.kernel import liger

        cls = liger.flce(hidden.device.type)
        if cls is not None:
            base, ce = liger.linear_ce(
                cls,
                hidden.reshape(B * T, C),
                weight,
                y_eff.reshape(B * T),
                z_loss=z_loss,
                scale=scale,
                ignore_index=ignore_index,
            )
            return base, ce.detach().float().reshape(1).expand(B)
    if chunk is None:
        chunk = 2048 if hidden.is_cuda else 4096
    flat_h = hidden.reshape(B * T, C)
    flat_y = y_eff.reshape(B * T)
    ce_parts = []
    z_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for i in range(0, B * T, chunk):
        lc = F.linear(flat_h[i : i + chunk], weight)
        if scale != 1.0:
            lc = lc * scale
        lc_f = lc.float()
        yc = flat_y[i : i + chunk]
        if z_loss > 0.0:
            valid = yc != ignore_index
            safe_yc = torch.where(valid, yc, 0)
            lse = torch.logsumexp(lc_f, dim=-1)
            tgt = lc_f.gather(-1, safe_yc.unsqueeze(-1)).squeeze(-1)
            ce_parts.append(torch.where(valid, lse - tgt, torch.zeros_like(lse)))
            z_sum = z_sum + lse.pow(2).sum()
        else:
            ce_parts.append(F.cross_entropy(lc_f, yc, reduction="none", ignore_index=ignore_index))
    ce = torch.cat(ce_parts).reshape(B, T)
    valid_mask = (y_eff != ignore_index).to(ce.dtype)
    valid_count = valid_mask.sum()
    denom_win = torch.clamp(valid_mask.sum(dim=1), min=1.0)
    per_window = (ce * valid_mask).sum(dim=1) / denom_win
    base = (ce * valid_mask).sum() / torch.clamp(valid_count, min=1.0)
    if z_loss > 0.0:
        base = base + z_loss * (z_sum / max(1, B * T))
    return base, per_window


def structured_decision_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    x_ids: torch.Tensor,
    y_ids: torch.Tensor,
    *,
    trigger_id: int,
    class_ids: list[int] | tuple[int, ...],
    ordered: bool = True,
    emd_weight: float = 0.25,
    label_smoothing: float = 0.02,
    class_weights: list[float] | None = None,
    scale: float = 1.0,
    sync_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Generalized StructuredDecisionLoss (`optim.decision_loss`): squared Earth-Mover Distance (CDF)
    + class-balanced CE evaluated ONLY on trigger positions (e.g. `<rate>` -> `<G>..<RC>`).

    When `sync_stats=False` (used inside `train_torch` with `NOTHINGUP_SYNC_EVERY > 1`), uses static-shape
    masked tensor math with zero `.any()` / boolean-indexing / `.item()` host-GPU synchronizations.
    """
    dev = hidden.device
    zero = torch.zeros((), dtype=torch.float32, device=dev)
    K = len(class_ids)
    if K < 2:
        return zero, {"n_triggers": 0.0 if sync_stats else zero, "ce": 0.0 if sync_stats else zero, "emd": 0.0 if sync_stats else zero}

    cid_t = torch.tensor(list(class_ids), dtype=torch.long, device=dev)
    if not sync_stats:
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_x = x_ids.reshape(-1)
        flat_y = y_ids.reshape(-1)
        eq = (flat_x == int(trigger_id)).unsqueeze(-1) & (flat_y.unsqueeze(-1) == cid_t.unsqueeze(0))
        valid_f = eq.any(dim=-1).float()
        cls_idx = eq.long().argmax(dim=-1)
        w_cls = weight.index_select(0, cid_t)
        logits = F.linear(flat_h, w_cls).float()
        if scale != 1.0:
            logits = logits * float(scale)
        counts = eq.float().sum(dim=0)
        if class_weights is not None and len(class_weights) == K:
            cw_t = torch.tensor([float(w) for w in class_weights], dtype=torch.float32, device=dev)
        else:
            present = counts > 0
            inv = torch.where(present, 1.0 / counts.clamp(min=1.0), torch.zeros_like(counts))
            cw_t = inv * (present.float().sum() / inv.sum().clamp(min=1e-8))
        sample_w = valid_f * cw_t[cls_idx]
        denom = sample_w.sum().clamp(min=1e-8)
        ce_per = F.cross_entropy(
            logits, cls_idx, weight=cw_t, label_smoothing=float(label_smoothing), reduction="none"
        )
        ce = (ce_per * valid_f).sum() / denom
        emd = zero
        if ordered and emd_weight > 0.0:
            probs = torch.softmax(logits, dim=-1)
            onehot = F.one_hot(cls_idx, num_classes=K).float()
            emd_per = (torch.cumsum(probs, dim=-1) - torch.cumsum(onehot, dim=-1)).pow(2).mean(dim=-1)
            emd = (emd_per * sample_w).sum() / denom
        has_any = (valid_f.sum() > 0).float()
        ce = ce * has_any
        emd = emd * has_any
        total = ce + float(emd_weight) * emd
        return total, {"n_triggers": valid_f.sum().detach(), "ce": ce.detach(), "emd": emd.detach()}

    trig_mask = x_ids == int(trigger_id)
    if not bool(trig_mask.any()):
        return zero, {"n_triggers": 0.0, "ce": 0.0, "emd": 0.0}

    h_trig = hidden[trig_mask]  # (M0, C)
    y_trig = y_ids[trig_mask]  # (M0,)
    # Map target token ids -> class indices [0, K-1]
    eq = y_trig.unsqueeze(-1) == cid_t.unsqueeze(0)  # (M0, K)
    valid = eq.any(dim=-1)
    if not bool(valid.any()):
        return zero, {"n_triggers": 0.0, "ce": 0.0, "emd": 0.0}

    h_sel = h_trig[valid]  # (M, C)
    cls_idx = eq[valid].long().argmax(dim=-1)  # (M,)
    w_cls = weight.index_select(0, cid_t)  # (K, C)
    logits = F.linear(h_sel, w_cls).float()
    if scale != 1.0:
        logits = logits * float(scale)

    cw_t: torch.Tensor | None = None
    if class_weights is not None and len(class_weights) == K:
        cw_t = torch.tensor([float(w) for w in class_weights], dtype=torch.float32, device=dev)
    else:
        # Automatic inverse-frequency balancing across present classes inside the batch
        counts = torch.bincount(cls_idx, minlength=K).float()
        present = counts > 0
        inv = torch.where(present, 1.0 / counts.clamp(min=1.0), torch.zeros_like(counts))
        if bool(present.any()):
            inv = inv * (present.float().sum() / inv.sum().clamp(min=1e-8))
            cw_t = inv

    ce = F.cross_entropy(logits, cls_idx, weight=cw_t, label_smoothing=float(label_smoothing))
    emd = zero
    if ordered and emd_weight > 0.0:
        probs = torch.softmax(logits, dim=-1)
        onehot = F.one_hot(cls_idx, num_classes=K).float()
        cdf_p = torch.cumsum(probs, dim=-1)
        cdf_y = torch.cumsum(onehot, dim=-1)
        # Squared Earth-Mover Distance (cumulative CDF L2 loss)
        emd_per = (cdf_p - cdf_y).pow(2).mean(dim=-1)
        if cw_t is not None:
            sample_w = cw_t[cls_idx]
            emd = (emd_per * sample_w).sum() / sample_w.sum().clamp(min=1e-8)
        else:
            emd = emd_per.mean()

    total = ce + float(emd_weight) * emd
    return total, {
        "n_triggers": float(cls_idx.numel()),
        "ce": float(ce.detach().item()),
        "emd": float(emd.detach().item()),
    }


def build_model(spec: dict, vocab: int, dev: torch.device | None = None):
    m = spec["model"]
    torch.manual_seed(spec["seed"])
    model = registry.build(
        m["family"],
        m["preset"],
        vocab,
        m["context"],
        m.get("positions", "learned"),
        backend="torch",
        kv_heads=int(m.get("kv_heads") or 0),
        layers=m.get("layers"),
        width=m.get("width"),
        heads=m.get("heads"),
        **registry.hull_switches(m),  # named switches reach gpt_torch, which refuses them (MLX only, 14 November)
    )
    return model.to(dev or device())


def init_model(spec: dict, vocab: int):
    """The run's model at initialisation (its own seed), in its compute precision (train.init_model)."""
    model = build_model(spec, vocab)
    return model.to(compute_dtype(spec["optim"].get("precision", "bf16")))


def load_flat(path) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file

    try:
        return load_file(str(path))
    except TypeError:
        from safetensors.torch import load_file as load_torch_file

        tensors = load_torch_file(str(path), device="cpu")
        return {
            k: (v.float().numpy() if v.dtype == torch.bfloat16 else v.numpy())
            for k, v in tensors.items()
        }


def save_flat(path, flat: dict[str, np.ndarray]) -> None:
    from safetensors.numpy import save_file

    # (np.ascontiguousarray would make a scalar, the optimiser's step, one-dimensional)
    save_file({k: np.ascontiguousarray(v) if v.ndim else v for k, v in flat.items()}, str(path))


def load_master(ckpt, dev: torch.device | None = None) -> dict[str, torch.Tensor]:
    dev = dev or device()
    return {
        k: torch.from_numpy(v.astype(np.float32)).to(dev)
        for k, v in load_flat(ckpt / "model.safetensors").items()
    }


def split_state(model, flat: dict) -> tuple[dict, dict]:
    """A checkpoint's tensors as (weights, state): the state is the model's `state_tensors()` (training state that is
    not a weight, kept outside the master weights and the optimiser; 3 December 2026). Every model before that date has
    none, so its weights come back whole."""
    names = set(model.state_tensors()) if hasattr(model, "state_tensors") else set()
    if not names:
        return flat, {}
    return {k: v for k, v in flat.items() if k not in names}, {k: v for k, v in flat.items() if k in names}


def set_state(model, state: dict) -> None:
    """Copy saved state into the model's state buffers, in float32. A name the model has no state for is refused; state
    a checkpoint lacks (one written before the model had it) keeps the model's starting value."""
    have = model.state_tensors() if hasattr(model, "state_tensors") else {}
    extra = set(state) - set(have)
    if extra:
        raise KeyError(f"checkpoint has state this model has no buffer for: {sorted(extra)}")
    with torch.no_grad():
        for k, v in state.items():
            buf = have[k]
            if tuple(buf.shape) != tuple(v.shape):
                raise ValueError(f"checkpoint state {k} has shape {tuple(v.shape)}, the model's is {tuple(buf.shape)}")
            buf.copy_(torch.as_tensor(v).to(device=buf.device, dtype=buf.dtype))


def state_np(model) -> dict[str, np.ndarray]:
    """The model's state, to be written beside the master weights in model.safetensors."""
    st = model.state_tensors() if hasattr(model, "state_tensors") else {}
    return {k: v.detach().float().cpu().numpy() for k, v in st.items()}


def weights_with_state(model) -> dict[str, torch.Tensor]:
    """The model's parameters and its state that is not a weight, as any writer of model.safetensors must save them
    (3 December 2026). A writer that saves `named_parameters()` alone drops an expert routing bias, and a reader then
    starts it at zero without a word: the ship routes its pieces differently from how it was trained."""
    out = {k: p.detach() for k, p in model.named_parameters()}
    if hasattr(model, "state_tensors"):
        out.update({k: v.detach() for k, v in model.state_tensors().items()})
    return out


def set_weights(model, master: dict[str, torch.Tensor]) -> None:
    """Copy the fp32 master weights into the model's parameters, cast to their dtype (uses fast multi-tensor copy on CUDA).
    Any state the dict carries (`split_state`) goes to the model's state buffers."""
    master, state = split_state(model, master)
    if state:
        set_state(model, state)
    params = dict(model.named_parameters())
    # Inference/post-training checkpoints saved via `inference_state_dict()` intentionally omit auxiliary `mtp_heads.*`.
    missing = {k for k in (set(params) - set(master)) if not k.startswith("mtp_heads.")}
    if missing:
        raise KeyError(f"checkpoint lacks {sorted(missing)}")
    extra = set(master) - set(params)
    if extra:
        raise KeyError(f"checkpoint has weights this model has no parameter for: {sorted(extra)}")
    present = {k: p for k, p in params.items() if k in master}
    wrong = {k: (tuple(master[k].shape), tuple(p.shape)) for k, p in present.items() if master[k].shape != p.shape}
    if wrong:
        raise ValueError(f"checkpoint weights of the wrong shape (checkpoint, model): {wrong}")
    with torch.no_grad():
        plist = list(present.values())
        mlist = [master[k] for k in present]
        if len(plist) > 1 and all(p.dtype == plist[0].dtype and p.device == plist[0].device for p in plist):
            torch._foreach_copy_(plist, mlist)
        else:
            for p, m in zip(plist, mlist, strict=True):
                p.copy_(m)
    if hasattr(model, "modules"):
        import nothingup.kernel.models.gpt_torch_ext  # noqa: F401 - avoid partial-import cycle via gpt_torch.__getattr__
        from nothingup.kernel.models.gpt_torch_ext_primitives import invalidate_fused_cache

        invalidate_fused_cache(model)


def load_model(spec: dict, vocab: int, ckpt):
    """A run's model from a checkpoint (either backend's), in its compute precision: rescore, teachers."""
    model = init_model(spec, vocab)
    set_weights(model, load_master(ckpt, model.device))
    return model


def _fsync_file(path: Path) -> None:
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def save_checkpoint_flat(
    rid: str, step: int, master_np: dict, opt_np: dict, state: dict, ema_np: dict | None = None
):
    d = T.checkpoint_root(rid) / f"step-{step}"
    tmp = d.with_name(f"{d.name}.tmp.{os.getpid()}")
    backup = d.with_name(f"{d.name}.old.{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        written = ["model.safetensors", "optimizer.safetensors", "state.json"]
        save_flat(tmp / "model.safetensors", master_np)
        if ema_np is not None:
            save_flat(tmp / "ema.safetensors", ema_np)
            written.append("ema.safetensors")
        save_flat(tmp / "optimizer.safetensors", opt_np)
        (tmp / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
        for fn in written:
            _fsync_file(tmp / fn)
        _fsync_dir(tmp)
        if d.exists():
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(d, backup)
        try:
            os.replace(tmp, d)
        except Exception:
            if backup.exists() and not d.exists():
                os.replace(backup, d)
            raise
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        _fsync_dir(d.parent)
    except Exception:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    return d


def save_checkpoint(rid: str, step: int, master: dict, opt: AdamW, state: dict, muon=None, ema: dict | None = None):
    master_np = {k: v.detach().cpu().numpy() for k, v in master.items()}
    ema_np = {k: v.detach().cpu().numpy() for k, v in ema.items()} if ema is not None else None
    flat = dict(opt.state_flat())
    if muon is not None:
        flat.update(muon.state_flat())
    return save_checkpoint_flat(rid, step, master_np, flat, state, ema_np=ema_np)


def _pull_newer_cloud_checkpoint(rid: str, cloud_store, local, log):
    """With a checkpoint already on this disk: the bucket's newest committed step when it is newer (`object_store.pull_newer_checkpoint`)."""
    if cloud_store is None:
        return None
    n = int(local.name.split("-")[1]) if local is not None else None
    return object_store.pull_newer_checkpoint(cloud_store, rid, T.checkpoint_root(rid), n, log)


def _maybe_pull_cloud_checkpoint(rid: str, cloud_store, log):
    """If no local checkpoint exists, take the newest usable one from the bucket (`object_store.pull_checkpoint`:
    committed steps only, verified, falling back one step at a time)."""
    if cloud_store is None:
        return None
    return object_store.pull_checkpoint(cloud_store, rid, T.checkpoint_root(rid), log)


def _maybe_pull_seed_cloud_checkpoint(seed: dict | None, cloud_store, log):
    """If `seeded_from`'s checkpoint is not on this disk, pull it from the bucket (`object_store.pull_checkpoint`).

    A restarted coordinator has no local checkpoint cache, so a seeded leg arrives on the box with only the parent's
    ledger row in its papers; the box pulls the parent's weights directly from the bucket before `seeded_master`."""
    if not isinstance(seed, dict) or not seed.get("run") or cloud_store is None:
        return None
    from nothingup.kernel import seed_parent

    step = seed.get("step")
    if step is not None:
        row = seed_parent._row(str(seed["run"]), T.reader())
    else:
        try:
            row = T.parent_run(str(seed["run"]), "seeded_from")
        except LookupError:
            return None
    if not row:
        return None
    src_rid = row["run_id"]
    want_file = "ema.safetensors" if seed.get("use_ema") else "model.safetensors"
    need_opt = bool(seed.get("inherit_optimizer"))
    if step is not None:
        ck = seed_parent.step_checkpoint(src_rid, int(step))
        if (ck / "state.json").exists() and (ck / want_file).exists() and (not need_opt or (ck / "optimizer.safetensors").exists()):
            return ck
        return object_store.pull_checkpoint(cloud_store, src_rid, T.checkpoint_root(src_rid), log, step=int(step))
    ck = T.latest_checkpoint(src_rid)
    if ck is not None and (ck / "state.json").exists() and (ck / want_file).exists() and (not need_opt or (ck / "optimizer.safetensors").exists()):
        return ck
    return object_store.pull_checkpoint(cloud_store, src_rid, T.checkpoint_root(src_rid), log)


# ---------------------------------------------------------------- the optimiser (MLX's, exactly)


def _copy_compute_params(master: dict[str, torch.Tensor], compute_params: dict[str, torch.Tensor], keys: list[str]) -> None:
    same_groups: dict[tuple[torch.dtype, torch.device], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    cast_groups: dict[tuple[torch.dtype, torch.dtype, torch.device], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for k in keys:
        cp = compute_params.get(k)
        if cp is None:
            continue
        p = master[k]
        if cp.data_ptr() == p.data_ptr() and cp.dtype == p.dtype and cp.device == p.device:
            continue
        if cp.dtype == p.dtype and cp.device == p.device:
            dsts, srcs = same_groups.setdefault((cp.dtype, cp.device), ([], []))
            dsts.append(cp)
            srcs.append(p)
        elif cp.device == p.device:
            dsts, srcs = cast_groups.setdefault((cp.dtype, p.dtype, cp.device), ([], []))
            dsts.append(cp)
            srcs.append(p)
        else:
            cp.copy_(p)
    for dsts, srcs in same_groups.values():
        if len(dsts) > 1:
            torch._foreach_copy_(dsts, srcs)
        else:
            dsts[0].copy_(srcs[0])
    for (dst_dt, _src_dt, _dev), (dsts, srcs) in cast_groups.items():
        if len(dsts) > 1:
            torch._foreach_copy_(dsts, [s.to(dst_dt) for s in srcs])
        else:
            dsts[0].copy_(srcs[0])


class FlatGradBuffer:
    """Single contiguous FP32 gradient accumulation buffer with zero-copy per-parameter `.view()` slices.

    Replaces dict-of-tensors `drain_grads` + `torch.cat` in `all_reduce_grads` + per-tensor `_foreach_norm`:
      - `zero_()` clears all gradients in 1 kernel launch.
      - `drain_from(params)` accumulates every non-None `p.grad` into its view and sets `p.grad = None`.
      - `clip_norm(max_norm)` computes a single `torch.linalg.vector_norm(self.flat)` and scales in place.
      - `all_reduce(dist_ctx, wire_dtype=None)` reduces `self.flat` in one contiguous collective (zero `torch.cat`).
    """

    def __init__(self, params: dict[str, torch.Tensor]) -> None:
        self.keys: list[str] = sorted(params)
        if self.keys:
            dev = params[self.keys[0]].device
            total = sum(int(params[k].numel()) for k in self.keys)
        else:
            dev = torch.device("cpu")
            total = 0
        self.flat: torch.Tensor = torch.zeros(total, dtype=torch.float32, device=dev)
        self.views: dict[str, torch.Tensor] = {}
        at = 0
        for k in self.keys:
            p = params[k]
            n = int(p.numel())
            self.views[k] = self.flat[at : at + n].view(p.shape)
            at += n

    @torch.no_grad()
    def zero_(self) -> None:
        self.flat.zero_()

    @torch.no_grad()
    def drain_from(self, params: dict[str, torch.Tensor]) -> None:
        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        for k, p in params.items():
            g = p.grad
            if g is None:
                continue
            p.grad = None
            v = self.views.get(k)
            if v is None:
                continue
            dsts.append(v)
            srcs.append(g)
        if not dsts:
            return
        if (
            len(dsts) > 1
            and all(d.dtype == dsts[0].dtype and d.device == dsts[0].device for d in dsts)
            and all(s.dtype == srcs[0].dtype and s.device == srcs[0].device for s in srcs)
        ):
            try:
                torch._foreach_add_(dsts, srcs)
                return
            except RuntimeError:
                pass
        for d, s in zip(dsts, srcs, strict=True):
            d.add_(s)

    @torch.no_grad()
    def clip_norm(self, max_norm: float) -> torch.Tensor:
        if self.flat.numel() == 0:
            return torch.zeros((), dtype=torch.float32, device=self.flat.device)
        total = torch.linalg.vector_norm(self.flat)
        scale = torch.clamp(float(max_norm) / (total + 1e-6), max=1.0)
        self.flat.mul_(scale)
        return total

    @torch.no_grad()
    def all_reduce(
        self,
        dist_ctx,
        wire_dtype: torch.dtype | None = None,
        *,
        local_weight: float | None = None,
    ) -> float | None:
        if dist_ctx is None or not getattr(dist_ctx, "is_distributed", False):
            return float(local_weight) if local_weight is not None else None
        import torch.distributed as dist

        from nothingup.kernel import distributed

        wire = wire_dtype if wire_dtype is not None else distributed.grad_comm_dtype()
        denom = float(dist_ctx.world_size)
        total_w: float | None = None
        if local_weight is not None:
            w = float(max(0.0, local_weight))
            w_t = torch.tensor([w], dtype=torch.float64, device=self.flat.device)
            dist.all_reduce(w_t, op=dist.ReduceOp.SUM)
            total_w = float(w_t.item())
            if total_w > 0.0:
                self.flat.mul_(w)
                denom = total_w
        if wire == torch.float32:
            dist.all_reduce(self.flat, op=dist.ReduceOp.SUM)
            self.flat.div_(denom)
        else:
            sent = self.flat.to(wire)
            dist.all_reduce(sent, op=dist.ReduceOp.SUM)
            self.flat.copy_(sent)
            self.flat.div_(denom)
        return total_w

    def as_dict(self) -> dict[str, torch.Tensor]:
        return dict(self.views)


_NO_DECAY_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "forget_proj.bias",
        "res_f",
        "ln_f.weight",
        "res_f_norm.weight",
    }
)
_NO_DECAY_SUFFIXES: tuple[str, ...] = (
    ".forget_proj.bias",
    ".bias",
    ".conv_b",
    ".A_log",
    ".dt_bias",
    ".vmix",
    ".alpha_pre",
    ".alpha_post",
    ".alpha_res",
    ".b_pre",
    ".b_post",
    ".b_res",
    ".res1",
    ".res2",
    ".ln1.weight",
    ".ln2.weight",
    ".norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    "_norm.weight",
)


def adamw_weight_decay(key: str, default_wd: float, *, ndim: int | None = None) -> float:
    """Per-parameter AdamW weight decay override.

    Returns 0.0 for all 0-D / 1-D parameters (`ndim < 2`) and for named non-decay
    parameters even when `ndim` is omitted (including 2-D `(4, 4)` `mhc*.b_res`).
    1-D `forget_proj.bias` stores multi-scale FoX half-life logits (e.g. +8.68 for
    4096-token half-life); decoupled weight decay must be 0.0 so they never shrink
    toward 0 (1-token half-life).
    """
    if ndim is not None and int(ndim) < 2:
        return 0.0
    if key in _NO_DECAY_EXACT_KEYS or key.endswith(_NO_DECAY_SUFFIXES):
        return 0.0
    return float(default_wd)


class AdamW:
    """mlx.optimizers.AdamW with its defaults (eps 1e-8, bias_correction False): w <- w (1 - lr wd), then
    m <- b1 m + (1 - b1) g, v <- b2 v + (1 - b2) g^2, w <- w - lr m / (sqrt(v) + eps). In place, fp32."""

    def __init__(
        self,
        lr: float,
        betas,
        weight_decay: float,
        eps: float = 1e-8,
        fused: bool = False,
        *,
        backend: str = "auto",
        stochastic_rounding: bool = False,
    ):
        self.learning_rate, self.betas, self.weight_decay, self.eps = (
            lr,
            tuple(betas),
            weight_decay,
            eps,
        )
        self.m: dict[str, torch.Tensor] = {}
        self.v: dict[str, torch.Tensor] = {}
        self.step = 0
        self.fused = fused
        self.backend = str(backend or "auto").strip().lower()
        self.stochastic_rounding = bool(stochastic_rounding)

    @torch.no_grad()
    def apply(
        self,
        grads: dict[str, torch.Tensor],
        master: dict[str, torch.Tensor],
        lr_scales: dict[str, float] | None = None,
        *,
        compute_params: dict[str, torch.Tensor] | None = None,
    ) -> None:
        keys = [k for k in master if k in grads]
        for k in keys:
            if k not in self.m:
                self.m[k], self.v[k] = torch.zeros_like(master[k]), torch.zeros_like(master[k])
        self.step += 1
        if self.fused and keys and self.backend != "eager":
            from nothingup.kernel import triton_kernels

            lr, (b1, b2), eps, wd = self.learning_rate, self.betas, self.eps, self.weight_decay
            wds = [adamw_weight_decay(k, wd, ndim=master[k].ndim) for k in keys]
            cp_all = compute_params is not None and all(k in compute_params for k in keys)
            triton_kernels.fused_adamw_step(
                [master[k] for k in keys],
                [grads[k] for k in keys],
                [self.m[k] for k in keys],
                [self.v[k] for k in keys],
                lr=lr,
                beta1=b1,
                beta2=b2,
                weight_decay=wd,
                weight_decays=wds if any(w != wd for w in wds) else None,
                eps=eps,
                lr_scales=[float(lr_scales.get(k, 1.0)) for k in keys] if lr_scales else None,
                compute_params=[compute_params[k] for k in keys] if (cp_all and compute_params is not None) else None,
                stochastic_rounding=self.stochastic_rounding,
                seed=self.step,
                use_triton=(self.backend in ("auto", "triton")),
            )
            if compute_params is not None and not cp_all:
                _copy_compute_params(master, compute_params, keys)
            return
        lr, (b1, b2), eps, wd = self.learning_rate, self.betas, self.eps, self.weight_decay
        for k in keys:
            p, g, m, v = master[k], grads[k], self.m[k], self.v[k]
            klr = lr * float(lr_scales.get(k, 1.0)) if lr_scales else lr
            kwd = adamw_weight_decay(k, wd, ndim=p.ndim)
            if kwd:
                p.mul_(1 - klr * kwd)
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            p.sub_(klr * m / (v.sqrt() + eps))
        if compute_params is not None:
            _copy_compute_params(master, compute_params, keys)

    def _apply_fused(self, keys: list[str], grads: dict[str, torch.Tensor], master: dict[str, torch.Tensor]) -> None:
        """The same update in one pass of multi-tensor kernels (CUDA): no per-parameter Python launch.

        The arithmetic is the eager path's exactly: decoupled decay first, no bias correction, eps under the
        root. `torch._foreach_*` is the same operation over every tensor, so a fused run and an eager run stay
        comparable step for step; only the order of the additions changes, within fp32 round-off.
        """
        lr, (b1, b2), eps, wd = self.learning_rate, self.betas, self.eps, self.weight_decay
        ps = [master[k] for k in keys]
        gs = [grads[k] for k in keys]
        ms = [self.m[k] for k in keys]
        vs = [self.v[k] for k in keys]
        decay_groups: dict[float, list[torch.Tensor]] = {}
        for p, k in zip(ps, keys, strict=True):
            kwd = adamw_weight_decay(k, wd, ndim=p.ndim)
            if kwd:
                df = 1.0 - lr * kwd
                decay_groups.setdefault(df, []).append(p)
        for df, group_ps in decay_groups.items():
            torch._foreach_mul_(group_ps, df)
        torch._foreach_mul_(ms, b1)
        torch._foreach_add_(ms, gs, alpha=1 - b1)
        torch._foreach_mul_(vs, b2)
        torch._foreach_addcmul_(vs, gs, gs, value=1 - b2)
        den = torch._foreach_sqrt(vs)
        torch._foreach_add_(den, eps)
        upd = torch._foreach_div(ms, den)
        torch._foreach_mul_(upd, lr)
        torch._foreach_sub_(ps, upd)

    def state_flat(self) -> dict[str, np.ndarray]:
        out = {
            "step": np.array(self.step, dtype=np.uint64),
            "learning_rate": np.array(self.learning_rate, dtype=np.float32),
        }
        for k in self.m:
            out[f"{k}.m"] = self.m[k].detach().cpu().numpy()
            out[f"{k}.v"] = self.v[k].detach().cpu().numpy()
        return out

    def load_flat(self, flat: dict[str, np.ndarray], dev: torch.device) -> None:
        self.step = int(np.asarray(flat.get("step", 0)).reshape(-1)[0])
        for key, a in flat.items():
            if key.endswith(".m"):
                self.m[key[:-2]] = torch.from_numpy(a.astype(np.float32)).to(dev)
            elif key.endswith(".v") and not key.startswith("muon:"):
                self.v[key[:-2]] = torch.from_numpy(a.astype(np.float32)).to(dev)


_MUON_EXCLUDED_LEAVES: frozenset[str] = frozenset(
    {
        "a_proj",
        "b_proj",
        "w_proj",
        "router",
        "b_res",
        "beta_proj",
        "forget_proj",
        "level_proj",
        "res1",
        "res2",
        "res_f",
        "alpha_proj",
        "eta_proj",
        "theta_proj",
        "W1_init",
        "W2_init",
    }
)


def is_muon_matrix(key: str, p: torch.Tensor) -> bool:
    """True for 2-D `layers.*` representation matrices stepped by Muon.

    Excludes low-rank per-head scalar gate / router / mHC bias projections
    (`a_proj`, `b_proj`, `w_proj`, `router`, `b_res`, `mhc*.proj`, `beta_proj`, `forget_proj`,
    `level_proj`) where Newton-Schulz orthogonalization harms correlated gating.
    """
    if not key.startswith("layers.") or p.ndim != 2:
        return False
    parts = key.split(".")
    if (
        "engrams" in parts
        or "engram" in parts
        or "tables" in parts
        or "stream_w" in parts
        or "mor_router" in parts
        or "gates" in parts
        or "inject_proj" in parts
    ):
        return False
    leaf = parts[-2] if parts[-1] == "weight" and len(parts) >= 2 else parts[-1]
    if leaf in _MUON_EXCLUDED_LEAVES:
        return False
    if leaf == "proj" and any(seg.startswith("mhc") for seg in parts):
        return False
    return True


class Muon:
    """mlx.optimizers.Muon, in torch (24 November, Justin: "adamw+muon needs to be in the torch trainer"): the
    layers' 2-D matrices only, AdamW on the rest, exactly as the MLX lane splits them. Each step, per parameter:

        g  <- g + wd * p                          (L2-style decay, as MLX applies it)
        v  <- mu * v + (1 - mu) * g               (the state, key "v", as MLX names it)
        u  <- g + mu * v  (nesterov)  else  v
        u  <- NS5(u)                              (the zeropower coefficients, fp32)
        p  <- p - lr * max(1, rows/cols)**0.5 * u

    The learning rate follows the voyage's schedule scaled by muon.lr / optim.lr, as the MLX lane scales it."""

    def __init__(self, lr: float, momentum: float = 0.95, weight_decay: float = 0.01,
                 nesterov: bool = True, ns_steps: int | None = None, *, decoupled_wd: bool = False,
                 rms_match: bool = False, ortho_method: str = "ns5", use_sym_xxt: bool = True,
                 normuon: bool = False, normuon_beta2: float = 0.95, cautious_wd: bool = False):
        self.ortho_method = str(ortho_method or "ns5").strip().lower()
        resolved_ns = (
            int(ns_steps)
            if ns_steps is not None
            else (4 if self.ortho_method == "polar_express" else 5)
        )
        self.learning_rate, self.momentum, self.weight_decay, self.nesterov, self.ns_steps = (
            lr, momentum, weight_decay, nesterov, resolved_ns)
        self.decoupled_wd = bool(decoupled_wd)
        self.rms_match = bool(rms_match)
        self.use_sym_xxt = bool(use_sym_xxt)
        self.normuon = bool(normuon)
        self.normuon_beta2 = float(normuon_beta2)
        if not (0.0 < self.normuon_beta2 < 1.0):
            raise ValueError(f"normuon_beta2 must be in (0, 1), got {self.normuon_beta2!r}")
        self.cautious_wd = bool(cautious_wd)
        self.v: dict[str, torch.Tensor] = {}
        self.v2: dict[str, torch.Tensor] = {}
        self.step = 0

    @staticmethod
    def _ns5(
        X: torch.Tensor,
        steps: int,
        use_bf16: bool = False,
        *,
        ortho_method: str = "ns5",
        use_sym_xxt: bool = True,
    ) -> torch.Tensor:
        """Newton-Schulz / Polar Express pass (symmetric XX^T Triton kernel on CUDA when available)."""
        from nothingup.kernel import triton_kernels

        return triton_kernels.muon_orthogonalize(
            X, steps=steps, use_bf16=use_bf16, method=ortho_method, use_sym_xxt=use_sym_xxt
        )

    @staticmethod
    def _ns5_batched(
        X: torch.Tensor,
        steps: int,
        use_bf16: bool = False,
        *,
        ortho_method: str = "ns5",
        use_sym_xxt: bool = True,
    ) -> torch.Tensor:
        """Batched Newton-Schulz / Polar Express over `(N, R, C)` same-shape matrices."""
        from nothingup.kernel import triton_kernels

        return triton_kernels.muon_orthogonalize(
            X, steps=steps, use_bf16=use_bf16, method=ortho_method, use_sym_xxt=use_sym_xxt
        )

    def _orth(self, us: list[torch.Tensor], use_bf16: bool) -> list[torch.Tensor]:
        """Orthogonalize same-shape matrices: one pass alone, one batched pass for several."""
        if not us:
            return []
        if len(us) == 1:
            return [
                self._ns5(
                    us[0],
                    self.ns_steps,
                    use_bf16=use_bf16,
                    ortho_method=self.ortho_method,
                    use_sym_xxt=self.use_sym_xxt,
                )
            ]
        orth = self._ns5_batched(
            torch.stack(us, dim=0),
            self.ns_steps,
            use_bf16=use_bf16,
            ortho_method=self.ortho_method,
            use_sym_xxt=self.use_sym_xxt,
        )
        return [orth[i] for i in range(len(us))]

    def _orth_shared(self, us: list[torch.Tensor], use_bf16: bool, ctx) -> list[torch.Tensor]:
        """`_orth` with the matrices dealt over the cards (27 November, NOTHINGUP_MUON_SHARD=1): card r orthogonalises
        every `world_size`-th matrix of the group from its r-th, writes them into a buffer that is zero elsewhere, and
        one sum over the cards hands every card every matrix, bit for bit as its owner made it. Every card holds the
        same gradient (the all-reduce's mean) and the same momentum, so each matrix is the one an unshared pass makes,
        up to the rounding of a batched product over fewer matrices; the cards' weights cannot drift apart, since all
        of them apply the same summed buffer. N cards do a 1/N share of the Newton-Schulz products each, for one
        all-reduce of the group (in the passes' own dtype: bf16 on CUDA)."""
        from nothingup.kernel import distributed

        mine = list(range(ctx.rank, len(us), ctx.world_size))
        done = self._orth([us[i] for i in mine], use_bf16)
        proto = us[0]
        dtype = torch.bfloat16 if (use_bf16 and proto.is_cuda) else torch.float32
        buf = torch.zeros((len(us), *proto.shape), dtype=dtype, device=proto.device)
        for i, u in zip(mine, done, strict=True):
            buf[i] = u
        distributed.sum_owned(buf, ctx)
        return [buf[i] for i in range(len(us))]

    @torch.no_grad()
    def apply(
        self,
        grads: dict[str, torch.Tensor],
        master: dict[str, torch.Tensor],
        lr_scales: dict[str, float] | None = None,
        ctx=None,
        *,
        compute_params: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """One step. `ctx` (the cards, `distributed.DistContext`) with NOTHINGUP_MUON_SHARD=1 shares the Newton-Schulz
        passes over the cards (`_orth_shared`); without it every card runs every pass, as before 27 November."""
        keys = [k for k in master if k in grads and is_muon_matrix(k, master[k])]
        for k in keys:
            if k not in self.v:
                self.v[k] = torch.zeros_like(master[k])
        self.step += 1
        if not keys:
            return
        lr, mu, wd = self.learning_rate, self.momentum, self.weight_decay
        use_bf16 = os.environ.get("NOTHINGUP_MUON_BF16", "1") != "0"
        shared = False
        if ctx is not None and getattr(ctx, "is_distributed", False):
            from nothingup.kernel import distributed

            shared = distributed.muon_shard_wanted(ctx)

        # Vectorized momentum & Nesterov preparation grouped by (device, dtype)
        prep_groups: dict[tuple[torch.device, torch.dtype], list[str]] = {}
        for k in keys:
            p = master[k]
            prep_groups.setdefault((p.device, p.dtype), []).append(k)
        u_map: dict[str, torch.Tensor] = {}
        for (_dev, _dt), gkeys in prep_groups.items():
            ps = [master[k] for k in gkeys]
            gs = [grads[k].to(torch.float32) if grads[k].dtype != torch.float32 else grads[k] for k in gkeys]
            vs = [self.v[k] for k in gkeys]
            if len(gkeys) > 1 and all(v.dtype == torch.float32 for v in vs) and all(p.dtype == torch.float32 for p in ps):
                if wd and not self.decoupled_wd:
                    gs = list(torch._foreach_add(gs, ps, alpha=wd))
                torch._foreach_mul_(vs, mu)
                torch._foreach_add_(vs, gs, alpha=1.0 - mu)
                us_grp = list(torch._foreach_add(gs, vs, alpha=mu)) if self.nesterov else vs
                for k, u in zip(gkeys, us_grp, strict=True):
                    u_map[k] = u
            else:
                for k, p, g, v in zip(gkeys, ps, gs, vs, strict=True):
                    if wd and not self.decoupled_wd:
                        g = g + wd * p
                    v.mul_(mu).add_(g, alpha=1.0 - mu)
                    u_map[k] = (g + mu * v) if self.nesterov else v

        by_shape: dict[tuple[int, int, int], list[tuple[str, torch.Tensor]]] = {}
        for k in keys:
            p = master[k]
            splits = 3 if (k.endswith((".delta.qkv.weight", ".gdn2.qkv.weight")) and p.shape[0] % 3 == 0) else 1
            by_shape.setdefault((p.shape[0] // splits, p.shape[1], splits), []).append((k, u_map[k]))
        for (rows, cols, splits), items in by_shape.items():
            if splits > 1:
                raw = [s for _, u in items for s in u.chunk(splits, dim=0)]
                orth_slices = self._orth_shared(raw, use_bf16, ctx) if shared else self._orth(raw, use_bf16)
                us = [torch.cat(orth_slices[i * splits : (i + 1) * splits], dim=0) for i in range(len(items))]
            else:
                raw = [u for _, u in items]
                us = self._orth_shared(raw, use_bf16, ctx) if shared else self._orth(raw, use_bf16)
            if self.rms_match:
                scale = 0.2 * (max(rows, cols) ** 0.5)
            else:
                scale = max(1.0, rows / cols) ** 0.5
            for (k, _), u in zip(items, us, strict=True):
                p = master[k]
                if self.normuon:
                    uf = u.float()
                    s = (uf * uf).mean(dim=-1, keepdim=True)  # (rows, 1)
                    if k not in self.v2:
                        self.v2[k] = torch.zeros_like(s)
                    b2 = self.normuon_beta2
                    self.v2[k].mul_(b2).add_(s, alpha=1.0 - b2)
                    v_hat = self.v2[k] / (1.0 - (b2 ** self.step))
                    u_norm = uf / (v_hat.sqrt() + 1e-7)
                    orig_fnorm = uf.norm()
                    new_fnorm = u_norm.norm().clamp(min=1e-12)
                    u = (u_norm * (orig_fnorm / new_fnorm)).to(u.dtype)
                k_scale = float(lr_scales.get(k, 1.0)) if lr_scales else 1.0
                if wd and self.decoupled_wd:
                    if self.cautious_wd:
                        wd_mask = ((u.float() * p.float()) > 0).to(p.dtype)
                        p.sub_(p * wd_mask, alpha=lr * k_scale * wd)
                    else:
                        p.mul_(1.0 - lr * k_scale * wd)
                p.sub_(u.to(p.dtype), alpha=lr * k_scale * scale)
        if compute_params is not None:
            _copy_compute_params(master, compute_params, keys)

    def state_flat(self) -> dict[str, np.ndarray]:
        out = {
            "muon:step": np.array(self.step, dtype=np.uint64),
            "muon:learning_rate": np.array(self.learning_rate, dtype=np.float32),
        }
        for k in self.v:
            out[f"muon:{k}.v"] = self.v[k].detach().cpu().numpy()
        for k in self.v2:
            out[f"muon:{k}.v2"] = self.v2[k].detach().cpu().numpy()
        return out

    def load_flat(self, flat: dict[str, np.ndarray], dev: torch.device) -> None:
        for key, a in flat.items():
            if key == "muon:step":
                self.step = int(np.asarray(a).reshape(-1)[0])
            elif key.endswith(".v") and key.startswith("muon:"):
                self.v[key[5:-2]] = torch.from_numpy(a.astype(np.float32)).to(dev)
            elif key.endswith(".v2") and key.startswith("muon:"):
                self.v2[key[5:-3]] = torch.from_numpy(a.astype(np.float32)).to(dev)


@torch.no_grad()
def apply_qk_clip(
    model: torch.nn.Module,
    max_attn_logits: dict[int, float] | float,
    tau: float = 100.0,
) -> dict[int, float]:
    """Kimi K2 MuonClip / QK-Clip: rescale Q and K weights by sqrt(tau / max_logit) for layers > tau.

    Handles both fused `qkv` (`[:H*hd]` Q and `[H*hd:2*H*hd]` K, leaving V untouched) and separate
    `q_proj`/`k_proj` projections across `block.attn` (and optional `block.branch_attns`).
    Returns `{layer_idx: gamma}` for every layer actually clipped.
    """
    tau_f = float(tau)
    if tau_f <= 0.0:
        raise ValueError(f"qk_clip tau must be > 0, got {tau!r}")
    layers = getattr(model, "layers", None)
    if layers is None:
        return {}
    clipped: dict[int, float] = {}
    for layer_idx, block in enumerate(layers):
        if isinstance(max_attn_logits, dict):
            if layer_idx not in max_attn_logits:
                continue
            max_logit = float(max_attn_logits[layer_idx])
        else:
            max_logit = float(max_attn_logits)
        if not math.isfinite(max_logit) or max_logit <= tau_f:
            continue
        gamma = (tau_f / max_logit) ** 0.5
        targets = []
        attn = getattr(block, "attn", None)
        if attn is not None:
            targets.append(attn)
        branch_attns = getattr(block, "branch_attns", None)
        if branch_attns is not None:
            targets.extend(list(branch_attns))
        if not targets and (hasattr(block, "qkv") or (hasattr(block, "q_proj") and hasattr(block, "k_proj"))):
            targets.append(block)
        did_clip = False
        for mod in targets:
            if hasattr(mod, "qkv") and hasattr(mod.qkv, "weight"):
                w = mod.qkv.weight
                h = int(getattr(mod, "heads", 0))
                hd = int(getattr(mod, "head_dim", 0))
                if h > 0 and hd > 0 and w.shape[0] >= 3 * h * hd:
                    q_end = h * hd
                    k_end = 2 * h * hd
                    w[:q_end].mul_(gamma)
                    w[q_end:k_end].mul_(gamma)
                    did_clip = True
                elif w.shape[0] % 3 == 0:
                    third = w.shape[0] // 3
                    w[: 2 * third].mul_(gamma)
                    did_clip = True
            elif (
                hasattr(mod, "q_proj")
                and hasattr(mod, "k_proj")
                and hasattr(mod.q_proj, "weight")
                and hasattr(mod.k_proj, "weight")
            ):
                mod.q_proj.weight.mul_(gamma)
                mod.k_proj.weight.mul_(gamma)
                did_clip = True
        if did_clip:
            clipped[layer_idx] = gamma
    if clipped:
        from nothingup.kernel.models.gpt_torch_ext_primitives import invalidate_fused_cache

        invalidate_fused_cache(model)
    return clipped


@torch.no_grad()
def clip_grad_norm(grads: dict[str, torch.Tensor], max_norm: float) -> torch.Tensor:
    """mlx.optimizers.clip_grad_norm, in place: returns the norm before clipping."""
    gs = list(grads.values())
    if not gs:
        return torch.tensor(0.0)
    if len(gs) > 1 and all(g.dtype == gs[0].dtype and g.device == gs[0].device for g in gs):
        norms = torch._foreach_norm(gs)
        total = torch.linalg.vector_norm(torch.stack(norms))
        scale = torch.clamp(max_norm / (total + 1e-6), max=1.0)
        torch._foreach_mul_(gs, scale)
        return total
    total = torch.sqrt(cast(torch.Tensor, sum((g * g).sum() for g in gs)))
    scale = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for g in gs:
        g.mul_(scale)
    return total


@torch.no_grad()
def drain_grads(params: dict, into: dict) -> None:
    """Each parameter's gradient added to `into` in float32, and the parameter's own cleared (26 November).

    A bf16 voyage's parameters are bf16, so `p.grad` is too: backward after backward summed the micro-steps' gradients
    in bf16, rounding at every micro-step (the 50m's eight micro-steps a step made eight roundings that one pass of the
    whole batch never makes). Drained after each micro-step, the sum is float32's, and the gradient the optimiser sees
    is the whole batch's up to one bf16 rounding per micro-step, whatever the number of passes."""
    acc_dst: list[torch.Tensor] = []
    acc_src: list[torch.Tensor] = []
    for k, p in params.items():
        g = p.grad
        if g is None:
            continue
        p.grad = None
        if k in into:
            acc_dst.append(into[k])
            acc_src.append(g)
        else:
            into[k] = g.float()  # a float32 parameter's own tensor: `p.grad` lets go of it above, so the next backward makes a new one
    if acc_dst:
        if (
            len(acc_dst) > 1
            and all(d.dtype == acc_dst[0].dtype and d.device == acc_dst[0].device for d in acc_dst)
            and all(s.dtype == acc_src[0].dtype and s.device == acc_src[0].device for s in acc_src)
        ):
            torch._foreach_add_(acc_dst, acc_src)
        else:
            for d, s in zip(acc_dst, acc_src, strict=True):
                d.add_(s)


def backward_accumulated(loss_fn, x: torch.Tensor, y: torch.Tensor, rows_per_micro: int,
                         params: dict | None = None, into: dict | None = None, before_last=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """Backprop one effective batch as `len(x) // rows_per_micro` micro-batches, returning its loss and readings.

    Each micro-step's loss is divided by the number of micro-steps BEFORE backward, so the gradients that accumulate
    in `p.grad` sum to the full batch's (the losses are means over the same number of windows, so the mean of their
    means is the batch's mean). Nothing is clipped here: the caller clips the accumulated gradient once. `p.grad` is
    the caller's to clear, once, before this.

    Exact for the terms that are means over equal micro-batches (cross-entropy, z-loss, distillation, the scaffold's
    per-head losses, riddles). `optim.copy_weight` normalises by the whole batch's weight, and a scaffold `sample` is
    a fixed slice of each micro-batch rather than the batch's, so those two are means of per-micro means, not the
    single-step value; `train.py` accumulates them the same way.

    With `params` and `into` (the loop's way since 26 November), each micro-step's gradient is drained into `into`
    in float32 (`drain_grads`) and `p.grad` is left empty; without them it accumulates in `p.grad` as before.

    `before_last` is called just before the last micro-step's backward (26 November: `distributed.GradOverlap.arm`,
    whose hooks drain that backward's gradients themselves and send them to the other cards as they finish).
    """
    rows = x.shape[0]
    n = rows // rows_per_micro
    if n == 1:  # the default: one micro-step, today's arithmetic exactly
        loss, per_window, parts = loss_fn(x, y)
        if before_last is not None:
            before_last()
        loss.backward()
        if params is not None and into is not None:
            drain_grads(params, into)
        return loss.detach(), per_window.detach(), parts.detach()
    total, per_window, parts = 0.0, [], []
    for j in range(n):
        s = slice(j * rows_per_micro, (j + 1) * rows_per_micro)
        loss, pw, sl = loss_fn(x[s], y[s])
        if before_last is not None and j == n - 1:
            before_last()
        (loss / n).backward()
        if params is not None and into is not None:
            drain_grads(params, into)
        total = total + loss.detach()
        per_window.append(pw.detach())
        parts.append(sl.detach())
    return cast(torch.Tensor, total / n), torch.cat(per_window), torch.stack(parts).mean(dim=0)


def backward_split(loss_fn, x: torch.Tensor, y: torch.Tensor, rows_per_micro: int, params: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """backward_accumulated for the pull's SPLIT methods (thorp/align_adapt.py): the language model's gradient
    accumulates in `p.grad` as there, and the pull's (unweighted) is gathered apart, so the two can be balanced or
    projected before they are added. The pull reads its own windows, so its graph is its own and the second gradient
    costs only its backward pass."""
    rows = x.shape[0]
    n = max(1, rows // rows_per_micro)
    names, plist = list(params), list(params.values())
    g_pull: dict[str, torch.Tensor] = {}
    total, per_window, parts = 0.0, [], []
    for j in range(n):
        s = slice(j * rows_per_micro, (j + 1) * rows_per_micro) if n > 1 else slice(None)
        main, aterm, pw, sl = loss_fn(x[s], y[s])
        (main / n).backward()
        if aterm.requires_grad:
            gs = torch.autograd.grad(aterm / n, plist, allow_unused=True)
            for k, g in zip(names, gs, strict=True):
                if g is not None:
                    g_pull[k] = g_pull[k] + g.float() if k in g_pull else g.float()
        total = total + main.detach()
        per_window.append(pw.detach())
        parts.append(sl.detach())
    return cast(torch.Tensor, total / n), torch.cat(per_window), torch.stack(parts).mean(dim=0), g_pull


# ---------------------------------------------------------------- the loss terms (train.py's, in torch)


def _tril(T_: int, k: int, dev) -> torch.Tensor:
    return torch.ones((T_, T_), dtype=torch.bool, device=dev).tril(k)


def copy_mask(x, y, kind: str, markers: torch.Tensor | None = None) -> torch.Tensor:
    """train.copy_mask: (batch, time) bool, the guesses the earlier text in the window could answer."""
    T_ = x.shape[1]
    if kind == "conclusion":
        if markers is None or markers.numel() == 0:
            return torch.zeros(x.shape, dtype=torch.bool, device=x.device)
        is_mark = (x[:, :, None] == markers[None, None, :]).any(dim=-1)
        win = _tril(T_, 0, x.device) & ~_tril(T_, -T.CONCLUSION_SPAN, x.device)
        return (is_mark[:, None, :] & win[None, :, :]).any(dim=-1)
    if kind == "induction":
        hit = (
            (x[:, :, None] == x[:, None, :])
            & (y[:, :, None] == y[:, None, :])
            & _tril(T_, -1, x.device)
        )
    elif kind == "duplicate":
        hit = (y[:, :, None] == x[:, None, :]) & _tril(T_, 0, x.device)
    else:
        raise ValueError(f"unknown copy_weight kind {kind!r}")
    return hit.any(dim=-1)


def copy_weighted(ce, x, y, cw: dict, markers=None):
    w = 1.0 + float(cw["alpha"]) * copy_mask(x, y, cw.get("kind", "induction"), markers).float()
    return (ce * w).sum() / w.sum()


def metre_flags(tok, recipe: list[str], dev) -> dict:
    """train.metre_flags, as tensors on the device."""
    pips = cast(Any, protocols.get_hook("eval_pips_mod"))()
    stars = cast(Any, protocols.get_hook("eval_stars_mod"))()

    out = {"delimiter": torch.as_tensor(stars.delimiters(tok), device=dev)}
    for k in ("number_spotter", "order_word", "premise_marker"):
        out[k] = torch.as_tensor(pips.flags(tok, k), device=dev)
    r = stars.rarity(tok, recipe)
    if r is not None:
        out["rare_word"] = torch.as_tensor((r - r.min()).astype("float32"), device=dev)
    return out


def metre_target(x, card: str, flags: dict | None = None):
    """train.metre_target: ((batch, time, time) target attention, (batch, time) rows that have one)."""
    B, T_ = x.shape
    dev = x.device
    idx = torch.arange(T_, device=dev)
    lag = idx[:, None] - idx[None, :]  # t - j
    before = (lag > 0)[None]
    if card == "previous_word":
        hit = (lag == 1)[None].expand(B, T_, T_)
    elif card == "words_back":
        hit = (lag == 2)[None].expand(B, T_, T_)
    elif card == "induction":
        eq = x[:, :, None] == x[:, None, :]
        shifted = torch.cat(
            [torch.zeros((B, T_, 1), dtype=torch.bool, device=dev), eq[:, :, :-1]], dim=2
        )
        hit = shifted & (lag >= 0)[None]
    elif card == "duplicate_word":
        hit = (x[:, :, None] == x[:, None, :]) & before
    elif card == "sink":
        first = (idx[None, :] == 0) & (idx[:, None] >= 1)
        hit = first[None].expand(B, T_, T_)
    elif card in T.KEYED:
        if not flags or card not in flags:
            raise ValueError(f"the {card} rule needs its class of pieces (metre_flags)")
        hit = flags[card][x][:, None, :] & before
    elif card == "rare_word":
        if not flags or "rare_word" not in flags:
            raise ValueError("the rare word's rule needs the shelf's rarities (metre_flags)")
        hit = flags["rare_word"][x][:, None, :] * before.float()
    else:
        raise ValueError(f"no metre pattern for {card!r} (have {', '.join(T.METRE_PATTERNS)})")
    hit = hit.float()
    n = hit.sum(dim=-1)
    return hit / torch.clamp(n, min=1e-6)[..., None], n > 0


def scaffold_head_losses(pats: dict, x, sc: dict, targets=None, flags=None) -> list:
    """train.scaffold_head_losses: each scaffolded head's distance from its card (or from the target given for the
    card: a teacher's attention), whatever the pull's weight."""
    out = []
    for h in sc["heads"]:
        card = h["card"]
        tgt, has = targets[card] if targets and card in targets else metre_target(x, card, flags)
        p = pats[(int(h["layer"]), int(h["head"]))]
        ce = -(tgt * torch.log(p + 1e-9)).sum(dim=-1)
        hf = has.float()
        out.append((ce * hf).sum() / torch.clamp(hf.sum(), min=1.0))
    return out


def scaffold_loss(
    pats: dict, x, sc: dict, targets=None, flags=None, on=None, weights=None, per_head: list | None = None
) -> torch.Tensor:
    """train.scaffold_loss: the mean, over the scaffolded heads (those started, when `on` is given), of each head's
    distance from its card. `weights` gives one weight a head (train.scaffold_weights: a head's own hold, fade, floor
    and release), so a card can fade out while another holds; without it the heads weigh 1 and the caller scales."""
    out = per_head if per_head is not None else scaffold_head_losses(pats, x, sc, targets, flags)
    if on is None:
        if weights is None:
            return cast(torch.Tensor, sum(out) / len(out))
        return cast(torch.Tensor, sum(weights[i] * v for i, v in enumerate(out)) / len(out))
    denom = torch.clamp(on[: len(out)].sum(), min=1.0)
    if weights is None:
        return cast(torch.Tensor, sum(on[i] * v for i, v in enumerate(out)) / denom)
    return cast(torch.Tensor, sum(weights[i] * on[i] * v for i, v in enumerate(out)) / denom)


def teacher_targets(teacher, x, sc: dict) -> dict | None:
    """train.py's scaffold_targets: the teacher's own heads as the scaffold's targets. For each head that names a
    `teacher_layer` and `teacher_head`, the attention the teacher's head puts on these tokens, with no gradient, every
    query row counted; keyed by the head's card, as train.py keys it. None when there is no teacher or no head names
    one, so every card falls back to its rule."""
    if teacher is None:
        return None
    t_picks: dict[int, list[int]] = {}
    for h in sc.get("heads") or []:
        if h.get("teacher_head") is not None:
            t_picks.setdefault(int(h["teacher_layer"]), []).append(int(h["teacher_head"]))
    if not t_picks:
        return None
    with torch.no_grad():
        _, tp = teacher.forward_attending(x, t_picks)
    out = {}
    for h in sc["heads"]:
        if h.get("teacher_head") is None:
            continue
        a = tp[(int(h["teacher_layer"]), int(h["teacher_head"]))].detach().float()
        out[h["card"]] = (a, torch.ones(a.shape[:-1], dtype=torch.float32, device=a.device))
    return out


def riddle_losses(model, rb: dict, riddle_cfg: dict) -> list:
    """train.py's riddle_losses: the comparator's head onto the year to exceed; the bridge's logit lens
    preferring the middle term to the distractor."""
    zero = torch.zeros((), device=model.device)
    out = []
    for key in ("comparator", "bridge"):
        r = riddle_cfg.get(key)
        if r is None or key not in rb:
            out.append(zero)
            continue
        w = float(r.get("weight", 1.0))
        if key == "comparator":
            t, q, m = rb["comparator"]
            li, hi = int(r["layer"]), int(r["head"])
            _, pats = model.forward_attending(t, {li: [hi]})
            p = pats[(li, hi)]
            row = p[torch.arange(p.shape[0], device=p.device), q.long(), :]
            out.append(w * (-(m * torch.log(row + 1e-9)).sum(dim=-1)).mean())
        else:
            t, q, bb, dd = rb["bridge"]
            h = model.hidden(t)[int(r["layer"])]
            ar = torch.arange(h.shape[0], device=h.device)
            lp = torch.log_softmax(model.lens(h[ar, q.long(), :]).float(), dim=-1)
            diff = lp[ar, bb.long()] - lp[ar, dd.long()]
            out.append(w * F.softplus(-diff).mean())  # log(1 + e^-diff), MLX's logaddexp(0, -diff)
    return out


# ---------------------------------------------------------------- what a voyage carries over


def _flat_np(master: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in master.items()}


def load_seed_optimizer(
    seed: dict,
    opt,
    muon,
    dev: torch.device,
    log,
    *,
    use_zero1: bool = False,
    master: dict[str, torch.Tensor] | None = None,
) -> bool:
    """Inherit AdamW+Muon optimizer moments from a `seeded_from` checkpoint for lossless modular-leg continuation.

    Returns `True` if optimizer state was loaded, or `False` if unavailable, incompatible, or under ZeRO-1.
    """
    if use_zero1:
        log("seeded_from: inherit_optimizer skipped under ZeRO-1; starting with fresh sharded optimizer state")
        return False

    from nothingup.kernel import seed_parent

    rows = seed_parent.seed_rows(seed, "seeded_from", log)
    src_rid = rows["run_id"]
    if seed.get("step") is not None:
        ck = T.checkpoint_root(src_rid) / f"step-{int(seed['step'])}"
    else:
        ck = T.latest_checkpoint(src_rid)
    opt_path = (ck / "optimizer.safetensors") if ck is not None else None
    if ck is None or opt_path is None or not opt_path.is_file():
        name = ck.name if ck is not None else f"step-{seed.get('step')}"
        log(f"seeded_from: no optimizer.safetensors found at {seed.get('run')} ({name}); starting cold")
        return False

    flat_opt = load_flat(opt_path)
    if master is not None:
        for key, arr in flat_opt.items():
            if key in ("step", "learning_rate", "muon:step", "muon:learning_rate"):
                continue
            if key.startswith("muon:") and key.endswith(".v"):
                pname = key[5:-2]
            elif key.endswith((".m", ".v")):
                pname = key[:-2]
            else:
                continue
            if pname in master and tuple(arr.shape) != tuple(master[pname].shape):
                log(
                    f"seeded_from: warning: optimizer tensor {key} shape {tuple(arr.shape)} != "
                    f"param {tuple(master[pname].shape)}; falling back to cold optimizer"
                )
                return False

    prev_opt_state = (int(opt.step), dict(opt.m), dict(opt.v)) if opt is not None else None
    prev_muon_state = (int(muon.step), dict(muon.v)) if muon is not None else None
    try:
        if opt is not None:
            opt.load_flat(flat_opt, dev)
        if muon is not None:
            muon.load_flat(flat_opt, dev)
    except Exception as exc:  # noqa: BLE001
        if prev_opt_state is not None and opt is not None:
            opt.step, opt.m, opt.v = prev_opt_state
        if prev_muon_state is not None and muon is not None:
            muon.step, muon.v = prev_muon_state
        log(f"seeded_from: warning: failed to inherit optimizer state from {ck.name} ({exc}); falling back to cold optimizer")
        return False

    log(f"seeded_from: inherited AdamW+Muon optimizer state from {ck.name}")
    return True


def seeded_master(spec: dict, seed: dict, master: dict, vocab: int, log, tokeniser_id: str | None = None) -> tuple:
    """train.seeded_master: the finished run `seed["run"]` grown into this model (thorp/growth.py)."""
    from nothingup.kernel import growth, seed_parent
    from nothingup.kernel.models import gpt_torch_ext

    spec_of = _ledger.spec_of

    rows = seed_parent.seed_rows(seed, "seeded_from", log)  # a seed at a named step may still be at sea (26 November)
    src_spec, src_rid = spec_of(rows), rows["run_id"]
    if src_spec.get("tokeniser", {}).get("vocab") != spec["tokeniser"]["vocab"] or src_spec[
        "tokeniser"
    ].get("train_on") != spec["tokeniser"].get("train_on"):
        raise ValueError("seeded_from: the seed must share this run's tokeniser")
    # the same vocabulary and list are not the same pieces (train.seeded_master, 11 November: four ids of 2,048 had
    # changed hands). Ported 18 November: the torch loop read the seed's weights through whatever table it had.
    seed_tid = T._checkpoint_tokeniser(src_rid)
    if tokeniser_id and seed_tid and not tokmod.same_pieces(seed_tid, tokeniser_id):
        raise ValueError(
            f"seeded_from: {seed['run']} was trained with tokeniser {seed_tid[:12]} and this leg reads with "
            f"{tokeniser_id[:12]}, whose pieces differ: the inherited weights would read other pieces than they learned"
        )
    src_pos, dst_pos = (
        src_spec["model"].get("positions", "learned"),
        spec["model"].get("positions", "learned"),
    )
    if src_pos != dst_pos:
        raise ValueError("seeded_from: the seed must use the same kind of positions as this run")
    # the shapes the runs were built with, overrides included, as train.seeded_master (11 November)
    def _shape(m: dict) -> dict:
        return {"layers": m.get("layers"), "width": m.get("width"), "heads": m.get("heads")}

    src_cfg = registry.config(
        src_spec["model"]["preset"], vocab, src_spec["model"]["context"], src_pos, **_shape(src_spec["model"])
    )
    dst_cfg = registry.config(
        spec["model"]["preset"], vocab, spec["model"]["context"], dst_pos, **_shape(spec["model"])
    )
    ck = T.latest_checkpoint(src_rid)
    if seed.get("step") is not None:
        ck = T.checkpoint_root(src_rid) / f"step-{int(seed['step'])}"
        if not (ck / "state.json").exists():
            raise LookupError(
                f"seeded_from: {seed['run']} has no checkpoint at step {seed['step']}"
            )
    assert ck is not None
    use_ema = bool(seed.get("use_ema"))
    weights_file = ck / ("ema.safetensors" if use_ema else "model.safetensors")
    if use_ema and not weights_file.exists():
        raise FileNotFoundError(
            f"seeded_from.use_ema: {seed['run']} at {ck.name} has no ema.safetensors: the stage asks for the "
            "averaged weights and will not fall back to model.safetensors"
        )
    src = {k: v.astype(np.float32) for k, v in load_flat(weights_file).items()}
    # the seed's training state (an expert routing bias, 3 December) is not a weight: growth would refuse it as one it
    # cannot carry, so it is left behind and this run's state starts from its own starting value
    state_names = {n for c in gpt_torch_ext.KeepsState.__subclasses__() for n in c.STATE}
    left = [k for k in src if k.rsplit(".", 1)[-1] in state_names]
    if left:
        src = {k: v for k, v in src.items() if k not in left}
        log(f"seeded_from: {len(left)} state tensors ({left[0]}, ...) left behind; this run's state starts afresh")
    new, mask = growth.inherit(src, src_cfg, _flat_np(master), dst_cfg)  # whole for a same-shape seed, refused when grow cannot carry it
    share = sum(m.sum() for m in mask.values()) / sum(m.size for m in mask.values())
    log(
        f"seeded from {seed['run']} ({src_rid[:12]}, {src_cfg.layers}x{src_cfg.width}), "
        f"mode {seed.get('mode', 'free')}{' from EMA' if use_ema else ''}: {share:.1%} of the weights inherited"
    )
    dev = next(iter(master.values())).device
    grown = {
        k: torch.as_tensor(new[k], dtype=torch.float32, device=dev) if k in new else v
        for k, v in master.items()
    }
    inherit = {
        "_checkpoint": str(ck),
        "_use_ema": use_ema,
        "mask": {
            k: torch.as_tensor(v, dtype=torch.float32, device=dev)
            for k, v in mask.items()
            if v.any()
        },
        "values": {
            k: torch.as_tensor(new[k], dtype=torch.float32, device=dev)
            for k, v in mask.items()
            if v.any()
        },
    }
    return grown, inherit


def load_teacher(teach: dict, spec: dict, vocab: int, log):
    """train.load_teacher: a finished run's model (either backend's checkpoint), frozen."""
    spec_of = _ledger.spec_of

    rows = T.parent_run(teach["run"], "teacher", log)
    t_spec, t_rid = spec_of(rows), rows["run_id"]
    if t_spec["tokeniser"].get("vocab") != spec["tokeniser"]["vocab"] or t_spec["tokeniser"].get(
        "train_on"
    ) != spec["tokeniser"].get("train_on"):
        raise ValueError("teacher: must share this run's tokeniser")
    t_model = load_model(t_spec, vocab, T.latest_checkpoint(t_rid))
    t_model.requires_grad_(False)
    t_model.eval()
    log(
        f"teacher: {teach['run']} ({t_rid[:12]}), alpha {teach.get('alpha', 0.5)}, temperature {teach.get('temperature', 1.0)}"
    )
    return t_model


def transplant_heads(spec: dict, master: dict, log) -> tuple:
    """train.transplant_heads on torch master weights: a finished run's heads for a star copied in."""
    STARS = cast(Any, protocols.get_hook("fleet_mod"))().STARS
    spec_of = _ledger.spec_of

    t = spec["transplant"]
    rows = T.parent_run(t["from_run"], "transplant", log)
    donor_spec, donor_rid = spec_of(rows), rows["run_id"]
    if (
        donor_spec["model"]["preset"] != spec["model"]["preset"]
        or donor_spec["tokeniser"] != spec["tokeniser"]
    ):
        raise ValueError("transplant: the donor must be the same class with the same tokeniser")
    star = t.get("star", "previous_word")
    kind, key = ("nevermore", "natural_scores") if star == "nevermore" else ("stars", star)
    text = reader().latest_artifact_text(donor_rid, kind)
    if text is None:
        raise LookupError(f"transplant: no {kind!r} artifact on {t['from_run']!r}")
    scores = np.array(json.loads(text)[key])
    layer = int(np.sort(scores, axis=1)[:, -2:].sum(axis=1).argmax())
    order = list(np.argsort(scores[layer])[::-1])
    heads = order[:1] if scores[layer][order[0]] >= STARS[star].threshold else order[:2]
    donor_ckpt = T.latest_checkpoint(donor_rid)
    assert donor_ckpt is not None
    donor = load_flat(donor_ckpt / "model.safetensors")
    flat = _flat_np(master)
    # the shape this model was built with, overrides included (build_model honours layers/width/heads): the bare preset
    # gave the wrong width and head size to a spec with an override, so the slices below cut the wrong rows (18 November)
    m = spec["model"]
    cfg = registry.config(
        m["preset"], flat["tok.weight"].shape[0], m["context"],
        layers=m.get("layers"), width=m.get("width"), heads=m.get("heads"),
    )
    D, hd = cfg.width, cfg.width // cfg.heads
    qkv, proj = f"layers.{layer}.attn.qkv.weight", f"layers.{layer}.attn.proj.weight"
    for h in heads:
        for b in range(3):
            r = slice(b * D + h * hd, b * D + (h + 1) * hd)
            flat[qkv][r] = donor[qkv][r]
        flat[proj][:, h * hd : (h + 1) * hd] = donor[proj][:, h * hd : (h + 1) * hd]
    if t.get("pos", True):
        flat["pos.weight"] = donor["pos.weight"]
    if t.get("tok"):
        flat["tok.weight"] = donor["tok.weight"]
    below = list(range(layer)) if t.get("below") else []
    for i in below:
        for k in [k for k in donor if k.startswith(f"layers.{i}.")]:
            flat[k] = donor[k]
    if t.get("ln", t.get("below")):
        flat[f"layers.{layer}.ln1.weight"] = donor[f"layers.{layer}.ln1.weight"]
    handed = {
        "from_run": t["from_run"],
        "from_run_id": donor_rid,
        "star": star,
        "layer": layer,
        "heads": [int(h) for h in heads],
        "donor_scores": [float(scores[layer][h]) for h in heads],
        "pos": bool(t.get("pos", True)),
        "tok": bool(t.get("tok")),
        "below": below,
        "ln": bool(t.get("ln", t.get("below"))),
    }
    log(
        f"transplant: {star} heads {handed['heads']} of layer {layer} from {t['from_run']} (scores {handed['donor_scores']}), position embeddings {'too' if handed['pos'] else 'not'}"
    )
    dev = next(iter(master.values())).device
    return {
        k: torch.as_tensor(np.array(v, dtype=np.float32), device=dev) for k, v in flat.items()
    }, handed


# ---------------------------------------------------------------- the loop


def topk_batch_slice(reader, batch_obj, bsz: int, seq_len: int, cur_step: int, dist_ctx, packed: bool, dev):
    """Read `(B, T, K)` aligned teacher top-K `(ids, logprobs)` for this batch (rank-aware for multi-GPU).

    Requires global `batch_obj.token_starts` and raises `ValueError` instead of silently modulo-wrapping
    when requested positions fall outside the teacher pack.
    """
    K = reader.k
    n_avail = reader.n
    starts = getattr(batch_obj, "token_starts", None)
    if starts is None:
        raise ValueError(
            "topk_batch_slice requires batch_obj.token_starts with global token offsets aligned to the teacher pack"
        )
    ids_np = np.empty((bsz, seq_len, K), dtype=np.int32)
    lp_np = np.empty((bsz, seq_len, K), dtype=np.float16)
    row_off = (dist_ctx.rank * bsz) if (dist_ctx.is_distributed and not packed) else 0
    compact_fn = getattr(reader, "slice_compact", None)
    for r in range(bsz):
        src_r = r if packed else (row_off + r)
        if src_r >= len(starts):
            raise ValueError(
                f"topk_batch_slice missing token_starts entry for row {src_r} (len={len(starts)})"
            )
        s = int(starts[src_r])
        if s < 0 or s + seq_len > n_avail:
            raise ValueError(
                f"topk_batch_slice offset out of range: start={s}, seq_len={seq_len}, available={n_avail}"
            )
        if compact_fn is not None:
            i_r, lp_r = compact_fn(s, seq_len)
        else:
            i_r_raw, lp_r_raw = reader.slice(s, seq_len)
            i_r = np.asarray(i_r_raw, dtype=np.int32)
            lp_r = np.asarray(lp_r_raw, dtype=np.float16)
        ids_np[r] = i_r
        lp_np[r] = lp_r
    return (
        torch.as_tensor(ids_np, dtype=torch.int32, device=dev),
        torch.as_tensor(lp_np, dtype=torch.float16, device=dev),
    )


def make_muon(
    o: dict,
    master: dict,
    log,
    *,
    allow_legacy_missing: bool = False,
    ortho_method: str | None = None,
):
    """Muon for the layers' matrices when the spec asks for it: (the optimiser, the weights it steps),
    or (None, an empty set) for AdamW. AdamW keeps every other weight.

    A named Muon optimiser without its complete settings is refused, never silently run as AdamW.
    Only an already-sailed run resuming its historical spec may take the old AdamW fallback; the
    caller passes that fact explicitly and the log says so.
    """
    muon = None
    muon_keys: set[str] = set()
    name = o.get("name")
    wants_muon = name in MUON_NAMES
    mo = o.get("muon") if isinstance(o.get("muon"), dict) else {}
    if not wants_muon:
        if o.get("muon") is not None:
            raise ValueError(
                f"optim.muon is set but optim.name is {name!r}, not a Muon optimiser; "
                "use optim.name='adamw+muon'"
            )
        return None, muon_keys
    missing = [key for key in MUON_REQUIRED if mo.get(key) is None]
    if missing:
        if allow_legacy_missing:
            log(
                f"WARNING: existing run resumes with optim.name={name!r} and no {', '.join(missing)} in optim.muon: "
                "keeping the historical AdamW fallback so the run can finish. A new run with this spec is refused."
            )
            return None, muon_keys
        raise ValueError(
            f"optim.name={name!r} needs optim.muon with {', '.join(MUON_REQUIRED)}; missing: {', '.join(missing)}"
        )
    resolved_ortho = ortho_method
    if not resolved_ortho:
        env_ortho = (os.environ.get("NOTHINGUP_MUON_ORTHO") or "").strip().lower()
        if env_ortho in ("ns5", "polar_express"):
            resolved_ortho = env_ortho
        else:
            from nothingup.kernel import execution

            prof = execution.get_active_profile()
            resolved_ortho = getattr(prof, "muon_ortho", "ns5") if prof is not None else "ns5"
    ns_steps = (
        int(mo["ns_steps"])
        if mo.get("ns_steps") is not None
        else (4 if resolved_ortho == "polar_express" else 5)
    )
    muon = Muon(
        float(mo["lr"]),
        float(mo["momentum"]),
        float(mo["weight_decay"]),
        ns_steps=ns_steps,
        decoupled_wd=bool(mo["decoupled_wd"]),
        rms_match=bool(mo["rms_match"]),
        ortho_method=resolved_ortho,
        normuon=bool(mo.get("normuon", False)),
        normuon_beta2=float(mo["normuon_beta2"]) if mo.get("normuon_beta2") is not None else 0.95,
        cautious_wd=bool(mo.get("cautious_wd", False)),
    )
    if muon.rms_match and muon.decoupled_wd and muon.learning_rate * muon.weight_decay > 5e-4:
        decay_per_step = muon.learning_rate * muon.weight_decay
        log(
            f"WARNING: Muon rms_match+decoupled_wd has lr*wd={decay_per_step:.4g}/step "
            f"(half-life ~{0.693 / decay_per_step:.0f} steps); Moonlight rms_match expects "
            f"AdamW-scale muon.lr (~1e-3..3e-3), not 0.02"
        )
    muon_keys = {k for k in master if is_muon_matrix(k, master[k])}
    return muon, muon_keys


def start_qat(raw_model, qat_cfg, step: int, log) -> None:
    """Quantisation-aware training switched on at this step: the weights are read through the device's format
    from here to the voyage's end."""
    from nothingup.kernel import quant_train

    qbits = int(qat_cfg.get("bits", 4)) if isinstance(qat_cfg, dict) else 4
    qgrp = int(qat_cfg.get("group_size", 64)) if isinstance(qat_cfg, dict) else 64
    qscheme = qat_cfg.get("scheme") if isinstance(qat_cfg, dict) else None
    qemb = bool(qat_cfg.get("embeddings")) if isinstance(qat_cfg, dict) else False
    handles = quant_train.enable_qat(raw_model, bits=qbits, group_size=qgrp, scheme=qscheme, embeddings=qemb)
    what = f"the device format {qscheme}" if qscheme else f"{qbits}-bit group={qgrp}"
    log(f"QAT enabled at step {step}: {what} on {sum(1 for h in handles if not hasattr(h, 'tok')) // 2} "
        f"Linear layers{' and the embedding table' if qemb else ''}")




def riddle_batch_torch(riddle_cfg: dict, pools: dict, step: int, dev: torch.device) -> dict:
    from nothingup.kernel import riddles

    out = {}
    for key, r in riddle_cfg.items():
        d = riddles.draw(pools[key], step, int(r.get("items", 16)))
        t = lambda a: torch.as_tensor(np.asarray(a), device=dev)  # noqa: E731
        if key == "comparator":
            out[key] = (t(d["tokens"]).long(), t(d["q"]), t(d["target"]).float())
        else:
            out[key] = (t(d["tokens"]).long(), t(d["q"]), t(d["b"]), t(d["d"]))
    return out


def sieves_keep_cpu(flat: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Offload Sieves snapshots to CPU (-4 bytes/param GPU HBM) while preserving exact norm deltas."""
    out: dict[str, torch.Tensor] = {}
    for k, v in flat.items():
        t = v.detach().float().to("cpu", non_blocking=v.is_cuda)
        out[k] = t.clone() if t.data_ptr() == v.data_ptr() else t
    return out


def drain_pending_steps(
    pending: list[dict],
    current_t: torch.Tensor,
    books,
    step: int,
    sync_every: int,
) -> tuple[list[dict], list[float]]:
    """Read all unread steps AND the current step in ONE single GPU->CPU transfer."""
    if not pending:
        return [], current_t.cpu().tolist()
    flat = torch.cat([*(p["t"] for p in pending), current_t]).cpu().tolist()
    at = 0
    for p in pending:
        n = p["n"]
        vals_p = flat[at : at + n]
        at += n
        p["gnorm"], p["loss_all"], p["ce"] = vals_p[0], vals_p[1], vals_p[2]
        idx_p = 3
        p["mtp"] = vals_p[idx_p] if p["has_mtp"] else None
        if p["has_mtp"]:
            idx_p += 1
        if p.get("has_dtk"):
            p["dtk_ce"] = vals_p[idx_p]
            p["dtk_kl"] = vals_p[idx_p + 1]
            idx_p += 2
        else:
            p["dtk_ce"] = None
            p["dtk_kl"] = None
        pw_p = vals_p[idx_p:]
        if not (math.isfinite(p["gnorm"]) and math.isfinite(p["loss_all"])):
            raise FloatingPointError(
                f"loss {p['loss_all']} and gradient norm {p['gnorm']} are not both finite at step {p['step']}: found "
                f"at the sync {step + 1 - p['step']} step(s) later (NOTHINGUP_SYNC_EVERY={sync_every}), after the weights "
                f"took it; no checkpoint was written since, so the voyage resumes from a clean one"
            )
        books.add(p["books"].tolist()[: len(pw_p)], pw_p)
        del p["t"], p["books"]
    out = list(pending)
    pending.clear()
    return out, flat[at:]


def is_sync_step(
    n: int,
    *,
    sync_every: int,
    start: int,
    total: int,
    every_eval: int,
    every_ckpt: int,
    light_every: int,
    plateau_step: int | None,
    stop_after: int | None,
    is_distributed: bool,
    has_signal: bool,
) -> bool:
    """Whether step `n` (its number once taken) reads the GPU. The same answer on every card."""
    return (
        sync_every <= 1
        or n % sync_every == 0
        or n % T.METRICS_EVERY == 0
        or n in (1, start + 1, total)
        or n % every_eval == 0
        or n % every_ckpt == 0
        or bool(light_every and n % light_every == 0)
        or (plateau_step is not None and n == plateau_step)
        or (stop_after is not None and n >= stop_after)
        or (not is_distributed and has_signal)
    )
