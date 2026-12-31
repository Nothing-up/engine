"""Offline Top-K logit distillation & on-policy Generalized Knowledge Distillation (GKD) for 50M / 500M.

Enables distilling dense teacher probability distributions (e.g. 500M -> 50M, 7m -> 50m tool routing,
or OLMo-3 7B/32B -> Hargrave 333M/1B) without materializing full `(B, T, V)` fp32 logit tensors in VRAM:
- `TopKLogitPack`: stores top-K `(ids, fp16 logprobs)` per token (`uint32` for `V > 65535`).
- `chunked_topk_kl_ce_loss`: computes exact forward/reverse/JSD divergence over top-K teacher support
  chunk-by-chunk directly from student hidden states + output projection weight (zero full-logits HBM!).
- `pack_megashard_topk_hf`: streaming disk-backed HF CausalLM precomputer supporting Channel A
  shadow-logit persona prefixing & stripping aligned 1:1 with neutral megashard offsets.
- `blend_topk_packs`: streaming weighted probability-space union blender for two aligned Top-K packs.
- `gkd_step_torch`: on-policy distillation where the student generates rollouts via `batched_generate_torch`
  and trains toward the teacher's token distribution on its own generated trajectories.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nothingup.kernel.models import ops

_VALID_KL_MODES = ("forward", "reverse", "jsd")


def _validate_kl_args(kl_mode: str, jsd_beta: float) -> tuple[str, float]:
    mode = str(kl_mode or "forward").lower()
    if mode not in _VALID_KL_MODES:
        raise ValueError(f"unsupported kl_mode {kl_mode!r}; expected one of {_VALID_KL_MODES}")
    beta = float(jsd_beta)
    if not (0.0 < beta < 1.0):
        raise ValueError(f"jsd_beta must lie strictly in (0, 1), got {jsd_beta!r}")
    return mode, beta


def resolve_topk_path(path_or_uri: str | Path, *, cache_root: Path | None = None) -> Path:
    """Resolve a local path or `az://`/`s3://`/`hf://` top-K logit pack URI to a local directory with `topk_manifest.json`."""
    raw = str(path_or_uri)
    for scheme in ("az://", "s3://", "hf://"):
        if raw.startswith(scheme):
            from nothingup.kernel import object_store, paths

            parsed = raw[len(scheme) :]
            container, _, prefix = parsed.partition("/")
            base = Path(cache_root) if cache_root is not None else (paths.data_dir() / "topk_cache")
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
            local_dir = base / f"{Path(prefix.rstrip('/')).name or 'pack'}-{digest}"
            local_dir.mkdir(parents=True, exist_ok=True)
            store = object_store.open_store(f"{scheme}{container}")
            if store is None:
                raise FileNotFoundError(f"cannot resolve remote top-K URI without object_store: {raw}")
            for fname in ("topk_manifest.json", "topk_ids.bin", "topk_logprobs.bin"):
                dst = local_dir / fname
                if not dst.exists():
                    key = f"{prefix.rstrip('/')}/{fname}" if prefix else fname
                    with object_store.atomic_target(dst) as tmp:
                        if hasattr(store, "download_file"):
                            store.download_file(key, tmp)
                        elif hasattr(store, "get"):
                            tmp.write_bytes(store.get(key))
                        else:
                            raise FileNotFoundError(f"object store backend cannot download {key}")
            return local_dir
    from nothingup.kernel import paths

    return paths.resolve(raw)


def _topk_divergence_per_token(
    student_logits_f: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs_f: torch.Tensor,
    T_temp: float,
    kl_mode: str,
    jsd_beta: float,
    *,
    s_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact non-negative per-token divergence (`forward`, `reverse`, or `jsd`)
    over the full-vocab `(K + 1)` distribution: top-K teacher support plus a tail-mass bucket
    representing `1 - sum_k p`. By Gibbs' inequality every mode is strictly `>= 0`."""
    s_scaled = student_logits_f if T_temp == 1.0 else (student_logits_f / T_temp)
    if s_lse is None:
        s_lse = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
    elif s_lse.ndim < s_scaled.ndim:
        s_lse = s_lse.unsqueeze(-1)
    s_raw_tk = torch.gather(s_scaled, dim=-1, index=topk_ids.long())
    s_topk_lp = s_raw_tk - s_lse

    t_lp_raw = topk_logprobs_f / T_temp
    t_lse_k = torch.logsumexp(t_lp_raw, dim=-1, keepdim=True)
    if T_temp == 1.0:
        t_lp_k = torch.where(t_lse_k > 1e-4, t_lp_raw - t_lse_k, t_lp_raw)
        t_mass_k = torch.exp(torch.logsumexp(t_lp_k, dim=-1, keepdim=True).clamp(max=0.0))
        t_tail_p = torch.clamp(1.0 - t_mass_k, min=0.0)
    else:
        t_lp_k = t_lp_raw - t_lse_k
        t_tail_p = torch.zeros_like(t_lse_k)

    # Full-vocab student tail probability outside top-K support
    s_mass_k = torch.exp(torch.logsumexp(s_topk_lp, dim=-1, keepdim=True).clamp(max=0.0))
    s_tail_p = torch.clamp(1.0 - s_mass_k, min=0.0)

    eps = 1e-12
    t_p_all = torch.cat([torch.exp(t_lp_k), t_tail_p], dim=-1)
    t_p_all = t_p_all / torch.clamp(t_p_all.sum(dim=-1, keepdim=True), min=eps)
    t_lp_all = torch.log(torch.clamp(t_p_all, min=eps))

    s_p_all = torch.cat([torch.exp(s_topk_lp), s_tail_p], dim=-1)
    s_p_all = s_p_all / torch.clamp(s_p_all.sum(dim=-1, keepdim=True), min=eps)
    s_lp_all = torch.log(torch.clamp(s_p_all, min=eps))

    if kl_mode == "forward":
        div = (t_p_all * (t_lp_all - s_lp_all)).sum(dim=-1)
    elif kl_mode == "reverse":
        div = (s_p_all * (s_lp_all - t_lp_all)).sum(dim=-1)
    else:  # "jsd"
        log_b = math.log(jsd_beta)
        log_1mb = math.log(1.0 - jsd_beta)
        m_lp = torch.logaddexp(log_b + t_lp_all, log_1mb + s_lp_all)
        kl_t_m = (t_p_all * (t_lp_all - m_lp)).sum(dim=-1)
        kl_s_m = (s_p_all * (s_lp_all - m_lp)).sum(dim=-1)
        div = jsd_beta * kl_t_m + (1.0 - jsd_beta) * kl_s_m

    return div.clamp(min=0.0) * (T_temp * T_temp)


def write_topk_logits(
    out_dir: Path,
    ids: np.ndarray,
    logprobs: np.ndarray,
    *,
    teacher_name: str,
    vocab_size: int,
    extra_meta: dict | None = None,
) -> Path:
    """Persist precomputed top-K teacher `(ids (N, K), logprobs (N, K))` as compact memmap-ready binaries."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    id_dtype = np.uint16 if int(vocab_size) <= 65535 else np.uint32
    ids_arr = np.asarray(ids, dtype=id_dtype)
    lp_arr = np.asarray(logprobs, dtype=np.float16)
    if ids_arr.shape != lp_arr.shape or ids_arr.ndim != 2:
        raise ValueError(f"expected matching 2-D (N, K) arrays, got {ids_arr.shape} and {lp_arr.shape}")
    ids_arr.tofile(out_dir / "topk_ids.bin")
    lp_arr.tofile(out_dir / "topk_logprobs.bin")
    meta = {
        "teacher": teacher_name,
        "vocab_size": int(vocab_size),
        "tokens": int(ids_arr.shape[0]),
        "k": int(ids_arr.shape[1]),
        "id_dtype": "uint16" if id_dtype == np.uint16 else "uint32",
        **(extra_meta or {}),
    }
    (out_dir / "topk_manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out_dir


class TopKLogitReader:
    """Memory-mapped reader for offline top-K teacher logits `(N, K)`."""

    def __init__(self, pack_dir: Path):
        self.pack_dir = Path(pack_dir)
        self.meta = json.loads((self.pack_dir / "topk_manifest.json").read_text(encoding="utf-8"))
        self.n = int(self.meta["tokens"])
        self.k = int(self.meta["k"])
        id_dtype = np.uint16 if self.meta["id_dtype"] == "uint16" else np.uint32
        self.ids = np.memmap(self.pack_dir / "topk_ids.bin", dtype=id_dtype, mode="r", shape=(self.n, self.k))
        self.logprobs = np.memmap(self.pack_dir / "topk_logprobs.bin", dtype=np.float16, mode="r", shape=(self.n, self.k))

    def slice(self, start: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.ids[start : start + length], dtype=np.int64), np.asarray(
            self.logprobs[start : start + length], dtype=np.float32
        )

    def slice_compact(self, start: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Return compact `(int32, float16)` top-K slices (2x lower PCIe & GPU HBM than `int64+fp32`)."""
        return np.asarray(self.ids[start : start + length], dtype=np.int32), np.asarray(
            self.logprobs[start : start + length], dtype=np.float16
        )


def topk_kl_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    *,
    temperature: float = 1.0,
    loss_mask: torch.Tensor | None = None,
    kl_mode: str = "forward",
    jsd_beta: float = 0.5,
) -> torch.Tensor:
    """Divergence over top-K teacher support (`forward`, `reverse`, or `jsd`), scaled by `T^2`.

    `student_logits`: `(..., V)`, `topk_ids`: `(..., K)` int64, `topk_logprobs`: `(..., K)` float.
    """
    mode, beta = _validate_kl_args(kl_mode, jsd_beta)
    kl_tok = _topk_divergence_per_token(
        student_logits.float(),
        topk_ids,
        topk_logprobs.float(),
        float(temperature),
        mode,
        beta,
    )
    if loss_mask is not None:
        m = loss_mask.to(kl_tok.dtype)
        return (kl_tok * m).sum() / torch.clamp(m.sum(), min=1.0)
    return kl_tok.mean()


def chunked_topk_kl_ce_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    y: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    *,
    alpha: float = 0.5,
    temperature: float = 1.0,
    scale: float = 1.0,
    loss_mask: torch.Tensor | None = None,
    chunk: int | None = None,
    kl_mode: str = "forward",
    jsd_beta: float = 0.5,
    z_loss: float = 0.0,
    checkpoint_chunks: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-materialization chunked `(1 - alpha) * CE + alpha * TopK-KL + z_loss` directly from hidden states.

    Reuses the chunk's `F.linear` logits (and `s_lse` when `temperature == 1.0`) for `z_loss` with zero
    second `lm_head` matmul, casts `(topk_ids, topk_logprobs)` chunk-by-chunk (keeping compact `int32+fp16`
    on GPU), and optionally checkpoints each chunk (`use_reentrant=False`) so full `(B*T, V)` FP32 logits
    are never retained across chunks. Returns `(total_loss, ce_mean, kl_mean)`.
    """
    mode, beta = _validate_kl_args(kl_mode, jsd_beta)
    B, T, C = hidden.shape
    N = B * T
    K = topk_ids.shape[-1]
    if chunk is None:
        chunk = 2048 if hidden.is_cuda else 4096
    chunk_sz = max(1, int(chunk))
    fh = hidden.reshape(N, C)
    fy = y.reshape(N)
    fi = topk_ids.reshape(N, K)
    flp = topk_logprobs.reshape(N, K)
    T_temp = float(temperature)
    z_val = float(z_loss)
    use_ckpt = bool(
        checkpoint_chunks
        and (hidden.requires_grad or weight.requires_grad)
        and N > chunk_sz
        and torch.is_grad_enabled()
    )

    def _chunk_eval(h_c: torch.Tensor, w_c: torch.Tensor, y_c: torch.Tensor, i_c: torch.Tensor, lp_c: torch.Tensor):
        lc = F.linear(h_c, w_c)
        if scale != 1.0:
            lc = lc * scale
        lc_f = lc.float()
        s_lse = torch.logsumexp(lc_f, dim=-1, keepdim=True) if (T_temp == 1.0 or z_val > 0.0) else None
        ce_c = F.cross_entropy(lc_f, y_c, reduction="none", ignore_index=-100)
        kl_c = _topk_divergence_per_token(
            lc_f,
            i_c.long(),
            lp_c.float(),
            T_temp,
            mode,
            beta,
            s_lse=s_lse if T_temp == 1.0 else None,
        )
        if z_val > 0.0:
            assert s_lse is not None
            return ce_c, kl_c, s_lse.squeeze(-1).pow(2)
        return ce_c, kl_c

    ce_parts, kl_parts = [], []
    z_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for i in range(0, N, chunk_sz):
        h_c = fh[i : i + chunk_sz]
        y_c = fy[i : i + chunk_sz]
        i_c = fi[i : i + chunk_sz]
        lp_c = flp[i : i + chunk_sz]
        if use_ckpt:
            res = torch.utils.checkpoint.checkpoint(
                _chunk_eval, h_c, weight, y_c, i_c, lp_c, use_reentrant=False
            )
        else:
            res = _chunk_eval(h_c, weight, y_c, i_c, lp_c)
        if z_val > 0.0:
            ce_c, kl_c, z_c = res  # type: ignore[misc]
            z_sum = z_sum + z_c.sum()
        else:
            ce_c, kl_c = res  # type: ignore[misc]
        ce_parts.append(ce_c)
        kl_parts.append(kl_c)

    ce = torch.cat(ce_parts).reshape(B, T)
    kl = torch.cat(kl_parts).reshape(B, T)
    valid = (y != -100).to(ce.dtype)
    if loss_mask is not None:
        m = loss_mask.to(ce.dtype) * valid
    else:
        m = valid
    denom = torch.clamp(m.sum(), min=1.0)
    ce_m = (ce * m).sum() / denom
    kl_m = (kl * m).sum() / denom
    total = (1.0 - alpha) * ce_m + alpha * kl_m
    if z_val > 0.0:
        total = total + z_val * (z_sum / max(1, N))
    return total, ce_m.detach(), kl_m.detach()


def gkd_step_torch(
    student,
    teacher,
    optimizer: torch.optim.Optimizer,
    prompts: list[list[int]],
    *,
    context: int,
    max_new: int = 64,
    temperature: float = 1.0,
    top_k: int = 32,
    stop_ids: set[int] | tuple[int, ...] = (),
    seed: int = 0,
    pad_id: int = 0,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """One on-policy Generalized Knowledge Distillation (GKD) step (Agarwal et al. 2024).

    1. Student generates on-policy completions via fast KV-cached `batched_generate_torch`.
    2. Frozen teacher scores those exact student trajectories and provides top-K soft targets.
    3. Student minimizes forward KL to teacher ONLY over the generated completion tokens.
    """
    student.eval()
    gen_res = ops.batched_generate_torch(
        student, prompts, max_new, context, stop_ids=stop_ids, temperature=temperature, seed=seed, pad_id=pad_id
    )
    completions = gen_res[0]
    seqs, comp_masks = [], []
    for p, c in zip(prompts, completions, strict=True):
        full = (list(p) + list(c))[-context:]
        cl = min(len(c), max(0, len(full) - 1))
        seqs.append(full)
        comp_masks.append((len(full) - cl, cl))

    max_len = max(len(s) for s in seqs)
    dev = student.device
    inp = torch.full((len(seqs), max_len), int(pad_id), dtype=torch.long, device=dev)
    mask = torch.zeros((len(seqs), max_len - 1), dtype=torch.float32, device=dev)
    for i, (s, (st, cl)) in enumerate(zip(seqs, comp_masks, strict=True)):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        if cl > 0 and st > 0:
            mask[i, st - 1 : st - 1 + cl] = 1.0

    with torch.no_grad():
        t_logits = teacher(inp)[:, :-1, :].float()
        k = min(int(top_k), t_logits.shape[-1])
        t_vals, t_idx = torch.topk(t_logits, k=k, dim=-1)

    student.train()
    optimizer.zero_grad(set_to_none=True)
    s_logits = student(inp)[:, :-1, :]
    loss = topk_kl_loss(s_logits, t_idx, t_vals, temperature=temperature, loss_mask=mask)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
    optimizer.step()
    return {"gkd_loss": float(loss.item()), "tokens": float(mask.sum().item())}


@torch.no_grad()
def pack_megashard_topk(
    teacher,
    ms_dir: Path,
    out_dir: Path,
    *,
    top_k: int = 32,
    context: int = 1024,
    batch_size: int = 4,
    teacher_name: str = "teacher",
    device: torch.device | None = None,
    log=print,
) -> Path:
    """Precompute aligned offline top-K teacher logits `(ids, fp16 logprobs)` over a megashard pack.

    Reads tokens sequentially across `ms_dir/shard-*.bin`, runs `teacher` over non-overlapping chunks of
    `context` tokens, and writes `(N, K)` top-K next-token distributions aligned 1:1 with megashard token
    offsets so `MegashardStream` (`batch.token_starts`) + `optim.distill_topk` look up exact teacher targets
    even under shuffled window dealing.
    """
    ms_dir = Path(ms_dir)
    manifest = json.loads((ms_dir / "manifest.json").read_text(encoding="utf-8"))
    dtype = np.uint16 if manifest["dtype"] == "uint16" else np.uint32
    vocab_size = int(manifest["vocab_size"])
    shards_arr = [np.memmap(ms_dir / sr["name"], dtype=dtype, mode="r") for sr in manifest["shards"]]
    total_tokens = int(sum(len(s) for s in shards_arr))
    if total_tokens < 2:
        raise ValueError(f"megashard pack at {ms_dir} has fewer than 2 tokens")

    flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in shards_arr])
    k = min(int(top_k), vocab_size)
    out_ids = np.zeros((total_tokens, k), dtype=np.uint16 if vocab_size <= 65535 else np.uint32)
    out_lp = np.zeros((total_tokens, k), dtype=np.float16)

    dev = device or getattr(teacher, "device", torch.device("cpu"))
    teacher.eval()
    chunk_starts = list(range(0, total_tokens, context))
    for i in range(0, len(chunk_starts), max(1, int(batch_size))):
        starts = chunk_starts[i : i + max(1, int(batch_size))]
        max_len = max(min(context, total_tokens - s) for s in starts)
        inp = torch.zeros((len(starts), max_len), dtype=torch.long, device=dev)
        lens = []
        for r, s in enumerate(starts):
            ln = min(context, total_tokens - s)
            lens.append(ln)
            inp[r, :ln] = torch.from_numpy(flat[s : s + ln]).to(dev)
        logits = teacher(inp).float()
        lp = F.log_softmax(logits, dim=-1)
        vals, idx = torch.topk(lp, k=k, dim=-1)
        idx_np = idx.cpu().numpy()
        vals_np = vals.cpu().numpy().astype(np.float16)
        for r, (s, ln) in enumerate(zip(starts, lens, strict=True)):
            out_ids[s : s + ln] = idx_np[r, :ln]
            out_lp[s : s + ln] = vals_np[r, :ln]

    written = write_topk_logits(out_dir, out_ids, out_lp, teacher_name=teacher_name, vocab_size=vocab_size)
    log(f"packed top-{k} teacher logits ({total_tokens:,} tokens, teacher={teacher_name}) -> {written}")
    return written


def _read_megashard_slice(
    shards_arr: list[np.memmap],
    cum_ends: np.ndarray,
    start: int,
    length: int,
) -> np.ndarray:
    """Read contiguous tokens `[start, start+length)` across memmapped shard files without loading full pack."""
    out = np.empty(length, dtype=np.int64)
    pos = 0
    cur = start
    end = start + length
    shard_idx = int(np.searchsorted(cum_ends, cur, side="right"))
    while cur < end:
        shard_start = 0 if shard_idx == 0 else int(cum_ends[shard_idx - 1])
        shard_end = int(cum_ends[shard_idx])
        take_end = min(end, shard_end)
        take = take_end - cur
        local_s = cur - shard_start
        out[pos : pos + take] = np.asarray(shards_arr[shard_idx][local_s : local_s + take], dtype=np.int64)
        pos += take
        cur = take_end
        shard_idx += 1
    return out


def _extract_hf_logits(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, dict) and "logits" in out:
        return out["logits"]
    raise TypeError(f"unsupported teacher output type: {type(out).__name__}")


_ONLINE_DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


class OnlineHFTeacher:
    """Co-located frozen HF CausalLM teacher computing top-K log-probabilities on the fly.

    Eliminates multi-TB offline Stage-2 top-K monoliths while reusing `chunked_topk_kl_ce_loss`'s
    exact `(int32 ids, float16 logprobs)` contract.
    """

    def __init__(
        self,
        teacher_model: str | torch.nn.Module,
        *,
        device: torch.device,
        k: int = 64,
        dtype: str = "bf16",
        chunk_tokens: int | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.k = int(k)
        self.dtype_name = str(dtype).lower()
        if self.dtype_name not in _ONLINE_DTYPES:
            raise ValueError(f"unsupported online teacher dtype {dtype!r}; expected one of {tuple(_ONLINE_DTYPES)}")
        self.torch_dtype = _ONLINE_DTYPES[self.dtype_name]
        self.chunk_tokens = int(chunk_tokens) if chunk_tokens is not None else None
        self.teacher_name = teacher_model if isinstance(teacher_model, str) else type(teacher_model).__name__
        if isinstance(teacher_model, str):
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(teacher_model, torch_dtype=self.torch_dtype)
        else:
            model = teacher_model
        model = model.to(device=self.device, dtype=self.torch_dtype)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model: torch.nn.Module | None = model

    @torch.no_grad()
    def topk_for_batch(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(topk_ids_int32, topk_logprobs_fp16)` matching `chunked_topk_kl_ce_loss`."""
        if self.model is None:
            raise RuntimeError("OnlineHFTeacher has been closed")
        inp = input_ids.to(device=self.device, dtype=torch.long)
        B, T = inp.shape
        if self.chunk_tokens is not None and B * T > self.chunk_tokens and B > 1:
            rows_per = max(1, self.chunk_tokens // max(1, T))
            ids_parts: list[torch.Tensor] = []
            lp_parts: list[torch.Tensor] = []
            for start in range(0, B, rows_per):
                sub = inp[start : start + rows_per]
                logits = _extract_hf_logits(self.model(sub))
                lp = F.log_softmax(logits.float(), dim=-1)
                k_eff = min(self.k, lp.shape[-1])
                vals, idx = torch.topk(lp, k=k_eff, dim=-1)
                ids_parts.append(idx.to(torch.int32))
                lp_parts.append(vals.to(torch.float16))
            return torch.cat(ids_parts, dim=0), torch.cat(lp_parts, dim=0)
        logits = _extract_hf_logits(self.model(inp))
        lp = F.log_softmax(logits.float(), dim=-1)
        k_eff = min(self.k, lp.shape[-1])
        vals, idx = torch.topk(lp, k=k_eff, dim=-1)
        return idx.to(torch.int32), vals.to(torch.float16)

    def close(self) -> None:
        self.model = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


@torch.no_grad()
def pack_megashard_topk_hf(
    teacher,
    tokenizer,
    ms_dir: Path,
    out_dir: Path,
    *,
    top_k: int = 32,
    context: int = 2048,
    batch_size: int = 8,
    teacher_name: str = "allenai/Olmo-3-1025-7B",
    persona_name: str = "base",
    persona_prompt: str | None = None,
    max_tokens: int | None = None,
    device: torch.device | None = None,
    dtype: str = "bf16",
    use_compile: bool = False,
    log=print,
) -> Path:
    """Streaming disk-backed top-K precomputer for HF CausalLM teachers (incl. Channel A persona prefixing).

    Writes directly into `np.memmap(..., mode="w+")` (`topk_ids.bin` + `topk_logprobs.bin`) chunk-by-chunk
    so multi-billion-token packs never blow host RAM. When `persona_prompt` is given, prepends encoded prefix
    tokens to every context window, runs the teacher forward, **strips prefix logits**, and stores `(N, K)`
    top-K distributions aligned 1:1 with the neutral megashard token offsets. Uses batched `log_softmax + topk`
    with a single `.cpu().numpy()` copy per batch to eliminate per-row host syncs.
    """
    ms_dir = Path(ms_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ms_dir / "manifest.json").read_text(encoding="utf-8"))
    shard_dtype = np.uint16 if manifest["dtype"] == "uint16" else np.uint32
    student_vocab = int(manifest["vocab_size"])
    shards_arr = [np.memmap(ms_dir / sr["name"], dtype=shard_dtype, mode="r") for sr in manifest["shards"]]
    lengths = np.array([len(s) for s in shards_arr], dtype=np.int64)
    cum_ends = np.cumsum(lengths)
    full_tokens = int(cum_ends[-1]) if len(cum_ends) else 0
    total_tokens = min(full_tokens, int(max_tokens)) if max_tokens is not None else full_tokens
    if total_tokens < 2:
        raise ValueError(f"megashard pack at {ms_dir} has fewer than 2 tokens")

    prefix_ids: list[int] = []
    persona_sha: str | None = None
    if persona_prompt:
        try:
            enc = tokenizer.encode(persona_prompt, add_special_tokens=False)
        except TypeError:
            enc = tokenizer.encode(persona_prompt)
        prefix_ids = [int(i) for i in enc]
        persona_sha = hashlib.sha256(persona_prompt.encode("utf-8")).hexdigest()
    pref_len = len(prefix_ids)
    raw_eos = getattr(tokenizer, "eos_id", None)
    if raw_eos is None:
        raw_eos = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(raw_eos if raw_eos is not None else 0)

    id_dtype = np.uint16 if student_vocab <= 65535 else np.uint32
    k = min(int(top_k), student_vocab)
    out_ids_path = out_dir / "topk_ids.bin"
    out_lp_path = out_dir / "topk_logprobs.bin"
    out_ids = np.memmap(out_ids_path, dtype=id_dtype, mode="w+", shape=(total_tokens, k))
    out_lp = np.memmap(out_lp_path, dtype=np.float16, mode="w+", shape=(total_tokens, k))

    dev = device or getattr(teacher, "device", None)
    if not isinstance(dev, torch.device):
        try:
            dev = next(teacher.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    teacher.eval()
    fwd_teacher = (
        torch.compile(teacher)
        if (use_compile and isinstance(teacher, torch.nn.Module) and dev.type == "cuda" and hasattr(torch, "compile"))
        else teacher
    )
    dt_norm = str(dtype or "bf16").strip().lower()
    ac_dtype: torch.dtype | None = None
    if dev.type == "cuda":
        if dt_norm in ("bf16", "bfloat16"):
            ac_dtype = torch.bfloat16
        elif dt_norm in ("fp16", "float16"):
            ac_dtype = torch.float16

    teacher_vocab: int | None = None
    cfg_vocab = getattr(getattr(teacher, "config", None), "vocab_size", None)
    if cfg_vocab is not None:
        teacher_vocab = int(cfg_vocab)

    ctx = max(1, int(context))
    bs = max(1, int(batch_size))
    chunk_starts = list(range(0, total_tokens, ctx))
    pref_tensor = torch.tensor(prefix_ids, dtype=torch.long, device=dev) if pref_len > 0 else None

    for i in range(0, len(chunk_starts), bs):
        starts = chunk_starts[i : i + bs]
        lens = [min(ctx, total_tokens - s) for s in starts]
        max_body_len = max(lens)
        max_len = pref_len + max_body_len
        inp = torch.full((len(starts), max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((len(starts), max_len), dtype=torch.long, device=dev)
        for r, (s, ln) in enumerate(zip(starts, lens, strict=True)):
            if pref_tensor is not None:
                inp[r, :pref_len] = pref_tensor
            win = _read_megashard_slice(shards_arr, cum_ends, s, ln)
            inp[r, pref_len : pref_len + ln] = torch.from_numpy(win).to(dev)
            attn_mask[r, : pref_len + ln] = 1

        if ac_dtype is not None:
            with torch.autocast(device_type=dev.type, dtype=ac_dtype):
                try:
                    raw_out = fwd_teacher(input_ids=inp, attention_mask=attn_mask)
                except TypeError:
                    raw_out = fwd_teacher(inp)
        else:
            try:
                raw_out = fwd_teacher(input_ids=inp, attention_mask=attn_mask)
            except TypeError:
                raw_out = fwd_teacher(inp)
        logits = _extract_hf_logits(raw_out)

        if teacher_vocab is None:
            teacher_vocab = int(logits.shape[-1])
        # Slice teacher vocab cleanly to student vocab if teacher is larger; when teacher_vocab <= student_vocab
        # (e.g. OLMo-3 100,278 <= dolma2 100,352) every emitted ID is natively valid with zero remapping.
        if logits.shape[-1] > student_vocab:
            logits = logits[..., :student_vocab]

        k_eff = min(k, int(logits.shape[-1]))
        # Strip prefix positions and upcast ONLY the active body slice to fp32 (single batched topk + 1 host copy)
        body_logits = logits[:, pref_len : pref_len + max_body_len, :].float()
        lp_b = F.log_softmax(body_logits, dim=-1)
        vals_b, idx_b = torch.topk(lp_b, k=k_eff, dim=-1)
        if k_eff < k:
            pad_vals = torch.full(
                (len(starts), max_body_len, k - k_eff), -27.6, dtype=vals_b.dtype, device=vals_b.device
            )
            pad_idx = torch.zeros((len(starts), max_body_len, k - k_eff), dtype=idx_b.dtype, device=idx_b.device)
            vals_b = torch.cat([vals_b, pad_vals], dim=-1)
            idx_b = torch.cat([idx_b, pad_idx], dim=-1)
        idx_np = idx_b.cpu().numpy().astype(id_dtype, copy=False)
        vals_np = vals_b.cpu().numpy().astype(np.float16, copy=False)
        for r, (s, ln) in enumerate(zip(starts, lens, strict=True)):
            out_ids[s : s + ln] = idx_np[r, :ln]
            out_lp[s : s + ln] = vals_np[r, :ln]

    out_ids.flush()
    out_lp.flush()
    meta = {
        "teacher": teacher_name,
        "persona_name": str(persona_name),
        "persona_prompt_sha256": persona_sha,
        "prefix_tokens": pref_len,
        "teacher_vocab": int(teacher_vocab or student_vocab),
        "vocab_size": student_vocab,
        "tokens": int(total_tokens),
        "k": int(k),
        "id_dtype": "uint16" if id_dtype == np.uint16 else "uint32",
        "context": ctx,
        "dtype": dt_norm,
        "source_megashard": str(ms_dir),
    }
    (out_dir / "topk_manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(
        f"packed HF top-{k} logits ({total_tokens:,} tokens, teacher={teacher_name}, "
        f"persona={persona_name}, prefix={pref_len}) -> {out_dir}"
    )
    return out_dir


def blend_topk_packs(
    pack_a: Path,
    pack_b: Path,
    out_dir: Path,
    *,
    weight_a: float = 0.5,
    top_k: int = 64,
    chunk_tokens: int = 65536,
) -> Path:
    """Stream-blend two aligned Top-K logit packs via exact probability-space weighted union.

    Useful for 2-teacher ensembles such as `0.5 * Olmo-3-1025-7B + 0.5 * Olmo-3-1125-32B`.
    """
    wa = float(weight_a)
    if not (0.0 <= wa <= 1.0):
        raise ValueError(f"weight_a must be in [0, 1], got {weight_a!r}")
    wb = 1.0 - wa

    ra = TopKLogitReader(Path(pack_a))
    rb = TopKLogitReader(Path(pack_b))
    if ra.n != rb.n:
        raise ValueError(f"token count mismatch: pack_a={ra.n} vs pack_b={rb.n}")
    vocab_a = int(ra.meta["vocab_size"])
    vocab_b = int(rb.meta["vocab_size"])
    if vocab_a != vocab_b:
        raise ValueError(f"vocab_size mismatch: pack_a={vocab_a} vs pack_b={vocab_b}")

    vocab_size = vocab_a
    n = ra.n
    k_out = min(int(top_k), vocab_size)
    id_dtype = np.uint16 if vocab_size <= 65535 else np.uint32

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ids = np.memmap(out_dir / "topk_ids.bin", dtype=id_dtype, mode="w+", shape=(n, k_out))
    out_lp = np.memmap(out_dir / "topk_logprobs.bin", dtype=np.float16, mode="w+", shape=(n, k_out))

    step = max(1, int(chunk_tokens))
    for s in range(0, n, step):
        e = min(n, s + step)
        m = e - s
        ia = np.asarray(ra.ids[s:e], dtype=np.int64)
        pa = np.exp(np.asarray(ra.logprobs[s:e], dtype=np.float32)) * wa
        ib = np.asarray(rb.ids[s:e], dtype=np.int64)
        pb = np.exp(np.asarray(rb.logprobs[s:e], dtype=np.float32)) * wb

        cand_ids = np.concatenate([ia, ib], axis=1)
        cand_p = np.concatenate([pa, pb], axis=1)
        k_tot = cand_ids.shape[1]

        order = np.argsort(cand_ids, axis=1, kind="mergesort")
        s_ids = np.take_along_axis(cand_ids, order, axis=1)
        s_p = np.take_along_axis(cand_p, order, axis=1)

        first = np.ones_like(s_ids, dtype=bool)
        first[:, 1:] = s_ids[:, 1:] != s_ids[:, :-1]
        first_flat = first.ravel()
        seg = np.cumsum(first_flat) - 1
        sum_p = np.bincount(seg, weights=s_p.ravel(), minlength=int(seg[-1]) + 1).astype(np.float32)

        row_idx = np.repeat(np.arange(m, dtype=np.int64), k_tot)[first_flat]
        col_idx = (np.cumsum(first, axis=1) - 1).ravel()[first_flat]
        merged_ids = np.repeat(cand_ids[:, :1], k_tot, axis=1).astype(np.int64, copy=True)
        merged_p = np.zeros((m, k_tot), dtype=np.float32)
        merged_ids[row_idx, col_idx] = s_ids.ravel()[first_flat]
        merged_p[row_idx, col_idx] = sum_p

        if k_tot >= k_out:
            top_order = np.argsort(-merged_p, axis=1)[:, :k_out]
            top_ids = np.take_along_axis(merged_ids, top_order, axis=1)
            top_p = np.take_along_axis(merged_p, top_order, axis=1)
        else:
            top_order = np.argsort(-merged_p, axis=1)
            pad = k_out - k_tot
            raw_ids = np.take_along_axis(merged_ids, top_order, axis=1)
            raw_p = np.take_along_axis(merged_p, top_order, axis=1)
            # Pad unused tail slots with the row's first valid token id and zero mass (never token 0 at -27.6)
            fill_ids = np.repeat(raw_ids[:, :1], pad, axis=1) if raw_ids.shape[1] else np.zeros((m, pad), dtype=np.int64)
            top_ids = np.concatenate([raw_ids, fill_ids], axis=1)
            top_p = np.pad(raw_p, ((0, 0), (0, pad)), constant_values=0.0)

        p_sum = top_p.sum(axis=1, keepdims=True)
        # Preserve original total probability mass <= 1 (only renormalize if numerical rounding exceeded 1.0)
        top_p = np.where(p_sum > 1.0, top_p / np.maximum(p_sum, 1e-12), top_p)
        top_lp = np.where(top_p > 0.0, np.log(np.maximum(top_p, 1e-12)), -1e4).astype(np.float16)
        out_ids[s:e] = top_ids.astype(id_dtype)
        out_lp[s:e] = top_lp

    out_ids.flush()
    out_lp.flush()
    teacher_label = f"blend({wa:.3f}*{ra.meta.get('teacher')}+{wb:.3f}*{rb.meta.get('teacher')})"
    meta = {
        "teacher": teacher_label,
        "blend_sources": [str(pack_a), str(pack_b)],
        "weights": [wa, wb],
        "vocab_size": vocab_size,
        "tokens": int(n),
        "k": int(k_out),
        "id_dtype": "uint16" if id_dtype == np.uint16 else "uint32",
    }
    (out_dir / "topk_manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out_dir
