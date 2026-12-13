"""Offline Top-K logit distillation & on-policy Generalized Knowledge Distillation (GKD) for 50M / 500M.

Enables distilling dense teacher probability distributions (e.g. 500M -> 50M, 7m -> 50m tool routing,
or Qwen3-1.7B/4B -> 50M/500M) without materializing full `(B, T, V)` fp32 logit tensors in VRAM:
- `TopKLogitPack`: stores top-K `(ids, fp16 logprobs)` per token (~128 B/tok for K=32 vs 131 KB/tok full).
- `chunked_topk_kl_loss`: computes exact forward/reverse KL over top-K teacher support chunk-by-chunk
  directly from student hidden states + output projection weight (zero full-logits HBM allocation!).
- `gkd_step_torch`: on-policy distillation where the student generates rollouts via `batched_generate_torch`
  and trains toward the teacher's token distribution on its own generated trajectories.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nothingup.kernel.models import ops


def write_topk_logits(
    out_dir: Path,
    ids: np.ndarray,
    logprobs: np.ndarray,
    *,
    teacher_name: str,
    vocab_size: int,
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


def topk_kl_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    *,
    temperature: float = 1.0,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward KL divergence over top-K teacher support: `sum_{k} p_T(k) * (log p_T(k) - log p_S(k)) * T^2`.

    `student_logits`: `(..., V)`, `topk_ids`: `(..., K)` int64, `topk_logprobs`: `(..., K)` float.
    """
    T_temp = float(temperature)
    s_scaled = student_logits.float() / T_temp
    s_lse = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
    s_topk_lp = torch.gather(s_scaled, dim=-1, index=topk_ids.long()) - s_lse
    # Re-normalize teacher probabilities over the top-K support at temperature T
    t_lp = F.log_softmax(topk_logprobs.float() / T_temp, dim=-1)
    t_p = torch.exp(t_lp)
    kl_tok = (t_p * (t_lp - s_topk_lp)).sum(dim=-1) * (T_temp * T_temp)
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
    chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-materialization chunked `(1 - alpha) * CE + alpha * TopK-KL` directly from hidden states.

    Never materializes `(B*T, V)` logits in VRAM. Returns `(total_loss, ce_mean, kl_mean)`.
    """
    B, T, C = hidden.shape
    K = topk_ids.shape[-1]
    fh = hidden.reshape(B * T, C)
    fy = y.reshape(B * T)
    fi = topk_ids.reshape(B * T, K).long()
    flp = topk_logprobs.reshape(B * T, K).float()
    T_temp = float(temperature)

    ce_parts, kl_parts = [], []
    for i in range(0, B * T, chunk):
        lc = F.linear(fh[i : i + chunk], weight)
        if scale != 1.0:
            lc = lc * scale
        lc_f = lc.float()
        ce_parts.append(F.cross_entropy(lc_f, fy[i : i + chunk], reduction="none"))
        s_scaled = lc_f / T_temp
        s_lse = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
        s_tk = torch.gather(s_scaled, dim=-1, index=fi[i : i + chunk]) - s_lse
        t_lp = F.log_softmax(flp[i : i + chunk] / T_temp, dim=-1)
        kl_parts.append((torch.exp(t_lp) * (t_lp - s_tk)).sum(dim=-1) * (T_temp * T_temp))

    ce = torch.cat(ce_parts).reshape(B, T)
    kl = torch.cat(kl_parts).reshape(B, T)
    if loss_mask is not None:
        m = loss_mask.to(ce.dtype)
        denom = torch.clamp(m.sum(), min=1.0)
        ce_m = (ce * m).sum() / denom
        kl_m = (kl * m).sum() / denom
    else:
        ce_m = ce.mean()
        kl_m = kl.mean()
    return (1.0 - alpha) * ce_m + alpha * kl_m, ce_m.detach(), kl_m.detach()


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
