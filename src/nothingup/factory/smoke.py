"""Cross-platform local Ned Kelly 7M smoke trainer (Apple Silicon MLX on macOS, PyTorch CUDA/CPU on PC/Linux)."""

from __future__ import annotations

import importlib.util
import platform
import time
from pathlib import Path
from typing import Any

from nothingup.viable import local_desktop


def _run_mlx_smoke(steps: int, db_path: Path | None = None) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    class Block(nn.Module):
        def __init__(self, d: int, heads: int):
            super().__init__()
            self.n1 = nn.RMSNorm(d)
            self.attn = nn.MultiHeadAttention(d, heads, bias=False)
            self.n2 = nn.RMSNorm(d)
            h = int(d * 8 / 3)
            self.w1 = nn.Linear(d, h, bias=False)
            self.w2 = nn.Linear(h, d, bias=False)
            self.w3 = nn.Linear(d, h, bias=False)

        def __call__(self, x, mask):
            h = self.n1(x)
            x = x + self.attn(h, h, h, mask=mask)
            h = self.n2(x)
            x = x + self.w2(nn.silu(self.w1(h)) * self.w3(h))
            return x

    class MiniNedKelly7M(nn.Module):
        def __init__(self, vocab: int = 8192, d: int = 320, layers: int = 6, heads: int = 5):
            super().__init__()
            self.tok = nn.Embedding(vocab, d)
            self.blocks = [Block(d, heads) for _ in range(layers)]
            self.norm = nn.RMSNorm(d)

        def __call__(self, idx):
            x = self.tok(idx)
            mask = nn.MultiHeadAttention.create_additive_causal_mask(idx.shape[1]).astype(x.dtype)
            for b in self.blocks:
                x = b(x, mask)
            return self.norm(x) @ self.tok.weight.T

    mx.random.seed(7)
    model = MiniNedKelly7M()
    mx.eval(model.parameters())
    param_count = int(sum(v.size for _, v in tree_flatten(model.parameters())))

    batch, seq = 4, 128
    pattern = mx.array(([12, 45, 108, 9, 301, 77, 512, 64] * ((seq + 8) // 8))[: seq + 1], dtype=mx.int32)
    tokens = mx.broadcast_to(pattern[None, :], (batch, seq + 1))
    x_in, y_tgt = tokens[:, :-1], tokens[:, 1:]

    opt = optim.AdamW(learning_rate=8e-4, weight_decay=0.01)

    def loss_fn(m, x, y):
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    l0, g0 = loss_and_grad(model, x_in, y_tgt)
    opt.update(model, g0)
    mx.eval(model.parameters(), opt.state, l0)
    initial_loss = float(l0.item())

    logs = [
        f"Metal device: {mx.default_device()} · Ned Kelly 7M hull ({param_count:,} params)",
        f"step  0 (warmup) · loss {initial_loss:.4f}",
    ]

    t0 = time.perf_counter()
    last_loss = initial_loss
    for s in range(1, steps + 1):
        loss, grads = loss_and_grad(model, x_in, y_tgt)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        last_loss = float(loss.item())
        if s == 1 or s % 5 == 0 or s == steps:
            logs.append(f"step {s:2d}/{steps}        · loss {last_loss:.4f}")
    elapsed = time.perf_counter() - t0

    ms_per_step = round((elapsed / steps) * 1000.0, 2)
    tok_per_sec = round((batch * seq * steps) / max(elapsed, 1e-6), 0)
    peak_mb = round(
        (float(mx.get_peak_memory()) / (1024.0 * 1024.0)) if hasattr(mx, "get_peak_memory") else 0.0,
        1,
    )

    passport = {
        "schema": "nothingup-local-passport-v1",
        "backend": "mlx",
        "device": str(mx.default_device()),
        "initial_loss": round(initial_loss, 4),
        "final_loss": round(last_loss, 4),
        "ms_per_step": ms_per_step,
        "tokens_per_sec": tok_per_sec,
        "peak_memory_mb": peak_mb,
    }
    saved = local_desktop.save_local_job(
        run_name=f"ned-7m-mlx-{steps}steps",
        kind="scratch-mlx",
        spec={"ship": "ned-7m", "steps": steps, "params": param_count, "offline": True},
        status="completed",
        passport=passport,
        db_path=db_path,
    )
    return {
        "ok": True,
        "backend": "mlx",
        "device": str(mx.default_device()),
        "param_count": param_count,
        "steps": steps,
        "ms_per_step": ms_per_step,
        "tokens_per_sec": tok_per_sec,
        "initial_loss": round(initial_loss, 4),
        "final_loss": round(last_loss, 4),
        "peak_memory_mb": peak_mb,
        "job_id": saved["job_id"],
        "passport": passport,
        "log": "\n".join(logs),
    }


def _run_torch_smoke(steps: int, db_path: Path | None = None) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    class Block(nn.Module):
        def __init__(self, d: int, heads: int):
            super().__init__()
            self.n1 = nn.RMSNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, bias=False, batch_first=True)
            self.n2 = nn.RMSNorm(d)
            h = int(d * 8 / 3)
            self.w1 = nn.Linear(d, h, bias=False)
            self.w2 = nn.Linear(h, d, bias=False)
            self.w3 = nn.Linear(d, h, bias=False)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            h = self.n1(x)
            attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
            x = x + attn_out
            h = self.n2(x)
            return x + self.w2(F.silu(self.w1(h)) * self.w3(h))

    class MiniNedKelly7M(nn.Module):
        def __init__(self, vocab: int = 8192, d: int = 320, layers: int = 6, heads: int = 5):
            super().__init__()
            self.tok = nn.Embedding(vocab, d)
            self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
            self.norm = nn.RMSNorm(d)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            x = self.tok(idx)
            seq_len = idx.shape[1]
            mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=idx.device), diagonal=1)
            for b in self.blocks:
                x = b(x, mask)
            return self.norm(x) @ self.tok.weight.T

    torch.manual_seed(7)
    model = MiniNedKelly7M().to(device)
    param_count = int(sum(p.numel() for p in model.parameters()))

    batch, seq = (4, 128) if device.type == "cuda" else (2, 64)
    pattern = torch.tensor(
        ([12, 45, 108, 9, 301, 77, 512, 64] * ((seq + 8) // 8))[: seq + 1],
        dtype=torch.long,
        device=device,
    )
    tokens = pattern.unsqueeze(0).expand(batch, -1).contiguous()
    x_in, y_tgt = tokens[:, :-1], tokens[:, 1:]

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    opt.zero_grad(set_to_none=True)
    logits = model(x_in)
    loss0 = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_tgt.reshape(-1))
    loss0.backward()
    opt.step()
    initial_loss = float(loss0.item())

    logs = [
        f"PyTorch device: {device_name} · Ned Kelly 7M hull ({param_count:,} params)",
        f"step  0 (warmup) · loss {initial_loss:.4f}",
    ]

    t0 = time.perf_counter()
    last_loss = initial_loss
    for s in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        logits = model(x_in)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_tgt.reshape(-1))
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
        if s == 1 or s % 5 == 0 or s == steps:
            logs.append(f"step {s:2d}/{steps}        · loss {last_loss:.4f}")
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    ms_per_step = round((elapsed / steps) * 1000.0, 2)
    tok_per_sec = round((batch * seq * steps) / max(elapsed, 1e-6), 0)
    peak_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )

    passport = {
        "schema": "nothingup-local-passport-v1",
        "backend": f"torch-{device.type}",
        "device": device_name,
        "initial_loss": round(initial_loss, 4),
        "final_loss": round(last_loss, 4),
        "ms_per_step": ms_per_step,
        "tokens_per_sec": tok_per_sec,
        "peak_memory_mb": peak_mb,
    }
    saved = local_desktop.save_local_job(
        run_name=f"ned-7m-torch-{steps}steps",
        kind=f"scratch-torch-{device.type}",
        spec={"ship": "ned-7m", "steps": steps, "params": param_count, "offline": True},
        status="completed",
        passport=passport,
        db_path=db_path,
    )
    return {
        "ok": True,
        "backend": f"torch-{device.type}",
        "device": device_name,
        "param_count": param_count,
        "steps": steps,
        "ms_per_step": ms_per_step,
        "tokens_per_sec": tok_per_sec,
        "initial_loss": round(initial_loss, 4),
        "final_loss": round(last_loss, 4),
        "peak_memory_mb": peak_mb,
        "job_id": saved["job_id"],
        "passport": passport,
        "log": "\n".join(logs),
    }


def run_local_smoke(steps: int = 20, *, db_path: Path | None = None) -> dict[str, Any]:
    """Run a local Ned Kelly 7M smoke train on the best available accelerator (MLX on macOS, PyTorch on PC/Linux)."""
    clamped = max(5, min(int(steps), 100))
    if platform.system() == "Darwin" and importlib.util.find_spec("mlx") is not None:
        return _run_mlx_smoke(clamped, db_path=db_path)
    if importlib.util.find_spec("torch") is not None:
        return _run_torch_smoke(clamped, db_path=db_path)
    return {
        "ok": False,
        "error": (
            "No local ML backend detected. Install Apple Silicon MLX (`uv sync --group mac`) "
            "or PyTorch (`uv sync --group cuda` / `uv sync --group torch`)."
        ),
    }
