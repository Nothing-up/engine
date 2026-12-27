#!/usr/bin/env python3
"""Stage B KL-guided hybrid layer layout probe CLI.

Measures per-layer output KL divergence `KL(p_base || p_ablated_i)` on calibration token batches
and emits a validated non-uniform `model.layout` JSON payload.

Examples:
  python scripts/kl_layout_probe.py --spec path/to/spec.yaml --synthetic --num-attn 5 --json
  python scripts/kl_layout_probe.py --spec path/to/spec.yaml --checkpoint model.pt \
      --tokens calib.npy --num-attn 5 --linear-mixer kda --pin-last --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load_tokens(path: str, *, batch_size: int, seq_len: int) -> list[Any]:
    import numpy as np
    import torch

    p = Path(path)
    if p.suffix == ".npy":
        arr = np.load(p)
        tok = torch.as_tensor(arr, dtype=torch.long)
    elif p.suffix in (".pt", ".pth"):
        tok = torch.load(p, map_location="cpu", weights_only=True)
        if not isinstance(tok, torch.Tensor):
            raise ValueError(f"{path} did not contain a Tensor")
        tok = tok.long()
    else:
        arr = np.fromfile(p, dtype=np.uint32)
        tok = torch.as_tensor(arr.astype(np.int64), dtype=torch.long)

    if tok.ndim == 1:
        usable = (tok.numel() // (batch_size * seq_len)) * (batch_size * seq_len)
        if usable == 0:
            raise ValueError(f"Token file {path} has {tok.numel()} tokens, smaller than batch_size*seq_len={batch_size * seq_len}")
        tok = tok[:usable].view(-1, batch_size, seq_len)
        return [tok[i] for i in range(tok.shape[0])]
    if tok.ndim == 2:
        return [tok[i : i + batch_size] for i in range(0, tok.shape[0], batch_size)]
    raise ValueError(f"Unsupported token tensor shape {tuple(tok.shape)} in {path}")


def _build_model(spec_path: str, checkpoint: str | None, device: str) -> tuple[Any, dict[str, Any]]:
    import torch

    from nothingup.kernel.models import registry
    from nothingup.kernel.spec import RunSpec

    run_spec = RunSpec.from_file(spec_path)
    model_dict = run_spec.model.to_raw_dict()
    vocab = int(run_spec.tokeniser.vocab) if (run_spec.tokeniser and run_spec.tokeniser.vocab) else 50257
    family = str(model_dict.get("family") or "gpt")
    preset = str(model_dict.get("preset") or "50m")
    context = int(model_dict.get("context") or 512)
    positions = str(model_dict.get("positions") or "learned")
    kv_heads = int(model_dict.get("kv_heads") or 0)
    switches = registry.hull_switches(model_dict)
    model = registry.build(
        family,
        preset,
        vocab,
        context,
        positions=positions,
        backend="torch",
        kv_heads=kv_heads,
        layers=model_dict.get("layers"),
        width=model_dict.get("width"),
        heads=model_dict.get("heads"),
        **switches,
    )
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, model_dict


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe per-layer KL sensitivity and emit a hybrid model.layout JSON.")
    p.add_argument("--spec", required=True, help="Path to RunSpec YAML/JSON file.")
    p.add_argument("--checkpoint", default=None, help="Optional checkpoint (.pt) to load into the built model.")
    p.add_argument("--tokens", default=None, help="Path to calibration tokens (.npy, .pt, or raw uint32).")
    p.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic tokens for dry-run probing.")
    p.add_argument("--batches", type=int, default=2, help="Number of synthetic calibration batches (default: 2).")
    p.add_argument("--batch-size", type=int, default=2, help="Batch size per calibration batch (default: 2).")
    p.add_argument("--seq-len", type=int, default=32, help="Sequence length per calibration batch (default: 32).")
    p.add_argument("--num-attn", type=int, required=True, help="Number of layers to assign full attention.")
    p.add_argument("--linear-mixer", default="deltanet", help="Mixer for non-attention layers (default: deltanet).")
    p.add_argument("--attn-mixer", default="attention", help="Mixer for selected attention layers (default: attention).")
    p.add_argument("--ablation", choices=("zero", "local_mean"), default="zero", help="Mixer ablation method.")
    p.add_argument("--pin-last", action="store_true", help="Always pin the final layer as an attention layer.")
    p.add_argument("--device", default="cpu", help="Device to run probing on (default: cpu).")
    p.add_argument("--seed", type=int, default=0, help="Random seed for --synthetic tokens.")
    p.add_argument("--json", action="store_true", help="Emit JSON output to stdout.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import torch

    from nothingup.kernel.kl_layout import score_layer_kl_sensitivity, select_kl_layout

    args = parse_args(argv)
    if not args.synthetic and not args.tokens:
        print("Error: specify either --tokens PATH or --synthetic", file=sys.stderr)
        return 2

    model, model_dict = _build_model(args.spec, args.checkpoint, args.device)
    num_layers = len(model.layers)
    vocab = int(model.tok.num_embeddings) if hasattr(model, "tok") and hasattr(model.tok, "num_embeddings") else 256

    if args.synthetic:
        gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
        batches = [
            torch.randint(0, vocab, (args.batch_size, args.seq_len), generator=gen, dtype=torch.long)
            for _ in range(max(1, args.batches))
        ]
    else:
        batches = _load_tokens(args.tokens, batch_size=args.batch_size, seq_len=args.seq_len)

    scores = score_layer_kl_sensitivity(model, batches, ablation=args.ablation)
    feed_forward = model_dict.get("feed_forward") or "swiglu"
    layout = select_kl_layout(
        scores,
        num_layers=num_layers,
        num_attn=args.num_attn,
        linear_mixer=args.linear_mixer,
        attn_mixer=args.attn_mixer,
        feed_forward=feed_forward,
        pin_last=args.pin_last,
    )
    payload = {
        "num_layers": num_layers,
        "num_attn": args.num_attn,
        "linear_mixer": args.linear_mixer,
        "attn_mixer": args.attn_mixer,
        "pin_last": bool(args.pin_last),
        "ablation": args.ablation,
        "kl_scores": {str(k): v for k, v in scores.items()},
        "layout": layout,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        attn_layers = [i for i, e in enumerate(layout) if e.get("mixer") in ("attn", "attention", "mla")]
        print(f"Scored {len(scores)} layers; selected attention layers: {attn_layers}")
        print(json.dumps(layout, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
