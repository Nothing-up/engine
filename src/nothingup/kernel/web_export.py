"""A run's checkpoint as a bundle a browser can run (16 November: "we just need to be able to have the
Ned Kelly 300k, 1m and 9m in the browser").

The bundle is two files, both static assets:

- ``model.bin`` — every weight, little-endian float32, back to back in the order the manifest lists
  them. No header, no compression: the browser reads it with one ``arrayBuffer`` and slices by offset.
- ``model.json`` — the hull (what the forward pass must do), the tensor table (name, shape, offset),
  the tokeniser (SentencePiece pieces, scores and types, so the browser needs no wasm), and the
  reference readings: for a few prompts, the pieces the tokeniser should produce and the logits the
  MLX model produces. The TypeScript reader is tested against those, not against itself.

Why float32 and not half: the 300k is 1.4 MB. Halving it saves a megabyte and spends the parity
budget, which is the only thing a browser model has to prove.

    python -m thorp.web_export --spec ships/specs/fitouts/300k@c4-mix-parallel-swiglu.yaml \\
        --checkpoint data/checkpoints/693dae0d.../step-2268 --out frontend/public/models/300k
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

# The prompts the browser's readings are pinned to. The first is the classifier's own (thorp/ned_kelly/
# classify.py PROMPT), so a bundle that passes parity is the bundle the interval task is read with.
PROMPTS = (
    "time: 2026-11-16T06:02\nplace: Australia/Brisbane\nask: what happened overnight?\nhours: ",
    "time: 2026-11-16T18:00\nplace: Australia/Sydney\nask: what happened in the last 4 hours?\nhours: ",
    "G'day — what happened in the last 8 hours? 100% overnight.",
)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hull_of(spec: dict, tensors: dict[str, np.ndarray]) -> dict:
    """The forward pass as data: read from the spec (the charter's own values), checked against the
    tensors that were actually written. A mismatch is an export that would lie in the browser."""
    from nothingup.kernel.models import registry

    m = spec["model"]
    # (3 December) the browser's forward pass has one feed-forward a layer, no sink column and one residual stream:
    # the CUDA plan's new parts are refused by name, read off the tensors that were written
    for what, has in (
        ("a mixture of experts (model.moe)", any(".mlp.router." in k or ".mlp.experts." in k for k in tensors)),
        ("learned attention sinks (model.attn_sink)", any(k.endswith(".sinks") for k in tensors)),
        ("block attention residuals (model.attn_res)", any(k == "res_f" or k.endswith((".res1", ".res2")) for k in tensors)),
    ):
        if has:
            raise SystemExit(f"the browser bundle does not build {what}")
    # layers and width are read from the tensors (a preset may supply them rather than the spec, and
    # the tensors are what was written); heads and the switches come from the spec, through the preset.
    preset = registry.PRESETS.get(str(m.get("preset")), {})
    width = int(tensors["tok.weight"].shape[1])
    layers = 1 + max(int(k.split(".")[1]) for k in tensors if k.startswith("layers."))
    if m.get("layers") and int(m["layers"]) != layers:
        raise SystemExit(f"the spec says {m['layers']} layers but the tensors say {layers}")
    if m.get("width") and int(m["width"]) != width:
        raise SystemExit(f"the spec says width {m['width']} but the tensors say {width}")
    heads = int(m.get("heads") or preset.get("heads") or 1)
    vocab = int(tensors["tok.weight"].shape[0])
    feed_forward = m.get("feed_forward", "gelu")
    gate = "layers.0.mlp.gate.weight" in tensors
    if (feed_forward in ("swiglu", "geglu")) != gate:
        raise SystemExit(f"the spec says feed_forward {feed_forward!r} but the tensors say gate={gate}")
    hidden = int(tensors["layers.0.mlp.down.weight"].shape[1]) if "layers.0.mlp.down.weight" in tensors else 0
    has_ssm = "layers.0.ssm.in_proj.weight" in tensors
    has_attn = "layers.0.attn.qkv.weight" in tensors
    qk_norm = "layers.0.attn.q_norm.weight" in tensors
    head_dim = int(tensors["layers.0.attn.q_norm.weight"].shape[0]) if qk_norm else width // heads
    qkv = tensors["layers.0.attn.qkv.weight"].shape if has_attn else None
    if qkv is not None and int(qkv[0]) != 3 * heads * head_dim:
        raise SystemExit(f"qkv is {qkv}, which is not 3 x {heads} heads x {head_dim}")
    hull = {
        "layers": layers,
        "width": width,
        "heads": heads,
        "head_dim": head_dim,
        "kv_heads": int(m.get("kv_heads") or heads),
        "vocab": vocab,
        "context": int(m.get("context", 1024)),
        "norm": m.get("norm", "layernorm"),
        "norm_eps": 1e-5,
        "qk_norm": qk_norm,
        "tied": not m.get("embeddings") == "untied",
        "positions": m.get("positions", "learned"),
        "rope_base": float(m.get("rope_base", 10000.0)),
        "feed_forward": feed_forward,
        "ffn_hidden": hidden,
        "block": m.get("mixer", "attention"),
        "mamba": None,
        # the plan is read from the tensors, one entry a layer: a layer that has both an attention block
        # and an SSM is the parallel block, whichever the spec's single `mixer` says.
        "plan": [
            "parallel" if f"layers.{i}.ssm.in_proj.weight" in tensors and f"layers.{i}.attn.qkv.weight" in tensors
            else "ssm" if f"layers.{i}.ssm.in_proj.weight" in tensors
            else "attn" if f"layers.{i}.attn.qkv.weight" in tensors
            else "ffn_only"
            for i in range(layers)
        ],
    }
    if has_ssm:
        di = int(tensors["layers.0.ssm.out_proj.weight"].shape[1])
        n_heads = int(tensors["layers.0.ssm.A_log"].shape[0])
        in_proj = tensors["layers.0.ssm.in_proj.weight"].shape[0]
        n_state = (int(in_proj) - 2 * di - n_heads) // 2
        hull["mamba"] = {
            "d_inner": di,
            "heads": n_heads,
            "head_dim": di // n_heads,
            "d_state": n_state,
            "d_conv": int(tensors["layers.0.ssm.conv_w.weight" if "layers.0.ssm.conv_w.weight" in tensors else "layers.0.ssm.conv_w"].shape[1]),
        }
    return hull


def reference(model, tok, prompts) -> list[dict]:
    """The readings a browser build must reproduce: the pieces and the logits, from the source model."""
    import mlx.core as mx

    out = []
    for prompt in prompts:
        ids = tok.encode(prompt)
        logits = np.array(model(mx.array([ids])), dtype=np.float32)
        out.append({
            "prompt": prompt,
            "ids": ids,
            "last": [round(float(v), 6) for v in logits[0, -1]],
            "argmax": [int(v) for v in logits[0].argmax(-1)],
        })
    return out


def tensor_order(tensors: dict[str, np.ndarray]) -> list[str]:
    """The manifest's order: the tokeniser's embedding first, the final norm, then every layer in the
    order the forward pass reads it. Deterministic, so a re-export of the same checkpoint is the same
    bytes."""
    def key(name: str):
        if name == "tok.weight":
            return (0, 0, 0, name)
        if name == "ln_f.weight":
            return (1, 0, 0, name)
        parts = name.split(".")
        if parts[0] == "layers":
            return (2, int(parts[1]), ".".join(parts[2:]), name)
        return (3, 0, name, name)

    return sorted(tensors, key=key)


def export(spec_path: Path, ckpt: Path, out: Path, name: str | None = None) -> dict:
    import mlx.core as mx
    import yaml

    from nothingup.kernel import protocols

    tokmod = protocols.require_hook("tokeniser_mod")()
    from nothingup.kernel.models.backend import backend_of
    from nothingup.kernel.train_mlx import build_model, load_master, to_compute

    # The reference must be exact float32. MLX's *batched* float32 matmul on the GPU is not: it lands
    # within ~2e-3 of the same product done exactly (the CPU backend's is exact), which is 100x the
    # difference between two honest float32 implementations. Read on the CPU, or the browser would be
    # graded against the GPU's rounding rather than the model's arithmetic.
    mx.set_default_device(mx.cpu)

    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    state = json.loads((ckpt / "state.json").read_text())
    tok = tokmod.load(state["tokeniser_id"])
    if backend_of(spec) != "mlx":
        raise SystemExit("the reference readings are the MLX model's; this spec is a torch voyage")

    model: Any = build_model(spec, tok.vocab_size)
    model.update(to_compute(load_master(ckpt), "fp32"))  # float32 on both sides: the browser's precision
    mx.eval(model.parameters())

    from safetensors.numpy import load_file

    tensors = {k: v.astype(np.float32) for k, v in load_file(str(ckpt / "model.safetensors")).items()}
    hull = hull_of(spec, tensors)
    order = tensor_order(tensors)

    out.mkdir(parents=True, exist_ok=True)
    offset, table = 0, []
    with open(out / "model.bin", "wb") as f:
        for tensor_name in order:
            a = np.ascontiguousarray(tensors[tensor_name], dtype="<f4")
            f.write(a.tobytes())
            table.append({"name": tensor_name, "shape": list(a.shape), "offset": offset, "count": int(a.size)})
            offset += a.nbytes

    pieces = [tok.sp.id_to_piece(i) for i in range(tok.vocab_size)]
    scores = [float(tok.sp.get_score(i)) for i in range(tok.vocab_size)]
    # The python binding exposes no is_user_defined: a declared symbol is a piece whose surface is
    # bracketed like a mark, which is exactly what the encoder must match whole (and what a control
    # piece can never be, since it is never emitted).
    types = [
        "unknown" if tok.sp.is_unknown(i) else
        "control" if tok.sp.is_control(i) else
        "unused" if tok.sp.is_unused(i) else
        "byte" if tok.sp.is_byte(i) else
        "user" if pieces[i].startswith("<") and pieces[i].endswith(">") else
        "normal"
        for i in range(tok.vocab_size)
    ]

    bundle = {
        "name": name or spec.get("name") or ckpt.parent.name,
        "params": int(sum(t["count"] for t in table)),
        "weights": "model.bin",
        "hull": hull,
        "source": {
            "spec": str(spec_path),
            "spec_sha256": _sha(spec_path),
            "checkpoint": str(ckpt),
            "checkpoint_sha256": _sha(ckpt / "model.safetensors"),
            "run_id": state.get("run_id"),
            "step": state.get("step"),
            "tokens_seen": state.get("tokens_seen"),
            "tokeniser_id": state.get("tokeniser_id"),
        },
        "tensors": table,
        "tokenizer": {
            "kind": "spm-bpe",
            "pieces": pieces,
            "scores": scores,
            "types": types,
            "byte_fallback": True,
            "add_dummy_prefix": False,
            "newline": tok.newline_id,
            "eos": tok.eos_id,
            "bos": tok.sp.bos_id(),
            "unk": tok.sp.unk_id(),
        },
        "reference": reference(model, tok, PROMPTS),
    }
    (out / "model.json").write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return bundle


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="nothingup.kernel.web_export", description=__doc__)
    p.add_argument("--spec", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name")
    a = p.parse_args(argv)
    b = export(Path(a.spec), Path(a.checkpoint), Path(a.out), a.name)
    size = (Path(a.out) / "model.bin").stat().st_size
    print(f"{b['name']}: {b['params']:,} parameters, {size/2**20:.2f} MiB, {len(b['reference'])} readings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
