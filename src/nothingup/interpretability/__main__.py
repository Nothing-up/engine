"""CLI entry point for `python -m nothingup.interpretability`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from nothingup.interpretability.gates import estimate_active_params, run_lifecycle_gates
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch_ext import GPTExt


def _build_from_spec(path: Path, device: str = "meta") -> GPTExt:
    spec = json.loads(path.read_text())
    m = spec["model"]
    tok_v = int(spec.get("tokeniser", {}).get("vocab", 32768))
    ext = components.ext_switches(m)
    cfg = SimpleNamespace(
        vocab=tok_v,
        context=int(m.get("context", 2048)),
        layers=int(m["layers"]),
        width=int(m["width"]),
        heads=int(m["heads"]),
        kv_heads=int(m.get("kv_heads", m["heads"])),
        head_dim=int(m.get("head_dim", m["width"] // m["heads"])),
        norm=str(m.get("norm", "rmsnorm")),
        positions=str(m.get("positions", "nope")),
        feed_forward=str(m.get("feed_forward", "swiglu")),
        qk_norm=bool(m.get("qk_norm", True)),
        value_residual=bool(m.get("value_residual", False)),
        loop=int(m.get("loop", 1)),
        ext=components.encode(ext),
    )
    with torch.device(device):
        return GPTExt(cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nothingup.interpretability",
        description="Unified Cammarata + Goodfire P1-P6 mechanistic lifecycle gates.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_gate = sub.add_parser("gate", help="Run lifecycle gates or inspect active/total parameters for a spec.")
    p_gate.add_argument("--spec", type=Path, required=True, help="Path to ship spec JSON.")
    p_gate.add_argument("--meta-only", action="store_true", help="Only report meta-device active/total parameter counts.")
    p_gate.add_argument("--seq-len", type=int, default=16, help="Synthetic probe sequence length.")
    args = parser.parse_args(argv)

    if args.cmd == "gate":
        if args.meta_only:
            model = _build_from_spec(args.spec, device="meta")
            print(json.dumps(estimate_active_params(model), indent=2))
            return 0
        model = _build_from_spec(args.spec, device="cpu")
        vocab = int(model.cfg.vocab)
        toks = [torch.randint(0, vocab, (2, args.seq_len))]
        report = run_lifecycle_gates(model, toks)
        print(json.dumps({"active_params": report["active_params"], "overall": report["overall"]}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
