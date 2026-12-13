"""Hold a device format to a real build's stored weights (job 5): what training rounds to is what the phone holds.

    PYTHONPATH=backend data/device-envs/litert/bin/python -m thorp.device.scheme_check <export dir> [--int8 wo8]

Reads every 8-bit constant in the export's LiteRT build (`thorp export litert --int8 wo8`), with its per-channel
scales, finds the checkpoint weight it came from (same shape, nearest values), and compares the stored integers
and scales with `schemes.squeeze(weight, "litert-wo8")`. Runs in the LiteRT environment; the CPU only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from nothingup.kernel.device import schemes
from nothingup.kernel.device.hull import load_weights


def main(argv: list[str] | None = None) -> int:
    from ai_edge_litert.interpreter import Interpreter

    ap = argparse.ArgumentParser(prog="nothingup.kernel.device.scheme_check")
    ap.add_argument("out")
    ap.add_argument("--int8", default="wo8")
    a = ap.parse_args(argv)
    out = Path(a.out)
    desc = json.loads((out / "device.json").read_text())
    path = next(p for p in out.glob(f"*-{a.int8}.tflite"))
    weights = {k: v.numpy() for k, v in load_weights(str(Path(desc["checkpoint"]) / "model.safetensors")).items()
               if v.ndim == 2}
    it = Interpreter(model_path=str(path), experimental_preserve_all_tensors=True)
    stored = [d for d in it.get_tensor_details()
              if d["dtype"] == np.int8 and len(d["shape"]) == 2 and d["quantization_parameters"]["scales"].size > 1]
    rows, worst_scale, ints_off, compared = [], 0.0, 0, 0
    for d in stored:
        q = it.get_tensor(d["index"]).astype(np.float32)
        sc = d["quantization_parameters"]["scales"].astype(np.float32)
        axis = int(d["quantization_parameters"]["quantized_dimension"])
        deq = q * (sc[:, None] if axis == 0 else sc[None, :])
        cands = [(k, w) for k, w in weights.items() if w.shape == deq.shape]
        cands += [(k + " (transposed)", w.T) for k, w in weights.items() if w.T.shape == deq.shape and w.shape != w.T.shape]
        if not cands:
            continue
        name, w = min(cands, key=lambda kw: float(np.abs(kw[1] - deq).max()))
        wq, wsc = schemes.squeeze(torch.from_numpy(np.ascontiguousarray(w if axis == 0 else w.T)), "litert-wo8")
        wq, wsc = wq.numpy().astype(np.float32), wsc.numpy().reshape(-1)
        mine_q = wq if axis == 0 else wq.T
        off = int((mine_q != q).sum())
        rel = float(np.abs(wsc - sc).max() / max(np.abs(sc).max(), 1e-12))
        worst_scale = max(worst_scale, rel)
        ints_off += off
        compared += q.size
        rows.append({"stored": d["name"], "weight": name, "shape": list(q.shape), "axis": axis,
                     "integers_different": off, "scale_rel_diff": rel})
    report = {"build": path.name, "tensors": len(rows), "integers": compared, "integers_different": ints_off,
              "worst_scale_rel_diff": worst_scale, "rows": rows,
              "pass": bool(rows) and ints_off <= compared * 1e-6 and worst_scale < 1e-6}
    (out / f"scheme-check-{a.int8}.json").write_text(json.dumps(report, indent=1))
    print(f"{path.name}: {len(rows)} stored 8-bit weights, {compared:,} integers; {ints_off} differ from "
          f"schemes.squeeze(litert-wo8); worst scale {worst_scale:.1e} relative; {'PASS' if report['pass'] else 'FAIL'}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
