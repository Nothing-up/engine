"""The training side of `thorp export coreai|litert`: read the run's hull, write what the converter needs, run it.

    thorp export coreai ships/specs/voyages/50m@c22-probe-wide-8x640.json data/checkpoints/<run>/step-6400 \\
        --out data/device/50m-wide --verify

1. The checkpoint is loaded into the run's own torch hull (GPTExt) on the CPU, in float32.
2. describe.py reads it into the plain description, refusing what device/hull.py does not build.
3. The parity cases (a file's, or a few seeded ones) are read through GPTExt: every row's logits, to parity.npz.
4. device/hull.py is held to those rows here, in plain PyTorch, before any converter sees it: a converted graph
   of the wrong hull is worse than none.
5. convert.py runs in the converter's own environment (data/device-envs/<target>, or NOTHINGUP_COREAI_PYTHON /
   NOTHINGUP_LITERT_PYTHON), converts, runs the file on each compute unit, and writes report-<target>.json.

The converters never enter the training environment. Make their environments once with SETUP.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from nothingup.kernel import paths
from nothingup.kernel.device import describe as D
from nothingup.kernel.device.hull import Hull, step_through

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
SETUP = {
    t: (f"uv venv --python 3.12 data/device-envs/{t}\n"
        f"uv pip install --python data/device-envs/{t}/bin/python -r backend/thorp/device/requirements-{t}.txt")
    for t in ("coreai", "litert")
}


def converter_python(target: str) -> Path:
    env = os.environ.get(f"NOTHINGUP_{target.upper()}_PYTHON")
    py = Path(env) if env else paths.data_dir() / "device-envs" / target / "bin" / "python"
    if not py.exists():
        raise SystemExit(f"no {target} converter environment at {py}; make it once (from the repo root):\n{SETUP[target]}")
    return py


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_cases(path: Path | None, vocab: int, longest: int, long: int = 0) -> list[tuple[str, list[int]]]:
    """A cases file ({"cases": [{"name", "ids"}]}, with an optional top-level "eos_id" put before each case's ids, as
    frontend/src/lib/tiny/parity-reference.json is written), or four seeded cases of 1, 9, 40 and `longest` ids; and,
    with `long`, one more seeded case of that many ids, which only a decode of at least that many slots reads."""
    rng = np.random.default_rng(0)
    if path is None:
        out = [(f"seeded-{n}", rng.integers(0, vocab, n).tolist()) for n in sorted({1, 9, min(40, longest), longest})]
    else:
        doc = json.loads(Path(path).read_text())
        eos = [doc["eos_id"]] if "eos_id" in doc else []
        out = [(c["name"], eos + list(c["ids"])) for c in doc["cases"]]
        over = [n for n, ids in out if len(ids) > longest]
        if over:
            raise SystemExit(f"cases longer than the largest context ({longest}): {over}")
    if long:
        out.append((f"long-{long}", rng.integers(0, vocab, long).tolist()))
    return out


def rows_read(n: int) -> np.ndarray:
    """Every row of a case up to 512 ids; past that every 32nd and the last 32, so a 4,096-id case is 152 rows of
    logits in parity.npz, not 4,096."""
    if n <= 512:
        return np.arange(n)
    return np.unique(np.concatenate([np.arange(0, n, 32), np.arange(n - 32, n)]))


MARKS = ("<question>", "<answer>", "<end>", "<think>", "</think>", "<tool_call>", "</tool_call>",
         "<tool_response>", "</tool_response>")


def tokeniser_of(ckpt_dir: Path) -> dict | None:
    """The checkpoint's tokeniser as a device package needs it (job 6): its SentencePiece model, the end-of-text id
    and the chat marks it holds. None when the checkpoint names no tokeniser."""
    from nothingup.kernel import protocols

    tokeniser = protocols.require_hook("tokeniser_mod")()

    state = ckpt_dir / "state.json"
    tid = json.loads(state.read_text()).get("tokeniser_id") if state.exists() else None
    if not tid:
        return None
    tok = tokeniser.load(tid)
    marks = {m: int(tok.sp.piece_to_id(m)) for m in MARKS if tok.sp.piece_to_id(m) != tok.sp.unk_id()}
    return {"id": tid, "spm": str(tok.dir / "spm.model"), "eos_id": int(tok.eos_id), "pad_id": 0,
            "vocab": int(tok.sp.get_piece_size()), "marks": marks}


def held_text(ckpt_dir: Path, text: str, n: int) -> list[int]:
    """A held-out text in the run's own pieces: the end-of-text mark, then its first n - 1 pieces. The tokeniser is
    the one the checkpoint names in its state.json."""
    from nothingup.kernel import protocols

    tokeniser = protocols.require_hook("tokeniser_mod")()

    state = ckpt_dir / "state.json"
    tid = json.loads(state.read_text()).get("tokeniser_id") if state.exists() else None
    if not tid:
        raise SystemExit(f"--text needs the checkpoint's tokeniser: {state} names none")
    tok = tokeniser.load(tid)
    return [tok.eos_id, *tok.encode(Path(text).read_text())[: n - 1]]


def prepare(spec_path: str, ckpt: str, out: Path, *, window: int, contexts: list[int], cases: str | None,
            long: int, tol: float, block: int = 64, precision: str = "fp32", text: str | None = None,
            text_tokens: int = 512) -> dict:
    from nothingup.kernel import train_mlx as train
    from nothingup.kernel import train_torch

    contexts = sorted(set(contexts))
    if long and long > contexts[-1]:
        raise SystemExit(f"--long {long} is longer than the largest context ({contexts[-1]})")
    spec = train.load_spec(spec_path)
    ckpt_dir = Path(ckpt).resolve()
    weights = ckpt_dir / "model.safetensors"
    cpu = torch.device("cpu")
    master = train_torch.load_master(ckpt_dir, cpu)
    model = train_torch.build_model(spec, int(master["tok.weight"].shape[0]), dev=cpu).float()
    train_torch.set_weights(model, master)
    model.eval()
    desc = D.describe(model)  # refuses here, before anything is written
    desc.update({
        "name": spec.get("name") or Path(spec_path).stem,
        "spec": str(Path(spec_path).resolve()),
        "run_id": train.run_id(spec),
        "checkpoint": str(ckpt_dir),
        "weights_sha256": _sha(weights),
        "params": sum(p.numel() for p in model.parameters()),
        "window": int(window),
        "contexts": contexts,
        "block": int(block),
        "precision": precision,
        "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    out.mkdir(parents=True, exist_ok=True)
    picked = load_cases(Path(cases) if cases else None, desc["vocab"],
                        contexts[-1] if cases else min(window, contexts[0]), long)
    tok = tokeniser_of(ckpt_dir)
    if tok:
        desc["tokeniser"] = tok
    if text:
        ids = held_text(ckpt_dir, text, min(text_tokens, contexts[-1]))
        picked.append(("held-text", ids))
        desc["held_text"] = {"file": str(Path(text).resolve()), "tokens": len(ids)}
    hull = Hull(desc, D.weights(model)).eval()
    arrays: dict[str, np.ndarray] = {"order": np.array(json.dumps([n for n, _ in picked]))}
    worst = 0.0
    with torch.no_grad():
        for n, ids in picked:
            rows = rows_read(len(ids))
            ref = model(torch.tensor([ids])).float().numpy()[0]
            arrays[f"ids_{n}"] = np.array(ids, dtype=np.int32)
            arrays[f"rows_{n}"] = rows
            arrays[f"ref_{n}"] = ref[rows]
            if len(ids) <= window:
                toks = torch.zeros((1, window), dtype=torch.int32)
                toks[0, : len(ids)] = torch.tensor(ids)
                worst = max(worst, float(np.abs(hull.window(toks).numpy()[0, : len(ids)] - ref).max()))
            C = next(c for c in contexts if c >= len(ids))
            worst = max(worst, float(np.abs(step_through(hull, ids, C).numpy()[rows] - ref[rows]).max()))
    desc["torch_hull_max_diff"] = worst
    np.savez(str(out / "parity.npz"), allow_pickle=True, **arrays)
    (out / "device.json").write_text(json.dumps(desc, indent=1))
    print(f"{desc['name']}: {desc['params']:,} parameters, {len(desc['layers'])} layers; {len(picked)} cases; "
          f"contexts {contexts}; the phone hull reads GPTExt's rows to {worst:.2e} in PyTorch", flush=True)
    if worst > tol:
        raise SystemExit(f"the phone hull is not the run's hull ({worst:.2e} > {tol:g}): nothing converted")
    return desc


def run(target: str, spec_path: str, ckpt: str, out: str, *, window: int = 128, contexts: list[int] | None = None,
        cases: str | None = None, long: int = 0, verify: bool = False, units: str = "", tol: float = 1e-3,
        block: int = 64, precision: str = "fp32", text: str | None = None, text_tokens: int = 512,
        placement: bool = False, quant: str = "") -> int:
    py = converter_python(target)
    outp = Path(out).resolve()
    prepare(spec_path, ckpt, outp, window=window, contexts=contexts or [512], cases=cases, long=long, tol=tol,
            block=block, precision=precision, text=text, text_tokens=text_tokens)
    env = {**os.environ, "PYTHONPATH": str(BACKEND)}
    if target == "coreai":
        env["USE_OS_COREAI"] = "1"  # macOS's own Core AI: the package's copy offers the CPU only
    cmd = [str(py), "-W", "ignore", "-m", "nothingup.kernel.device.convert", target, str(outp), "--tol", str(tol)]
    if verify:
        cmd.append("--verify")
    if units:
        cmd += ["--units", units]
    if placement:
        cmd.append("--placement")
    if quant:
        cmd += ["--quant", quant]
    return subprocess.run(cmd, env=env, check=False).returncode
