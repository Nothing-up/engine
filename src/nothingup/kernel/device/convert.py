"""The converter side of `thorp export coreai|litert`: run inside a converter's own environment.

    PYTHONPATH=backend data/device-envs/coreai/bin/python -m thorp.device.convert coreai <out> --verify
    PYTHONPATH=backend data/device-envs/litert/bin/python -m thorp.device.convert litert <out> --verify

<out> holds what export.py wrote: device.json (the description, the window, the context sizes, the checkpoint's
path) and parity.npz (each case's ids and GPTExt's logits for its rows). This builds the graphs from
thorp/device/hull.py and converts them into one file with the weights once:

  Core AI  .aimodel, entry points `window`, and `prefill_<C>` and `decode_<C>` for each context size. They keep the
           saved state as declared state (keyCache, valueCache, convStates, recurrentStates), which the runtime
           holds between calls and the graph changes in place; prefill and decode take one set of it.
  LiteRT   .tflite, signatures `window`, `prefill_<C>` and `decode_<C>`. Each takes the saved state as inputs and
           gives back the new slots' keys and values and the new Mamba state; the runner writes them. Python's LiteRT 2.3.0
           cannot make a buffer over our arrays without a copy (create_from_host_memory gives a 1-D buffer, and a
           ranked input refuses it), so this runner copies the state in every token, and the reading gives the
           graph's own time (ms_graph) beside the whole token's. A phone's runner writes the one slot in place.

It then runs the file on each compute unit asked for, holds every row to GPTExt's, and writes report-<target>.json.
The CPU reading is the gate. The other units are reported, not gated: on Core AI a unit is a preference the runtime
may not honour, and which operations ran where is job 4 of the plan, not this file.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nothingup.kernel.device.hull import (
    DecodeSplit,
    DecodeState,
    Hull,
    PrefillSplit,
    PrefillState,
    Window,
    decode_inputs,
    decode_name,
    load_weights,
    prefill_inputs,
    prefill_name,
    split_outputs,
    write,
    write_block,
)

UNITS = {"coreai": ("cpu",), "litert": ("cpu",)}  # the default readings: the CPU only (26 November, below)

# 26 November: loading these models onto the Neural Engine panicked this Mac's kernel twice in ten minutes (in
# AppleH16ANEInterface, from aned), each time killing every session's work. Core AI tries the Neural Engine when the
# Neural Engine is the preferred unit, so that unit is refused unless NOTHINGUP_ALLOW_NEURAL_ENGINE=1 says the machine's
# owner has agreed, and no reading asks for it by default. LiteRT's GPU on this Mac gave wrong answers (job 1), so
# it too is read only when asked for.
NEURAL_ENGINE_OK = "NOTHINGUP_ALLOW_NEURAL_ENGINE"


def _cases(out: Path) -> list[tuple[str, list[int], np.ndarray, np.ndarray]]:
    """(name, ids, the rows read, GPTExt's logits at those rows)."""
    z = np.load(out / "parity.npz")
    order = json.loads(str(z["order"]))
    return [(n, z[f"ids_{n}"].tolist(), z[f"rows_{n}"], z[f"ref_{n}"]) for n in order]


def _blank(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


# ---------------------------------------------------------------- converting


def to_coreai(hull: Hull, path: Path) -> None:
    import coreai_torch
    from coreai_torch import TorchConverter

    half = hull.desc.get("precision") == "fp16"

    def staged(mod, sample):
        def export(m):
            ep = torch.export.export(m, args=sample).run_decompositions(coreai_torch.get_decomp_table())
            if half:  # weights, state and arithmetic in float16, with float32 kept where a value would overflow
                from coreai_opt.casting import cast_fp32_to_fp16

                ep = cast_fp32_to_fp16(ep)
            return ep

        return export

    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    T = hull.T
    conv.add_pytorch_module(Window(hull).eval(), export_fn=staged(None, (torch.zeros((1, T), dtype=torch.int32),)),
                            input_names=["tokens"], output_names=["logits"], entrypoint_name="window")
    for C in hull.contexts:
        conv.add_pytorch_module(DecodeState(hull, C).eval(), export_fn=staged(None, decode_inputs(0, 0)),
                                input_names=["input_ids", "position_ids"], output_names=["logits"],
                                state_names=list(hull.state_shapes(C)), entrypoint_name=decode_name(C))
        conv.add_pytorch_module(PrefillState(hull, C).eval(), export_fn=staged(None, prefill_inputs([0], 0, hull.Q)),
                                input_names=["input_ids", "position_ids", "count"], output_names=["logits"],
                                state_names=list(hull.state_shapes(C)), entrypoint_name=prefill_name(C))
    _blank(path)
    conv.to_coreai().save_asset(path)


def to_litert(hull: Hull, path: Path) -> None:
    import litert_torch

    if hull.desc.get("precision") == "fp16":
        print("litert: built in float32; half precision and integers for LiteRT are job 5 and job 6", flush=True)

    # given as keywords, so the signatures' inputs carry our names (given positionally, LiteRT calls them args_0, ...)
    conv = litert_torch.signature("window", Window(hull).eval(),
                                  sample_kwargs={"tokens": torch.zeros((1, hull.T), dtype=torch.int32)})
    for C in hull.contexts:
        ids, pos = decode_inputs(0, 0)
        kw = {"input_ids": ids, "position_ids": pos, **{k: torch.zeros(s) for k, s in hull.state_shapes(C).items()}}
        conv = conv.signature(decode_name(C), DecodeSplit(hull, C).eval(), sample_kwargs=kw)
        ids, pos, count = prefill_inputs([0], 0, hull.Q)
        kw = {"input_ids": ids, "position_ids": pos, "count": count,
              **{k: torch.zeros(s) for k, s in hull.state_shapes(C).items()}}
        conv = conv.signature(prefill_name(C), PrefillSplit(hull, C).eval(), sample_kwargs=kw)
    _blank(path)
    conv.convert().export(str(path))


QUANT = {
    # 26 November, the 7m: weights in 8 bits, arithmetic in float. 9.2 MB from 28.9; held-text loss within 0.0013
    # nats; 98% of decode rows keep GPTExt's top answer (the 99% mark is not met: job 5's squeeze-aware leg is the
    # plan's answer).
    "wo8": "weight_only_wi8_afp32",
    # weights in 8 bits and activations quantised as it runs: the same size, held-text loss within 0.002 nats, 94.5%
    # of rows. Quantising activations is what costs, not the shared output table (left in float, it made no odds).
    "wi8": "dynamic_wi8_afp32",
    # weights in 4 bits, one scale a row, arithmetic in float: the format squeeze-aware training (job 5) is for
    "wo4": "weight_only_wi4_afp32",
}
# Not built: weights and activations both 8 bits with calibration (static_wi8_ai8, what the Qualcomm and MediaTek
# chips run). On the 7m it made a file bigger than the float one (31 MB) and turned the inputs, outputs and saved
# state into 8 bits with their own scales, so a runner must rescale the state on every write. That is for the
# per-chip builds, with a phone to read them on (job 6).


def quantize_litert(path: Path, scheme: str) -> Path:
    """The float .tflite beside it in a reduced build, through Google's quantiser (ai-edge-quantizer, which now says
    it is deprecated for litert-quantizer)."""
    from ai_edge_quantizer import quantizer, recipe

    dst = path.with_name(f"{path.stem}-{scheme}.tflite")
    q = quantizer.Quantizer(str(path))
    q.load_quantization_recipe(getattr(recipe, QUANT[scheme])())
    _blank(dst)
    q.quantize().export_model(str(dst), overwrite=True)
    print(f"litert: {scheme} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB from {path.stat().st_size / 1e6:.1f})", flush=True)
    return dst


# ---------------------------------------------------------------- running


def placed(model) -> dict:
    """How many Core AI operations each unit was given (job 4): the model loaded with debugging on carries, for every
    operation MPSGraph made, a `residency` (GPU, ANE). Only the operations that stand for one Core AI operation are
    counted; the one that wraps a whole Neural Engine block (it stands for many) is not."""
    import collections

    c: collections.Counter = collections.Counter()
    for e in json.loads(model._model._debug_infos):
        if e.get("identifier") != "MPSGraph_optimized_op_id":
            continue
        for op in e.get("operations", []):
            ids, res = set(), None
            for md in op.get("metadatas", []):
                v = md["value"]
                if md["key"] == "op_id" and v["dictionary"]["_0"]["type"]["string"]["_0"] == "coreai":
                    ids.add(v["dictionary"]["_0"]["value"]["integer"]["_0"])
                elif md["key"] == "residency":
                    res = v["string"]["_0"]
            if res and len(ids) == 1:
                c[res] += 1
    return dict(c)


class CoreAIRunner:
    def __init__(self, path: Path, unit: str, hull: Hull, placement: bool = False):
        from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions

        self.hull = hull
        self.loop = asyncio.new_event_loop()
        opts = (SpecializationOptions.cpu_only() if unit == "cpu"
                else SpecializationOptions.from_preferred_compute_unit_kind(getattr(ComputeUnitKind, unit)()))
        if placement and unit != "cpu":
            opts = opts.with_debug(enabled=True)
        model = self.loop.run_until_complete(AIModel.load(path, opts))
        self.placement = placed(model) if placement and unit != "cpu" else None
        self.fns = {g: model.load_function(g)
                    for g in ["window", *map(decode_name, hull.contexts), *map(prefill_name, hull.contexts)]}

    def close(self) -> None:
        loop = getattr(self, "loop", None)
        if loop is not None and not loop.is_closed():
            loop.close()
        self.loop = None  # type: ignore[assignment]

    def __enter__(self) -> CoreAIRunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def window(self, toks: np.ndarray) -> np.ndarray:
        from coreai.runtime import NDArray

        out = self.loop.run_until_complete(self.fns["window"]({"tokens": NDArray(toks)}))
        return out["logits"].numpy().astype(np.float32)

    def decoder(self, C: int):
        from coreai.runtime import NDArray

        fn, pre = self.fns[decode_name(C)], self.fns[prefill_name(C)]
        shapes = list(self.hull.state_shapes(C).values())  # the module's buffers, in the order it made them
        dtypes = [np.float16 if "16" in str(fn.desc.state_descriptor(n).dtype) else np.float32
                  for n in fn.desc.state_names]  # float16 in a half-precision build
        arrays: list = []
        state: dict = {}

        def reset():
            # one set of arrays for both functions, by position: each function names its states its own way
            arrays[:] = [NDArray(np.zeros(s, dtype=d)) for s, d in zip(shapes, dtypes, strict=True)]
            state["decode"] = dict(zip(fn.desc.state_names, arrays, strict=True))
            state["prefill"] = dict(zip(pre.desc.state_names, arrays, strict=True))

        def step(t: int, p: int) -> np.ndarray:
            ins = {"input_ids": NDArray(np.array([[t]], np.int32)), "position_ids": NDArray(np.array([[p]], np.int32))}
            return self.loop.run_until_complete(fn(ins, state=state["decode"]))["logits"].numpy()[0].astype(np.float32)

        def fill(ids: list[int], at: int, n: int) -> np.ndarray:
            if at + self.hull.Q > C:  # the prefill writes all Q columns: a block that would run past C goes stepwise
                row: np.ndarray | None = None
                for k, t in enumerate(ids):
                    row = step(t, at + k)
                assert row is not None
                return row
            ins = {k: NDArray(v.numpy()) for k, v in zip(("input_ids", "position_ids", "count"),
                                                          prefill_inputs(ids, at, self.hull.Q), strict=True)}
            return self.loop.run_until_complete(pre(ins, state=state["prefill"]))["logits"].numpy()[0].astype(np.float32)

        return {"reset": reset, "step": step, "fill": fill}


class LiteRTRunner:
    def __init__(self, path: Path, unit: str, hull: Hull):
        from ai_edge_litert.compiled_model import (
            CompiledModel,
            GpuOptions,
            HardwareAccelerator,
            Options,
        )

        self.hull = hull
        # the GPU with the CPU beside it: an operation the GPU delegate lacks (the embedding's gather) falls back,
        # and fully_accelerated says whether any did. In float32: half precision is job 4's question.
        if unit == "cpu":
            self.cm = CompiledModel.from_file(str(path), hardware_accel=HardwareAccelerator.CPU)
        else:
            opts = Options(hardware_accelerators=HardwareAccelerator.GPU | HardwareAccelerator.CPU,
                           gpu_options=GpuOptions(enforce_f32=True))
            self.cm = CompiledModel.from_file(str(path), options=opts)
        self.fully_accelerated = bool(self.cm.is_fully_accelerated()) if unit != "cpu" else None
        self.sigs = self.cm.get_signature_list()
        self.graph_seconds = 0.0  # the decode graph's own time, without this runner's copies

    def _outs(self, sig: str) -> list[str]:
        got = list(self.sigs[sig]["outputs"])
        return sorted(got, key=lambda n: int(n.rsplit("_", 1)[-1]))  # output_0, output_1, ...: forward()'s order

    def window(self, toks: np.ndarray) -> np.ndarray:
        V = int(self.hull.desc["vocab"])
        b = self.cm.create_input_buffer_by_name("window", "tokens")
        b.write(np.ascontiguousarray(toks))
        out = self.cm.create_output_buffer_by_name("window", self._outs("window")[0])
        self.cm.run_by_name("window", {"tokens": b}, {self._outs("window")[0]: out})
        return out.read(self.hull.T * V, np.float32).reshape(1, self.hull.T, V)

    def decoder(self, C: int):
        sig = decode_name(C)
        V = int(self.hull.desc["vocab"])
        shapes = self.hull.state_shapes(C)
        out_names = self._outs(sig)
        ours = split_outputs(self.hull)
        new_shapes = {"logits": (1, V), "keyNew": None, "valueNew": None,
                      "convStates": shapes.get("convStates"), "recurrentStates": shapes.get("recurrentStates")}
        if "keyCache" in shapes:
            La, _, KV, _, hd = shapes["keyCache"]
            new_shapes["keyNew"] = new_shapes["valueNew"] = (La, 1, KV, 1, hd)
        outs = {n: self.cm.create_output_buffer_by_name(sig, n) for n in out_names}
        ins = {n: self.cm.create_input_buffer_by_name(sig, n) for n in ["input_ids", "position_ids", *shapes]}
        psig = prefill_name(C)
        pouts = {n: self.cm.create_output_buffer_by_name(psig, n) for n in self._outs(psig)}
        pins = {n: self.cm.create_input_buffer_by_name(psig, n) for n in ["input_ids", "position_ids", "count", *shapes]}
        Q = self.hull.Q
        block_shapes = {k: (s if k not in ("keyNew", "valueNew") or s is None else (*s[:3], Q, s[4]))
                        for k, s in new_shapes.items()}
        held: dict = {}

        def reset():
            held["st"] = {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}

        def step(t: int, p: int) -> np.ndarray:
            ins["input_ids"].write(np.array([[t]], np.int32))
            ins["position_ids"].write(np.array([[p]], np.int32))
            for k, a in held["st"].items():  # the copy a phone's runner would not make
                ins[k].write(a)
            t0 = time.perf_counter()
            self.cm.run_by_name(sig, ins, outs)
            self.graph_seconds += time.perf_counter() - t0
            got = {k: outs[n].read(int(np.prod(new_shapes[k])), np.float32).reshape(new_shapes[k])
                   for k, n in zip(ours, out_names, strict=True)}
            write(held["st"], got, p)
            return got["logits"][0]

        def fill(ids: list[int], at: int, n: int) -> np.ndarray:
            for k, v in zip(("input_ids", "position_ids", "count"), prefill_inputs(ids, at, Q), strict=True):
                pins[k].write(v.numpy())
            for k, a in held["st"].items():
                pins[k].write(a)
            t0 = time.perf_counter()
            self.cm.run_by_name(psig, pins, pouts)
            self.graph_seconds += time.perf_counter() - t0
            got = {
                k: pouts[nm].read(int(np.prod(block_shapes[k] or ())), np.float32).reshape(block_shapes[k])
                for k, nm in zip(ours, self._outs(psig), strict=True)
            }
            write_block(held["st"], got, at, n)
            return got["logits"][0]

        return {"reset": reset, "step": step, "fill": fill}


# The pass mark for a half-precision build, set before its first run (26 November): the same top answer as GPTExt's
# on at least 99 rows in 100 read, and the mean next-piece loss on the held-out text within 0.01 nats of GPTExt's.
# A float32 build is held to the logits themselves (tol), as before.
HALF_ARGMAX = 0.99
HALF_LOSS = 0.01


def judged(worst: float, agree: int, nrows: int, tol: float, half: bool) -> bool:
    return agree >= HALF_ARGMAX * nrows if half else worst <= tol


def loss(rows: np.ndarray, ids: list[int]) -> float:
    """Mean next-piece cross-entropy, in nats, of rows [n, V] read at positions 0 .. n - 1 of ids."""
    r = rows[:-1].astype(np.float64)
    lse = np.log(np.exp(r - r.max(-1, keepdims=True)).sum(-1)) + r.max(-1)
    return float((lse - r[np.arange(len(r)), ids[1 : len(rows)]]).mean())


def read(run, hull: Hull, cases, tol: float) -> dict:
    T = hull.T
    half = hull.desc.get("precision", "fp32") != "fp32"  # half precision or 8 bits: the reduced-build pass mark
    out: dict = {"window": None, "decode": {}}
    worst, tw, nw, wa, wr = 0.0, 0.0, 0, 0, 0
    for _name, ids, rows, ref in cases:
        if len(ids) > T:
            continue
        toks = np.zeros((1, T), dtype=np.int32)
        toks[0, : len(ids)] = ids
        t0 = time.perf_counter()
        got = run.window(toks)[0, : len(ids)]
        tw += time.perf_counter() - t0
        nw += 1
        worst = max(worst, float(np.abs(got[rows] - ref).max()))
        wa += int((got[rows].argmax(-1) == ref.argmax(-1)).sum())
        wr += len(rows)
    if nw:
        out["window"] = {"max_diff": worst, "argmax_rows": f"{wa}/{wr}", "ms": round(1000 * tw / nw, 3),
                         "pass": judged(worst, wa, wr, tol, half)}
    out["prefill"] = {}
    for C in hull.contexts:
        d = run.decoder(C)
        reset, step, fill = d["reset"], d["step"], d["fill"]
        out["prefill"][str(C)] = prefilled(reset, step, fill, hull.Q, C, cases, tol, half)
        worst, ts, tg, ns, agree, nrows, timed = 0.0, 0.0, 0.0, 0, 0, 0, []
        graph = hasattr(run, "graph_seconds")
        for name, ids, rows, ref in cases:
            if len(ids) > C:
                continue
            reset()
            want = {int(r): i for i, r in enumerate(rows)}
            mine = []
            for p, t in enumerate(ids):
                g0 = run.graph_seconds if graph else 0.0
                t0 = time.perf_counter()
                row = step(t, p)
                dt = time.perf_counter() - t0
                if p < 256:  # the cost of a token at C slots, read over the same early positions for every C
                    ts += dt
                    tg += (run.graph_seconds - g0) if graph else 0.0
                    ns += 1
                if p in want:
                    r = ref[want[p]]
                    worst = max(worst, float(np.abs(row - r).max()))
                    agree += int(row.argmax() == r.argmax())
                    nrows += 1
                if name == "held-text":
                    mine.append(row)
            if name == "held-text":  # every row of it is read (it is 512 pieces at most)
                dev, gpt = loss(np.array(mine), ids), loss(ref, ids)
                out["held_text"] = {"context": C, "loss": round(dev, 5), "gptext_loss": round(gpt, 5),
                                    "delta": round(dev - gpt, 5), "pass": abs(dev - gpt) <= HALF_LOSS}
            timed.append(len(ids))
        out["decode"][str(C)] = {"max_diff": worst, "argmax_rows": f"{agree}/{nrows}", "cases": len(timed),
                                 "longest": max(timed, default=0), "ms_token": round(1000 * ts / max(ns, 1), 3),
                                 "ms_graph": round(1000 * tg / max(ns, 1), 3) if graph else None,
                                 "pass": judged(worst, agree, nrows, tol, half)}
    parts = [out["window"], *out["decode"].values(), *out["prefill"].values(), out.get("held_text")]
    out["pass"] = all(r["pass"] for r in parts if r)
    return out


def blocks(fill, ids: list[int], Q: int) -> np.ndarray:
    """A prompt through the prefill graph, Q at a time; the last real token's logits."""
    row: np.ndarray | None = None
    for at in range(0, len(ids), Q):
        part = ids[at : at + Q]
        row = fill(part, at, len(part))
    assert row is not None
    return row


def prefilled(reset, step, fill, Q: int, C: int, cases, tol: float, half: bool = False) -> dict:
    """Each case's ids but the last 8 as blocks, then those 8 one at a time, every row read held to GPTExt's; and the
    time to the first word on a 500-id prompt (when C holds one), as blocks and as one token at a time."""
    worst, agree, nrows = 0.0, 0, 0
    longest = []
    for _name, ids, rows, ref in cases:
        if len(ids) > C:
            continue
        want = {int(r): i for i, r in enumerate(rows)}
        n = max(1, len(ids) - 8)
        reset()
        got = {n - 1: blocks(fill, ids[:n], Q)}
        for p in range(n, len(ids)):
            got[p] = step(ids[p], p)
        for p, row in got.items():
            if p in want:
                r = ref[want[p]]
                worst = max(worst, float(np.abs(row - r).max()))
                agree += int(row.argmax() == r.argmax())
                nrows += 1
        longest.append(ids)
    res = {"max_diff": worst, "argmax_rows": f"{agree}/{nrows}", "pass": judged(worst, agree, nrows, tol, half)}
    if C >= 500 and longest:
        src = max(longest, key=len)
        prompt = (src * (500 // len(src) + 1))[:500]
        reset()
        t0 = time.perf_counter()
        blocks(fill, prompt, Q)
        res["ms_first_word_blocks"] = round(1000 * (time.perf_counter() - t0), 1)
        reset()
        t0 = time.perf_counter()
        for p, t in enumerate(prompt):
            step(t, p)
        res["ms_first_word_steps"] = round(1000 * (time.perf_counter() - t0), 1)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nothingup.kernel.device.convert")
    ap.add_argument("target", choices=sorted(UNITS))
    ap.add_argument("out")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--units", default="", help="comma-separated; default every unit the target has")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--placement", action="store_true", help="coreai: count the operations each unit placed")
    ap.add_argument("--quant", default="", choices=["", "wo8", "wi8", "wo4"],
                    help="litert: also write and read an 8-bit build (wo8 weights only; wi8 weights and on-the-fly activations)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    desc = json.loads((out / "device.json").read_text())
    hull = Hull(desc, load_weights(str(Path(desc["checkpoint"]) / "model.safetensors"))).eval()
    name = f"{desc['name']}-w{hull.T}-c{'-'.join(map(str, hull.contexts))}"
    path = out / (f"{name}.aimodel" if a.target == "coreai" else f"{name}.tflite")
    t0 = time.perf_counter()
    with torch.no_grad():
        (to_coreai if a.target == "coreai" else to_litert)(hull, path)
    if a.quant:
        if a.target != "litert":
            raise SystemExit("--quant is for litert; Core AI's reduced build is --precision fp16")
        path = quantize_litert(path, a.quant)
        hull.desc["precision"] = a.quant  # read against the reduced-build pass mark, not the float tolerance
    size = sum(f.stat().st_size for f in path.rglob("*")) if path.is_dir() else path.stat().st_size
    report = {"target": a.target, "file": path.name, "bytes": size, "contexts": hull.contexts,
              "precision": desc.get("precision", "fp32"),
              "convert_seconds": round(time.perf_counter() - t0, 1), "tol": a.tol, "readings": []}
    print(f"{a.target}: converted in {report['convert_seconds']}s -> {path} ({size / 1e6:.1f} MB)", flush=True)
    ok = True
    if a.verify:
        cases = _cases(out)
        units = a.units.split(",") if a.units else list(UNITS[a.target])
        if "neural_engine" in units and os.environ.get(NEURAL_ENGINE_OK) != "1":
            raise SystemExit(f"the Neural Engine is not read on this machine unless {NEURAL_ENGINE_OK}=1: loading these "
                             "models onto it panicked the kernel twice on 26 November")
        for unit in units:
            t1 = time.perf_counter()
            try:
                run = (CoreAIRunner(path, unit, hull, a.placement) if a.target == "coreai"
                       else LiteRTRunner(path, unit, hull))
                r = {"unit": unit, "load_seconds": round(time.perf_counter() - t1, 2), **read(run, hull, cases, a.tol)}
                placement = getattr(run, "placement", None)
                if placement is not None:
                    r["placement"] = placement
                fully_acc = getattr(run, "fully_accelerated", None)
                if fully_acc is not None:
                    r["fully_accelerated"] = fully_acc
            except Exception as e:  # noqa: BLE001 (a unit this machine cannot load is a reading, not a crash)
                r = {"unit": unit, "pass": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            r["gate"] = unit == "cpu"
            ok = ok and (r["pass"] or not r["gate"])
            report["readings"].append(r)
            tag = "" if r["gate"] else " (not gated)"
            if "error" in r:
                print(f"  {unit:13s} {r['error']}{tag}", flush=True)
                continue
            if r.get("placement") is not None:
                print(f"  {unit:13s} placement    {r['placement']}", flush=True)
            if r.get("held_text"):
                h = r["held_text"]
                print(f"  {unit:13s} held text    loss {h['loss']:.4f} against GPTExt's {h['gptext_loss']:.4f} "
                      f"({h['delta']:+.4f})  {'pass' if h['pass'] else 'FAIL'}{tag}", flush=True)
            w = r["window"]
            if w:
                print(f"  {unit:13s} window       {w['max_diff']:.2e}  argmax {w['argmax_rows']}  {w['ms']:7.2f} ms a window  "
                      f"{'pass' if w['pass'] else 'FAIL'}{tag}", flush=True)
            for C, d in r["decode"].items():
                g = f" ({d['ms_graph']:.2f} in the graph)" if d.get("ms_graph") is not None else ""
                print(f"  {unit:13s} decode {C:>5s}  {d['max_diff']:.2e}  {d['ms_token']:7.2f} ms a token{g}  argmax "
                      f"{d['argmax_rows']}, {d['cases']} cases to {d['longest']}  {'pass' if d['pass'] else 'FAIL'}{tag}",
                      flush=True)
            for C, d in r["prefill"].items():
                fw = (f"  500-id prompt to its first word: {d['ms_first_word_blocks']:.0f} ms in blocks of {hull.Q}, "
                      f"{d['ms_first_word_steps']:.0f} ms a token at a time" if "ms_first_word_blocks" in d else "")
                print(f"  {unit:13s} prefill {C:>4s}  {d['max_diff']:.2e}  argmax {d['argmax_rows']}"
                      f"{fw}  {'pass' if d['pass'] else 'FAIL'}{tag}", flush=True)
    report["pass"] = ok
    (out / f"report-{a.target}.json").write_text(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
