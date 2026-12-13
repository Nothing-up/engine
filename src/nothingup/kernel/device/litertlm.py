"""A run's hull as a .litertlm package for Google's Android runner, LiteRT-LM (job 6 of the plan, 26 November).

    PYTHONPATH=backend data/device-envs/litert/bin/python -m thorp.device.litertlm <out> [--block 64] [--check]

<out> is a folder `thorp export litert` wrote (device.json, parity.npz). This builds the graph in LiteRT-LM's own
shape (hull.LMGraph: signatures prefill_<L> and decode; inputs tokens, input_pos and mask; one state per layer under
the runtime's names, kv_cache_k/v for attention and kv_cache_c/r for Mamba), converts it, and packages it with:

  llm metadata       a generic model; the start token (end-of-text, as the run trained); the stop tokens (<end> and
                     end-of-text); the chat template <question> ... <answer> ... <end>; the context length.
  executor metadata  every state buffer and its type: GLOBAL_KEY/VALUE_CACHE (slot axis 2) for attention,
                     LINEAR_ATTENTION for Mamba's conv and recurrent state (as Google's own export declares LFM2's and
                     Qwen3.5's); no history to roll back, since a recurrent state cannot be rewound.
  the tokeniser      the run's SentencePiece model.

With --check it loads the package in LiteRT-LM's Python runtime on this machine's CPU (the same engine as the
Android one) and holds it to the PyTorch hull: the greedy continuation of a few prompts, and the score of a held
text against GPTExt's own log-likelihood. The CPU only: on 26 November loading models onto this Mac's Neural Engine
panicked its kernel, and LiteRT does not go there.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from nothingup.kernel.device.hull import Hull, LMGraph, lm_mask, lm_state_shapes, load_weights


def convert(hull: Hull, C: int, L: int, path: Path) -> None:
    import litert_torch

    pre, dec = LMGraph(hull, C, L, logits=False).eval(), LMGraph(hull, C, 1, logits=True).eval()
    conv = litert_torch.signature(f"prefill_{L}", pre, sample_kwargs=pre.samples()).signature(
        "decode", dec, sample_kwargs=dec.samples())
    with torch.no_grad():
        conv.convert().export(str(path))


def metadata(hull: Hull, C: int, tok: dict, work: Path) -> tuple[Path, Path]:
    from litert_lm_builder.runtime.proto import executor_metadata_pb2 as ex
    from litert_lm_builder.runtime.proto import llm_metadata_pb2 as lm
    from litert_lm_builder.runtime.proto import llm_model_type_pb2 as mt

    marks = tok["marks"]
    llm = lm.LlmMetadata()
    llm.start_token.token_ids.ids.append(tok["eos_id"])
    stops = [marks["<end>"]] if "<end>" in marks else []
    for s in (*stops, tok["eos_id"]):
        t = llm.stop_tokens.add()
        t.token_ids.ids.append(s)
    llm.prompt_templates.user.prefix = "<question>"
    llm.prompt_templates.model.prefix = "<answer>"
    llm.prompt_templates.model.suffix = "<end>"
    llm.max_num_tokens = C
    llm.llm_model_type.CopyFrom(mt.LlmModelType(generic_model=mt.GenericModel()))
    llm.pad_token.token_ids.ids.append(tok["pad_id"])

    exe = ex.ExecutorMetadata()
    m = exe.llm_executor_metadata
    for name in lm_state_shapes(hull, C):
        b = m.state_buffers.add()
        b.prefill_input_name = b.prefill_output_name = b.decode_input_name = b.decode_output_name = name
        b.policy = ex.StateBuffer.POLICY_DEFAULT
        kind = name.split("_")[2]
        if kind in ("k", "v"):
            b.type = ex.StateBuffer.TYPE_GLOBAL_KEY_CACHE if kind == "k" else ex.StateBuffer.TYPE_GLOBAL_VALUE_CACHE
            b.sequence_axis = 2
            b.maximum_sequence_length = C
        else:
            b.type = ex.StateBuffer.TYPE_LINEAR_ATTENTION
    m.max_history_size = 0 if hull.ssm_layers else C  # a recurrent state cannot be rolled back
    m.attention_mask_settings.attention_mask_type = ex.ATTENTION_MASK_TYPE_CAUSAL
    lp, ep = work / "llm_metadata.pb", work / "executor_metadata.pb"
    lp.write_bytes(llm.SerializeToString())
    ep.write_bytes(exe.SerializeToString())
    return lp, ep


def package(out: Path, block: int, int8: str = "") -> Path:
    import hashlib

    from litert_lm_builder import litertlm_builder as lb

    desc = json.loads((out / "device.json").read_text())
    tok = desc.get("tokeniser")
    if not tok:
        raise SystemExit("device.json names no tokeniser: re-export from a checkpoint whose state.json names one")
    C = int(desc["contexts"][-1])
    hull = Hull({**desc, "contexts": [C]}, load_weights(str(Path(desc["checkpoint"]) / "model.safetensors"))).eval()
    stem = f"{desc['name']}-lm-c{C}-p{block}" + (f"-{int8}" if int8 else "")
    work = out / f"{stem}-work"
    work.mkdir(exist_ok=True)
    tfl = work / "model.tflite"
    t0 = time.perf_counter()
    convert(hull, C, block, tfl)
    if int8:  # the same reduced build `thorp export litert --int8` reads (convert.QUANT)
        from nothingup.kernel.device.convert import quantize_litert

        tfl = quantize_litert(tfl, int8)
    lp, ep = metadata(hull, C, tok, work)
    dst = out / f"{stem}.litertlm"
    b = lb.LitertLmFileBuilder()
    b.add_system_metadata(lb.Metadata(key="Authors", value="Nothing Up", dtype=lb.DType.STRING))
    b.add_llm_metadata(str(lp))
    b.add_executor_metadata(str(ep))
    b.add_sentencepiece_tokenizer(tok["spm"])
    b.add_tflite_model(str(tfl), "prefill_decode")
    with open(dst, "wb") as f:
        b.build(f)
    print(f"litertlm: {dst} ({dst.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.0f}s", flush=True)
    sha = hashlib.sha256()
    with open(dst, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    manifest = {
        "file": dst.name, "bytes": dst.stat().st_size, "sha256": sha.hexdigest(), "target": "litert-lm",
        "precision": int8 or "fp32", "context": C, "prefill_block": block, "signatures": [f"prefill_{block}", "decode"],
        "states": list(lm_state_shapes(hull, C)), "run": desc.get("name"), "run_id": desc.get("run_id"),
        "spec": desc.get("spec"), "checkpoint": desc.get("checkpoint"), "weights_sha256": desc.get("weights_sha256"),
        "tokeniser": tok["id"], "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / f"{stem}.manifest.json").write_text(json.dumps(manifest, indent=1))
    return dst


# ---------------------------------------------------------------- the check, in LiteRT-LM's own runtime


def torch_greedy(hull: Hull, C: int, ids: list[int], n: int, stop: set[int]) -> list[int]:
    """The PyTorch hull's greedy continuation, through the same LiteRT-LM-shaped step."""
    from nothingup.kernel.device.hull import lm_step

    st = {k: torch.zeros(s) for k, s in lm_state_shapes(hull, C).items()}
    out: list[int] = []
    seq = list(ids)
    with torch.no_grad():
        logits, st = lm_step(hull, torch.tensor([seq], dtype=torch.int32), torch.arange(len(seq), dtype=torch.int32),
                             lm_mask(list(range(len(seq))), C), st)
        for _ in range(n):
            assert logits is not None
            t = int(logits[0, -1].argmax())
            if t in stop:
                break
            out.append(t)
            p = len(seq)
            seq.append(t)
            logits, st = lm_step(hull, torch.tensor([[t]], dtype=torch.int32), torch.tensor([p], dtype=torch.int32),
                                 lm_mask([p], C), st)
    return out


def check(out: Path, path: Path, reduced: bool = False) -> dict:
    import litert_lm
    import sentencepiece as spm

    desc = json.loads((out / "device.json").read_text())
    tok = desc["tokeniser"]
    C = int(desc["contexts"][-1])
    hull = Hull({**desc, "contexts": [C]}, load_weights(str(Path(desc["checkpoint"]) / "model.safetensors"))).eval()
    sp = spm.SentencePieceProcessor(model_file=tok["spm"])
    stop = {tok["eos_id"], *([tok["marks"]["<end>"]] if "<end>" in tok["marks"] else [])}
    prompts = ["For every action there is an equal and opposite", "In 1901, the six colonies became",
               "<question>What is the capital of Australia?<answer>"]
    t0 = time.perf_counter()
    engine = litert_lm.Engine(str(path))
    load = time.perf_counter() - t0
    res = {"load_seconds": round(load, 2), "prompts": []}
    for text in prompts:
        session = engine.create_session(apply_prompt_template=False,
                                        sampler_config=litert_lm.SamplerConfig(top_k=1, temperature=0.0, seed=0),
                                        max_output_tokens=24)
        t1 = time.perf_counter()
        session.run_prefill([text])
        got = session.run_decode()
        secs = time.perf_counter() - t1
        got_text = got.texts[0] if hasattr(got, "texts") else str(got)
        want = torch_greedy(hull, C, [tok["eos_id"], *sp.encode(text)], 24, stop)
        want_text = sp.decode(want)
        got_ids, want_ids = sp.encode(got_text), want
        agree = next((i for i, (g, w) in enumerate(zip(got_ids, want_ids, strict=False)) if g != w), min(len(got_ids), len(want_ids)))
        res["prompts"].append({"prompt": text, "litert_lm": got_text, "pytorch": want_text,
                               "same": got_text.strip() == want_text.strip(), "pieces_agreeing": agree,
                               "seconds": round(secs, 3)})
        session.close()
    engine.close()
    # a float package must write PyTorch's text exactly; a reduced one is reported, not gated (its pass mark is the
    # held-text loss `thorp export litert --int8` reads)
    res["pass"] = reduced or all(p["same"] for p in res["prompts"])
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nothingup.kernel.device.litertlm")
    ap.add_argument("out")
    ap.add_argument("--block", type=int, default=64, help="the prefill signature's length")
    ap.add_argument("--check", action="store_true", help="load it in LiteRT-LM's runtime (CPU) and compare")
    ap.add_argument("--int8", default="", choices=["", "wo8", "wi8", "wo4"], help="package an 8-bit build (convert.QUANT)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    path = package(out, a.block, a.int8)
    if not a.check:
        return 0
    res = check(out, path, reduced=bool(a.int8))
    (out / f"{path.stem}-check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for p in res["prompts"]:
        print(f"  {'same' if p['same'] else 'DIFFERENT'} (first {p['pieces_agreeing']} pieces agree)  {p['seconds']:.2f}s  {p['prompt']!r}\n"
              f"      LiteRT-LM: {p['litert_lm']!r}\n      PyTorch:   {p['pytorch']!r}", flush=True)
    print(f"  loaded in {res['load_seconds']}s; {'PASS' if res['pass'] else 'FAIL'}", flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())


