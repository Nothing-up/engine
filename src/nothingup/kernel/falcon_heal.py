"""The 21m Falcon cut, healed by copying Falcon-H1-Tiny-R-90M's next-token distributions, then read (20 November)

The reasoner's arm A (ships/plans/21m-reasoner-arms-2026-11-20.md §2), the torch half that runs on a hired box as the
errand `falcon-heal`. The cut (`thorp.falcon_cut`) and the teacher share Falcon's 32,768-piece tokeniser, so the heal
is the full distillation the tokenisers of our own ships never allowed: KL from the teacher's distribution to the
student's at every position (`--alpha` of the loss; the rest is the ordinary cross-entropy), on reasoning text:

- OpenMathReasoning's chain-of-thought solutions (nvidia/OpenMathReasoning, CC BY 4.0), streamed;
- the teacher's own kept solutions (`--traces`, the r90-traces errand's kept.jsonl), the share `--trace-share`.

Time-boxed (`--hours`, a cosine schedule fitted to it). A held-out reading every `--every` steps (nats a piece, student
and teacher on the same windows), the model saved at the end, then the readings the plan's bar asks for, for the
student and the teacher both:

- ARC-Easy and ARC-Challenge through lm-evaluation-harness (log-likelihood);
- 100 held-out word problems, the student allowed to think (`--probe`), right when every gold number is in its answer.

Writes under `--out`: progress.jsonl, model/ (Hugging Face), results/<who>.json, summary.json.

    python -m thorp.falcon_heal --student data/compact/falcon-r-21m-cut --out data/errands/<name> --hours 6 \\
        --traces data/errands/r90-traces-v1/kept.jsonl --probe ships/lists/r90-probe-v1.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

TEACHER = "tiiuae/Falcon-H1-Tiny-R-90M"


def trace_text(k: dict) -> str:
    return f"{k['question']}\n<think>\n{k['thinking']}\n</think>\n{k['answer']}"


def stream_texts(traces: list[dict], share: float, seed: int = 1):
    """An endless stream of training documents: OpenMathReasoning's solutions, a share of them the teacher's own."""
    rng = random.Random(seed)
    try:  # on a box: the dataset, streamed
        from datasets import load_dataset

        rows = iter(load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True).shuffle(seed=seed, buffer_size=2000))
        omr = (f"{r['problem']}\n<think>\n{r['generated_solution']}" for r in rows)
    except ImportError:  # a rehearsal on the Mac: the library's own OpenMathReasoning volumes
        from nothingup.kernel import paths

        vols = sorted(paths.texts_dir("openmathreasoning").glob("openmathreasoning-*.txt"))
        text = vols[seed % len(vols)].read_text(encoding="utf-8", errors="replace")
        omr = (text[i : i + 4000] for i in range(0, len(text), 4000))
    while True:
        if traces and rng.random() < share:
            yield trace_text(rng.choice(traces))
        else:
            yield next(omr)


def batches(tok, docs, length: int, rows: int):
    """Documents packed into rows of `length` pieces, an end-of-text between them."""
    import torch

    buf: list[int] = []
    eos = tok.eos_token_id
    while True:
        while len(buf) < length * rows:
            buf += tok(next(docs), add_special_tokens=False)["input_ids"] + [eos]
        x = torch.tensor(buf[: length * rows]).view(rows, length)
        buf = buf[length * rows :]
        yield x


def held_ce(model, x, bs: int = 8) -> float:
    import torch

    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            b = x[i : i + bs]
            lg = model(b).logits[:, :-1].float()
            tot += float(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), reduction="sum"))
            n += b[:, 1:].numel()
    return tot / n


def probe(model, tok, problems: list[dict], max_new: int = 768, bs: int = 32) -> dict:
    """The word-problem probe: thinking allowed; right when every gold number is in the answer (first \\boxed{}, else
    what follows </think>, else the whole reply)."""
    import torch

    from nothingup.kernel import protocols

    _tt = protocols.require_hook("teacher_traces_mod")()
    ASK, nums, split = _tt.ASK, _tt.nums, _tt.split

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    right, by = 0, {}
    for i in range(0, len(problems), bs):
        part = problems[i : i + bs]
        prompts = [tok.apply_chat_template([{"role": "user", "content": r["question"] + ASK}], add_generation_prompt=True,
                                           tokenize=False) for r in part]  # fmt: skip
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, text in zip(part, tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True), strict=True):
            got = split(text)
            ok = nums(r["gold"]) <= nums(got[1] if got else text) and bool(nums(r["gold"]))
            right += ok
            by.setdefault(r.get("kind", "?"), []).append(int(ok))
    return {"n": len(problems), "right": right / max(1, len(problems)),
            "by_kind": {k: sum(v) / len(v) for k, v in by.items()}}  # fmt: skip


def lm_eval(path: str, out: Path, who: str, limit: int | None = None) -> dict:
    import lm_eval

    res = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={path},dtype=bfloat16",
                                  tasks=["arc_easy", "arc_challenge"], batch_size=32, limit=limit)  # fmt: skip
    keep = {"results": res.get("results"), "n-samples": res.get("n-samples"), "versions": res.get("versions")}
    (out / "results").mkdir(exist_ok=True)
    (out / "results" / f"{who}.json").write_text(json.dumps(keep, indent=1, default=str))
    return {t: (res["results"][t].get("acc,none"), res["results"][t].get("acc_norm,none")) for t in res["results"]}


def main(argv=None) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--traces", default="")
    ap.add_argument("--trace-share", type=float, default=0.3)
    ap.add_argument("--probe", default="")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4, help="rows a micro-batch (the gradient is accumulated over them)")
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--rehearse", action="store_true", help="a few steps, a few probe problems, no harness")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prog = (out / "progress.jsonl").open("a")

    def note(**k):
        prog.write(json.dumps({"at": time.strftime("%H:%M:%S"), **k}) + "\n")
        prog.flush()
        print(json.dumps(k), flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.student)
    from typing import Any

    student: Any = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.float32)
    student = student.to(dev)
    teacher: Any = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=dt)
    teacher = teacher.to(dev).eval()
    traces = [json.loads(x) for x in Path(a.traces).read_text().splitlines() if x.strip()] if a.traces else []
    note(event="start", device=dev, student_params=sum(p.numel() for p in student.parameters()), traces=len(traces),
         args=vars(a))  # fmt: skip
    docs = stream_texts(traces, a.trace_share)
    held = next(batches(tok, stream_texts(traces, a.trace_share, seed=99), a.length, 32 if not a.rehearse else 4))
    held = held.to(dev)
    note(event="held", student=held_ce(student, held), teacher=held_ce(teacher, held))
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    t0, step = time.time(), 0
    budget = a.hours * 3600 if not a.rehearse else 60
    for x in batches(tok, docs, a.length, a.rows):
        frac = (time.time() - t0) / budget
        if frac >= 1 or (a.rehearse and step >= 5):
            break
        lr = a.lr * (min(1.0, step / 200) if step < 200 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x = x.to(dev)
        # micro-batches of `--micro` rows, the gradient accumulated (20 November: 16 rows x 1,024 x 32,768 logits in
        # float32, student and teacher, ran a 32 GB RTX 5090 out of memory on the first step)
        opt.zero_grad(set_to_none=True)
        chunks = x.split(a.micro)
        loss_v = kl_v = ce_v = 0.0
        for xc in chunks:
            with torch.autocast(device_type=dev, dtype=dt, enabled=dev == "cuda"):
                s_logits = student(xc).logits[:, :-1].float()
                with torch.no_grad():
                    t_logits = teacher(xc).logits[:, :-1].float()
            ce = torch.nn.functional.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), xc[:, 1:].reshape(-1))
            t_lp = torch.log_softmax(t_logits, dim=-1)
            del t_logits
            kl = (t_lp.exp() * (t_lp - torch.log_softmax(s_logits, dim=-1))).sum(-1).mean()
            loss = (a.alpha * kl + (1 - a.alpha) * ce) / len(chunks)
            loss.backward()
            loss_v, kl_v, ce_v = loss_v + float(loss), kl_v + float(kl) / len(chunks), ce_v + float(ce) / len(chunks)
            del s_logits, t_lp, loss
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 25 == 0:
            note(event="step", step=step, loss=loss_v, kl=kl_v, ce=ce_v, lr=lr,
                 minutes=round((time.time() - t0) / 60, 1))  # fmt: skip
        if step % a.every == 0:
            student.eval()
            note(event="held", step=step, student=held_ce(student, held))
            student.train()
    student.eval()
    (out / "model").mkdir(exist_ok=True)
    student.save_pretrained(out / "model")
    tok.save_pretrained(out / "model")
    summary = {"steps": step, "minutes": round((time.time() - t0) / 60, 1),
               "held_out_nats": {"student": held_ce(student, held), "teacher": held_ce(teacher, held)}}  # fmt: skip
    note(event="healed", **summary)
    if a.probe:
        problems = [json.loads(x) for x in Path(a.probe).read_text().splitlines() if x.strip()]
        problems = problems[:4] if a.rehearse else problems
        summary["probe"] = {"student": probe(student, tok, problems, max_new=128 if a.rehearse else 768),
                            "teacher": probe(teacher, tok, problems, max_new=128 if a.rehearse else 768)}  # fmt: skip
        note(event="probe", **summary["probe"])
    if not a.rehearse:
        summary["arc"] = {"student": lm_eval(str(out / "model"), out, "student"), "teacher": lm_eval(TEACHER, out, "teacher")}
        note(event="arc", **summary["arc"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    note(event="end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
