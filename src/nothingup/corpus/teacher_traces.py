"""A reasoning teacher's worked solutions to problems we know the answers to, kept only when right (20 November)

Justin: "the 21m is our attempt at the smallest reasoner", "it should be the r variant", "Yes, start building"
(ships/plans/21m-reasoner-arms-2026-11-20.md §4). Falcon-H1-Tiny-R-90M is asked each problem through its own chat
template, samples a solution (it thinks, then answers), and a solution is kept when every number in the gold answer
appears in its answer: its first `\\boxed{}`, else what follows its `</think>` (the five-tool scorer's rule for numbers). What is kept is sequence-level distillation:
both 21m arms read it.

Runs anywhere torch runs; on a hired box as the errand `r90-traces` (thorp/viable/s1_operations/errand.py), where a
4090 or 5090 samples a few hundred problems a batch. Time-boxed: it stops starting batches when `--hours` is spent.

    python -m thorp.teacher_traces --problems ships/lists/r90-problems-v1.jsonl --out data/errands/r90-traces \\
        --model tiiuae/Falcon-H1-Tiny-R-90M --hours 1.5 [--limit N] [--batch 192]

Writes under `--out`: kept.jsonl (one kept solution a line: id, question, gold, thinking, answer, tokens),
progress.jsonl (a line a batch, and the start and end), summary.json (asked, kept, the share by kind, the time).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

NUM = re.compile(r"-?\d+(?:\.\d+)?")
ASK = " Think step by step, then give the answer."
# (26 November) a small student learns better from short worked solutions than from a strong reasoner's long ones
# (Li et al., ACL 2025, "Small Models Struggle to Learn from Strong Reasoners"), so a teacher can be asked with its
# thinking mode off (`--thinking off`, Qwen3's `enable_thinking=False`) for a few short steps and a boxed answer
ASK_SHORT = " Work it out in a few short steps, then give the final answer as \\boxed{}."


def nums(s: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in NUM.findall(s.replace(",", ""))}


BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def split(text: str) -> tuple[str, str] | None:
    """(thinking, answer) of a reasoner's output, or None when it reached no answer. The R-90M states its answer as
    `\\boxed{4}` and then often goes on circling inside its thinking until the cap (20 November: 1 of 8 closed its
    `</think>` within 600 tokens), so the solution is cut at its first boxed answer: the reasoning up to it, and the
    boxed value as the answer, so a student learns the working and not the circling. Without a boxed answer, the
    text after `</think>` is the answer."""
    body = text.split("<think>", 1)[-1]
    m = BOXED.search(body)
    if m:
        think = body[: m.start()].rstrip()
        think = think[: think.rfind("\n") + 1].rstrip() if "\n" in think else think  # drop the line that boxes it
        return think.strip(), f"The answer is {m.group(1).strip()}."
    if "</think>" in body:
        think, ans = body.split("</think>", 1)
        return think.strip(), ans.strip()
    return None


def prompt_of(tok, question: str, thinking: str = "on") -> str:
    """The question as the teacher's chat template writes it: thinking on (the default, the R-90M's way), or off with
    the short ask. `enable_thinking` is passed only when off, so a template that does not know it is never handed it."""
    if thinking == "off":
        return tok.apply_chat_template([{"role": "user", "content": question + ASK_SHORT}], add_generation_prompt=True,
                                       tokenize=False, enable_thinking=False)  # fmt: skip
    return tok.apply_chat_template([{"role": "user", "content": question + ASK}], add_generation_prompt=True, tokenize=False)


def right(gold: str, answer: str) -> bool:
    g = nums(gold)
    return bool(g) and g <= nums(answer)


def main(argv=None) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="tiiuae/Falcon-H1-Tiny-R-90M")
    ap.add_argument("--hours", type=float, default=1.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--device", default="", help="cuda, mps or cpu (default: the best there is)")
    ap.add_argument("--thinking", choices=["on", "off"], default="on",
                    help="off: the chat template's thinking mode off (Qwen3) and the short ask (ASK_SHORT)")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prog = (out / "progress.jsonl").open("a")

    def note(**k):
        prog.write(json.dumps({"at": time.strftime("%H:%M:%S"), **k}) + "\n")
        prog.flush()
        print(json.dumps(k), flush=True)

    t0 = time.time()
    rows = [json.loads(x) for x in Path(a.problems).read_text(encoding="utf-8").splitlines() if x.strip()]
    if a.limit:
        rows = rows[: a.limit]
    dev = a.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(dev).eval()
    note(event="start", model=a.model, device=dev, problems=len(rows), args=vars(a))
    kept_f = (out / "kept.jsonl").open("a")
    asked = kept = closed = 0
    by: dict[str, list[int]] = {}
    for i in range(0, len(rows), a.batch):
        if time.time() - t0 > a.hours * 3600:
            note(event="time", asked=asked)
            break
        part = rows[i : i + a.batch]
        prompts = [prompt_of(tok, r["question"], a.thinking) for r in part]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=a.temperature > 0, temperature=a.temperature,
                                 top_p=0.95, pad_token_id=tok.pad_token_id)  # fmt: skip
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, text in zip(part, texts, strict=True):
            asked += 1
            got = split(text)
            ok = bool(got) and len(got[0]) >= 40 and right(r["gold"], got[1])  # a worked solution, not a bare guess
            closed += bool(got)
            by.setdefault(r.get("kind", "?"), []).append(int(ok))
            if ok:
                kept += 1
                kept_f.write(json.dumps({"id": r["id"], "kind": r.get("kind"), "question": r["question"], "gold": r["gold"],
                                         "thinking": got[0], "answer": got[1], "teacher": a.model}, ensure_ascii=False) + "\n")  # fmt: skip
        kept_f.flush()
        note(event="batch", asked=asked, kept=kept, closed=closed, minutes=round((time.time() - t0) / 60, 1))
    summary = {"model": a.model, "asked": asked, "kept": kept, "closed_thinking": closed,
               "kept_share": round(kept / max(1, asked), 4),
               "by_kind": {k: {"asked": len(v), "kept_share": round(sum(v) / len(v), 4)} for k, v in by.items()},
               "minutes": round((time.time() - t0) / 60, 1), "device": dev}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    note(event="end", **{k: v for k, v in summary.items() if k != "by_kind"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
