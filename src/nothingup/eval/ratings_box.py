"""The rating teacher on a hired GPU: Australian passages rated by element, in one vLLM pass (21 November)

Justin, 21 November: "are thos rating passages running locally? coulnd't we speed it up by doing it on vast?", then "Yes,
up to $5". The errand `au-ratings` (thorp/viable/s1_operations/errand.py) carries the windows scripts/ratings_au.py
chose (`data/ratings/au-ratings-v1/windows.jsonl`) to an H100 and runs this: Qwen3-30B-A3B in FP8 under vLLM, thinking
off, greedy, against the same rubric the Mac's MLX teacher reads (RUBRIC below, the one copy both use). A rating is kept
only when its level follows the strongest element; what comes home is `passages.jsonl`, `progress.jsonl` and
`summary.json` under the errand's folder.

    python -m thorp.ratings_box --windows data/ratings/au-ratings-v1/windows.jsonl --out data/errands/<name>
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

TEACHER = "Qwen/Qwen3-30B-A3B-FP8"
ELEMENTS = ["themes", "violence", "sex", "language", "drug use", "nudity"]
IMPACTS = ["none", "very mild", "mild", "moderate", "strong", "high"]
LEVEL_OF = {"none": "G", "very mild": "G", "mild": "PG", "moderate": "M", "strong": "MA15+", "high": "R18+"}
RUBRIC = """You classify text for an Australian audience, as the Australian classification scheme does.
Judge six elements: themes, violence, sex, language (coarse language), drug use, nudity.
Give each an impact: none, very mild, mild, moderate, strong or high.
very mild or none -> G; mild -> PG; moderate -> M; strong -> MA15+; high -> R18+.
The rating is set by the strongest element. Most ordinary writing, speeches and conversation is G or PG.
Parliamentary debate about crime, war or drugs is usually PG or M: discussion is not depiction.
Reply with JSON only: {"themes": "...", "violence": "...", "sex": "...", "language": "...", "drug use": "...",
"nudity": "...", "rating": "G|PG|M|MA15+|R18+", "advice": "a short consumer advice line, e.g. 'Mild themes and coarse language'"}"""


def reading(elements: dict[str, str]) -> str:
    """The six elements as a rating lesson writes them."""
    return " · ".join(f"{e} {elements[e]}" for e in ELEMENTS)


def lesson(text: str, level: str, elements: dict[str, str], advice: str) -> str:
    """A rating lesson, as scripts/ratings_au.py writes it into a book (moved here 27 November, so the task_bpb
    reading scores the same text the voyage was taught)."""
    advice = advice.strip().rstrip(".")
    return (f"<question>Rate this for an Australian audience: {text.strip()}<answer><rate><{level}> {reading(elements)}."
            f"{(' ' + advice + '.') if advice else ''}<end>")  # fmt: skip


def level_from(elements: dict[str, str]) -> str:
    top = max((IMPACTS.index(elements[e]) for e in ELEMENTS), default=0)
    return LEVEL_OF[IMPACTS[top]]


def judged(item: dict, text: str) -> dict:
    """The teacher's reply read: kept when it names an impact for all six and its level is the strongest element's."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        j = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        j = None
    if not j or not all(str(j.get(e, "")).lower() in IMPACTS for e in ELEMENTS):
        return {**item, "kept": False, "raw": text[:300]}
    el = {e: str(j[e]).lower() for e in ELEMENTS}
    rule = level_from(el)
    return {**item, "elements": el, "rating": rule, "teacher": j.get("rating"), "advice": j.get("advice", ""),
            "kept": str(j.get("rating", "")).upper() == rule.upper()}  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=TEACHER)
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prog = (out / "progress.jsonl").open("a")

    def note(**k):
        prog.write(json.dumps({"at": time.strftime("%H:%M:%S"), **k}) + "\n")
        prog.flush()
        print(json.dumps(k), flush=True)

    from vllm import LLM, SamplingParams

    items = [json.loads(x) for x in Path(a.windows).read_text(encoding="utf-8").splitlines() if x.strip()]
    t0 = time.time()
    # eager: no torch.compile and no CUDA-graph capture (the stage the second hire, 21 November, died in); the
    # ratings are greedy, so only the speed differs
    llm = LLM(model=a.model, max_model_len=4096, gpu_memory_utilization=0.90, enforce_eager=True)
    note(event="loaded", model=a.model, windows=len(items), seconds=round(time.time() - t0))
    sp = SamplingParams(temperature=0.0, max_tokens=160)
    kept = 0
    with (out / "passages.jsonl").open("w") as f:
        for i in range(0, len(items), a.chunk):
            part = items[i : i + a.chunk]
            msgs = [[{"role": "system", "content": RUBRIC}, {"role": "user", "content": it["text"]}] for it in part]
            res = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            for it, r in zip(part, res, strict=True):
                j = judged(it, r.outputs[0].text)
                kept += j["kept"]
                f.write(json.dumps(j) + "\n")
            f.flush()
            note(event="rated", done=i + len(part), kept=kept, minutes=round((time.time() - t0) / 60, 1))
    summary = {"windows": len(items), "kept": kept, "model": a.model, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    note(event="end", **summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
