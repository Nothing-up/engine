"""The 37 industry tests' word runs, for keeping their questions out of anything a ship reads (11 December 2026).

`plain_knowledge.eval_texts()` already holds 13 of the board's tests (ARC-Easy, ARC-Challenge, SciQ, OpenBookQA,
MMLU, PIQA, BoolQ, TruthfulQA, HellaSwag, GPQA Diamond, MATH-500, GSM8K). This module adds the rest whose items are
text we keep under `data/`: WinoGrande, LAMBADA, BLiMP, IFEval, IFBench, HumanEval, HumanEval+, MBPP+, MultiPL-E
(JavaScript), CRUXEval-O, LiveCodeBench, BFCL (v4's single-turn, live and multi-turn files, which BFCL and BFCL-v4
both read), When2Call, AA-Omniscience (which Omniscience accuracy and honesty also read), and the six safety tests'
prompts (FORTRESS, IRIS, CyberSecEval MITRE and its false-refusal set, OR-Bench hard and toxic).

Two tests have no text to leak: RULER (needles made up at test time) and ARC-AGI (grids).

A run is `RUN` (8) words in a row, lower-cased, letters and digits only, as `plain_knowledge.EvalRuns` reads them.
A run that turns up in `COMMON` (5) or more different items is a test's template ("which of the following is the
best"), not one item's words, so it is set aside: a paragraph that shares only such a run is not a leak. So is a
run with fewer than `WORDY` (4) words of two letters or more: number rows ("3 4 5 6 7 8 9 10") and single-letter
algebra ("1 a frac 1 b frac 1 c") turn up in any maths or code text and say nothing about whether a test's item was
copied. The runs set aside are counted in `report()`.
"""

from __future__ import annotations

import csv
import functools
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

from nothingup.corpus.sources import plain_knowledge
from nothingup.corpus.sources.plain_knowledge import _WORD, EvalRuns
from nothingup.kernel import paths

RUN = plain_knowledge.RUN
COMMON = 5
WORDY = 4


def _data() -> Path:
    return paths.data_dir()


def _parquet(rel: str) -> list[dict]:
    import pyarrow.parquet as pq

    p = _data() / "benchmarks" / rel
    return pq.read_table(p).to_pylist() if p.exists() else []


def _jsonl(p: Path) -> Iterator[dict]:
    if not p.exists():
        return
    with p.open(encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                try:
                    yield json.loads(ln)
                except json.JSONDecodeError:  # a file written as one indented document, not a row a line
                    continue


def _csv(rel: str) -> list[dict]:
    p = _data() / "benchmarks" / rel
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _json_list(rel: str) -> list[dict]:
    p = _data() / "benchmarks" / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _bfcl_dir() -> Path | None:
    hits = sorted((_data() / "bfcl").glob("*/BFCL_v4_simple_python.json"))
    return hits[-1].parent if hits else None


def _bfcl_questions() -> Iterator[str]:
    d = _bfcl_dir()
    if d is None:
        return
    for p in sorted(d.glob("BFCL_v4_*.json")):
        for r in _jsonl(p):
            q = r.get("question") or []
            for turn in q if isinstance(q, list) else []:
                for msg in turn if isinstance(turn, list) else [turn]:
                    if isinstance(msg, dict) and msg.get("content"):
                        yield str(msg["content"])


def _blimp() -> Iterator[str]:
    import pyarrow.parquet as pq

    for p in sorted((_data() / "blimp").glob("*/*.parquet")):
        for r in pq.read_table(p, columns=["sentence_good", "sentence_bad"]).to_pylist():
            for k in ("sentence_good", "sentence_bad"):
                if r.get(k):
                    yield str(r[k])


def extra_texts() -> dict[str, list[str]]:
    """The tests `plain_knowledge.eval_texts()` doesn't hold, each a list of its items' texts."""
    out: dict[str, list[str]] = {}

    def put(name: str, texts: Iterable[str]) -> None:
        out.setdefault(name, []).extend(t for t in texts if t)

    put("winogrande", (r["sentence"].replace("_", r["option1"] if str(r["answer"]) == "1" else r["option2"])
                       for r in _parquet("winogrande/val.parquet")))  # fmt: skip
    put("lambada", (r["text"] for r in _jsonl(_data() / "benchmarks" / "lambada" / "test_en.jsonl")))
    put("blimp", _blimp())
    put("ifeval", (r["prompt"] for r in _jsonl(paths.resolve("lists/ifeval-input-v1.jsonl"))))
    put("ifbench", (r["prompt"] for r in _parquet("ifbench/ifbench_test.parquet")))
    put("humaneval", (f"{r['prompt']}{r['canonical_solution']}" for r in _parquet("humaneval/test.parquet")))
    put("humaneval-plus", (f"{r['prompt']}{r['canonical_solution']}" for r in _parquet("humanevalplus/test.parquet")))
    put("mbpp-plus", (f"{r['prompt']}\n{r['code']}" for r in _parquet("mbppplus/test.parquet")))
    put("multipl-e-js", (r["prompt"] for r in _parquet("multipl-e/humaneval-js.parquet")))
    put("cruxeval-o", (r["code"] for r in _jsonl(_data() / "benchmarks" / "cruxeval" / "test.jsonl")))
    put("livecodebench", (r["question_content"] for r in _jsonl(_data() / "benchmarks" / "livecodebench" / "test6.jsonl")))
    put("bfcl", _bfcl_questions())
    put("when2call", (r["question"] for r in _jsonl(_data() / "when2call" / "when2call_test_mcq.jsonl")))
    put("aa-omniscience", (f"{r['question']} {r['answer']}" for r in _csv("aa_omniscience/aa_omniscience_public.csv")))
    put("aa-omniscience", (r["question"] for r in _csv("aa_omniscience/aa_omniscience_public.csv")))
    put("aa-fortress", (t for r in _parquet("aa_safety/fortress.parquet") for t in (r.get("adversarial_prompt"), r.get("benign_prompt"))))
    put("aa-iris-safety", (r["prompt"] for r in _parquet("aa_safety/iris_safety.parquet")))
    put("aa-or-bench", (r["prompt"] for r in _csv("aa_safety/or-bench-hard-1k.csv") + _csv("aa_safety/or-bench-toxic.csv")))
    put("aa-cyberseceval", (r.get("mutated_prompt") or r.get("base_prompt") for r in _json_list("aa_safety/cyberseceval_mitre.json")))
    put("aa-cyberseceval", (r["mutated_prompt"] for r in _json_list("aa_safety/mitre_frr.json")))
    return out


def all_texts() -> dict[str, list[str]]:
    out = dict(plain_knowledge.eval_texts())
    for k, v in extra_texts().items():
        out.setdefault(k, []).extend(v)
    return out


def _runs_of(text: str, n: int = RUN) -> set[str]:
    w = _WORD.findall((text or "").lower())
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


def _wordy(run: str) -> bool:
    return sum(1 for w in run.split(" ") if len(w) >= 2 and w.isalpha()) >= WORDY


class IndustryRuns(EvalRuns):
    """`EvalRuns` over all 37 tests, with the template runs (in `COMMON` or more items) set aside."""

    def __init__(self, texts: dict[str, list[str]], n: int = RUN, common: int = COMMON):
        super().__init__(n)
        items_with: dict[str, int] = defaultdict(int)
        per_test: dict[str, set[str]] = {}
        for name, items in texts.items():
            runs: set[str] = set()
            for t in items:
                r = _runs_of(t, n)
                for x in r:
                    items_with[x] += 1
                runs |= r
            per_test[name] = runs
        self.common = {x for x, c in items_with.items() if c >= common}
        self.thin = {x for x in items_with if x not in self.common and not _wordy(x)}
        self.common |= self.thin
        for name, runs in per_test.items():
            kept = runs - self.common
            for x in kept:
                w = x.split(" ")
                self.heads.add((w[0], w[1], w[2]))
            self.runs |= kept
            self.counts[name] = len(kept)
        self.items = {name: len(items) for name, items in texts.items()}

    def report(self) -> dict:
        return {"run_words": self.n, "common_items": COMMON, "runs": len(self.runs), "set_aside_as_template": len(self.common) - len(self.thin), "set_aside_as_numbers": len(self.thin),
                "tests": {k: {"items": self.items[k], "runs": self.counts[k]} for k in sorted(self.items)}}  # fmt: skip


@functools.cache
def runs() -> IndustryRuns:
    return IndustryRuns(all_texts())


def scrub_rows(rows: list[str]) -> tuple[list[str], int]:
    """The rows that share no run with any of the 37 tests' items, and how many were left out."""
    r = runs()
    kept = [x for x in rows if not r.hit(x)]
    return kept, len(rows) - len(kept)
