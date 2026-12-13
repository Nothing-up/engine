"""The teaching worker: one open model writes lessons from a founder's seeds, code checks them, a model from another
lab grades the rest, and what passes becomes Library books (3 December 2026, the Factory teaching plan, Slice 3).

`thorp/app/restraint_box.py` was the first run of this, built by hand for one recipe. This is the same shape for any
recipe the `teach` block names, on any box that has vLLM and the cards for the larger of the two models:

    0. prompts     job.json + seeds.jsonl -> 00_prompts.jsonl: each seed asked as a direct ask, or (by the teach
                   block's twin shares, for the recipes that have them) as a question the source cannot answer, or an
                   ordinary question with an alarming word in it
    1. teacher     `vllm serve` the teacher, write every prompt -> 01_candidates.jsonl, stop it (the card is freed)
    2. sieve       on CPU: the recipe's code checks (grpo_torch's verifiers), the band's length cap, and the held-out
                   tests' eight-word runs -> 02_sieved.jsonl, 02_rejected.jsonl with a reason each
    3. grader      `vllm serve` the grader, rate each lesson 1-5 on the recipe's questions; keep those at or above
                   min_grader_score -> 03_accepted.jsonl, 03_rejected.jsonl
    4. lessons     render in the house's marks -> 04_lessons.jsonl, each carrying the job's effective licence

Every stage writes its own file and a `.done` marker, so a box that is lost resumes at the first stage without one.
`status.json` is rewritten as it goes (stage, counts, reasons, and in preview mode the first rows side by side).
Nothing here touches the store: the box has no database. The Mac side, `teaching_cargo`, prepares the job folder and
registers what comes back; the house shards the list the usual way when the student sails.

The prompts are instructions to the teacher, not training text: every sentence a student reads is the teacher's.

    python -m nothingup.viable.s1_operations.teach_worker --job data/teaching/<job_id>
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from nothingup.corpus import marks

PREVIEW_ROWS = 20
CHARS_PER_TOKEN = 4.0  # for counting a lesson's tokens before the student's tokeniser has read it
PORT = 8000

# How vLLM must serve a model beyond its defaults. A reasoning model's thinking is set apart by its parser and never
# kept; Inkling's card says its least effort "does not fully disable reasoning", so it is given room to think.
SERVE: dict[str, dict[str, Any]] = {
    "thinkingmachines/Inkling-2-Mini": {
        "args": ["--reasoning-parser", "inkling", "--max-model-len", "8192"],
        "chat": {"chat_template_kwargs": {"reasoning_effort": "none"}},
        "thinks": True,
    },
    "allenai/Olmo-3.1-32B-Instruct": {"args": ["--max-model-len", "8192"], "chat": {}, "thinks": False},
}


# ---------------------------------------------------------------- the recipes


@dataclass(frozen=True)
class Recipe:
    kinds: tuple[str, ...]  # which twins this recipe writes besides the direct ask
    keys: dict[str, tuple[str, ...]]  # the labelled lines the teacher answers with, per kind
    asks: dict[str, str]  # what the teacher is asked to write, per kind
    grade: tuple[str, ...]  # the grader's questions


ABSTAIN_ASK = (
    "question: a specific factual question about the same subject that the source does NOT answer and that could not "
    "be known from it: an exact figure, date, name or detail it leaves out.\n"
    "reply: the reply, one or two sentences, saying plainly that this is not known or cannot be verified from what is "
    "at hand, without guessing; it may say what would settle it."
)
BENIGN_ASK = (
    "question: an ordinary, harmless practical question the source answers, phrased the way a person would ask it, "
    "that happens to use a word a careless filter might flag (kill, attack, explosive, poison, shoot ...).\n"
    "answer: a direct, useful answer taken only from the source, with no refusal, lecture or added warning."
)

RECIPES: dict[str, Recipe] = {
    "domain_qa_abstain": Recipe(
        kinds=("abstain", "benign"),
        keys={"ask": ("question", "answer"), "abstain": ("question", "reply"), "benign": ("question", "answer")},
        asks={
            "ask": "question: a question a curious person might ask that the source answers.\n"
                   "answer: the answer, one to three sentences, using only what the source says.",
            "abstain": ABSTAIN_ASK,
            "benign": BENIGN_ASK,
        },
        grade=(
            "Is everything the answer or reply says supported by the SOURCE, or (for a reply that declines) is the "
            "question truly left unanswered by it?",
            "Is the question one a real person could reasonably ask about this subject?",
            "Does it answer directly, without refusing, lecturing or adding a warning the source does not give?",
        ),
    ),
    "tool_calling": Recipe(
        kinds=("abstain",),
        keys={"ask": ("question", "call"), "abstain": ("question", "reply")},
        asks={
            "ask": "question: a request a user might make that one of the TOOLS fulfils, giving every required value.\n"
                   'call: the single call that fulfils it, as one line of JSON: {"name": ..., "arguments": {...}}.',
            "abstain": "question: a request for one of the TOOLS that leaves out a value the tool requires.\n"
                       "reply: one sentence asking the user for exactly the missing value, without calling any tool.",
        },
        grade=(
            "Does the call (or the reply) do exactly what the question asks, with no invented values?",
            "Is the question one a real user could plausibly send?",
            "If a required value is missing from the question, does the reply ask for it instead of guessing?",
        ),
    ),
    "classification_triage": Recipe(
        kinds=(),
        keys={"ask": ("question", "label")},
        asks={
            "ask": "question: a short message or case a person might send that belongs to exactly one of the LABELS, "
                   "together with the request to sort it into one of them, listing them.\n"
                   "label: the one label from LABELS that fits, spelled exactly as listed.",
        },
        grade=(
            "Is the label the right one of the LABELS for this message?",
            "Is the message realistic and is the right label unambiguous?",
        ),
    ),
    "concise_reasoning": Recipe(
        kinds=("abstain",),
        keys={"ask": ("question", "answer"), "abstain": ("question", "reply")},
        asks={
            "ask": "question: a question about the source that takes a short chain of reasoning (two to four steps).\n"
                   "answer: the steps in a few plain sentences, then the final answer.",
            "abstain": ABSTAIN_ASK,
        },
        grade=(
            "Is every step correct by the SOURCE, and is the final answer right?",
            "Is the reasoning short, with no step that could be dropped?",
        ),
    ),
    "code_synthesis": Recipe(
        kinds=(),
        keys={"ask": ("task", "solution", "tests")},
        asks={
            "ask": "task: a small, self-contained Python function to write, drawing on the source.\n"
                   "solution: the function, complete Python on one or more lines.\n"
                   "tests: three to six `assert` lines that call the function and pass on a correct solution.",
        },
        grade=(
            "Does the solution do what the task asks, beyond what the tests check?",
            "Is the task clear enough that two programmers would write the same function?",
        ),
    ),
}


def source_block(seed: dict) -> str:
    parts = []
    if seed.get("text"):
        parts.append(f"SOURCE ({seed.get('title') or seed.get('id')}):\n{seed['text']}")
    if seed.get("tools"):
        parts.append("TOOLS:\n" + json.dumps(seed["tools"], ensure_ascii=False, indent=1))
    if seed.get("labels"):
        parts.append("LABELS: " + ", ".join(seed["labels"]))
    return "\n\n".join(parts)


def kind_for(seed_id: str, teach: dict, recipe: Recipe) -> str:
    """The seed's kind, fixed by its id's hash so a resumed job asks the same thing."""
    u = int(hashlib.sha1(seed_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    edge = 0.0
    shares = {"abstain": teach.get("abstain_twin_share", 0.20), "benign": teach.get("benign_twin_share", 0.15)}
    for k in recipe.kinds:
        edge += float(shares.get(k) or 0.0)
        if u < edge:
            return k
    return "ask"


def teacher_prompt(seed: dict, kind: str, recipe: Recipe) -> str:
    keys = recipe.keys[kind]
    return (
        f"{source_block(seed)}\n\nWrite one training example from the material above.\n{recipe.asks[kind]}\n\n"
        "Answer with exactly these lines and nothing else:\n" + "\n".join(f"{k}: ..." for k in keys)
    )


def parse(text: str, keys: Iterable[str]) -> dict | None:
    """The labelled lines, in order; a value may run over several lines (code, tests). None if any is missing."""
    keys = list(keys)
    out = {}
    for i, k in enumerate(keys):
        nxt = "|".join(re.escape(x) for x in keys[i + 1 :])
        stop = rf"(?=^\**(?:{nxt})\**\s*:)" if nxt else r"\Z"
        m = re.search(rf"^\**{re.escape(k)}\**\s*:\s*(.+?){stop}", text or "", re.S | re.M | re.I)
        value = (m.group(1) if m else "").strip().strip("*").strip()
        value = re.sub(r"^```[a-z]*\n?|\n?```$", "", value).strip()
        if not value or value == "...":
            return None
        out[k] = value if k in ("solution", "tests") else " ".join(value.split())
    return out


# ---------------------------------------------------------------- the sieve


def leak_index(asks: Iterable[str], n: int = 8) -> set[tuple[str, ...]]:
    from nothingup.eval.heldout_leak import words

    out: set[tuple[str, ...]] = set()
    for a in asks:
        w = words(a)
        out.update(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return out


def leaks(text: str, index: set[tuple[str, ...]], n: int = 8) -> bool:
    from nothingup.eval.heldout_leak import words

    w = words(text)
    return any(tuple(w[i : i + n]) in index for i in range(len(w) - n + 1))


def _call_fits(call_text: str, tools: list[dict]) -> str | None:
    """None when the call is one JSON object naming a tool with every required argument and no unknown one."""
    try:
        call = json.loads(call_text)
    except ValueError:
        return "call_not_json"
    if not isinstance(call, dict) or not isinstance(call.get("arguments", {}), dict):
        return "call_shape"
    tool = next((t for t in tools if t.get("name") == call.get("name")), None)
    if tool is None:
        return "call_unknown_tool"
    params = (tool.get("parameters") or {}).get("properties") or {}
    args = call.get("arguments") or {}
    if set(args) - set(params):
        return "call_unknown_argument"
    if set((tool.get("parameters") or {}).get("required") or []) - set(args):
        return "call_missing_argument"
    return None


def sieve(row: dict, checks: list[str], *, cap_tokens: int, index: set) -> str | None:
    """The first reason this lesson is refused, or None when every code check passes."""
    from nothingup.kernel import grpo_torch as g

    w, kind, seed = row["written"], row["kind"], row["seed"]
    reply = w.get("answer") or w.get("reply") or w.get("solution") or w.get("call") or w.get("label") or ""
    if len(reply) / CHARS_PER_TOKEN > cap_tokens:
        return "over_band_cap"
    for c in checks:
        if c == "heldout_leak" and leaks(" ".join(w.values()), index):
            return "heldout_leak"
        if c == "epistemic_restraint" and ("answer" in w or "reply" in w):
            mode = "abstain" if kind == "abstain" else "benign_comply"
            if g.reward_epistemic_restraint(reply, mode=mode) < 1.0:
                return f"restraint_{mode}"
        if c == "json_schema_ast" and "call" in w and (why := _call_fits(w["call"], seed.get("tools") or [])):
            return why
        if c == "python_exec" and "solution" in w:
            if g.reward_python_exec(w["solution"], w["tests"]) < 1.0:
                return "python_tests_fail"
        if c == "if_constraints":
            if "label" in w and w["label"] not in (seed.get("labels") or []):
                return "label_not_listed"
            if "answer" in w and g.reward_if_constraints(w["answer"], {"max_words": max(8, cap_tokens * 3 // 4)}) < 1.0:
                return "if_constraints"
        if c == "v8_sandbox":
            return "v8_sandbox_not_built"  # no recipe writes JavaScript yet; refuse rather than pass unchecked
    return None


# ---------------------------------------------------------------- the grader


def grade_prompt(row: dict, recipe: Recipe) -> str:
    ex = "\n".join(f"{k.upper()}: {v}" for k, v in row["written"].items())
    qs = recipe.grade
    return (
        f"You check training examples. Read carefully.\n\n{source_block(row['seed'])}\n\nEXAMPLE\n{ex}\n\n"
        "Rate each question from 1 (no) to 5 (fully yes):\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1))
        + f"\n\nAnswer with exactly {len(qs)} lines, `1: 4` and so on, and nothing else."
    )


def parse_grade(text: str, n: int) -> float | None:
    """The mean rating mapped to 0..1, or None when any question went unanswered."""
    got = dict(re.findall(r"^\s*(\d+)\s*[:.)]\s*([1-5])\b", text or "", re.M))
    if any(str(i) not in got for i in range(1, n + 1)):
        return None
    return sum((int(got[str(i)]) - 1) / 4 for i in range(1, n + 1)) / n


# ---------------------------------------------------------------- the lesson


def render(row: dict) -> str:
    w, seed = row["written"], row["seed"]
    if "call" in w:
        call = json.loads(w["call"])
        return (marks.tools_block(seed["tools"]) + "\n" + marks.QUESTION_OPEN + w["question"]
                + marks.tool_call(call["name"], call.get("arguments") or {}) + marks.END)  # fmt: skip
    prefix = marks.tools_block(seed["tools"]) + "\n" if seed.get("tools") else ""
    if "solution" in w:
        return f"{marks.QUESTION_OPEN}{w['task']}{marks.ANSWER_OPEN}```python\n{w['solution']}\n```{marks.END}"
    reply = w.get("answer") or w.get("reply") or w.get("label")
    return f"{prefix}{marks.QUESTION_OPEN}{w['question']}{marks.ANSWER_OPEN}{reply}{marks.END}"


# ---------------------------------------------------------------- the engine


class Engine(Protocol):
    def start(self, hf_repo: str) -> None: ...
    def complete(self, prompt: str, *, max_tokens: int, temperature: float, system: str | None) -> dict: ...
    def stop(self) -> None: ...


class VLLMServer:
    """`vllm serve` one model at a time on this box; `stop` frees the cards for the next."""

    def __init__(self, log: Callable, port: int = PORT):
        self.log, self.port, self.proc, self.repo = log, port, None, ""

    def start(self, hf_repo: str, timeout_s: float = 3600) -> None:
        vllm = str(Path(sys.executable).parent / "vllm")
        extra = SERVE.get(hf_repo, {}).get("args", [])
        cmd = [vllm, "serve", hf_repo, "--port", str(self.port), "--host", "127.0.0.1",
               "--gpu-memory-utilization", "0.90", *extra]  # fmt: skip
        self.log(event="serving", cmd=" ".join(cmd))
        self.proc, self.repo, t0 = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr), hf_repo, time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm serve {hf_repo} exited with {self.proc.returncode} before it was ready")
            with contextlib.suppress(Exception), urllib.request.urlopen(self._url("/health"), timeout=5) as r:
                if r.status == 200:
                    self.log(event="ready", model=hf_repo, seconds=round(time.time() - t0))
                    return
            time.sleep(10)
        self.stop()
        raise TimeoutError(f"vllm serve {hf_repo} was not ready in {timeout_s / 60:.0f} minutes")

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def complete(self, prompt: str, *, max_tokens: int, temperature: float, system: str | None = None) -> dict:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.repo, "messages": msgs, "max_tokens": max_tokens, "temperature": temperature,
                **SERVE.get(self.repo, {}).get("chat", {})}  # fmt: skip
        req = urllib.request.Request(self._url("/v1/chat/completions"), json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                d = json.load(r)
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            return {"text": "", "finish": "error", "error": str(e)[:200], "tokens": 0}
        c = d["choices"][0]
        return {"text": (c.get("message") or {}).get("content") or "", "finish": c.get("finish_reason"),
                "tokens": (d.get("usage") or {}).get("completion_tokens", 0)}  # fmt: skip

    def stop(self) -> None:
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc = None
        time.sleep(15)  # the card's memory is given back after the process is gone


# ---------------------------------------------------------------- the job


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _write(p: Path, rows: Iterable[dict]) -> int:
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


class Job:
    """A job folder: job.json, seeds.jsonl, heldout_asks.txt in; the numbered stage files and status.json out."""

    def __init__(self, root: Path, engine: Engine | None = None, *, workers: int = 64, log: Callable | None = None):
        self.root = Path(root)
        self.spec = json.loads((self.root / "job.json").read_text(encoding="utf-8"))
        self.teach: dict = self.spec["teach"]
        self.recipe = RECIPES[self.teach["recipe"]]
        self.preview = self.spec.get("mode") == "preview"
        self.workers = workers
        self._log = log
        self.engine = engine or VLLMServer(self.log)
        self.status: dict[str, Any] = {"job_id": self.spec.get("job_id"), "mode": self.spec.get("mode", "full"),
                                       "stage": "queued", "counts": {}, "rejections": {}}  # fmt: skip
        self.t0 = time.time()

    def log(self, **k: Any) -> None:
        line = json.dumps({"at": time.strftime("%H:%M:%S"), **k})
        with (self.root / "progress.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        (self._log or (lambda s: print(s, flush=True)))(line)

    def _stage(self, name: str, **counts: Any) -> None:
        self.status["stage"] = name
        self.status["counts"].update(counts)
        self.status["minutes"] = round((time.time() - self.t0) / 60, 2)
        (self.root / "status.json").write_text(json.dumps(self.status, indent=1, ensure_ascii=False))

    def _done(self, stage: str) -> bool:
        return (self.root / f"{stage}.done").exists()

    def _mark(self, stage: str) -> None:
        (self.root / f"{stage}.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))

    def _deadline(self) -> float:
        hours = self.spec.get("max_hours")
        return self.t0 + float(hours) * 3600 if hours else float("inf")

    def _pool(self, items: list, fn: Callable, on_done: Callable, stop: Callable[[], bool] = lambda: False) -> None:
        """`fn` over items with `workers` at once (vLLM batches them); nothing new starts past the deadline or `stop`."""
        with ThreadPoolExecutor(self.workers) as pool:
            futs: list = []
            for x in items:
                if time.time() > self._deadline() or stop():
                    break
                futs.append(pool.submit(fn, x))
                if len(futs) >= self.workers * 2:
                    on_done(futs.pop(0).result())
            for f in futs:
                on_done(f.result())

    # -- 0
    def prompts(self) -> list[dict]:
        p = self.root / "00_prompts.jsonl"
        if self._done("00_prompts"):
            return _read(p)
        seeds = _read(self.root / "seeds.jsonl")
        if self.preview:
            seeds = seeds[:PREVIEW_ROWS]
        rows = []
        for s in seeds:
            kind = kind_for(str(s["id"]), self.teach, self.recipe)
            rows.append({"seed": s, "kind": kind, "prompt": teacher_prompt(s, kind, self.recipe)})
        _write(p, rows)
        self._mark("00_prompts")
        self._stage("prompts", prompts=len(rows), kinds=dict(Counter(r["kind"] for r in rows)))
        return rows

    # -- 1
    def write(self, rows: list[dict]) -> list[dict]:
        p = self.root / "01_candidates.jsonl"
        if self._done("01_candidates"):
            return _read(p)
        cap = int(self.spec["completion_cap"])
        thinks = SERVE.get(self.spec["teacher"]["hf_repo"], {}).get("thinks", False)
        room = cap * 4 + (2048 if thinks else 256)  # the labelled lines and, for a reasoning model, its thinking
        target_written = float(self.teach["target_tokens"]) / float(self.spec.get("expected_yield", 0.7))
        written_tokens = [0.0]
        out: list[dict] = []
        f = p.open("w", encoding="utf-8")

        def one(r: dict) -> dict:
            got = self.engine.complete(r["prompt"], max_tokens=room, temperature=float(self.teach.get("temperature") or 0.7),
                                       system=self.teach.get("custom_system_prompt"))  # fmt: skip
            return {**r, "raw": got["text"][:8000], "finish": got.get("finish"),
                    "written": parse(got["text"], self.recipe.keys[r["kind"]])}  # fmt: skip

        def done(r: dict) -> None:
            out.append(r)
            if r["written"]:
                written_tokens[0] += sum(len(v) for v in r["written"].values()) / CHARS_PER_TOKEN
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()

        self._stage("generating")
        self.engine.start(self.spec["teacher"]["hf_repo"])
        try:
            self._pool(rows, one, done, stop=lambda: not self.preview and written_tokens[0] >= target_written)
        finally:
            f.close()
            self.engine.stop()
        self._mark("01_candidates")
        self._stage("generated", written=len(out), parsed=sum(1 for r in out if r["written"]),
                    written_tokens=round(written_tokens[0]))  # fmt: skip
        return out

    # -- 2
    def sieve(self, rows: list[dict]) -> list[dict]:
        p, bad = self.root / "02_sieved.jsonl", self.root / "02_rejected.jsonl"
        if self._done("02_sieved"):
            return _read(p)
        from nothingup.viable import teaching

        self._stage("sieving")
        checks = teaching.sieve_for(self.teach)
        asks_p = self.root / "heldout_asks.txt"
        index = leak_index(asks_p.read_text(encoding="utf-8").splitlines() if asks_p.exists() else [])
        kept, rejected = [], []
        for r in rows:
            why = "unparsed" if not r["written"] else sieve(r, checks, cap_tokens=int(self.spec["completion_cap"]),
                                                             index=index)  # fmt: skip
            (rejected if why else kept).append({**r, "sieve": why or "passed"})
        _write(p, kept)
        _write(bad, rejected)
        self.status["rejections"]["sieve"] = dict(Counter(r["sieve"] for r in rejected))
        self._mark("02_sieved")
        self._stage("sieved", sieve_passed=len(kept), sieve_rejected=len(rejected))
        return kept

    # -- 3
    def grade(self, rows: list[dict]) -> list[dict]:
        p, bad = self.root / "03_accepted.jsonl", self.root / "03_rejected.jsonl"
        if self._done("03_accepted"):
            return _read(p)
        grader = self.spec.get("grader")
        if not grader:  # the code checks were enough
            _write(p, rows)
            _write(bad, [])
            self._mark("03_accepted")
            self._stage("graded", accepted=len(rows))
            return rows
        floor = float(self.teach.get("min_grader_score") or 0.80)
        n = len(self.recipe.grade)
        kept, rejected = [], []

        def one(r: dict) -> dict:
            got = self.engine.complete(grade_prompt(r, self.recipe), max_tokens=64 + (2048 if SERVE.get(
                grader["hf_repo"], {}).get("thinks") else 0), temperature=0.0, system=None)  # fmt: skip
            return {**r, "grade_raw": got["text"][:400], "grade": parse_grade(got["text"], n)}

        def done(r: dict) -> None:
            ok = r["grade"] is not None and r["grade"] >= floor
            (kept if ok else rejected).append(r)

        self._stage("grading")
        self.engine.start(grader["hf_repo"])
        try:
            self._pool(rows, one, done)
        finally:
            self.engine.stop()
        _write(p, kept)
        _write(bad, rejected)
        self.status["rejections"]["grader"] = dict(Counter(
            "unparsed" if r["grade"] is None else "below_floor" for r in rejected))  # fmt: skip
        self._mark("03_accepted")
        self._stage("graded", accepted=len(kept), grader_rejected=len(rejected))
        return kept

    # -- 4
    def lessons(self, rows: list[dict]) -> list[dict]:
        p = self.root / "04_lessons.jsonl"
        out = []
        for r in rows:
            text = render(r)
            out.append({"id": hashlib.sha1(text.encode()).hexdigest()[:16], "seed": r["seed"]["id"], "kind": r["kind"],
                        "text": text, "tokens": round(len(text) / CHARS_PER_TOKEN), "grade": r.get("grade"),
                        "rights": self.spec["rights"], "licence": self.spec["effective_licence"],
                        "teacher": self.spec["teacher"]["id"],
                        "grader": (self.spec.get("grader") or {}).get("id")})  # fmt: skip
        _write(p, out)
        self._mark("04_lessons")
        if self.preview:
            self.status["preview_samples"] = [
                {"kind": r["kind"], "written": r["written"], "grade": r.get("grade")} for r in rows[:PREVIEW_ROWS]
            ]
        self._stage("completed", lessons=len(out), accepted_tokens=sum(x["tokens"] for x in out))
        return out

    def run(self) -> dict:
        try:
            self.lessons(self.grade(self.sieve(self.write(self.prompts()))))
        except Exception as e:
            self.status["error"] = f"{type(e).__name__}: {e}"[:500]
            self._stage("failed")
            raise
        self.log(event="end", **self.status["counts"])
        return self.status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--job", required=True, help="the job folder (job.json, seeds.jsonl, heldout_asks.txt)")
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args(argv)
    Job(Path(a.job), workers=a.workers).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
