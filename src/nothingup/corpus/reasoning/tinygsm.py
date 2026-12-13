"""TinyGSM's programs in our `js` form (19 November 2026; S5 #67, Justin: "67 fine"; #58: train on it, never publish).

TinyGSM (arXiv 2312.09241) is 12.3M grade-school problems, each solved by a short Python function written by
GPT-3.5-turbo. Its 125M model reached 53% on GSM8K from random initialisation on that data alone: the strongest
per-parameter result in the reasoning brief. Our ships do not run Python; they call the browser's `js` tool. So each
program is carried over to a `js` call, and a trace is kept only when the two languages agree on the answer.

How a program is carried over:
- Only straight-line arithmetic is taken: assignments (a tuple too), `+=` and its kin, numbers, names, `+ - * / // %
  **`, unary minus, and `round`, `abs`, `min`, `max`, `int`, `float`, `math.sqrt`, `math.ceil`, `math.floor`,
  `math.pi`. A loop, a branch, a list, a string, an import or any other call is not translated: it is skipped, never
  guessed at.
- Python's answer is computed here, by walking the same tree (no `exec`, no `eval`).
- The JavaScript is run in the real sandbox (thorp/reasoning/sandbox.py). Python's `//` and `%` floor, so they become
  `Math.floor(a / b)` and `((a % b) + b) % b`; `round` rounds a half to even in Python and away from zero in JS, so a
  tie shows up as a disagreement and the trace is dropped.
- A trace is kept when the sandbox's number equals Python's to 1e-9 (relative), and is finite.

A kept trace is the corpus's `word-problem` shape: the question, one short think, the `js` call, the sandbox's
result, and the answer. Its `source` is `tinygsm` and its `rights` `mit`, with the GPT-3.5 provenance the passport and
S5 #58 carry: train on it, never publish it.

    python -m thorp.reasoning.tinygsm --files 4 --name tinygsm-js-v1
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import time
from collections import Counter

from nothingup.corpus import tool_names as T
from nothingup.corpus.reasoning.traces import _fmt, think, trace
from nothingup.kernel import paths

REPO = "TinyGSM/TinyGSM"
FILES = 17
RIGHTS = "mit"
HELD = 0.01  # a hundredth held out (by a hash of the question): a GSM-shaped reading in our own format
THINKS = ("Work it out with a short program.", "A few lines of arithmetic will do it.", "Let me compute it step by step.")
_JS_RESERVED = frozenset("""break case catch class const continue debugger default delete do else enum export extends
false finally for function if implements import in instanceof interface let new null package private protected public
return static super switch this throw true try typeof var void while with yield arguments eval undefined NaN
Infinity Math Number""".split())


class Skip(Exception):
    """A program this carrier does not translate (the reason is the message)."""


_BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}
_FUNCS = {"abs": "Math.abs", "min": "Math.min", "max": "Math.max", "int": "Math.trunc", "float": "Number"}
_MATH = {"sqrt": "Math.sqrt", "ceil": "Math.ceil", "floor": "Math.floor"}


def _name(n: str) -> str:
    return f"{n}_" if n in _JS_RESERVED else n


class Carrier:
    """Walk one function body: the JavaScript lines and Python's own value for every name."""

    def __init__(self) -> None:
        self.env: dict[str, float] = {}
        self.lines: list[str] = []
        self.declared: set[str] = set()

    def expr(self, n: ast.AST) -> tuple[str, float]:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return repr(n.value), float(n.value)
        if isinstance(n, ast.Name):
            if n.id not in self.env:
                raise Skip(f"{n.id} is read before it is set")
            return _name(n.id), self.env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            js, v = self.expr(n.operand)
            return (f"(-{js})", -v) if isinstance(n.op, ast.USub) else (js, v)
        if isinstance(n, ast.BinOp):
            (a, x), (b, y) = self.expr(n.left), self.expr(n.right)
            if type(n.op) in _BIN:
                op = _BIN[type(n.op)]
                try:
                    # only the operator the program wrote: computing all five and picking one raised a power's
                    # OverflowError on an ordinary product (16% of programs skipped for nothing, 19 November)
                    v = {"+": lambda: x + y, "-": lambda: x - y, "*": lambda: x * y, "/": lambda: x / y,
                         "**": lambda: x**y}[op]()  # fmt: skip
                except (ZeroDivisionError, OverflowError) as e:
                    raise Skip(f"{type(e).__name__}") from e
                if isinstance(v, complex):
                    raise Skip("a complex power")
                return f"({a} {op} {b})", float(v)
            if isinstance(n.op, ast.FloorDiv):
                if y == 0:
                    raise Skip("ZeroDivisionError")
                return f"Math.floor({a} / {b})", float(x // y)
            if isinstance(n.op, ast.Mod):
                if y == 0:
                    raise Skip("ZeroDivisionError")
                return f"((({a} % {b}) + {b}) % {b})", float(x % y)
            raise Skip(f"operator {type(n.op).__name__}")
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "math" and n.attr == "pi":
            return "Math.PI", math.pi
        if isinstance(n, ast.Call) and not n.keywords:
            args = [self.expr(a) for a in n.args]
            js, vals = [a for a, _ in args], [v for _, v in args]
            f = n.func
            if isinstance(f, ast.Name) and f.id == "round" and len(args) in (1, 2):
                if len(args) == 1:
                    return f"Math.round({js[0]})", float(round(vals[0]))
                d = int(vals[1])
                return f"(Math.round({js[0]} * 10 ** {d}) / 10 ** {d})", float(round(vals[0], d))
            if isinstance(f, ast.Name) and f.id in _FUNCS and args:
                v = {"abs": lambda: abs(vals[0]), "min": lambda: min(vals), "max": lambda: max(vals),
                     "int": lambda: float(int(vals[0])), "float": lambda: float(vals[0])}[f.id]()  # fmt: skip
                return f"{_FUNCS[f.id]}({', '.join(js)})", float(v)
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "math" \
                    and f.attr in _MATH and len(args) == 1:  # fmt: skip
                try:
                    v = {"sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor}[f.attr](vals[0])
                except ValueError as e:
                    raise Skip("math domain") from e
                return f"{_MATH[f.attr]}({js[0]})", float(v)
            raise Skip("a call this carrier does not translate")
        raise Skip(f"an expression of kind {type(n).__name__}")

    def assign(self, name: str, js: str, v: float) -> None:
        kw = "" if name in self.declared else "let "
        self.declared.add(name)
        self.env[name] = v
        self.lines.append(f"{kw}{_name(name)} = {js};")

    def stmt(self, s: ast.stmt) -> tuple[str, float] | None:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
            return None  # the docstring
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            t = s.targets[0]
            if isinstance(t, ast.Name):
                self.assign(t.id, *self.expr(s.value))
                return None
            if isinstance(t, ast.Tuple) and isinstance(s.value, ast.Tuple) and len(t.elts) == len(s.value.elts) \
                    and all(isinstance(e, ast.Name) for e in t.elts):  # fmt: skip
                vals = [self.expr(e) for e in s.value.elts]  # all read before any is set, as Python does
                for e, (js, v) in zip(t.elts, vals, strict=True):
                    self.assign(e.id, js, v)
                return None
            raise Skip("an assignment to something other than a name")
        if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
            return self.stmt(ast.Assign(targets=[ast.Name(s.target.id)],
                                        value=ast.BinOp(ast.Name(s.target.id), s.op, s.value)))
        if isinstance(s, ast.Return) and s.value is not None:
            return self.expr(s.value)
        raise Skip(f"a statement of kind {type(s).__name__}")


def carry(code: str) -> tuple[str, float]:
    """The JavaScript for one TinyGSM program and Python's answer; raises Skip when it is not straight-line maths."""
    try:
        mod = ast.parse(code)
    except SyntaxError as e:
        raise Skip("not Python") from e
    body = [n for n in mod.body if not (isinstance(n, (ast.Import, ast.ImportFrom))
                                        and all(a.name == "math" for a in n.names))]  # fmt: skip
    fns = [n for n in body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1 or len(body) != 1 or fns[0].args.args:
        raise Skip("not one function of no arguments")
    c = Carrier()
    stmts = [s for s in fns[0].body if not (isinstance(s, (ast.Import, ast.ImportFrom))
                                            and all(a.name == "math" for a in s.names))]  # fmt: skip
    for i, s in enumerate(stmts):
        got = c.stmt(s)
        if got is not None:
            if i != len(stmts) - 1:
                raise Skip("a return before the end")
            js, v = got
            if not math.isfinite(v):
                raise Skip("not a finite answer")
            return "\n".join(c.lines + [js]), v
    raise Skip("no return")


def agrees(result: str, want: float) -> bool:
    try:
        got = float(result)
    except ValueError:
        return False
    return math.isfinite(got) and abs(got - want) <= 1e-9 * max(1.0, abs(want))


def answer(result: str) -> str:
    v = float(result)
    if v.is_integer():
        return f"{_fmt(result)}."
    return f"About {round(v, 2):,}."


def to_trace(question: str, js: str, result: str, i: int) -> dict:
    t = trace("tinygsm-js", question, [think(THINKS[i % len(THINKS)]),
                                      {"call": {"name": T.BROWSER_JS, "arguments": {"code": js}}, "result": result}],
              answer(result), source="tinygsm", rights=RIGHTS)  # fmt: skip
    t["id"] = "tinygsm-js-" + hashlib.sha1(question.encode()).hexdigest()[:12]
    return t


def held(question: str) -> bool:
    return int(hashlib.sha1(question.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < HELD


def rows(files: int, first: int = 0):
    import pyarrow.parquet as pq

    from nothingup.corpus.sources.bulk import hf_download

    for k in range(first, first + files):
        p = hf_download(REPO, f"data/train-{k:05d}-of-{FILES:05d}.parquet")
        for b in pq.ParquetFile(p).iter_batches(batch_size=4096, columns=["question", "code"]):
            yield from b.to_pylist()


def build(files: int, name: str, limit: int | None = None, log=print, first: int = 0) -> dict:
    """Carry `files` TinyGSM shards over, starting at shard `first`; write `data/reasoning/<name>/` traces.jsonl, heldout.jsonl, report.json."""
    from nothingup.corpus.reasoning.sandbox import Sandbox

    out = paths.data_dir() / "reasoning" / name
    out.mkdir(parents=True, exist_ok=True)
    why: Counter = Counter()
    n = kept = chars = 0
    t0 = time.time()
    with Sandbox() as box, (out / "traces.jsonl").open("w", encoding="utf-8") as tr, \
            (out / "heldout.jsonl").open("w", encoding="utf-8") as ho:  # fmt: skip
        for r in rows(files, first):
            if limit is not None and n >= limit:
                break
            n += 1
            q, code = (r.get("question") or "").strip(), (r.get("code") or "").strip()
            try:
                js, want = carry(code)
            except Skip as e:
                why[str(e)] += 1
                continue
            got = box.run(js)
            if not got.ok or not agrees(got.text, want):
                why["the sandbox disagreed" if got.ok else "the sandbox refused"] += 1
                continue
            t = to_trace(q, js, got.text.strip(), kept)
            line = json.dumps(t, ensure_ascii=False) + "\n"
            (ho if held(q) else tr).write(line)
            kept += 1
            chars += len(line)
            if n % 50_000 == 0:
                log(f"tinygsm-js: {n:,} read, {kept:,} kept ({kept / n:.0%}), {time.time() - t0:,.0f} s")
    report = {"name": name, "files": files, "first": first, "read": n, "kept": kept, "chars": chars, "skipped": dict(why.most_common()),
              "rights": RIGHTS, "note": "GPT-3.5 output (S5 #58): train on it, never publish it", "seconds": round(time.time() - t0)}  # fmt: skip
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"tinygsm-js: {n:,} read, {kept:,} kept, {chars / 1e6:,.0f}M chars; {out}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--files", type=int, default=4)
    ap.add_argument("--name", default="tinygsm-js-v1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--first", type=int, default=0, help="the shard to start at (a second set reads new problems)")
    a = ap.parse_args(argv)
    build(a.files, a.name, a.limit, first=a.first)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
