"""The coding standards the house reads itself (9 December 2026, Justin: "add all 8 please"), beside HumanEval in
`industry_suite`. Each is graded by running code, never by a judge:

- **humaneval-plus** (EvalPlus HumanEval+): the 164 HumanEval problems with EvalPlus's many-times-larger tests.
- **mbpp-plus** (EvalPlus MBPP+): 378 MBPP problems, the docstring prompt EvalPlus uses for a base model.
- **multipl-e-js** (MultiPL-E, JavaScript): HumanEval translated to JavaScript, run under `node`.
- **cruxeval-o** (CRUXEval, output prediction): read an 800-function deck's code and say what it returns; the
  answer is checked by running `assert f(input) == answer`.
- **livecodebench** (LiveCodeBench code generation, release v6: 175 problems dated 4 January to 6 April 2025):
  AtCoder problems read stdin and write stdout, LeetCode problems call a `Solution` method; every public and
  private test must pass.

BigCodeBench, SWE-bench Verified, Aider Polyglot and Terminal-Bench are on the board as published standards only:
their tasks touch files, the network and processes, so they need a container sandbox or an agent harness this
runner does not have.

Generated code runs in a fresh temporary folder, as its own process (`python -I`, `node`), under a time limit. Items
the coding leak scan (`scripts/once/scan_coding_leaks.py`) found in a ship's code shelves are dropped for every model
alike, so all models are read on the same items.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import math
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import common
from nothingup.eval.benchmarks.adapters import (
    assemble_humaneval_code,
    batch_generate,
    strip_ship_thought,
)
from nothingup.kernel import paths

CODING_TASKS = ("humaneval-plus", "mbpp-plus", "multipl-e-js", "cruxeval-o", "livecodebench")
EXTENDED_CODING_TASKS = (*CODING_TASKS, "micro-swe")

LCB_FILE = "test6.jsonl"  # release v6: 175 problems, 2025-01-04 to 2025-04-06


# ------------------------------------------------------------------------------------------------ fetch + leaks


def _fetch(repo: str, filename: str, local_name: str) -> Path:
    return common.fetch_hf_file(repo, filename, local_name)


def _parquet(repo: str, filename: str, local_name: str) -> list[dict[str, Any]]:
    return common.read_parquet(_fetch(repo, filename, local_name))


def _jsonl(repo: str, filename: str, local_name: str) -> list[dict[str, Any]]:
    return common.read_jsonl(_fetch(repo, filename, local_name))


def leaks_path() -> Path:
    return paths.data_dir() / "leaks" / "coding-tests.json"


def leaked_ids(task: str) -> set[str]:
    """Item ids of `task` that the coding leak scan found in a ship's code shelves (empty before any scan)."""
    p = leaks_path()
    if not p.exists():
        return set()
    try:
        return {str(x) for x in (json.loads(p.read_text()).get("leaked") or {}).get(task, [])}
    except (OSError, ValueError):
        return set()


def _sample(rows: list[dict[str, Any]], limit: int | None, task: str, seed: int = 42) -> list[dict[str, Any]]:
    gone = leaked_ids(task)
    rows = [r for r in rows if str(r["id"]) not in gone]
    return common.sample_rows(rows, limit, seed=seed)


# ------------------------------------------------------------------------------------------------ loaders


def load_humaneval_plus(limit: int | None) -> list[dict[str, Any]]:
    rows = _parquet("evalplus/humanevalplus", "data/test-00000-of-00001-5973903632b82d40.parquet", "humanevalplus/test.parquet")
    return _sample([{**r, "id": r["task_id"]} for r in rows], limit, "humaneval-plus")


def load_mbpp_plus(limit: int | None) -> list[dict[str, Any]]:
    rows = _parquet("evalplus/mbppplus", "data/test-00000-of-00001-d5781c9c51e02795.parquet", "mbppplus/test.parquet")
    out = []
    for r in rows:
        m = re.match(r"\s*assert\s+(?:\w+\()*?(\w+)\(", r["test_list"][0])
        out.append({**r, "id": f"Mbpp/{r['task_id']}", "entry_point": m.group(1) if m else ""})
    return _sample(out, limit, "mbpp-plus")


def load_multipl_e_js(limit: int | None) -> list[dict[str, Any]]:
    rows = _parquet("nuprl/MultiPL-E", "humaneval-js/test-00000-of-00001.parquet", "multipl-e/humaneval-js.parquet")
    return _sample([{**r, "id": r["name"]} for r in rows], limit, "multipl-e-js")


def load_cruxeval(limit: int | None) -> list[dict[str, Any]]:
    rows = _jsonl("cruxeval-org/cruxeval", "test.jsonl", "cruxeval/test.jsonl")
    return _sample(rows, limit, "cruxeval-o")


class _OnlyText(pickle.Unpickler):
    """LiveCodeBench packs its private tests as a pickled JSON string: allow the string and nothing that names code."""

    def find_class(self, module: str, name: str):  # noqa: D102
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def _lcb_private(blob: str) -> list[dict[str, Any]]:
    try:
        return json.loads(blob)
    except ValueError:
        raw = zlib.decompress(base64.b64decode(blob.encode("utf-8")))
        return json.loads(_OnlyText(io.BytesIO(raw)).load())


def load_livecodebench(limit: int | None) -> list[dict[str, Any]]:
    rows = _jsonl("livecodebench/code_generation_lite", LCB_FILE, f"livecodebench/{LCB_FILE}")
    out = []
    for r in rows:
        meta = json.loads(r.get("metadata") or "{}")
        out.append({
            "id": r["question_id"], "title": r["question_title"], "content": r["question_content"],
            "starter": r.get("starter_code") or "", "func": meta.get("func_name"), "date": r["contest_date"],
            "difficulty": r["difficulty"], "public": r["public_test_cases"], "private": r["private_test_cases"],
        })
    return _sample(out, limit, "livecodebench")


# ------------------------------------------------------------------------------------------------ running code


def _make_preexec(max_mem_mb: int, max_fsize_mb: int, timeout: float, max_nproc: int = 32):
    """Build a POSIX `preexec_fn` applying resource limits inside the child process."""

    def _apply() -> None:
        import resource

        cpu_s = max(1, int(math.ceil(timeout)) + 1)
        fsize_b = max(1, int(max_fsize_mb)) * 1024 * 1024
        for lim, val in (
            (resource.RLIMIT_CPU, (cpu_s, cpu_s)),
            (resource.RLIMIT_FSIZE, (fsize_b, fsize_b)),
            (resource.RLIMIT_NOFILE, (256, 256)),
        ):
            try:
                _soft, cur_hard = resource.getrlimit(lim)
                soft = val[0] if cur_hard == resource.RLIM_INFINITY else min(val[0], cur_hard)
                hard = val[1] if cur_hard == resource.RLIM_INFINITY else min(val[1], cur_hard)
                resource.setrlimit(lim, (soft, hard))
            except (OSError, ValueError):
                pass
        # RLIMIT_NPROC applies per-UID on POSIX; apply on Linux where child tests don't share desktop UID procs.
        if sys.platform.startswith("linux") and max_nproc > 0:
            try:
                _soft, cur_hard = resource.getrlimit(resource.RLIMIT_NPROC)
                soft = max_nproc if cur_hard == resource.RLIM_INFINITY else min(max_nproc, cur_hard)
                hard = max_nproc if cur_hard == resource.RLIM_INFINITY else min(max_nproc, cur_hard)
                resource.setrlimit(resource.RLIMIT_NPROC, (soft, hard))
            except (OSError, ValueError):
                pass
        # RLIMIT_AS breaks macOS ARM64 Python/Node virtual memory reservations;
        # enforce the virtual address cap on Linux only.
        if sys.platform.startswith("linux") and max_mem_mb > 0:
            mem_b = int(max_mem_mb) * 1024 * 1024
            try:
                _soft, cur_hard = resource.getrlimit(resource.RLIMIT_AS)
                soft = mem_b if cur_hard == resource.RLIM_INFINITY else min(mem_b, cur_hard)
                hard = mem_b if cur_hard == resource.RLIM_INFINITY else min(mem_b, cur_hard)
                resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
            except (OSError, ValueError):
                pass

    return _apply


def _macos_sandbox_profile(workdir: str) -> str:
    """Seatbelt profile denying network access and writes outside the temp sandbox directory."""
    real_wd = os.path.realpath(workdir)
    escaped_wd = real_wd.replace("\\", "\\\\").replace('"', '\\"')
    home_dir = os.path.realpath(os.path.expanduser("~")).replace("\\", "\\\\").replace('"', '\\"')
    return (
        "(version 1)"
        "(allow default)"
        "(deny network*)"
        f'(deny file-read* (subpath "{home_dir}/.ssh") (subpath "{home_dir}/.aws") '
        f'(subpath "{home_dir}/.config") (subpath "{home_dir}/.gnupg"))'
        f'(deny file-write* (subpath "{home_dir}"))'
        f'(allow file-write* (subpath "{escaped_wd}") (subpath "/private/tmp") (subpath "/tmp"))'
    )


_MACOS_SB_AVAILABLE: bool | None = None


def _macos_sandbox_available(workdir: str) -> str | None:
    """Return `sandbox-exec` path when macOS Seatbelt permits nesting; None inside an already-sandboxed process."""
    global _MACOS_SB_AVAILABLE
    if sys.platform != "darwin":
        return None
    sb_exec = shutil.which("sandbox-exec")
    if not sb_exec:
        return None
    if _MACOS_SB_AVAILABLE is None:
        try:
            probe = subprocess.run(
                [sb_exec, "-p", _macos_sandbox_profile(workdir), "/usr/bin/true"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            _MACOS_SB_AVAILABLE = probe.returncode == 0
        except (OSError, subprocess.SubprocessError):
            _MACOS_SB_AVAILABLE = False
    return sb_exec if _MACOS_SB_AVAILABLE else None


def run_sandboxed(
    cmd: list[str],
    src: str,
    suffix: str,
    timeout: float,
    stdin: str | None = None,
    max_mem_mb: int = 1024,
    max_fsize_mb: int = 32,
) -> tuple[bool, str]:
    """Run untrusted `src` in a fresh temp dir with sanitized env, resource limits, and process-group kill."""
    d = tempfile.mkdtemp(prefix="thorp-code-")
    try:
        f = Path(d) / f"main{suffix}"
        f.write_text(src, encoding="utf-8")
        safe_path_parts = ["/usr/local/bin", "/usr/bin", "/bin"]
        if cmd:
            exe_parent = str(Path(cmd[0]).parent)
            if exe_parent and exe_parent not in ("", ".") and exe_parent not in safe_path_parts:
                safe_path_parts.insert(0, exe_parent)
        env = {
            "PATH": os.pathsep.join(safe_path_parts),
            "HOME": d,
            "TMPDIR": d,
            "TEMP": d,
            "TMP": d,
            "PYTHONDONTWRITEBYTECODE": "1",
            "NO_COLOR": "1",
        }
        is_posix = os.name == "posix"
        if not is_posix:
            for k in ("SYSTEMROOT", "WINDIR", "COMSPEC"):
                if k in os.environ:
                    env[k] = os.environ[k]
        exec_cmd = list(cmd) + [str(f)]
        sb_exec = _macos_sandbox_available(d)
        if sb_exec:
            exec_cmd = [sb_exec, "-p", _macos_sandbox_profile(d), *exec_cmd]
        popen_kw: dict[str, Any] = {
            "cwd": d,
            "env": env,
            "stdin": subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if is_posix:
            popen_kw["start_new_session"] = True
            popen_kw["preexec_fn"] = _make_preexec(max_mem_mb, max_fsize_mb, timeout)
        proc = subprocess.Popen(exec_cmd, **popen_kw)
        try:
            out, _err = proc.communicate(input=stdin, timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                if is_posix:
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except (ProcessLookupError, OSError):
                pass
            try:
                proc.communicate(timeout=2.0)
            except (subprocess.TimeoutExpired, OSError):
                pass
            return False, ""
        return proc.returncode == 0, out
    except (OSError, ValueError):
        return False, ""
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _run(cmd: list[str], src: str, suffix: str, timeout: float, stdin: str | None = None) -> tuple[bool, str]:
    """Run `src` as a sandboxed file in a fresh folder; (exited 0, stdout)."""
    return run_sandboxed(cmd, src, suffix, timeout, stdin=stdin)


def run_python(src: str, timeout: float = 10.0, stdin: str | None = None) -> tuple[bool, str]:
    return _run([sys.executable, "-I"], src, ".py", timeout, stdin)


def run_node(src: str, timeout: float = 10.0) -> tuple[bool, str]:
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("multipl-e-js needs node on the PATH")
    return _run([node], src, ".js", timeout)


def _score(ok: int, n: int) -> dict[str, float]:
    return common.proportion_score(ok, n)


def _strip(gen: str) -> str:
    return strip_ship_thought(gen) if ("</think>" in gen or "<answer>" in gen) else gen


def _fenced(s: str) -> str | None:
    m = re.search(r"```(?:[a-zA-Z0-9_+-]*)?\s*\n(.*?)(?:```|$)", s, flags=re.DOTALL)
    return m.group(1).rstrip() if m else None


# ------------------------------------------------------------------------------------------------ evaluators


def eval_humaneval_plus(adapter: Any, items: list[dict[str, Any]]) -> dict[str, float]:
    gens = batch_generate(adapter, [it["prompt"] for it in items], 256)
    ok = 0
    for it, gen in zip(items, gens, strict=True):
        cand = assemble_humaneval_code(it["prompt"], gen, it["entry_point"])
        if run_python(f"{cand}\n\n{it['test']}\ncheck({it['entry_point']})\n", timeout=20.0)[0]:
            ok += 1
    return _score(ok, len(items))


def mbpp_plus_prompt(it: dict[str, Any]) -> str:
    """EvalPlus's base-model prompt: the task and its first test as a docstring."""
    return f'"""\n{it["prompt"].strip()}\n{it["test_list"][0].strip()}\n"""\n'


def _mbpp_code(prompt: str, gen: str, entry: str) -> str:
    s = _strip(gen)
    f = _fenced(s)
    if f is not None:
        s = f
    for stop in ('\n"""', "\nassert ", "\nif __name__", "\nprint(", "\n# Test", "```"):
        if stop in s:
            s = s.split(stop, 1)[0]
    return s


def eval_mbpp_plus(adapter: Any, items: list[dict[str, Any]]) -> dict[str, float]:
    prompts = [mbpp_plus_prompt(it) for it in items]
    gens = batch_generate(adapter, prompts, 256)
    ok = 0
    for it, prompt, gen in zip(items, prompts, gens, strict=True):
        code = _mbpp_code(prompt, gen, it["entry_point"])
        head = "\n".join(it.get("test_imports") or [])
        if run_python(f"{head}\n{code}\n\n{it['test']}\n", timeout=20.0)[0]:
            ok += 1
    return _score(ok, len(items))


def _js_completion(gen: str, stops: list[str]) -> str:
    s = _strip(gen)
    cut = len(s)
    for st in stops:
        i = s.find(st)
        if i != -1:
            cut = min(cut, i)
    return s[:cut]


def eval_multipl_e_js(adapter: Any, items: list[dict[str, Any]]) -> dict[str, float]:
    gens = batch_generate(adapter, [it["prompt"] for it in items], 256)
    ok = 0
    for it, gen in zip(items, gens, strict=True):
        body = _js_completion(gen, list(it["stop_tokens"]) + ["```"])
        if run_node(f"{it['prompt']}{body}\n\n{it['tests']}\n")[0]:
            ok += 1
    return _score(ok, len(items))


CRUX_PROMPT = """You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal (no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(n):
    return n
assert f(17) == ??
[/PYTHON]
[ANSWER]
assert f(17) == 17
[/ANSWER]

[PYTHON]
def f(s):
    return s + "a"
assert f("x9j") == ??
[/PYTHON]
[ANSWER]
assert f("x9j") == "x9ja"
[/ANSWER]

[PYTHON]
{code}
assert f({input}) == ??
[/PYTHON]
[ANSWER]
"""


def crux_answer(gen: str) -> str:
    """The output literal a model wrote: the right side of its assertion, or its first line when it wrote no assert.
    Cut at [/ANSWER] before stripping thought: Maincoder runs on past its answer into a stray </think>, and stripping
    first threw the answer away with everything before that tag."""
    s = _strip(gen.split("[/ANSWER]", 1)[0]).strip()
    line = next((x for x in s.splitlines() if x.strip()), "")
    if "==" in line:
        line = line.split("==", 1)[1]
    return line.strip()


def eval_cruxeval_o(adapter: Any, items: list[dict[str, Any]]) -> dict[str, float]:
    prompts = [CRUX_PROMPT.format(code=it["code"], input=it["input"]) for it in items]
    gens = batch_generate(adapter, prompts, 96)
    ok = 0
    for it, gen in zip(items, gens, strict=True):
        ans = crux_answer(gen)
        if not ans:
            continue
        try:
            parsed = ast.literal_eval(ans)
        except (SyntaxError, ValueError):
            continue
        check_src = (
            f"{it['code']}\n"
            f"_got = f({it['input']})\n"
            f"_want = {parsed!r}\n"
            "assert type(_got) is type(_want) and _got == _want\n"
        )
        if run_python(check_src, timeout=5.0)[0]:
            ok += 1
    return _score(ok, len(items))


LCB_HEAD = (
    "from typing import *\nfrom collections import *\nfrom functools import *\nfrom itertools import *\n"
    "import math, heapq, bisect, string, re, sys\n"
)


def lcb_prompt(it: dict[str, Any]) -> str:
    """LiveCodeBench's prompt for a base model."""
    if it["starter"]:
        fmt = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
        code = it["starter"]
    else:
        fmt = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
               "sample inputs). Enclose your code within delimiters as follows.")
        code = "# YOUR CODE HERE"
    return (f"### Question:\n{it['content'].strip()}\n\n### Format: {fmt}\n```python\n{code}\n```\n\n"
            "### Answer: (use the provided format with backticks)\n\n```python\n")


def _same_output(got: str, want: str) -> bool:
    g, w = got.strip().split(), want.strip().split()
    if g == w:
        return True
    if len(g) != len(w):
        return False
    for a, b in zip(g, w, strict=True):
        if a == b:
            continue
        try:
            if abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b))):
                return False
        except ValueError:
            return False
    return True


_LCB_CALL = """
import json, sys
_tests = json.loads(sys.stdin.read())
for _t in _tests:
    _args = [json.loads(x) for x in _t["input"].split("\\n") if x.strip()]
    _got = getattr(Solution(), {func!r})(*_args)
    if json.loads(json.dumps(_got)) != json.loads(_t["output"]):
        sys.exit(1)
"""


def lcb_passes(it: dict[str, Any], code: str, time_per_test: float = 6.0) -> bool:
    tests = json.loads(it["public"]) + _lcb_private(it["private"])
    if not tests:
        return False
    if tests[0].get("testtype") == "functional":
        if not it.get("func"):
            return False
        src = LCB_HEAD + code + _LCB_CALL.format(func=it["func"])
        return run_python(src, timeout=time_per_test * min(len(tests), 10), stdin=json.dumps(tests))[0]
    src = LCB_HEAD + code
    for t in tests:
        ran, out = run_python(src, timeout=time_per_test, stdin=t["input"])
        if not ran or not _same_output(out, t["output"]):
            return False
    return True


def eval_livecodebench(adapter: Any, items: list[dict[str, Any]]) -> dict[str, float]:
    prompts = [lcb_prompt(it) for it in items]
    gens = batch_generate(adapter, prompts, 768)
    ok = 0
    for it, raw in zip(items, gens, strict=True):
        gen = _strip(raw)
        code = gen.split("```", 1)[0]
        if code.strip() and lcb_passes(it, code):
            ok += 1
    return _score(ok, len(items))


def run_coding(adapter: Any, task: str, n: int | None) -> dict[str, float]:
    if task == "humaneval-plus":
        return eval_humaneval_plus(adapter, load_humaneval_plus(n))
    if task == "mbpp-plus":
        return eval_mbpp_plus(adapter, load_mbpp_plus(n))
    if task == "multipl-e-js":
        return eval_multipl_e_js(adapter, load_multipl_e_js(n))
    if task == "cruxeval-o":
        return eval_cruxeval_o(adapter, load_cruxeval(n))
    if task == "livecodebench":
        return eval_livecodebench(adapter, load_livecodebench(n))
    if task == "micro-swe":
        from nothingup.eval.benchmarks import micro_swe

        return micro_swe.eval_micro_swe(adapter, micro_swe.load_micro_swe(n))
    raise ValueError(f"not a coding task: {task}")
