"""An errand on a hired GPU: one command, not a voyage (19 November)

The charter (`charter.py` beside this) sails voyages: a spec, its shards, its ledger, its checkpoints. Some work on a
GPU is none of those, such as cutting a Hugging Face model and reading it on the benchmarks (`thorp.compact_box`).
An errand is that work: the code goes aboard, the environment is synced as for a voyage, a few pinned packages are
added, one command runs, and one folder comes home.

It spends money in the charter's terms, not beside them:

- the quote is put to S5's `charter` policy at the gate, as a voyage's is (class ceiling, verified host, one
  voyage's budget and the week's, the account's credit, the ships out);
- the hire takes a berth, so the errand counts against `max_instances` like any ship;
- the hire and the release go in S3's spend log with what it cost, so the week's spend and `thorp charter audit`
  see it (labelled `thorp:errand-<name>`, so `--release-orphans` finds a lost one);
- the box is released however the errand ends, unless NOTHINGUP_KEEP_BOX is set, as for a voyage.

    python -m nothingup.viable.s1_operations.errand littlelamb --quote       read the market; hires nothing
    python -m nothingup.viable.s1_operations.errand littlelamb               hire, run, bring home, release

As a queue line, on the Vast lane so the Mac lane sails on:

    vast: cmd: [timeout=6h] PYTHONPATH=backend backend/.venv/bin/python -m nothingup.viable.s1_operations.errand littlelamb

The timeout is a backstop: the errand bounds itself (its quote's hours times the terms' overrun), and a timeout's
SIGTERM is caught while the box is hired, so the box is released either way.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import shlex
import time
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable.s1_operations import charter as ch
from nothingup.viable.s1_operations.vast import NoKey, Vast, VastError, api_key, http_transport
from nothingup.viable.s2_coordination import charter as s2
from nothingup.viable.s3_control import charter as s3
from nothingup.viable.s5_policy import charter as s5

REMOTE = ch.REMOTE
POLL_S = 60.0
PULL_EVERY_S = 1200.0  # what the box has written comes home every 20 minutes, as a voyage's rows do
SETUP_HOURS = 0.5  # hire, ssh, the code, the environment and the packages: the charter's fit-outs take 15 to 30 min

# What an errand may run, by name: its command on the box, the packages it needs beyond the torch group (pinned to
# the versions rehearsed on the Mac), and the hours it is quoted for beyond setting up.
ERRANDS = {
    "littlelamb": {
        "what": "LittleLamb's shape cut from Qwen3-0.6B, healed by distillation, read on MMLU/HellaSwag/BoolQ/GSM8K",
        "command": "backend/.venv/bin/python -m thorp.compact_box --out {out} --heal-hours {heal_hours} "
                   "--hidden {hidden} --intermediate {intermediate}",
        "packages": ["transformers==5.22.1", "lm-eval==0.4.13", "datasets==5.2.0", "accelerate==1.16.0"],
        # the heal, its probes (about 3 min each), then the models through the harness: ours took 34 min on a 4090,
        # LittleLamb 19 and the parent about 25 (19 November)
        "hours": lambda a: a.heal_hours + (0.05 * (a.heal_hours / a.probe_hours + 1) if a.probe_hours else 0)
                           + (0.6 if a.bench == "ours" else 1.4),  # fmt: skip
        "gpus": ["RTX 5090", "RTX 4090"],  # first that keeps the terms; the heal is time-boxed, so faster is better
        "fold": lambda *a, **k: fold_lm_eval(*a, **k),  # what came home, into Postgres (defined below)
    },
    # the reasoning teacher's worked solutions for the 21m reasoner (20 November, Justin: "Yes, start building";
    # ships/plans/21m-reasoner-arms-2026-11-20.md §4): Falcon-H1-Tiny-R-90M samples a solution to each of ~40k problems
    # with known answers (ships/lists/r90-problems-v1.jsonl), and the right ones come home. `--heal-hours` is its time box.
    "r90-traces": {
        "what": "Falcon-H1-Tiny-R-90M's worked solutions to problems with known answers, kept when right",
        "command": "backend/.venv/bin/python -m thorp.teacher_traces --problems ships/lists/r90-problems-v1.jsonl "
                   "--out {out} --hours {heal_hours}",
        "packages": ["transformers==5.22.1", "accelerate==1.16.0"],
        "hours": lambda a: a.heal_hours + 0.2,  # the model's download and load
        "gpus": ["RTX 5090", "RTX 4090"],
        "fold": lambda *a, **k: fold_teacher_traces(*a, **k),
    },
    # the 50m plan's breadth teacher (24 November, Justin: "Qwen3-1.7B for breadth need to be used in the plan for
    # aim 5"): Qwen3-1.7B's worked solutions to the same problems, kept when right — the Falcon-independent teacher
    # whose kept solutions become the breadth stage; the receipts name the teacher, which is not the benchmark.
    # 26 November, Justin: "Couldn't we use Qwen 0.6B rather? that's my preference": Qwen3-0.6B, thinking off, short
    # solutions (a 50m student learns better from a teacher nearer its size and from short working: the capacity-gap
    # law, ACL 2025, and Li et al., ACL 2025). Batch 128: the 0.6B's KV cache at 384 new tokens is ~8 GB of a 5090's 32.
    "qwen-breadth": {
        "what": "Qwen3-0.6B's short worked solutions to problems with known answers, kept when right",
        "command": "backend/.venv/bin/python -m thorp.teacher_traces --problems ships/lists/r90-problems-v1.jsonl "
                   "--out {out} --model Qwen/Qwen3-0.6B --hours {heal_hours} --batch 128 --thinking off --max-new 384",
        "packages": ["transformers==5.22.1", "accelerate==1.16.0"],
        "hours": lambda a: a.heal_hours + 0.3,  # the 0.6B's download and load
        "gpus": ["RTX 5090", "RTX 4090"],
        "fold": lambda *a, **k: fold_teacher_traces(*a, **k),
    },
    # the reasoner's arm A (ships/plans/21m-reasoner-arms-2026-11-20.md §2): the 21m cut from Falcon-H1-Tiny-R-90M
    # (thorp/falcon_cut.py, data/compact/falcon-r-21m-cut) healed by copying R-90M's distributions on reasoning text and
    # the teacher's kept solutions, then read: ARC (lm-eval) and the 100-problem probe, student and teacher.
    "falcon-heal": {
        "what": "the 21m Falcon R cut, healed by distillation from Falcon-H1-Tiny-R-90M, read on ARC and the probe",
        "command": "backend/.venv/bin/python -m thorp.falcon_heal --student data/compact/falcon-r-21m-cut --out {out} "
                   "--hours {heal_hours} --traces data/errands/r90-traces-v1/kept.jsonl "
                   "--probe ships/lists/r90-probe-v1.jsonl",
        "packages": ["transformers==5.22.1", "lm-eval==0.4.13", "datasets==5.2.0", "accelerate==1.16.0"],
        "hours": lambda a: a.heal_hours + 0.6,  # the probe and ARC for both models after the heal
        "gpus": ["RTX 5090", "RTX 4090"],
        # what the box needs from home: the cut, and the teacher's kept solutions (paths under data/)
        "carry": lambda a: ["compact/falcon-r-21m-cut/" + f for f in ("config.json", "model.safetensors", "cut.json",
                            "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
                           + ["errands/r90-traces-v1/kept.jsonl"],  # fmt: skip
    },
    # the 50m's aims decay leg, aim 1 (26 November, Justin: "Yes, cap $3"): the teacher's conversations about Australia,
    # the Mac's prompts and checks (scripts/teach_au_talk.py) under vLLM on an H100 (thorp/talk_box.py), ~100,000 asked
    # and time-boxed by `--heal-hours`; every reply comes home as talk.jsonl for scripts/make_50m_talk_pack.py
    "au-talk": {
        "what": "Qwen3-30B-A3B's conversations about Australia under vLLM (FP8 on an H100, 4-bit on a 5090), for the 50m's aims decay leg",
        "command": "backend/.venv/bin/python -m thorp.talk_box --out {out} --n 100000 --first 1000000 --seed 27 "
                   "--hours {heal_hours}",
        "packages": ["vllm==0.11.0", "transformers==4.57.1"],  # as au-ratings: vLLM 0.11.0 wants transformers under 5
        "apt": ["gcc", "libc6-dev"],  # Triton's C helper for the FP8 experts (au-ratings, 21 November)
        "hours": lambda a: a.heal_hours + 0.3,  # the model's download (31 GB FP8, 17 GB 4-bit) and load
        "gpus": ["H100 SXM", "H100 PCIE", "RTX 5090"],  # an H100 first; a 5090 reads the 4-bit release (thorp/talk_box.py)
        "fold": lambda *a, **k: fold_talk(*a, **k),
    },
    # the 7m's rating lessons (21 November, Justin: "coulnd't we speed it up by doing it on vast?", then "Yes, up to $5"):
    # the windows scripts/ratings_au.py chose, rated by Qwen3-30B-A3B in FP8 under vLLM on an H100 (thorp/ratings_box.py,
    # the same rubric as the Mac's teacher); the kept ratings come home as passages.jsonl
    "au-ratings": {
        "what": "Australian passages rated at the classification levels by element, Qwen3-30B-A3B FP8 under vLLM",
        "command": "backend/.venv/bin/python -m thorp.ratings_box --windows data/ratings/au-ratings-v1/windows.jsonl "
                   "--out {out}",
        # transformers pinned under 5: the lock's 5.22.1 has no `all_special_tokens_extended`, which vLLM 0.11.0's
        # tokenizer cache reads (the first hire, 21 November, failed there at the model's load; $0.27)
        "packages": ["vllm==0.11.0", "transformers==4.57.1"],
        # a C compiler: the runtime image has none, and Triton builds a small C helper before its first kernel (vLLM's
        # FP8 experts are Triton); the second hire, 21 November, loaded the model and failed there ($0.43)
        "apt": ["gcc", "libc6-dev"],
        "hours": lambda a: 0.6,  # the ~31 GB model's download and load, then ~15 min of rating
        "gpus": ["H100 SXM", "H100 PCIE"],
        "carry": lambda a: ["ratings/au-ratings-v1/windows.jsonl"],
        "fold": lambda *a, **k: fold_ratings(*a, **k),
    },
}


def fold_ratings(home: Path, name: str, gpu: str | None = None, log=print) -> list[str]:
    """The rated passages into the rating lessons' folder (data/ratings/au-ratings-v1/passages.jsonl), replacing any
    there: scripts/ratings_au.py `shelf` builds the books from it. Returns nothing to register."""
    src = home / "passages.jsonl"
    if not src.exists():
        log(f"fold: {src} is missing: nothing rated came home")
        return []
    dst = paths.data_dir() / "ratings" / "au-ratings-v1" / "passages.jsonl"
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    rows = [json.loads(x) for x in dst.read_text().splitlines() if x.strip()]
    log(f"fold: {sum(r.get('kept', False) for r in rows):,} of {len(rows):,} ratings kept -> {dst} ({gpu or 'box'})")
    return []


# the 70m's restraint lessons (3 December 2026, Justin: "let's just do it on vast", having chosen Inkling to write and
# Olmo to grade so that nothing obliges him to name his models after another lab's): Inkling 2 Mini writes from
# Simple Wikipedia articles and Stack Exchange answers (data/restraint/seeds-v1.jsonl, make_70m_restraint_seeds.py),
# the RLVR verifier checks, Olmo 3.1 32B grades; thorp/app/restraint_box.py. Inkling needs vLLM's nightly build (its
# recipe: vLLM >= 0.35, CUDA 13.2 wheels, verified on H100 and not said for the RTX 5090), so an H100; Olmo's BF16
# weights (64.5 GB) want its 80 GB too, the two served one after the other. `--heal-hours` is the writing time box.
ERRANDS["restraint-teacher"] = {
    "what": "Inkling 2 Mini writes abstention and benign-answer lessons, Olmo 3.1 32B grades them (vLLM nightly, H100)",
    "command": "backend/.venv/bin/python -m nothingup.app.restraint_box --seeds data/restraint/seeds-v1.jsonl --out {out} "
               "--write-hours {heal_hours} --grade-hours 0.6",
    # the recipe's own install line (recipes.vllm.ai/thinkingmachines/Inkling-2-Mini, read 3 December)
    "packages": ["-U", "vllm", "--torch-backend=auto", "--extra-index-url", "https://wheels.vllm.ai/nightly"],
    "apt": ["gcc", "libc6-dev"],  # Triton's C helper, as au-ratings and au-talk needed
    # the writer's time box, the grader's 0.6 h, and the two downloads (20 GB, 64.5 GB) and loads
    "hours": lambda a: a.heal_hours + 0.6 + 0.4,
    "gpus": ["H100 SXM", "H100 PCIE"],
    "carry": lambda a: ["restraint/seeds-v1.jsonl"],
    "fold": lambda *a, **k: fold_restraint(*a, **k),
}


def fold_restraint(home: Path, name: str, gpu: str | None = None, log=print) -> list[str]:
    """The written and graded lessons beside the seeds (data/restraint/teacher-<errand>/); the pack builder reads
    them. Returns nothing to register."""
    dst = paths.data_dir() / "restraint" / f"teacher-{name}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("written.jsonl", "graded.jsonl", "summary.json", "progress.jsonl"):
        if (home / f).exists():
            (dst / f).write_bytes((home / f).read_bytes())
    summary = json.loads((home / "summary.json").read_text()) if (home / "summary.json").exists() else {}
    log(f"fold: {summary.get('grade', {}).get('kept', 0):,} lessons kept of {summary.get('write', {}).get('asked', 0):,} "
        f"written -> {dst} ({gpu or 'box'})")  # fmt: skip
    return []


def fold_talk(home: Path, name: str, gpu: str | None = None, log=print) -> list[str]:
    """The box's conversations beside the Mac's (data/chat/au-talk-teacher-<errand>.jsonl): scripts/make_50m_talk_pack.py
    reads every au-talk-teacher-*.jsonl. Returns nothing to register (the pack builder registers the books)."""
    src = home / "talk.jsonl"
    if not src.exists():
        log(f"fold: {src} is missing: no conversations came home")
        return []
    dst = paths.data_dir() / "chat" / f"au-talk-teacher-{name}.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    rows = [json.loads(x) for x in dst.read_text(encoding="utf-8").splitlines() if x.strip()]
    log(f"fold: {sum(r.get('kept', False) for r in rows):,} of {len(rows):,} conversations kept -> {dst} ({gpu or 'box'})")
    return []


def fold_teacher_traces(home: Path, name: str, gpu: str | None = None, log=print) -> list[str]:
    """The kept solutions, as reasoning books (bare: `<question>Q<think>working<answer>A<end>`), the book name
    `teacher-r90-<errand>`; the summary into S4's outside readings. Returns the books' ids."""
    from nothingup.corpus.reasoning import build, traces
    from nothingup.viable.s4_intelligence import readings

    kept = home / "kept.jsonl"
    if not kept.exists():
        log(f"errand: {kept} is not there; nothing to fold")
        return []
    rows = []
    for x in kept.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        k = json.loads(x)
        rows.append(traces.trace(f"teacher-{k.get('kind') or 'problem'}", k["question"], [traces.think(k["thinking"])],
                                 k["answer"], source=f"teacher:{k.get('teacher')}", rights="falcon-llm-licence"))  # fmt: skip
    ids = build.register(rows, f"teacher-r90-{name}", log=log, render=lambda t: traces.render(t, with_tools=False))
    summary = json.loads((home / "summary.json").read_text()) if (home / "summary.json").exists() else {}
    readings.put(f"teacher-traces-{name}", {**summary, "books": len(ids), "kept": len(rows), "gpu": gpu, "errand": name})
    log(f"errand: {len(rows)} kept solutions into {len(ids)} reasoning books (teacher-r90-{name})")
    return ids


def fold_lm_eval(home: Path, name: str, gpu: str | None = None, log=print) -> list[str]:
    """What a benchmark errand brought home, into S4's outside readings (metasystem.s4_outside_readings, kind `lm-eval`): one
    row a model, named `lm-eval-<model>` as the other kinds are, holding the harness's full results, the headline
    score a task, the held-out bits a piece and the parameter count; our own cut's row adds how it was cut and
    healed. The files under data/errands/ stay as the box wrote them; the rows are the record. Idempotent: a row
    is replaced by the same reading. Returns the names written."""
    from nothingup.viable.s4_intelligence import readings

    PARENT = "Qwen/Qwen3-0.6B"
    LITTLELAMB = "MultiverseComputingCAI/LittleLamb"
    _HEADLINE = {"mmlu": "acc,none", "hellaswag": "acc_norm,none", "boolq": "acc,none", "gsm8k": "exact_match,flexible-extract"}

    def headline(res: dict) -> dict:
        out = {}
        for task, key in _HEADLINE.items():
            row = (res.get("results") or {}).get(task) or {}
            if key in row:
                out[task] = round(float(row[key]), 4)
                se = row.get(key.replace(",", "_stderr,"))
                if isinstance(se, (int, float)):
                    out[task + "_stderr"] = round(float(se), 4)
        return out

    summary = json.loads((home / "summary.json").read_text()) if (home / "summary.json").exists() else {}
    cut = json.loads((home / "cut.json").read_text()) if (home / "cut.json").exists() else {}
    models = {"parent": PARENT, "littlelamb": LITTLELAMB, "ours": f"thorp/{name}"}
    written = []
    for key, model in models.items():
        f = home / "results" / f"{key}.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        reading = {"model": model, "harness": "lm-evaluation-harness", "errand": name, "gpu": gpu,
                   "headline": headline(res), "results": res.get("results"), "n-samples": res.get("n-samples"),
                   "versions": res.get("versions"),
                   "bits_per_piece": (summary.get("bits_per_piece") or cut.get("bits_per_piece") or {}).get(key),
                   "params": (summary.get("params") or {}).get(key)}  # fmt: skip
        if key == "ours":
            reading["cut"] = {k: v for k, v in cut.items() if k != "bits_per_piece"}
            reading["parent"] = PARENT
        rname = "lm-eval-" + model.replace("/", "--")
        readings.put(rname, reading)
        written.append(rname)
    log(f"errand: {len(written)} reading(s) into metasystem.s4_outside_readings: {', '.join(written) or 'none (no results came home)'}")
    weights = home / "model" / "model.safetensors"
    if weights.exists():  # our cut gets a passport like any voyage, its corpus left blank and said so (19 November)
        from nothingup.viable import passport

        events = []
        with contextlib.suppress(Exception):
            events = [json.loads(x) for x in (home / "progress.jsonl").read_text().splitlines() if x.strip()]
        start = next((e for e in events if e.get("event") == "start"), {})
        revision = next((e.get("revision") for e in events if e.get("event") == "parent"), None)
        # the cut's own run row first (2 December): a passport's run key is enforced on every new write
        # (migration f1a2b3c4d5e6), so the errand writes its run as the soup does, then its passport
        from nothingup.viable import ledger

        ledger.recorder().run({"run_id": f"errand-{name}", "name": name, "ship": f"a width cut of {PARENT} (errand)",
                               "spec_json": json.dumps({"errand": "littlelamb", "parent": PARENT, "cut": cut}, sort_keys=True),
                               "hardware": gpu, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": "finished"})  # fmt: skip
        passport.build_derived(
            f"errand-{name}", f"thorp/{name}", PARENT, weights,
            method={"kind": "width cut (compact.narrow_weights)", "hidden": cut.get("hidden"),
                    "intermediate": cut.get("intermediate"), "params": cut.get("params"),
                    "stream_energy_kept": cut.get("stream_energy_kept")},
            heal={"kind": "distillation from the parent (KL)", **(cut.get("healing") or {}),
                  "sources": ["HuggingFaceFW/fineweb-edu sample-10BT", "HuggingFaceH4/ultrachat_200k train_sft"],
                  "chat_share": (start.get("args") or {}).get("chat_share"),
                  "rows_digest": None, "rows_digest_why_blank": "the streamed rows were not hashed on the box"},
            reading={"harness": "lm-evaluation-harness", "headline": (summary.get("benchmarks") or {}).get("ours"),
                     "bits_per_piece": (summary.get("bits_per_piece") or {}).get("ours"), "gpu": gpu},
            parent_revision=revision, log=log)  # fmt: skip
        written.append(f"passport errand-{name}")
    return written


def _offers(vast, gpu: str, t: dict, hours: float) -> list[dict]:
    out = []
    for o in vast.search(gpu, t, limit=3, avoid=ch.avoided_now()):
        storage = float(o.get("storage_cost") or 0.0) * float(t["disk_gb"]) / 730.0  # $/GB/month as $ an hour
        out.append({**o, "hours": round(hours, 2), "storage_dph": round(storage, 4),
                    "cost": round((o["dph"] + storage) * hours, 2)})  # fmt: skip
    return out


def quote(name: str, hours: float, gpus: list[str], vast=None, log=print, max_cost: float | None = None) -> dict:
    """The market for this errand: every class in `gpus`, cheapest offers first, each with the terms it breaks.
    Hires nothing. The first offer of the first class that keeps the terms is the one `sail` takes."""
    t = s5.terms()
    vast = vast or Vast(http_transport(api_key()))
    spent, out_, credit = s3.week_spent(), len(s3.out_now()), vast.credit()
    found = []
    for g in gpus:
        if g not in t["gpus"]:
            log(f"errand: {g} is not a class the terms hire ({', '.join(t['gpus'])})")
            continue
        for q in _offers(vast, g, t, hours):
            q.update(week_spent=spent, credit=credit, instances_out=out_, errand=name)
            q["breaks"] = s3.violations(q, t)
            if max_cost is not None and q["cost"] > max_cost:  # the price the errand was approved at, under the terms
                q["breaks"].append(f"the quote (${q['cost']:.2f}) is over this errand's approved ${max_cost:.2f}")
            found.append(q)
    keep = [q for q in found if not q["breaks"]]
    pick = next((q for g in gpus for q in keep if q["gpu"] == g), None)
    return {"terms": t, "vast": vast, "quotes": found, "pick": pick}


def _release(vast, hire: dict, status: str, log, error: str | None = None) -> None:
    instance, ended = hire["instance"], time.time()
    if os.environ.get("NOTHINGUP_KEEP_BOX"):
        log(f"errand: KEEPING instance {instance} ({status}): NOTHINGUP_KEEP_BOX is set; release it by hand")
        return
    try:
        vast.release(instance)
    except Exception as e:  # noqa: BLE001
        log(f"errand: RELEASE FAILED for instance {instance} ({e!r}): thorp charter audit --release-orphans")
        with contextlib.suppress(Exception):
            from nothingup.viable.s2_coordination import lanes

            lanes.alert(f"[vast] errand instance {instance} ({hire.get('name')}) was NOT released ({e!r}): it is still "
                        "billing - `thorp charter audit --release-orphans`")  # fmt: skip
        return
    s3.record("released", instance=instance, run_id=hire["run_id"], gpu=hire["gpu"], dph=hire["dph"], name=hire["name"],
              started=hire["started"], ended=ended, cost=s3.cost_of(hire, ended), status=status, errand=True,
              **({"error": error[:600]} if error else {}))  # fmt: skip
    log(f"errand: instance {instance} released ({status}); ${s3.cost_of(hire, ended):.2f} for {(ended - hire['started']) / 3600:.2f} h")


def sail(name: str, command: str, packages: list[str], hours: float, gpus: list[str], home: Path, vast=None,
         log=print, sleep=time.sleep, box_factory=None, max_cost: float | None = None,
         carry: list[str] | None = None, apt: list[str] | None = None) -> dict:  # fmt: skip
    """Hire, fit out, run `command` on the box, bring `data/errands/<name>/` home to `home`, release. `carry` is
    files under the data folder (relative to it) put aboard after the code, such as an earlier errand's weights;
    `apt` is system packages the box's image lacks, installed before the pinned Python packages."""
    q0 = quote(name, hours + SETUP_HOURS, gpus, vast=vast, log=log, max_cost=max_cost)
    t, vast, q = q0["terms"], q0["vast"], q0["pick"]
    if q is None:
        why = "; ".join(f"{x['gpu']} ${x['dph']:.3f}/h: {', '.join(x['breaks'])}" for x in q0["quotes"][:4]) or "no offers"
        raise ch.NoOffer(f"no offer keeps the terms for {', '.join(gpus)} ({why})")
    from nothingup.viable import liberty_machine

    liberty_machine.gate_one("charter", {"name": f"errand {name}", "charter": {"quote": q}}, where="errand")
    rid = f"errand-{name}"
    remote_out = f"data/errands/{name}"
    status, error = "lost", None
    with s2.berth(t["max_instances"], rid):
        image, why_image = ch.box_image(t)
        log(f"errand: {q['gpu']} offer {q['offer_id']} at ${q['dph']:.3f}/h, quoted {q['hours']:.1f} h, ${q['cost']:.2f}; image {image} ({why_image})")
        instance = vast.hire(q["offer_id"], image, int(t["disk_gb"]), ch.LABEL + rid)
        hire = {"instance": instance, "run_id": rid, "name": rid, "gpu": q["gpu"], "dph": q["dph"],
                "storage_dph": q.get("storage_dph"), "started": time.time()}  # fmt: skip
        guard = ch._recallable(log)  # a SIGTERM (the lane's timeout, a stop) raises here, so the release still runs
        g = guard.__enter__()
        try:
            from nothingup.viable import store as _store

            with contextlib.ExitStack() as lock_stack:
                with contextlib.suppress(_store.StoreDown, ModuleNotFoundError):
                    if _store.available():
                        sess = lock_stack.enter_context(_store.session())
                        s3.hire_lock(sess)
                        live_out = len(s3.out_now())
                        if live_out >= int(t.get("max_instances", 1)):
                            raise ch.NoOffer(
                                f"{live_out} ship(s) already hired (the terms allow {t.get('max_instances', 1)} at once)"
                            )
                s3.record("hired", **{k: v for k, v in hire.items() if k != "started"}, started=hire["started"],
                          offer=q["offer_id"], machine_id=q.get("machine_id"), quote=q["cost"], quote_hours=q["hours"],
                          errand=True, command=command)  # fmt: skip
            key = ch._public_key(t)
            if key:
                vast.attach_ssh(instance, key)
            provision = ch.PROVISION_PREBUILT_S if image != t["image"] else ch.PROVISION_S
            inst = vast.wait_running(instance, timeout=provision, sleep=sleep)
            actual = float(inst.get("dph_total") or 0.0)
            if actual > 0:
                with contextlib.suppress(Exception):
                    s3.reprice(instance, actual)
                hire["dph"] = actual
            box = (box_factory or (lambda i: ch.Box(i["ssh_host"], i["ssh_port"], log=log)))(inst)
            limit = ch.fitout_limit()
            box.deadline = time.time() + limit if limit else None  # fitting out is bounded as a voyage's is
            box.wait_ssh(timeout_s=ch.BOARD_SSH_S, sleep=sleep, refresh=lambda: vast.show(instance),
                         on_denied=(lambda: vast.attach_ssh(instance, key)) if key else None)  # fmt: skip
            box.bootstrap()
            if hasattr(box, "line_check"):  # a test's box may not time a line
                box.line_check()
            box.put_tar(paths.ROOT, ch.code_carried())
            if carry:
                box.put(paths.data_dir(), carry, dst="data")
            box.sync_env()
            if apt:
                box.sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
                       + " ".join(shlex.quote(x) for x in apt) + " > /dev/null", timeout=600)  # fmt: skip
            box.sh(f"cd {REMOTE} && ~/.local/bin/uv pip install --python backend/.venv/bin/python "
                   + " ".join(shlex.quote(p) for p in packages), timeout=1800)  # fmt: skip
            inner = f"cd {REMOTE} && mkdir -p {remote_out} && {command} > {remote_out}.out 2>&1; echo $? > {remote_out}.exit"
            box.sh(f"rm -f {REMOTE}/{remote_out}.exit; nohup sh -c {shlex.quote(inner)} > /dev/null 2>&1 < /dev/null &", timeout=120)
            box.deadline = None  # the fit-out is over: its bound must not refuse the polls and the pulls
            log(f"errand: {name} is running on instance {instance}")
            deadline = time.time() + hours * float(t["overrun"]) * 3600
            with contextlib.suppress(Exception):
                s3.record("at sea", instance=instance, run_id=rid, deadline=deadline)
            pulled, said = time.time(), ""
            while True:
                sleep(POLL_S)
                r = box.sh(f"cat {REMOTE}/{remote_out}.exit 2>/dev/null; echo '|'; tail -n 1 {REMOTE}/{remote_out}/progress.jsonl 2>/dev/null",
                           check=False, timeout=60, quiet=True)  # fmt: skip
                code, _, last = (r.stdout or "").partition("|")
                last = last.strip()
                if last and last != said:
                    log(f"[box] {last[-300:]}")
                    said = last
                if code.strip():
                    status = "home" if code.strip() == "0" else f"failed (exit {code.strip()})"
                    break
                if time.time() > deadline:
                    status = "overran its deadline"
                    break
                if time.time() - pulled > PULL_EVERY_S:
                    with contextlib.suppress(Exception):
                        box.get(f"{remote_out}/", home, timeout=600)
                    pulled = time.time()
            box.get(f"{remote_out}/", home, timeout=1800)
            box.get(f"{remote_out}.out", home.with_suffix(".out"), timeout=300)
            if status != "home":
                tail = box.sh(f"tail -n 30 {REMOTE}/{remote_out}.out", check=False, timeout=60, quiet=True).stdout or ""
                error = f"{status}: {tail.strip()[-600:]}"
                log(f"errand: {name} {status}; the end of its log:\n{tail.strip()[-2000:]}")
        except ch.Recalled as e:
            status, error = f"recalled ({e})", f"recalled ({e})"
            log(f"errand: {e} while instance {instance} is hired: releasing it")
            raise
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            log(f"errand: {name} failed on instance {instance}, releasing it: {error[-600:]}")
            raise
        finally:
            g.closing()
            try:
                _release(vast, hire, status, log, error=error)
            finally:
                guard.__exit__(None, None, None)
    return {"errand": name, "status": status, "instance": instance, "home": str(home), "gpu": hire["gpu"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="an errand on a hired GPU, within the charter's terms")
    ap.add_argument("errand", choices=sorted(ERRANDS))
    ap.add_argument("--fold", metavar="DIR", help="fold a folder already home into Postgres; hire nothing")
    ap.add_argument("--quote", action="store_true", help="read the market and the terms; hire nothing")
    ap.add_argument("--gpu", action="append", help="the class to hire (repeat for a preference order)")
    ap.add_argument("--heal-hours", type=float, default=1.5)
    # the shape cut from the parent: LittleLamb's own by default (544 x 2,560, 293,258,528 parameters); 464 x 2,560 is
    # 250,133,328, the 250m cut from Qwen (19 November, Justin: "Yes, cut it from Qwen")
    ap.add_argument("--hidden", type=int, default=544)
    ap.add_argument("--intermediate", type=int, default=2560)
    ap.add_argument("--name", help="the errand's folder name (default: <errand>-<date>)")
    ap.add_argument("--max-cost", type=float, help="refuse any quote over this many dollars (the price approved)")
    # the long heal (19 November, Justin: "Yes, do both"): on from an earlier errand's weights, a slice of MMLU every
    # hour that stops a flat heal, and only our cut scored at the end
    ap.add_argument("--start-from", metavar="NAME", help="an errand folder already home: heal on from its weights")
    ap.add_argument("--probe-hours", type=float, default=0.0, help="a slice of MMLU this often in the heal (0: none)")
    ap.add_argument("--bench", default="all", choices=["all", "ours"])
    a = ap.parse_args(argv)
    e = ERRANDS[a.errand]
    name = a.name or f"{a.errand}-{time.strftime('%Y%m%d-%H%M')}"
    hours = float(e["hours"](a))
    gpus = a.gpu or e["gpus"]
    if a.fold:
        e["fold"](Path(a.fold), Path(a.fold).name, gpu=None)
        return 0
    if a.quote:
        q = quote(name, hours + SETUP_HOURS, gpus, max_cost=a.max_cost)
        for x in q["quotes"]:
            print(f"{x['gpu']:10s} offer {x['offer_id']} ${x['dph']:.3f}/h x {x['hours']:.1f} h = ${x['cost']:.2f}"
                  + (f"  BREAKS: {'; '.join(x['breaks'])}" if x["breaks"] else "  keeps the terms"))  # fmt: skip
        p = q["pick"]
        print(f"would hire: {p['gpu']} offer {p['offer_id']} for ${p['cost']:.2f}" if p else "would hire: nothing keeps the terms")
        return 0
    home = paths.data_dir() / "errands" / name
    log = functools.partial(print, flush=True)  # a queued errand's log is a file: unflushed, it read empty while it ran
    command = e["command"].format(out=f"data/errands/{name}", heal_hours=a.heal_hours, hidden=a.hidden,
                                  intermediate=a.intermediate)  # fmt: skip
    carry = [c for c in (e["carry"](a) if e.get("carry") else []) if (paths.data_dir() / c).exists()]
    if a.start_from:
        start = paths.data_dir() / "errands" / a.start_from
        if not (start / "model" / "model.safetensors").exists():
            print(f"errand: {start} holds no model/model.safetensors to heal on from; nothing was hired")
            return 2
        carry = [str(f.relative_to(paths.data_dir())) for f in sorted((start / "model").iterdir()) if f.is_file()]
        carry += [str((start / "cut.json").relative_to(paths.data_dir()))] if (start / "cut.json").exists() else []
        command += f" --start-from data/errands/{a.start_from}"
    if a.probe_hours:
        command += f" --probe-hours {a.probe_hours}"
    if a.bench != "all":
        command += f" --bench {a.bench}"
    try:
        r = sail(name, command, e["packages"], hours, gpus, home, log=log, max_cost=a.max_cost, carry=carry,
                 apt=e.get("apt"))
    except (VastError, NoKey, ch.NoOffer) as err:
        print(f"errand: {err}")
        return 2
    if e.get("fold"):
        try:
            e["fold"](home, name, gpu=r.get("gpu"), log=log)
        except Exception as err:  # noqa: BLE001 - the files are home; `--fold` puts them in later
            log(f"errand: the fold into Postgres failed ({err!r}); the files are in {home}: --fold {home}")
    print(json.dumps(r))
    summary = home / "summary.json"
    if summary.exists():
        print(summary.read_text())
    return 0 if r["status"] == "home" else 1


if __name__ == "__main__":
    raise SystemExit(main())
