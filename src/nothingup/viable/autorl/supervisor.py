"""T1: the loop. A signal becomes a charter delta, the store checks it, and a signed grant lets it act.

The authority model is the whole design, and it is narrower than the paper's on purpose:

1. A **Proposer** may only name a value of the charter. It cannot write code, edit a spec, or change a signed
   value. Every candidate is a small delta on parameters the signal already named, so a proposal is legible to a
   person who has never seen the paper.
2. An intervention is an **arm**: a delta on the current version, rendered into a new spec, after the same
   `validate` and gate every other arm passes. It never becomes the base. Only Justin's signature rolls an arm
   into a version, so the supervisor can propose a better recipe but cannot make one current.
3. Acting needs a **grant**: his words, bounded by run, fault kind, parameter, count and date. The queue is edited
   only on those words (S5 policy `queue`), which is why the grant carries them rather than the act inventing them.
4. The intervention is **COLD**: the voyage is stopped at a step boundary, the arm is rendered with
   `seeded_from` pointing at the checkpoint, and the queue sails it. The paper's HOT channel — a live change to a
   running trainer — has no counterpart here yet, because the trainer polls nothing.

The chain from a fault to a new run is therefore: signal → proposal → grant check → stop → arm (seeded) → queue →
ledger. Each link is a record, and `lineage` reads the chain back out of the charter store.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date

from nothingup.kernel import paths
from nothingup.viable import charter_render as R
from nothingup.viable import charter_store as S
from nothingup.viable.autorl.perceptors import Signal
from nothingup.viable.autorl.stream import RunStream
from nothingup.viable.s2_coordination import proc_table

# ---------------------------------------------------------------- the candidates
# One delta per fault kind, read off the current values so an arm is a change from where the ship is, not a
# constant. Each is the smallest lever that answers the question the signal asked.


def _half(v, floor=1e-5):
    return max(floor, round(float(v) / 2, 8))


CANDIDATES = {
    "loss_spike": lambda s, v: {"optim.lr": _half(v.get("optim.lr", 1e-4))},
    "grad_blowup": lambda s, v: {
        "optim.grad_clip": round(max(0.5, float(v.get("optim.grad_clip", 1.0)) / 2), 4),
        "optim.lr": _half(v.get("optim.lr", 1e-4)),
    },
    "nonfinite": lambda s, v: {"optim.lr": _half(v.get("optim.lr", 1e-4))},
    "lr_jump": lambda s, v: (
        {"optim.warmup_steps": int(v.get("optim.warmup_steps", 100)) * 2}
        if s.step <= int(v.get("optim.warmup_steps", 100)) * 2
        else {"optim.lr": _half(v.get("optim.lr", 1e-4))}
    ),
    "stagnation": lambda s, v: {"optim.min_lr_ratio": 0.3},
    "throughput_collapse": lambda s, v: {
        "optim.batch_tokens": max(4096, int(v.get("optim.batch_tokens", 32768)) // 2)
    },
    "stall": lambda s, v: {"eval.every_steps": int(v.get("eval.every_steps", 640)) * 2},
    "mem_jump": lambda s, v: {
        "optim.batch_tokens": max(4096, int(v.get("optim.batch_tokens", 32768)) // 2)
    },
    "starved": lambda s, v: {"data.passes": max(1, int(v.get("data.passes", 4)) - 1)},
    "plateau": lambda s, v: {"optim.min_lr_ratio": 0.3},
    "regression": lambda s, v: {"optim.lr": _half(v.get("optim.lr", 1e-4))},
    "catastrophe": lambda s, v: {"optim.lr": _half(v.get("optim.lr", 1e-4))},
    "milestone_missed": lambda s, v: {"optim.lr": _half(v.get("optim.lr", 1e-4))},
    "overran": lambda s, v: {"eval.every_steps": int(v.get("eval.every_steps", 640)) * 2},
    "oom": lambda s, v: {
        "optim.batch_tokens": max(4096, int(v.get("optim.batch_tokens", 32768)) // 2)
    },
}

EXPECT = {
    "train": "the signal that fired stops firing, and the loss keeps falling",
    "data": "the same shelf is read at the rate it was read before the fault",
    "eval": "a new best on the reading that went flat, within a pass",
    "efficiency": "the voyage finishes inside its quote",
}


@dataclass(frozen=True)
class Proposal:
    """A candidate intervention: one arm, its delta, and the evidence it rests on."""

    signal: Signal
    size: str
    version: int
    arm: str
    sets: dict
    proves: tuple[str, ...]
    why: str
    expect: str

    def rows(self) -> tuple[str, ...]:
        return tuple(k for k in self.sets if k not in ("seeded_from",))

    def plan(self) -> str:
        delta = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(self.sets.items()))
        return (
            f"{self.arm} on the {self.size} charter v{self.version}: {delta}\n"
            f"  because {self.signal.kind} at step {self.signal.step} of {self.signal.run_id[:8]}: "
            f"{self.signal.evidence}\n"
            f"  expect {self.expect}"
        )


def _key(kind: str) -> str:
    return "autorl-" + re.sub(r"[^a-z0-9]+", "-", kind.lower()).strip("-")


def _free_key(size: str, kind: str) -> str:
    """An arm's key, suffixed when a previous intervention of the same kind already holds the name."""
    base = _key(kind)
    taken = {a["key"] for a in S.arms(size)}
    if base not in taken:
        return base
    n = 2
    while f"{base}-v{n}" in taken:
        n += 1
    return f"{base}-v{n}"


def propose(stream: RunStream, signal: Signal, *, values: dict | None = None) -> tuple[Proposal | None, list[str]]:
    """A delta for the signal, and every reason it cannot be an arm (empty when it can)."""
    size = stream.size or ""
    version = stream.version or 0
    if not size or not version:
        return None, ["the run's spec names no charter, so there is no version to add an arm to"]
    fn = CANDIDATES.get(signal.kind)
    if fn is None:
        return None, [f"no candidate answers a {signal.kind} signal yet"]
    values = values if values is not None else S.values(size, version)
    sets = fn(signal, values)
    proves = tuple(k for k in sets if k not in ("seeded_from",))
    cat = R.Catalogue.load()
    problems = R.validate(cat, size, values, sets)
    if problems:
        return None, problems
    proposal = Proposal(
        signal=signal,
        size=size,
        version=version,
        arm=_free_key(size, signal.kind),
        sets=sets,
        proves=proves,
        why=f"an AutoRL intervention on a {signal.kind} signal: {signal.evidence}",
        expect=EXPECT.get(signal.perceptor, "the fault stops, and the voyage's own reading improves"),
    )
    return proposal, []


# ---------------------------------------------------------------- the grant


@dataclass
class Grant:
    """Justin's standing words: which runs, which faults, which parameters, how many, until when."""

    words: str
    runs: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    most: int = 1
    until: str = ""
    signed: str = field(default_factory=lambda: date.today().isoformat())

    def save(self) -> Grant:
        path = _grants_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = load()
        rows.append(self)
        path.write_text(json.dumps([g.__dict__ for g in rows], indent=1) + "\n")
        return self

    def check(self, proposal: Proposal, run_id: str, used: list[dict] | None = None) -> list[str]:
        """Every reason this grant does not cover the intervention (empty when it does)."""
        out: list[str] = []
        if not (self.words or "").strip():
            out.append("a grant carries Justin's words: the queue is edited only on them")
        if self.until and date.today() > date.fromisoformat(self.until):
            out.append(f"the grant expired on {self.until}")
        if self.runs and not any(_same(run_id, r) for r in self.runs):
            out.append(f"the grant covers {', '.join(self.runs)}, not {run_id[:8]}")
        if self.kinds and proposal.signal.kind not in self.kinds:
            out.append(f"the grant covers {', '.join(self.kinds)}, not {proposal.signal.kind}")
        if self.params:
            stray = [k for k in proposal.sets if k not in self.params and k != "seeded_from"]
            if stray:
                out.append(f"the grant covers {', '.join(self.params)}, not {', '.join(stray)}")
        if used is not None and len(used) >= self.most:
            out.append(f"the grant allows {self.most} intervention(s) and {len(used)} are taken")
        return out


def _same(run_id: str, pattern: str) -> bool:
    return run_id == pattern or run_id.startswith(pattern) or pattern == "*"


def _grants_path():
    return paths.data_dir() / "autorl" / "grants.json"


def load() -> list[Grant]:
    path = _grants_path()
    if not path.exists():
        return []
    try:
        rows = json.loads(path.read_text())
    except ValueError:
        return []
    out = []
    for r in rows:
        try:
            out.append(
                Grant(
                    words=r["words"],
                    runs=tuple(r.get("runs") or ()),
                    kinds=tuple(r.get("kinds") or ()),
                    params=tuple(r.get("params") or ()),
                    most=int(r.get("most", 1)),
                    until=r.get("until", ""),
                    signed=r.get("signed", ""),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def covering(proposal: Proposal, run_id: str, used: list[dict] | None = None) -> Grant | None:
    """The first live grant that covers this intervention."""
    for grant in load():
        if not grant.check(proposal, run_id, used):
            return grant
    return None


# ---------------------------------------------------------------- acting


def interventions(size: str) -> list[dict]:
    """The arms this supervisor has added to a size's charter, newest first, with what seeded them.

    The arm is its own receipt: the delta, the reason, the expectation, the version and the run it was grown from
    are all rows of `fleet.charter_experiments`. Nothing else needs to be written down.
    """
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        rows = s.execute(
            text(
                "select key, name, delta, version, seeds, spec, why, expect from fleet.charter_experiments "
                "where charter = :c and delta ? 'seeded_from' and key like 'autorl-%' order by ordinal desc"
            ),
            {"c": S.key_of(size)},
        ).mappings()
        return [dict(r) for r in rows]


def act(
    proposal: Proposal,
    *,
    run_id: str | None = None,
    stop=None,
    queue: bool = True,
    dry_run: bool = True,
    resume_step: int | None = None,
) -> dict:
    """Apply one intervention, or say what it would do.

    `stop` is the callable that ends the voyage (the CLI passes `stop_run`); without it, or with `dry_run`, nothing
    is written and nothing is stopped. `queue=False` adds the arm but leaves the sailing to a person.
    """
    run_id = run_id or proposal.signal.run_id
    used = [r for r in interventions(proposal.size) if run_id[:8] in json.dumps(r.get("delta"))]
    grant = covering(proposal, run_id, used)
    if grant is None:
        reasons = []
        for g in load():
            reasons.extend(g.check(proposal, run_id, used))
        raise PermissionError(
            "no grant covers this intervention"
            + (": " + "; ".join(reasons) if reasons else " (there is no grant in data/autorl/grants.json)")
        )

    out = {
        "run_id": run_id,
        "arm": proposal.arm,
        "sets": dict(proposal.sets),
        "version": proposal.version,
        "grant": grant.words,
        "queued": False,
        "stopped": False,
    }
    if resume_step is not None:
        out["sets"]["seeded_from"] = {"run": run_id, "step": int(resume_step)}
    if dry_run:
        out["plan"] = proposal.plan()
        return out

    if stop is not None:
        stop(run_id)
        out["stopped"] = True

    from nothingup.viable import charter_arms

    added = charter_arms.add_arm(
        proposal.size,
        proposal.arm,
        sets=out["sets"],
        proves=list(proposal.proves),
        kind="experiment",
        seeds=[1],
        why=proposal.why,
        expect=proposal.expect,
        version=proposal.version,
        write=True,
    )
    out["spec"] = added["specs"][0][0] if added.get("specs") else None

    if queue and out["spec"]:
        from nothingup.viable.s2_coordination import queue_store

        line = f"fitouts/{out['spec']}"
        queue_store.add(line, by=f"justin: {grant.words}")
        out["queued"] = True
        out["line"] = line
    return out


def stop_run(run_id: str, *, kill=None) -> int:
    """SIGTERM the process sailing this run, found by its run id in the command line.

    The trainer turns SIGTERM into a checkpoint and a stop (`train.stoppable`), which is the only live control it
    has. The caller waits for the ledger to show the run stopped before adding the arm: an arm grown from a
    checkpoint the voyage has not written yet would seed from the wrong step.
    """
    # ProcTableUnavailable propagates: not being able to look is not the same
    # as the voyage having already stopped.
    table = proc_table.read_table()
    excluded = proc_table.self_and_ancestors(table, os.getpid())
    pids = sorted(proc.pid for proc in table.values() if proc.pid not in excluded and run_id in proc.command)
    if not pids:
        raise LookupError(f"no process is sailing {run_id[:8]}: the voyage has already stopped")
    for pid in pids:
        try:
            if kill is not None:
                kill(pid)
                continue
            import signal

            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    return len(pids)
