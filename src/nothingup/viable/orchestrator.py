"""The orchestrator-worker harness, as a contract rather than a prompt (15 November 2026).

Justin, 15 November: "implement all the options into the charter model". The charter's row is `post.orchestrator` (a leg
value: `none`, `worker` or `orchestrator`); this module is the harness that row names. It is deliberately *not* a voter:
the research is that consensus among samples of one model is mostly theatre -- a homogeneous team adopts the modal answer
(up to 85.5%), abandons correct reasoning (vulnerability up to 70%), and discards answers already in the pool (oracle gap
up to 32.3 points), at 2.1-3.4x the tokens of plain self-correction (Bertalanic and Fortuna, CAIS '26). What survives a
compute-normalised comparison is *voting over independent first answers*, and what actually adds information is
heterogeneity and decomposition -- not clones agreeing.

So the harness does the four things the evidence supports and refuses the fifth:

1. **A delegation contract.** Every task must carry an objective, an output format, the tools it may use and its
   boundaries. Anthropic's account of their own orchestrator is that vague briefs caused duplicated work and gaps, and
   that the contract was the fix. A task without one is refused here rather than sent.
2. **Claims with provenance.** A report is claims, not prose: each has a topic, a comparable value, a locator and the
   evidence it rests on, plus what it *checked and did not find*. Compression to a sentence is where provenance dies.
3. **Contradiction first.** The hub's job at the join is to find where reports disagree, not to summarise them. A
   synthesis-first hub smooths contradictions into a confident paragraph, which is the worst possible output because it
   looks finished.
4. **Five states, never one average.** agree / conflict / one-sided / missing / unsupported. A conflict is not resolved
   by choosing the more confident-sounding claim.
5. **Abstention.** A load-bearing conflict, or coverage below the threshold, returns an abstention that names what would
   settle it. It does not return a best guess wearing a synthesis.

No model, no tokens and no network: `plan`, `work`, `verify` and `judge` are callables the caller supplies, so the
harness is testable on fakes and reads the same under the Mac's model and a hired box's. The fan-out is the caller's to
parallelise; `run` is sequential and deterministic, which is what a reading needs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

STATES = ("agree", "conflict", "one_sided", "missing", "unsupported")


class ContractError(ValueError):
    """A task that cannot be delegated: the hub must say what good looks like before it spends a worker."""


@dataclass(frozen=True)
class Task:
    """One unit of delegated work. Every field is required: the brief is the interface."""

    objective: str
    output_format: str
    tools: tuple[str, ...] = ()
    boundaries: str = ""
    key: str = ""

    def check(self) -> None:
        missing = [f for f in ("objective", "output_format", "boundaries") if not str(getattr(self, f) or "").strip()]
        if missing:
            raise ContractError(
                f"task {self.key or self.objective[:40]!r} has no {', '.join(missing)}: a worker briefed without them "
                "duplicates work or leaves gaps"
            )


@dataclass
class Claim:
    """One thing a worker says it found.

    `value` is the comparable form -- a number, a date, a short answer -- and it is what a contradiction is computed on,
    so the hub never has to average prose. `verified` is the caller's check against an artifact (None: not checked yet);
    an unverified claim is `unsupported` and is never merged into an agreement. `checked_absent` is what the worker
    looked for and did not find: the field that separates "no evidence" from "never asked".
    """

    topic: str
    text: str
    value: str | None = None
    locator: str = ""
    evidence: str = ""
    confidence: float = 0.5
    checked_absent: tuple[str, ...] = ()
    verified: bool | None = None


@dataclass
class Report:
    task: Task
    claims: list[Claim] = field(default_factory=list)
    note: str = ""
    failed: str = ""  # why the worker produced nothing, when it did not


@dataclass
class Finding:
    topic: str
    state: str
    claims: list[Claim]

    @property
    def values(self) -> list[str]:
        return sorted({c.value for c in self.claims if c.value is not None})


@dataclass
class Abstention:
    reason: str
    what_would_change_it: str
    findings: list[Finding]


@dataclass
class Synthesis:
    question: str
    findings: list[Finding]
    decision: str = ""

    @property
    def conflicts(self) -> list[Finding]:
        return [f for f in self.findings if f.state == "conflict"]

    @property
    def missing(self) -> list[Finding]:
        return [f for f in self.findings if f.state == "missing"]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "decision": self.decision,
            "findings": [
                {"topic": f.topic, "state": f.state, "values": f.values,
                 "claims": [{"text": c.text, "value": c.value, "locator": c.locator, "evidence": c.evidence,
                             "confidence": c.confidence, "checked_absent": list(c.checked_absent),
                             "verified": c.verified} for c in f.claims]}
                for f in self.findings
            ],
        }


def classify(reports: Iterable[Report], tasks: Iterable[Task] | None = None, *,
             verify: Callable[[Claim], bool | None] | None = None) -> list[Finding]:
    """The five states, per topic. `verify` may settle a claim's check; a claim it leaves None keeps its own."""
    reports = list(reports)
    topics: dict[str, list[Claim]] = {}
    for rep in reports:
        for c in rep.claims:
            if verify is not None and c.verified is None:
                c.verified = verify(c)
            topics.setdefault(c.topic, []).append(c)
    out: list[Finding] = []
    for topic, claims in topics.items():
        good = [c for c in claims if c.verified is not False]
        bad = [c for c in claims if c.verified is False]
        if len(good) >= 2 and len({c.value for c in good if c.value is not None}) > 1:
            out.append(Finding(topic, "conflict", good))
        elif len(good) >= 2:
            out.append(Finding(topic, "agree", good))
        elif len(good) == 1:
            out.append(Finding(topic, "one_sided", good))
        else:
            out.append(Finding(topic, "unsupported", bad))
        if bad and good:  # keep the refused claims visible beside the finding, without letting them vote
            out.append(Finding(f"{topic} (unverified)", "unsupported", bad))
    named = {f.topic for f in out}
    for t in tasks or ():
        if t.key and t.key not in named and t.key not in topics:
            out.append(Finding(t.key, "missing", []))
    return out


def run(
    question: str,
    *,
    plan: Callable[[str], list[Task]],
    work: Callable[[Task], Report],
    verify: Callable[[Claim], bool | None] | None = None,
    judge: Callable[[str, list[Finding]], str] | None = None,
    min_coverage: float = 0.5,
    allow_conflict: bool = False,
) -> Synthesis | Abstention:
    """Plan, delegate, collect, check, and join -- or abstain.

    `plan(question)` returns the tasks (each with its contract); `work(task)` returns a Report; `verify(claim)` returns
    True (checked against an artifact), False (contradicted) or None (not checked); `judge(question, findings)` writes the
    decision when the findings allow one. A load-bearing conflict, or fewer verified topics than `min_coverage` of the
    tasks asked, returns an Abstention instead.
    """
    tasks = list(plan(question))
    if not tasks:
        return Abstention("no tasks were planned", "a decomposition of the question into at least one briefed task", [])
    for t in tasks:
        t.check()
    reports = [work(t) for t in tasks]
    findings = classify(reports, tasks, verify=verify)
    # a contradiction is evidence, not absence: it counts as coverage, and is then refused below on its own terms
    settled = [f for f in findings if f.state in ("agree", "one_sided", "conflict")]
    asked = len({t.key for t in tasks if t.key}) or len(tasks)
    covered = len({f.topic for f in settled})
    conflicts = [f for f in findings if f.state == "conflict"]
    if covered < max(1, int(round(min_coverage * asked))):
        return Abstention(
            f"only {covered} of {asked} topics came back verified",
            "evidence for the topics that came back missing or unverified",
            findings,
        )
    if conflicts and not allow_conflict:
        topics = ", ".join(f.topic for f in conflicts)
        return Abstention(
            f"the reports contradict each other on: {topics}",
            f"a check that settles {topics} -- the disagreement is the finding, not something to average away",
            findings,
        )
    decision = judge(question, findings) if judge is not None else ""
    return Synthesis(question=question, findings=findings, decision=decision)
