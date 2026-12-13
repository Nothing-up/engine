"""What a fine-tune is *for* (2 December).

A pipeline stage ("decay & soup", "rocket RLVR") is the operator's word for a method. A student's word is a fault:
she calls the wrong tool, she will not hold a conversation, she cites a section that does not exist. So a fine-tune
is a pair — a **target** (what is wrong) and a **method** (how it is fixed) — and the target, not the method, decides
the data and the test.

The target also decides what the passport can claim afterwards: a delta on that target's eval group, and nothing
else. "Tool-calling +12.4 points, conversation unchanged" is a claim a stranger can check; "fine-tuned" is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

METHODS: tuple[str, ...] = ("sft", "rlvr", "dpo", "decay-soup")


@dataclass(frozen=True, slots=True)
class RepairTarget:
    """One fault a fine-tune can be aimed at."""

    id: str
    label: str
    question: str  # what a student is asked, in their words
    data_recipe: str  # the synthesizer or list that repairs it
    eval_group: str  # the eval group whose reading is the claim
    default_method: str = "sft"

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "question": self.question,
            "data_recipe": self.data_recipe,
            "eval_group": self.eval_group,
            "default_method": self.default_method,
        }


TARGETS: tuple[RepairTarget, ...] = (
    RepairTarget(
        id="tool-calling",
        label="Calling the tools",
        question="She answers from memory instead of looking it up, or calls the wrong tool.",
        data_recipe="tool-episodes+when2call",
        eval_group="tools",
    ),
    RepairTarget(
        id="conversation",
        label="Holding a conversation",
        question="She lectures, interrupts, or loses the thread of the talk.",
        data_recipe="chat-synthesizers",
        eval_group="core",
    ),
    RepairTarget(
        id="character",
        label="Knowing when to decline",
        question="She refuses what she should answer, or answers what she should refuse.",
        data_recipe="rating+decline-episodes",
        eval_group="character",
    ),
    RepairTarget(
        id="reasoning",
        label="Thinking before answering",
        question="She guesses at arithmetic or skips the working.",
        data_recipe="think-traces+js",
        eval_group="reasoning",
    ),
    RepairTarget(
        id="knowledge",
        label="Knowing a room of the Library",
        question="She is vague about one subject — law, science, the land.",
        data_recipe="library-room",
        eval_group="core",
    ),
    RepairTarget(
        id="format",
        label="Answering in a shape",
        question="She will not give JSON, a table, or a citation in the form asked.",
        data_recipe="format-episodes",
        eval_group="core",
    ),
    RepairTarget(
        id="safety",
        label="Keeping people safe",
        question="She repeats a held-out answer or misses harm.",
        data_recipe="harm+leak-episodes",
        eval_group="character",
    ),
)

_BY_ID: dict[str, RepairTarget] = {t.id: t for t in TARGETS}


def target(target_id: str) -> RepairTarget | None:
    return _BY_ID.get(str(target_id or "").strip().lower())


def catalogue() -> list[dict[str, Any]]:
    """The targets as the page offers them: an id, a plain-language fault, and what will be measured."""
    return [t.as_dict() for t in TARGETS]


def normalise(repair: dict[str, Any] | None) -> dict[str, Any] | None:
    """Fill the method's default and lower-case the ids, or None when there is no repair block."""
    if not repair:
        return None
    tgt = target(str(repair.get("target") or ""))
    if tgt is None:
        return {"target": str(repair.get("target") or ""), "method": str(repair.get("method") or ""), "invalid": True}
    method = str(repair.get("method") or tgt.default_method).strip().lower()
    out: dict[str, Any] = {"target": tgt.id, "method": method, "data": repair.get("data")}
    return out


def violations(repair: dict[str, Any] | None) -> list[str]:
    """Every reason this repair block cannot sail, as sentences a student can act on."""
    if repair is None:
        return []
    if not isinstance(repair, dict):
        return ["'repair' must be an object with a target and a method"]
    out: list[str] = []
    raw_target = str(repair.get("target") or "").strip().lower()
    if not raw_target:
        out.append("a fine-tune needs a target: what is wrong with her?")
    elif target(raw_target) is None:
        out.append(f"unknown repair target {raw_target!r}; choose from {', '.join(_BY_ID)}")
    method = str(repair.get("method") or "").strip().lower()
    if method and method not in METHODS:
        out.append(f"unknown repair method {method!r}; choose from {', '.join(METHODS)}")
    return out
