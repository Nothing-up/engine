"""Ned Kelly's classifier: the six-way move from the words, the clock and the zone.

Two readers, one contract ``classify(question, now, tz) -> (hours, provenance)``:

- ``heuristic`` — a keyword table that deliberately ignores the clock, so it is the *floor* on
  the clock-conditioned items the task exists for, never the oracle.
- ``checkpoint`` — a finished run's checkpoint read zero-shot by likelihood, exactly as the fleet
  reads When2Call: the prompt ends in ``hours: `` and each continuation (``1 4 8 16 24 0``) is
  scored by its mean loss a piece; the lowest wins. Generation is never asked of a 300k model
  that cannot write a clean call.

The model's entire job is this move. The window, the fetch and the prose are the harness's.
"""

from __future__ import annotations

import re
from datetime import datetime

from nothingup.eval.ned_kelly.intervals import CONTINUATIONS, GRID, HOURS
from nothingup.kernel import protocols as _protocols

PROMPT = "time: {iso}\nplace: {tz}\nhour: {hour}\nask: {utterance}\nhours: "


def prompt_for(question: str, now: datetime, tz: str) -> str:
    """The classifier prompt: the same three fields the task is conditioned on, nothing else."""
    return PROMPT.format(iso=now.isoformat(timespec="minutes"), tz=tz, hour=now.hour, utterance=question.strip())


# ---- the heuristic (the floor) ------------------------------------------------------------


def heuristic(question: str, now: datetime | None = None, tz: str | None = None) -> int:
    """The keyword table. Reads the words only; the clock and zone are accepted for the contract
    but not read, which is exactly what keeps it a floor on the clock items."""
    low = question.lower()
    m = re.search(r"(?i)\b(?:last|past|over the last|over the past)\s+(\d{1,2})\s+hours?\b", low)
    if m:
        n = int(m.group(1))
        return n if n in HOURS else 0
    if re.search(r"(?i)\bovernight\b|\bwhile (?:i|I) (?:was asleep|slept)\b|\blast night\b|\bsince (?:I )?(?:went|was going) to bed\b", low):
        return 8
    if re.search(r"(?i)\byesterday\b|\bthe last day\b|\bthe past day\b|\b24 hours\b|\b24h\b", low):
        return 24
    if re.search(r"(?i)\bthe last hour\b|\bthe past hour\b|\ban hour ago\b", low):
        return 1
    if re.search(r"(?i)\bthis morning\b|\bsince (?:I )?woke\b|\bsince dawn\b|\bthis afternoon\b|\bthis evening\b|\btonight\b", low):
        return 4
    if re.search(r"(?i)\btoday\b|\bso far today\b", low):
        return 8
    return 0


# ---- the checkpoint reader (the measurement) ---------------------------------------------


def _model_scorer(run: str, step: int | None = None):
    """The run's model, tokeniser and a scorer factory ``make(question, now, tz) -> scorer``.
    Imported lazily so the dataset and heuristic paths never touch model loading. The prompt's
    pieces are the same for every continuation, so only the continuation's own pieces are paid
    for, as ``when2call.score`` does."""
    import numpy as np

    chat = _protocols.get_hook("chat_mod")()
    from nothingup.kernel.models import ops

    model, tok, _spec, _ckpt = chat.load(run, step)

    def make(question: str, now: datetime, tz: str):
        head = tok.encode(prompt_for(question, now, tz))

        def scorer(continuation: str) -> float:
            cont = tok.encode(continuation)
            if not cont:
                return float("inf")
            seq = np.asarray([[*head, *cont]], dtype=np.int32)
            ce = ops.token_ce(model, seq[:, :-1], seq[:, 1:])
            return float(np.asarray(ce)[0, -len(cont) :].mean())

        return scorer

    return make


def classify_checkpoint(question: str, now: datetime, tz: str, run: str, step: int | None = None) -> tuple[int, str]:
    """The likelihood reading: each continuation's mean loss a piece after the shared prompt;
    the lowest wins. Provenance is `checkpoint:<run>`."""
    make = _model_scorer(run, step)
    score = make(question, now, tz)
    losses = {h: score(CONTINUATIONS[h]) for h in GRID}
    best = min(losses, key=losses.get)  # type: ignore[arg-type]
    return best, f"checkpoint:{run}"


def classify(question: str, now: datetime, tz: str, *, run: str | None = None, step: int | None = None) -> tuple[int, str]:
    """One move. With ``run`` the checkpoint reading (``NED_KELLY_RUN`` in the terminal), else the
    heuristic, so the harness side is testable before any model can do the job."""
    if run:
        return classify_checkpoint(question, now, tz, run, step)
    return heuristic(question), "heuristic"


def explain(hours: int) -> str:
    """The move as prose the terminal shows (the harness's words, not the model's)."""
    return f"the last {hours} hours" if hours in HOURS else "declined (outside the 1/4/8/16/24 grid)"
