"""AutoRL on the charter: a supervisor that reads a voyage as it runs (17 November 2026).

The reading is Tang et al., "AutoRL: A Multi-Agent System towards Autonomous Reinforcement Learning"
(arXiv:2611.17790, 13 Nov 2026): four Perceptors watch a training run, three Proposers diagnose and debate, and an
Orchestrator applies a change either live (HOT) or from a checkpoint (COLD). The paper's arm is an RL recipe on
Qwen3; ours is a chartered voyage on a 300k hull, and its interventions are charter values rather than code patches.

This package is two things, and it keeps them apart:

- **The reading (T0).** `stream` reads what a voyage has written down, `perceptors` turns it into signals with
  evidence, `faults` holds the faults whose answer is known, and `replay` scores detection against them. It reads
  the ledger and trains nothing.
- **The loop (T1).** `supervisor` turns a signal into a charter delta, checks it against the store, and (only under
  a signed grant, and only COLD) stops the voyage, adds the arm seeded from its checkpoint and queues it.

What it may not do is the point of the design. The supervisor never changes a signed charter value: an
intervention is an **arm**, and only Justin's signature rolls an arm into a version. The queue is edited only on
his words (S5 policy `queue`), so a grant is his words, bounded by run, kind, parameter, count and date. Where the
paper's Orchestrator has standing authority over a training job, ours has standing authority over one named voyage
for a stated number of interventions.

The three streams a Perceptor can be given are named, because the gap between them is the first finding:

- `curve` — the per-step metrics (`loss`, `lr`, `step_ms`, `tokens_per_s`, `grad_norm`, `mem_gb`, evals);
- `status` — the run's own status line (a runtime receipt: OOM, killed, overran, recalled);
- `fitout` — what happened before any metric existed (a spec refused, a corpus empty, a tokeniser with no marks).
  Nothing here reads it yet; T0 measures how much that costs.
"""

from __future__ import annotations

__all__ = ["stream", "perceptors", "faults", "replay", "supervisor"]
