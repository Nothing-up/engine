"""Asynchronous off-box checkpoint scorer (`nothingup.viable.s2_coordination.async_score`).

When `execution.defer_generative_evals=True`, multi-GPU boxes run only fast tensor-loss
readings (`ce_bpb`, `task_bpb`, <10 s) on-box, while enqueuing generative evaluations
(`browser_tools`, `bfcl`, `when2call`, `ontology_v2`, `niah`, `ratings`) as durable off-box
`thorp score` jobs that write directly into `fleet.metrics` and `fleet.evals`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nothingup.kernel import paths

DEFAULT_DEFERRED_EVALUATORS: tuple[str, ...] = (
    "browser_tools",
    "bfcl",
    "when2call",
    "ontology_v2",
    "niah",
    "ratings",
)


@dataclass(frozen=True)
class AsyncScoreJob:
    run_id: str
    step: int
    checkpoint_path: str
    evaluators: tuple[str, ...]
    enqueued_at: str
    status: str = "queued"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evaluators"] = list(self.evaluators)
        return d


class AsyncCheckpointScorer:
    """Durable off-box generative evaluation queue & background dispatcher."""

    def __init__(
        self,
        *,
        queue_path: Path | None = None,
        max_workers: int = 2,
        runner=None,
    ):
        self.queue_path = queue_path or (paths.data_dir() / "async_score_queue.jsonl")
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="thorp-score")
        self._runner = runner or self._default_runner
        self._futures: list[Future[dict[str, Any]]] = []

    @staticmethod
    def _default_runner(job: AsyncScoreJob) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-m",
            "thorp",
            "score",
            job.run_id,
            "--step",
            str(job.step),
            "--evaluators",
            ",".join(job.evaluators),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return {
            "run_id": job.run_id,
            "step": job.step,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-400:],
            "stderr_tail": proc.stderr[-400:],
        }

    def enqueue(
        self,
        run_id: str,
        step: int,
        checkpoint_path: str | Path,
        evaluators: list[str] | tuple[str, ...] | None = None,
        *,
        dispatch: bool = True,
    ) -> AsyncScoreJob:
        evals = tuple(evaluators) if evaluators else DEFAULT_DEFERRED_EVALUATORS
        job = AsyncScoreJob(
            run_id=str(run_id),
            step=int(step),
            checkpoint_path=str(checkpoint_path),
            evaluators=evals,
            enqueued_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        with open(self.queue_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(job.to_dict(), sort_keys=True) + "\n")
        if dispatch:
            self._futures.append(self._executor.submit(self._runner, job))
        return job

    def pending_jobs(self) -> list[dict[str, Any]]:
        if not self.queue_path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in self.queue_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def wait_all(self, timeout: float | None = None) -> list[dict[str, Any]]:
        results = [f.result(timeout=timeout) for f in self._futures]
        self._futures.clear()
        return results

    def close(self) -> None:
        self._executor.shutdown(wait=True)


def score_checkpoint_and_gate(
    run_id: str,
    step: int,
    ckpt_path: str | Path,
    *,
    stage_ordinal: int,
    scores_override: dict[str, Any] | None = None,
    auto_advance: bool = False,
    eval_runner=None,
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score a kept checkpoint (e.g. `ema.safetensors`) with Top-100 MCP eval and evaluate its stage gate."""
    from nothingup.eval.top100_mcp_eval import evaluate_top100_mcp
    from nothingup.viable.s2_coordination.stage_gate import evaluate_stage_gate

    p = Path(ckpt_path)
    mcp_report: dict[str, Any] | None = None
    scores: dict[str, Any] = dict(scores_override or {})

    if eval_runner is not None:
        mcp_report = evaluate_top100_mcp(eval_runner, items=items)
        scores.setdefault("top100_mcp", mcp_report["accuracy"])
        scores.setdefault("top100_mcp_slices", dict(mcp_report["slices"]))
        scores.setdefault("extra_key_rejections", mcp_report["extra_key_rejections"])

    gate = evaluate_stage_gate(int(stage_ordinal), scores, auto_advance=auto_advance)
    return {
        "run_id": str(run_id),
        "step": int(step),
        "checkpoint_path": str(p),
        "stage": int(stage_ordinal),
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "scores": scores,
        "top100_mcp": mcp_report,
        "gate": gate,
    }
