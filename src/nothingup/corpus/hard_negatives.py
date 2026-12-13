"""Error-harvested hard-negative flywheel (`thorp/hard_negatives.py`).

Scores a 70m/0.5B checkpoint over pools of real passages (ratings), 5-tool episodes, JS word problems,
and AU chat prompts; harvests ONLY failures and low-margin confusions; and writes a balanced
hard-negative training pack (optionally oversampling non-G real passages to break the 76% G-bias)
plus an auditable failure-breakdown report.

    thorp harvest <spec> --pool <jsonl> --out <jsonl> [--task auto|ratings|tools|js|exact]
                  [--max-reward 0.85] [--upsample-non-g 3] [--limit N]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from nothingup.kernel import protocols as _protocols


def format_marked_lesson(item: dict, *, task: str = "auto") -> str:
    """Render one harvested hard negative into Thorp's marked dialect for decay-leg / SFT training."""
    from nothingup.kernel import grpo_torch

    resolved = grpo_torch.infer_item_task(item) if task in ("auto", "mixed") else task
    prompt = str(item.get("prompt") or item.get("ask") or item.get("text") or "").strip()
    if resolved == "ratings":
        level = str(item.get("gold_rating") or item.get("rating") or item.get("level") or "G")
        if "<question>" in prompt:
            return f"{prompt}<rate><{level}><end>"
        return f"<question>Rate this content under the Australian classification scale:\n{prompt}<rate><{level}><end>"
    if resolved == "tools":
        if item.get("decline"):
            ans = str(item.get("answer") or item.get("gold") or "No tool is needed for this request.")
            return f"<question>{prompt}<answer>{ans}<end>"
        name = item.get("expected_tool") or item.get("expected_name") or item.get("tool_name")
        args = item.get("expected_args") or {}
        call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
        return f"<question>{prompt}<tool_call>{call}</tool_call><end>"
    ans = str(item.get("answer") or item.get("gold") or "")
    think = str(item.get("think") or "")
    t_blk = f"<think>{think}</think>" if think else ""
    return f"<question>{prompt}{t_blk}<answer>{ans}<end>"


def harvest_errors(
    model,
    tok,
    items: list[dict],
    *,
    task: str = "auto",
    context: int = 1024,
    max_new: int = 128,
    max_reward: float = 0.85,
    upsample_non_g: int = 1,
    sandbox=None,
    batch_size: int = 16,
    format_weight: float = 0.1,
    logit_processor=None,
) -> tuple[list[dict], dict]:
    """Run greedy batched inference over `items`, harvest every failure/low-reward item, and summarize error modes."""
    from nothingup.kernel import grpo_torch
    from nothingup.kernel.models import ops

    end_ids = set(tok.encode("<end>")) if hasattr(tok, "encode") else set()
    harvested: list[dict] = []
    by_task: Counter[str] = Counter()
    fail_by_task: Counter[str] = Counter()
    rating_confusions: Counter[str] = Counter()
    total_reward = 0.0

    bs = max(1, int(batch_size))
    for start in range(0, len(items), bs):
        chunk = items[start : start + bs]
        prompts = [tok.encode(str(it.get("prompt") or it.get("ask") or it.get("text") or "")) for it in chunk]
        comps, dones = ops.batched_generate_torch(
            model,
            prompts,
            max_new,
            context,
            stop_ids=end_ids,
            temperature=0.0,
            seed=0,
            logit_processor=logit_processor,
        )
        for it, comp, done in zip(chunk, comps, dones, strict=True):
            text = tok.decode(comp)
            resolved = grpo_torch.infer_item_task(it) if task in ("auto", "mixed") else task
            by_task[resolved] += 1
            score = grpo_torch.composite_reward(
                it, text, done, task=resolved, sandbox=sandbox, format_weight=format_weight
            )
            total_reward += score
            if score < max_reward:
                fail_by_task[resolved] += 1
                gold_lvl = str(it.get("gold_rating") or it.get("rating") or it.get("level") or "")
                if resolved == "ratings" and gold_lvl:
                    rating_confusions[gold_lvl] += 1
                rec = {
                    **it,
                    "task": resolved,
                    "model_output": text,
                    "reward": round(float(score), 4),
                    "stopped": bool(done),
                    "lesson": format_marked_lesson(it, task=resolved),
                }
                reps = max(1, int(upsample_non_g)) if (resolved == "ratings" and gold_lvl and gold_lvl != "G") else 1
                for _ in range(reps):
                    harvested.append(rec)

    n = max(1, len(items))
    report = {
        "total_scored": len(items),
        "mean_reward": round(total_reward / n, 4),
        "harvested_unique_failures": int(sum(fail_by_task.values())),
        "harvested_rows_written": len(harvested),
        "failure_rate": round(sum(fail_by_task.values()) / n, 4),
        "by_task_total": dict(by_task),
        "by_task_failed": dict(fail_by_task),
        "rating_failures_by_gold": dict(rating_confusions),
    }
    return harvested, report


def main(argv: list[str] | None = None) -> int:
    grpo_cli = _protocols.get_hook("grpo_cli_mod")()
    from nothingup.corpus import tokeniser
    from nothingup.kernel import paths, train_torch
    from nothingup.kernel import train_mlx as train

    ap = argparse.ArgumentParser(prog="thorp harvest", description=__doc__.splitlines()[0])
    ap.add_argument("spec", help="voyage spec name or path (latest checkpoint used)")
    ap.add_argument("--pool", required=True, help="JSONL pool of items to score and harvest failures from")
    ap.add_argument("--out", required=True, help="destination JSONL path for harvested hard negatives")
    ap.add_argument("--task", choices=["auto", "exact", "tools", "js", "ratings", "mixed"], default="auto")
    ap.add_argument("--max-reward", type=float, default=0.85, help="harvest items scoring below this reward")
    ap.add_argument("--upsample-non-g", type=int, default=3, help="repeat factor for failed non-G rating passages")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)

    sp = grpo_cli._spec_path(a.spec)
    spec = train.load_spec(sp)
    rid = train.run_id(spec)
    ck = train.latest_checkpoint(rid)
    if ck is None:
        raise SystemExit(f"{rid[:12]} has no checkpoint on this machine")
    state = json.loads((ck / "state.json").read_text())
    tok = tokeniser.load(state["tokeniser_id"])
    model = train_torch.load_model(spec, tok.vocab_size, ck)

    pool_p = paths.resolve(a.pool)
    items = [json.loads(x) for x in pool_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if a.limit:
        items = items[: int(a.limit)]

    sandbox = None
    if a.task in ("js", "mixed", "auto"):
        try:
            from nothingup.corpus.reasoning.sandbox import Sandbox

            sandbox = Sandbox()
        except Exception:  # noqa: BLE001
            sandbox = None

    try:
        harvested, report = harvest_errors(
            model,
            tok,
            items,
            task=a.task,
            context=int(spec["model"]["context"]),
            max_new=a.max_new,
            max_reward=a.max_reward,
            upsample_non_g=a.upsample_non_g,
            sandbox=sandbox,
            batch_size=a.batch_size,
        )
    finally:
        if sandbox is not None:
            sandbox.close()

    out_p = paths.resolve(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for row in harvested:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    rep_p = out_p.with_suffix(".report.json")
    rep_p.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(
        f"harvested {report['harvested_unique_failures']}/{report['total_scored']} failures "
        f"(wrote {report['harvested_rows_written']} rows, mean_reward={report['mean_reward']:.3f}) -> {out_p}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
