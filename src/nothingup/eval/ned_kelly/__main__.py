"""Ned Kelly's command line: the dataset, the reading, one move, one payload.

    python -m thorp.ned_kelly dataset --n 400 --seed 0       # generate the frozen JSONL
    python -m thorp.ned_kelly eval --run 300k@c4-mix-parallel-swiglu --limit 200
    python -m thorp.ned_kelly classify "what happened overnight?"
    python -m thorp.ned_kelly demo "what happened overnight?"   # the full payload, stub fetch

The demo is the harness side end to end — classifier, window, fetch, admission, sections —
without a key or a model, which is the version that went into the terminal first.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from nothingup.eval.ned_kelly import dataset
from nothingup.eval.ned_kelly.classify import classify, explain
from nothingup.eval.ned_kelly.intervals import LABELS, aware_now


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nothingup.eval.ned_kelly", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("dataset", help="generate the frozen interval JSONL")
    d.add_argument("--n", type=int, default=dataset.DEFAULT_N)
    d.add_argument("--seed", type=int, default=dataset.DEFAULT_SEED)
    d.add_argument("--force", action="store_true", help="overwrite an existing dataset")

    e = sub.add_parser("eval", help="the confusion-matrix reading")
    e.add_argument("--run", help="a finished run's name (else the heuristic alone)")
    e.add_argument("--step", type=int, help="a checkpoint step of that run")
    e.add_argument("--limit", type=int, help="read only the first N items")

    c = sub.add_parser("classify", help="one move from one utterance")
    c.add_argument("question")
    c.add_argument("--run", help="a finished run's name (else the heuristic)")
    c.add_argument("--tz", default="Australia/Brisbane")
    c.add_argument("--now", help="ISO local instant; defaults to now in --tz")

    m = sub.add_parser("demo", help="the full payload for one utterance (stub fetch, no key)")
    m.add_argument("question")
    m.add_argument("--run", help="a finished run's name (else the heuristic)")
    m.add_argument("--tz", default="Australia/Brisbane")
    m.add_argument("--now", help="ISO local instant; defaults to now in --tz")

    args = parser.parse_args(argv)
    if args.command == "dataset":
        p = dataset.write(n=args.n, seed=args.seed, force=args.force)
        print(f"wrote {p}")
        print(f"gold balance: {dataset.label_balance(dataset.load())}")
        return 0
    if args.command == "eval":
        from nothingup.eval.ned_kelly.eval import evaluate

        evaluate(run=args.run, limit=args.limit, step=args.step)
        return 0
    tz = args.tz
    now = datetime.fromisoformat(args.now) if getattr(args, "now", None) else datetime.now(ZoneInfo(tz))
    now = aware_now(now, tz)
    if args.command == "classify":
        move, classifier = classify(args.question, now, tz, run=args.run)
        print(f"{LABELS[move]}\t({explain(move)}; {classifier})")
        return 0
    if args.command == "demo":
        from nothingup.eval.ned_kelly.pipeline import answer

        out = answer(args.question, now, tz, run=args.run)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
