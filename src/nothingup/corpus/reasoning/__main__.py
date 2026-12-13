"""`python -m thorp.reasoning build|samples|index`: the reasoning corpus from the command line (thorp/reasoning/build.py)."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nothingup.corpus.reasoning", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write, execute and check the traces; --register enters them in the library")
    b.add_argument("--n", type=int, default=3000)
    b.add_argument("--name", default="pilot-v1")
    b.add_argument("--seed", type=int, default=19)
    b.add_argument("--register", action="store_true")
    b.add_argument("--exclude", default=None, help="earlier builds (comma-separated) whose held-out questions are not trained on")
    b.add_argument("--mix", default="pilot", choices=["pilot", "300k", "300k-book", "page", "21m", "50m", "50m-pack2", "50m-reason", "50m-holes", "7m-units"], help="the kinds' shares (build.MIXES); 50m is pack 1, 50m-pack2 the holes' pass, 50m-reason the reasoning pack, 50m-holes the lookup/units closure pack, 7m-units the units primitive's pack")
    s = sub.add_parser("samples", help="print a few rendered traces of each kind")
    s.add_argument("--name", default="pilot-v1")
    s.add_argument("--k", type=int, default=2)
    sub.add_parser("index", help="build the lookup index and say how big it is")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        from nothingup.corpus.reasoning import build

        build.build(a.n, a.name, a.seed, a.register, exclude=a.exclude, mix=a.mix)
    elif a.cmd == "samples":
        from nothingup.corpus.reasoning import build

        print(build.samples(a.name, a.k))
    else:
        from nothingup.corpus.reasoning import index

        print(json.dumps(index.report(index.load()), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
