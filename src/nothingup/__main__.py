"""`python -m nothingup` entrypoint."""

from __future__ import annotations

import sys

from nothingup.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
