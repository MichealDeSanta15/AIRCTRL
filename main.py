"""Entry point for packaging.

Build tools are given a script outside the package on purpose. Pointing them at
`airctrl/__main__.py` instead makes Nuitka treat that file's directory as the import
root, which flattens the package: `airctrl.types` becomes top-level `types` and
shadows the standard library module of the same name, producing a circular-import
crash at startup. A thin launcher keeps the `airctrl` package intact.
"""
from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    from airctrl.__main__ import main as airctrl_main

    return airctrl_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
