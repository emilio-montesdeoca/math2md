"""Entrypoint for ``python -m math2md``."""

from __future__ import annotations

import sys

from math2md.cli import main

if __name__ == "__main__":
    sys.exit(main())
