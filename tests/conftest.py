"""Shared pytest configuration.

Puts this directory and the repo root on ``sys.path`` so test modules can
import the local helper module ``golden_scenarios`` and the package itself
without depending on pytest's import mode or on the package being installed
in the active environment.
"""

from __future__ import annotations

import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
