"""Capture (bless) golden-master fixtures for the simulator's output.

Usage
-----
    # Record fixtures from the current environment
    python tests/bless_golden.py --write

    # Compare the current environment against recorded fixtures without
    # touching them (same check the pytest suite performs)
    python tests/bless_golden.py --check

    # Record under a named environment tag, for cross-backend comparison
    python tests/bless_golden.py --write --tag meridian2-tf

Fixtures land in ``tests/golden/<tag>.json``. The default tag is ``reference``,
which is what ``test_golden.py`` enforces.

IMPORTANT: re-blessing is how a deliberate change to the generative process
gets recorded. Never re-bless to make a red test green without first
establishing *why* the numbers moved -- that is the entire purpose of these
fixtures.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

# Allow running as a plain script from anywhere: we need `tests/` on the path
# to import golden_scenarios, and the repo root to import meridian_simulator
# when it is not pip-installed in the active environment.
_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(1, str(_HERE.parent))

import golden_scenarios as G  # noqa: E402

GOLDEN_DIR = pathlib.Path(__file__).resolve().parent / "golden"


def _environment() -> dict:
    """Record what produced these numbers, so a mismatch is explicable."""
    import numpy as np
    import meridian

    env = {
        "meridian": meridian.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
    }
    try:
        from meridian.backend import config as bcfg
        backend = bcfg.get_backend()
        env["meridian_backend"] = getattr(backend, "value", str(backend))
    except Exception:
        env["meridian_backend"] = "unknown"
    try:
        import tensorflow as tf
        env["tensorflow"] = tf.__version__
    except Exception:
        pass
    try:
        import jax
        env["jax"] = jax.__version__
        env["jax_enable_x64"] = bool(jax.config.jax_enable_x64)
    except Exception:
        pass
    return env


def capture() -> dict:
    """Run every scenario and return the full fixture payload."""
    out = {"_environment": _environment(), "scenarios": {}}
    for name in G.SCENARIOS:
        print(f"  running {name} ...", flush=True)
        out["scenarios"][name] = G.digest(G.run_scenario(name))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="record fixtures")
    ap.add_argument("--check", action="store_true",
                    help="compare against recorded fixtures")
    ap.add_argument("--tag", default="reference", help="fixture file name")
    ap.add_argument("--rtol", type=float, default=G.DEFAULT_RTOL,
                    help="relative tolerance for --check "
                         f"(default {G.DEFAULT_RTOL:g})")
    args = ap.parse_args()

    if not (args.write or args.check):
        ap.error("pass --write or --check")

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    path = GOLDEN_DIR / f"{args.tag}.json"

    current = capture()

    if args.write:
        path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        print(f"\nwrote {path}")
        print(f"environment: {current['_environment']}")
        for name, d in current["scenarios"].items():
            print(f"  {name:24s} {d['sha256'][:16]}  "
                  f"kpi_sum={d['stats']['kpi_sum']}")
        return 0

    # --check
    if not path.exists():
        print(f"no fixtures at {path}; run with --write first", file=sys.stderr)
        return 2
    recorded = json.loads(path.read_text())
    print(f"\nrecorded in: {recorded.get('_environment')}")
    print(f"running  in: {current['_environment']}\n")

    bad = 0
    for name in G.SCENARIOS:
        want = recorded["scenarios"].get(name)
        got = current["scenarios"][name]
        if want is None:
            print(f"  {name:24s} NEW (not in fixtures)")
            bad += 1
            continue
        exact = want["sha256"] == got["sha256"]
        problems = G.compare(want, got, rtol=args.rtol)
        if exact:
            print(f"  {name:24s} match (exact)")
        elif not problems:
            # Equivalent but not byte-identical: the expected outcome of a
            # backend or Meridian version change. Not a failure.
            print(f"  {name:24s} match (within rtol={args.rtol:g}, not bit-identical)")
        else:
            bad += 1
            print(f"  {name:24s} MISMATCH")
            for p in problems:
                print(f"        {p}")
    print()
    if bad:
        print(f"{bad} scenario(s) differ from {path.name} beyond rtol={args.rtol:g}")
    else:
        print(f"all {len(G.SCENARIOS)} scenarios equivalent to {path.name}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
