"""Golden-master regression tests.

These pin the actual numbers the simulator produces for a fixed set of
``(config, seed)`` scenarios, so that a refactor, a dependency bump or a
backend change cannot silently alter the generative process.

If one of these fails, do NOT re-bless the fixtures to make it green. Work out
why the numbers moved first. Re-blessing is for deliberate, understood changes:

    python tests/bless_golden.py --write

Comparison is numeric within ``rtol`` rather than byte-exact, because exact
equality is not achievable across environments -- moving Meridian 1.7.0 ->
2.2.2 on the same TensorFlow backend already shifts one KPI cell by a relative
9.0e-8 (below float32 epsilon) from an op-order change inside Meridian.
Structure (channel names and ordering) is compared exactly, because a
reordering misattributes ROI downstream even when the values are intact.
"""

from __future__ import annotations

import json
import pathlib

import pytest

import golden_scenarios as G

GOLDEN = pathlib.Path(__file__).resolve().parent / "golden" / "reference.json"


@pytest.fixture(scope="module")
def recorded():
    if not GOLDEN.exists():
        pytest.skip(f"no golden fixtures at {GOLDEN}; "
                    "run `python tests/bless_golden.py --write`")
    return json.loads(GOLDEN.read_text())


@pytest.fixture(scope="module")
def rtol(recorded):
    """Tight tolerance in the recorded environment, looser across environments.

    In the environment the fixtures were recorded in, the numbers must match
    essentially exactly -- that is what catches an unintended change from a
    refactor. Running against a different Meridian version or backend, the
    comparison has to absorb Meridian's own internal float width; see
    ``CROSS_ENV_RTOL`` for the measured mechanism.
    """
    import sys
    import pathlib

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import bless_golden

    current = bless_golden._environment()
    same = G.environments_match(recorded.get("_environment", {}), current)
    return G.DEFAULT_RTOL if same else G.CROSS_ENV_RTOL


@pytest.mark.parametrize("name", sorted(G.SCENARIOS))
def test_scenario_matches_golden(name, recorded, rtol):
    want = recorded["scenarios"].get(name)
    if want is None:
        pytest.fail(
            f"scenario {name!r} has no recorded fixture. If it is new, record "
            f"it with `python tests/bless_golden.py --write`."
        )
    got = G.digest(G.run_scenario(name))
    problems = G.compare(want, got, rtol=rtol)
    assert not problems, (
        f"scenario {name!r} diverged from the golden master "
        f"(recorded under {recorded.get('_environment')}, rtol={rtol:g}):\n  "
        + "\n  ".join(problems)
    )


def test_every_scenario_is_recorded(recorded):
    """Guard against a scenario being added without being blessed."""
    missing = sorted(set(G.SCENARIOS) - set(recorded["scenarios"]))
    assert not missing, (
        f"scenarios defined but never recorded: {missing}. "
        f"Run `python tests/bless_golden.py --write`."
    )


def test_digest_is_deterministic_within_a_process():
    """Two runs of the same config in one process must agree exactly.

    This is the property the old `test_reproducibility_with_advanced_features`
    checked. It is kept because it isolates a different failure: unseeded
    randomness inside a single process, as opposed to drift across versions.
    """
    a = G.digest(G.run_scenario("minimal"))
    b = G.digest(G.run_scenario("minimal"))
    assert a["sha256"] == b["sha256"]
