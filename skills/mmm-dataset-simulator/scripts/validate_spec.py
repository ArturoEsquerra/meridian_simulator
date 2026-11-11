#!/usr/bin/env python3
"""Check a spec JSON before spending minutes on a simulation.

    python scripts/validate_spec.py SPEC.json [--show]

Exit 0  the spec is simulatable; a summary of what it will produce is printed.
Exit 2  one actionable error is printed to stderr. Fix the spec and re-run.

This imports no TensorFlow and no Meridian, so it returns instantly. Always run
it before `simulate.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_lib  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--show", action="store_true",
                    help="print the fully resolved spec as JSON")
    args = ap.parse_args()

    try:
        raw = json.loads(Path(args.spec).read_text())
    except FileNotFoundError:
        print(f"SPEC ERROR: no such file: {args.spec}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as e:
        print(f"SPEC ERROR: {args.spec} is not valid JSON ({e}).", file=sys.stderr)
        return 2

    try:
        spec = spec_lib.normalize(raw)
    except spec_lib.SpecError as e:
        print(f"SPEC ERROR: {e}", file=sys.stderr)
        return 2
    except (TypeError, ValueError) as e:
        print(f"SPEC ERROR: {e}", file=sys.stderr)
        return 2

    if args.show:
        print(json.dumps(spec, indent=2))
        return 0

    g = spec["geography"]
    print(f"OK - '{spec['name']}' is simulatable.")
    print(f"  period     {spec['_n_times']} weeks from {spec['_start_date']}")
    print(f"  geography  {g['level']}, {g['n_geos']} geo(s)")
    print(f"  rows       {g['n_geos'] * spec['_n_times']:,}")
    print(f"  KPI        {spec['kpi']['label']} "
          f"(media drives ~{spec['kpi']['media_revenue_share']:.0%} of revenue, "
          f"noise {spec['kpi']['noise_pct']:.0%})")
    print("  paid channels:")
    for c in spec["channels"]:
        print(f"    {c['name']:<22} share {c['spend_share']:>6.1%}  "
              f"ROI {float(c['true_roi']):>5.2f}x  adstock {c['adstock']:.2f}  "
              f"ec {c['saturation_ec']:.2f}  [{c['unit']}]")
    for key, lbl in [("organic_channels", "organic channels"),
                     ("controls", "controls"),
                     ("collinear_distractors", "collinear distractors"),
                     ("endogenous_distractors", "endogenous distractors"),
                     ("promo_events", "promo events"),
                     ("experiments", "experiments")]:
        items = spec.get(key) or []
        if items:
            names = ", ".join(i.get("name", i.get("channel", "?")) for i in items)
            print(f"  {lbl}: {names}")

    if spec.get("_spend_share_renormalised"):
        print(f"  NOTE: spend shares summed to {spec['_spend_share_renormalised']} "
              "and were renormalised to 1.0 — mention this to the user.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
