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


def _population_note(g: dict) -> str:
    """Describe the population model, or nothing when it is the default."""
    if g.get("population_values") is not None:
        return "  [explicit populations]"
    if g.get("heterogeneous_population"):
        return f"  [skewed population, cv {float(g.get('population_cv', 1.1)):.2f}]"
    return ""


def _intensity_note(c: dict) -> str:
    """Describe a channel's cross-geo intensity, or nothing when off."""
    cv = float(c.get("geo_intensity_cv", 0.0) or 0.0)
    if cv <= 0:
        return ""
    rho = float(c.get("geo_intensity_pop_corr", 0.0) or 0.0)
    tail = f", pop-corr {rho:+.2f}" if rho else ""
    return f"  [geo-intensity cv {cv:.2f}{tail}]"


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
    print(f"  geography  {g['level']}, {g['n_geos']} geo(s){_population_note(g)}")
    print(f"  rows       {g['n_geos'] * spec['_n_times']:,}")
    print(f"  KPI        {spec['kpi']['label']} "
          f"(media drives ~{spec['kpi']['media_revenue_share']:.0%} of revenue, "
          f"noise {spec['kpi']['noise_pct']:.0%})")
    print("  paid channels:")
    for c in spec["channels"]:
        print(f"    {c['name']:<22} share {c['spend_share']:>6.1%}  "
              f"ROI {float(c['true_roi']):>5.2f}x  adstock {c['adstock']:.2f}  "
              f"ec {c['saturation_ec']:.2f}  [{c['unit']}]{_intensity_note(c)}")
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

    med = spec.get("brand_mediator")
    if med is not None:
        print(f"  brand mediator: {med['name']}  "
              f"adstock {float(med['adstock']):.2f}  "
              f"max_lag {int(med['max_lag'])}  "
              f"cv {float(med['target_cv']):.2f}"
              + ("" if med["include_in_output"] else "  [WITHHELD from CSV]"))
        print("    FULL FUNNEL: true_roi is each channel's TOTAL ROI, split as:")
        for ch, sh in med["indirect_share"].items():
            roi = next(float(c["true_roi"]) for c in spec["channels"]
                       if c["name"] == ch)
            print(f"      {ch:<20} total {roi:.2f}x = indirect "
                  f"{roi * sh:.2f}x ({sh:.0%}) + remaining "
                  f"{roi * (1 - sh):.2f}x")
        unmediated = [c["name"] for c in spec["channels"]
                      if c["name"] not in med["indirect_share"]]
        if unmediated:
            print(f"      no brand pathway (indirect must be 0.00x): "
                  f"{', '.join(unmediated)}")

    if spec.get("_spend_share_renormalised"):
        print(f"  NOTE: spend shares summed to {spec['_spend_share_renormalised']} "
              "and were renormalised to 1.0 — mention this to the user.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
