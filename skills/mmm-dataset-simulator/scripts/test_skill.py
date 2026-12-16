#!/usr/bin/env python3
"""Fast regression tests for the skill's spec layer and notebook generator.

    python scripts/test_skill.py

No TensorFlow, no Meridian, no MCMC — runs in under a second. Covers the things
that have actually broken: archetype selection, date snapping, share
renormalisation, channel-name collisions, Meridian's media-then-R&F ordering,
and the separate alpha_m / alpha_rf priors.
"""

from __future__ import annotations

import ast
import json
import pathlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_notebook  # noqa: E402
import spec_lib  # noqa: E402

FAILS: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  ok    {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        FAILS.append(label)


def expect_error(label: str, spec: dict, fragment: str) -> None:
    try:
        spec_lib.normalize(spec)
    except spec_lib.SpecError as e:
        check(label, fragment.lower() in str(e).lower(), f"-> {e}")
        return
    check(label, False, "-> no error raised")


BASE = {
    "date_range": {"start": "2024-01-01", "end": "2026-08-31"},
    "channels": [
        {"name": "google_search", "spend_share": 0.3, "true_roi": 2.5},
        {"name": "tv", "spend_share": 0.7, "true_roi": 0.7},
    ],
}


def t_archetypes():
    print("archetypes")
    s = spec_lib.normalize(json.loads(json.dumps(BASE)))
    search, tv = s["channels"]
    check("search gets short adstock", search["adstock"] < 0.3, f"= {search['adstock']}")
    check("search unit is clicks", search["unit"] == "clicks")
    check("search volume is click-scale", search["volume"] < 0.2)
    check("tv gets long adstock", tv["adstock"] > 0.6, f"= {tv['adstock']}")
    check("tv unit is impressions", tv["unit"] == "impressions")
    check("tv volume >> search volume", tv["volume"] > 20 * search["volume"])

    s2 = spec_lib.normalize({**json.loads(json.dumps(BASE)),
                             "controls": [{"name": "category_price_index"},
                                          {"name": "gdp_index"}]})
    price, gdp = s2["controls"]
    check("price control has negative effect", price["effect"] < 0, f"= {price['effect']}")
    check("gdp control is persistent", gdp["ar1"] > 0.8, f"= {gdp['ar1']}")

    s3 = spec_lib.normalize({**json.loads(json.dumps(BASE)),
                             "channels": BASE["channels"] + [
                                 {"name": "wildcard_thing", "spend_share": 0.1,
                                  "true_roi": 1.0}]})
    check("unknown name falls back to default archetype",
          s3["channels"][2]["adstock"] == spec_lib.DEFAULT_ARCHETYPE["adstock"])


def t_dates():
    print("dates")
    s = spec_lib.normalize(json.loads(json.dumps(BASE)))
    check("start snaps to a Monday", s["_start_date"] == "2024-01-01")
    check("week count is correct", s["_n_times"] == 140, f"= {s['_n_times']}")

    s2 = spec_lib.normalize({**json.loads(json.dumps(BASE)),
                             "date_range": {"start": "2024-01-03",
                                            "end": "2026-08-31"}})
    check("mid-week start snaps forward", s2["_start_date"] == "2024-01-08")

    expect_error("range under a year is rejected",
                 {**json.loads(json.dumps(BASE)),
                  "date_range": {"start": "2024-01-01", "end": "2024-06-01"}},
                 "52 weeks")
    expect_error("end before start is rejected",
                 {**json.loads(json.dumps(BASE)),
                  "date_range": {"start": "2026-01-01", "end": "2024-01-01"}},
                 "must be after")


def t_shares():
    print("spend shares")
    s = spec_lib.normalize({**json.loads(json.dumps(BASE)),
                            "channels": [
                                {"name": "tv", "spend_share": 60, "true_roi": 1.0},
                                {"name": "search", "spend_share": 40, "true_roi": 3.0}]})
    tot = sum(c["spend_share"] for c in s["channels"])
    check("percentages are renormalised to 1", abs(tot - 1.0) < 1e-9, f"= {tot}")
    check("renormalisation is reported", bool(s.get("_spend_share_renormalised")))
    check("relative mix is preserved", abs(s["channels"][0]["spend_share"] - 0.6) < 1e-9)

    s2 = spec_lib.normalize(json.loads(json.dumps(BASE)))
    check("already-normalised shares are not flagged",
          not s2.get("_spend_share_renormalised"))


def t_validation():
    print("validation")
    expect_error("missing true_roi", {**json.loads(json.dumps(BASE)), "channels": [
        {"name": "tv", "spend_share": 1.0}]}, "true_roi")
    expect_error("missing spend_share", {**json.loads(json.dumps(BASE)), "channels": [
        {"name": "tv", "true_roi": 1.0}]}, "spend_share")
    expect_error("no channels", {**json.loads(json.dumps(BASE)), "channels": []},
                 "at least one")
    expect_error("paid/organic name collision",
                 {**json.loads(json.dumps(BASE)),
                  "organic_channels": [{"name": "tv"}]}, "more than once")
    expect_error("duplicate paid channel",
                 {**json.loads(json.dumps(BASE)), "channels": [
                     {"name": "tv", "spend_share": 0.5, "true_roi": 1.0},
                     {"name": "tv", "spend_share": 0.5, "true_roi": 1.0}]}, "duplicate")
    expect_error("collinear source must exist",
                 {**json.loads(json.dumps(BASE)),
                  "collinear_distractors": [{"name": "x", "source": "nope"}]},
                 "neither 'population'")
    expect_error("endogenous driver must exist",
                 {**json.loads(json.dumps(BASE)),
                  "endogenous_distractors": [{"name": "x", "driver": "nope"}]},
                 "neither 'kpi'")
    expect_error("experiment channel must exist",
                 {**json.loads(json.dumps(BASE)),
                  "experiments": [{"channel": "nope"}]}, "does not match")
    expect_error("half-specified experiment window",
                 {**json.loads(json.dumps(BASE)),
                  "experiments": [{"channel": "tv", "start_week": 10}]},
                 "both be")
    expect_error("promo week out of range",
                 {**json.loads(json.dumps(BASE)),
                  "promo_events": [{"name": "p", "weeks": [9999]}]}, "outside")
    expect_error("implausible media revenue share",
                 {**json.loads(json.dumps(BASE)),
                  "kpi": {"media_revenue_share": 0.95}}, "0.02-0.75")
    expect_error("too few geos for a geo model",
                 {**json.loads(json.dumps(BASE)),
                  "geography": {"level": "us_states", "n_geos": 3}}, "badly identified")
    expect_error("unknown geography level",
                 {**json.loads(json.dumps(BASE)),
                  "geography": {"level": "mars"}}, "unknown geography")


def t_geography():
    print("geography")
    s = spec_lib.normalize({**json.loads(json.dumps(BASE)),
                            "geography": {"level": "us_states", "n_geos": 20}})
    check("20 US states selected", len(s["_geo_names"]) == 20)
    check("largest state first", s["_geo_names"][0] == "California")
    s2 = spec_lib.normalize(json.loads(json.dumps(BASE)))
    check("defaults to national", s2["geography"]["n_geos"] == 1)
    check("national geo is labelled", s2["_geo_names"] == ["National"])
    s3 = spec_lib.normalize({**json.loads(json.dumps(BASE)),
                             "geography": {"level": "custom",
                                           "geo_names": ["A", "B", "C", "D", "E"]}})
    check("custom geo names kept", s3["_geo_names"] == ["A", "B", "C", "D", "E"])


def t_promo_dates():
    print("promo date conversion")
    s = spec_lib.normalize({**json.loads(json.dumps(BASE)),
                            "promo_events": [{"name": "bf",
                                              "dates": ["2024-01-01", "2024-01-15"]}]})
    check("dates convert to week indices",
          s["promo_events"][0]["weeks"] == [0, 2],
          f"= {s['promo_events'][0]['weeks']}")
    s2 = spec_lib.normalize({**json.loads(json.dumps(BASE)),
                             "promo_events": [{"name": "neg", "weeks": [5],
                                               "lift_pct": -0.3}]})
    check("negative lift auto-enables allow_negative_lift",
          s2["promo_events"][0]["allow_negative_lift"] is True)


def t_notebook():
    print("notebook generation")
    specs = {
        "no-rf": spec_lib.normalize(json.loads(json.dumps(BASE))),
        "with-rf": spec_lib.normalize({
            **json.loads(json.dumps(BASE)),
            "channels": [
                {"name": "google_search", "spend_share": 0.2, "true_roi": 2.5},
                {"name": "youtube", "spend_share": 0.3, "true_roi": 1.8, "kind": "rf"},
                {"name": "tv", "spend_share": 0.5, "true_roi": 0.7},
            ],
            "organic_channels": [{"name": "organic_social"}],
            "controls": [{"name": "gdp_index"}],
            "collinear_distractors": [{"name": "store_count"}],
            "experiments": [{"channel": "tv"}],
            "promo_events": [{"name": "sale", "weeks": [10]}],
        }),
    }
    for label, spec in specs.items():
        nb = make_notebook.build(spec, 1000, 4, True)
        bad = []
        for c in nb["cells"]:
            if c["cell_type"] != "code":
                continue
            src = c["source"]
            if src.lstrip().startswith("%%"):
                src = "\n".join(src.split("\n")[1:])
            try:
                ast.parse(src)
            except SyntaxError as e:
                bad.append(str(e))
        check(f"[{label}] every code cell parses", not bad, f"-> {bad[:1]}")
        check(f"[{label}] has cells", len(nb["cells"]) > 20, f"= {len(nb['cells'])}")

        joined = "\n".join(c["source"] for c in nb["cells"])
        check(f"[{label}] sets the TF backend before importing meridian",
              "os.environ['MERIDIAN_BACKEND'] = 'tensorflow'" in joined)
        check(f"[{label}] asserts the prior attached",
              "prior did NOT attach" in joined)
        check(f"[{label}] uses the schema-robust R-hat helper",
              "def max_rhat" in joined and "get_rhat()" in joined)
        check(f"[{label}] reports mean and median ROI",
              "post_mean" in joined and "post_median" in joined)
        check(f"[{label}] scores against TRUE_ROI",
              "TRUE_ROI" in joined and "target_roi fixes the EXPECTED" in joined)

    # Meridian returns paid channels media-then-R&F; the labels must match.
    nb = make_notebook.build(specs["with-rf"], 1000, 4, True)
    builder = next(c["source"] for c in nb["cells"]
                   if c["cell_type"] == "code"
                   and c["source"].startswith("from meridian.data"))
    paid_line = next(l for l in builder.split("\n") if l.startswith("PAID"))
    check("PAID puts R&F channels last",
          paid_line.index("'youtube'") > paid_line.index("'tv'"),
          f"-> {paid_line}")

    prior_cell = next(c["source"] for c in nb["cells"]
                      if c["cell_type"] == "code" and "alpha_means_rf" in c["source"])
    check("alpha_m holds only the media channels",
          "alpha_means    = np.array([0.2, 0.7]" in prior_cell
          or "alpha_means    = np.array([0.2, 0.7]," in prior_cell,
          f"-> {[l for l in prior_cell.split(chr(10)) if 'alpha_means' in l]}")
    check("alpha_rf is a separate prior", "prior_kwargs['alpha_rf']" in prior_cell)
    check("organic media uses the paid _impression suffix",
          "organic_media_cols=[f'{c}_impression'" in builder)
    check("R&F builder uses .with_reach(",
          ".with_reach(data," in builder and "with_reach_frequency" not in builder)
    check("experiment calibration splits roi_m and roi_rf",
          "prior_kwargs['roi_m']" in prior_cell
          and "prior_kwargs['roi_rf']" in prior_cell
          and "rf_roi_calibration_period" in prior_cell)


def t_examples():
    print("bundled examples")
    for f in sorted((HERE.parent / "resources" / "examples").glob("*.json")):
        try:
            spec_lib.normalize(json.loads(f.read_text()))
            check(f"{f.name} normalises", True)
        except Exception as e:  # noqa: BLE001
            check(f"{f.name} normalises", False, f"-> {e}")


def main() -> int:
    for fn in (t_archetypes, t_dates, t_shares, t_validation, t_geography,
               t_promo_dates, t_notebook, t_full_funnel, t_examples):
        fn()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        return 1
    print("all checks passed")
    return 0



# ---------------------------------------------------------------------------
# Full funnel + geo realism
# ---------------------------------------------------------------------------


def _ff_spec(**over):
    spec = {
        "name": "ff",
        "geography": {"level": "us_states", "n_geos": 10},
        "date_range": {"start": "2024-01-01", "end": "2025-12-28"},
        "channels": [
            {"name": "search", "true_roi": 3.0, "spend_share": 0.5},
            {"name": "video", "true_roi": 2.0, "spend_share": 0.5},
        ],
        "brand_mediator": {"indirect_share": {"video": 0.5}},
    }
    spec.update(over)
    return spec


def t_full_funnel():
    print("full funnel + geo realism")
    # defaults fill in
    s = spec_lib.normalize(_ff_spec())
    med = s["brand_mediator"]
    check("mediator defaults applied",
          med["adstock"] == 0.85 and med["max_lag"] == 13
          and med["target_cv"] == 0.15 and med["include_in_output"] is True)
    check("mediator channel names slugged", "video" in med["indirect_share"])
    check("geo population defaults off",
          s["geography"]["heterogeneous_population"] is False)
    check("geo intensity defaults off",
          all(c["geo_intensity_cv"] == 0.0 for c in s["channels"]))

    # indirect_share must name a real paid channel
    expect_error("mediator rejects unknown channel",
                 _ff_spec(brand_mediator={"indirect_share": {"nope": 0.3}}),
                 "not a paid channel")
    expect_error("mediator rejects share == 1.0",
                 _ff_spec(brand_mediator={"indirect_share": {"video": 1.0}}),
                 "must be in")
    expect_error("mediator rejects empty indirect_share",
                 _ff_spec(brand_mediator={"indirect_share": {}}),
                 "indirect_share")
    expect_error("mediator rejects adstock >= 1",
                 _ff_spec(brand_mediator={"indirect_share": {"video": 0.5},
                                          "adstock": 1.0}),
                 "adstock")

    # a mediated channel needs a true_roi, since the split is a fraction of it
    no_roi = _ff_spec()
    no_roi["channels"] = [
        {"name": "search", "true_roi": 3.0, "spend_share": 0.5},
        {"name": "video", "spend_share": 0.5},
    ]
    expect_error("mediator requires true_roi on mediated channels",
                 no_roi, "true_roi")

    # name collisions would silently overwrite a column
    collide = _ff_spec()
    collide["controls"] = [{"name": "branded_gqv"}]
    expect_error("mediator rejects name collision", collide, "collides")

    # population knobs
    expect_error("population_cv must be positive",
                 _ff_spec(geography={"level": "us_states", "n_geos": 10,
                                     "population_cv": 0}),
                 "population_cv")
    expect_error("population_values length is checked",
                 _ff_spec(geography={"level": "us_states", "n_geos": 10,
                                     "population_values": [1, 2]}),
                 "population_values")
    expect_error("heterogeneous_population rejected for national",
                 {"name": "n", "geography": {"level": "national",
                                             "heterogeneous_population": True},
                  "date_range": {"start": "2024-01-01", "end": "2025-12-28"},
                  "channels": [{"name": "a", "true_roi": 2.0,
                                "spend_share": 1.0}]},
                 "national")

    # geo intensity validation
    bad_cv = _ff_spec()
    bad_cv["channels"][0]["geo_intensity_cv"] = -0.1
    expect_error("geo_intensity_cv must be >= 0", bad_cv, "geo_intensity_cv")
    bad_rho = _ff_spec()
    bad_rho["channels"][0]["geo_intensity_cv"] = 0.3
    bad_rho["channels"][0]["geo_intensity_pop_corr"] = 1.5
    expect_error("geo_intensity_pop_corr must be in [-1, 1]", bad_rho,
                 "geo_intensity_pop_corr")

    # the vendored analyzer must be present and look like the real thing
    vendor = (pathlib.Path(__file__).resolve().parent.parent
              / "resources" / "vendor" / "analyzer_full_funnel.py")
    check("vendored AnalyzerFullFunnel present", vendor.exists())
    if vendor.exists():
        src = vendor.read_text()
        check("vendored file records provenance",
              "github.com/google/meridian" in src and "Apache" in src)
        check("vendored file defines the class",
              "class AnalyzerFullFunnel(analyzer.Analyzer)" in src)
        # The message is wrapped across two source lines upstream, so match
        # the stable prefix rather than the full sentence.
        check("vendored file validates effect_type",
              "Invalid effect_type" in src)
        check("vendored file supports all three effect types",
              all(f"{t}" in src for t in ("indirect", "remaining", "total")))


if __name__ == "__main__":
    raise SystemExit(main())
