#!/usr/bin/env python3
"""Simulate an MMM dataset from a spec JSON.

    python scripts/simulate.py SPEC.json --outdir OUT [--iters 4] [--quiet]

Writes into OUT:
    <name>_geo.csv                  modelling dataset, geo x week
    <name>_national.csv             the same data aggregated to one geo
    <name>_GROUND_TRUTH.pkl         true parameters -- INSTRUCTOR ONLY
    <name>_truth_summary.json       readable truth + calibration report
    <name>_spec.resolved.json       the spec after defaults were applied

The calibration loop is the part worth understanding. Two things have to be
true at once and neither is a direct config field:

  1. Each channel's share of total investment must match the brief. Spend is
     `units x unit_cost`, so unit_cost is the lever.
  2. Media must drive a believable share of revenue. Total spend sets that, and
     the baseline is whatever the baseline config produces.

Both are solved by a short fixed-point iteration. Changing unit_cost only
re-solves the back-solved media coefficient, so the target ROIs survive it --
that is why this converges instead of chasing itself.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

# Meridian >= 2.0 defaults to a JAX backend that cannot consume the TensorFlow
# tensors meridian_simulator builds. This must precede `import meridian`, which
# happens inside meridian_simulator.
os.environ.setdefault("MERIDIAN_BACKEND", "tensorflow")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_lib  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def build_config(spec: dict, unit_costs: dict[str, float]):
    """Map a normalised spec + per-unit costs onto a SimulationConfig."""
    from meridian_simulator import (  # noqa: PLC0415
        BaselineConfig,
        CollinearVariableConfig,
        ContextVariableConfig,
        EndogenousVariableConfig,
        ExperimentConfig,
        MediaChannelConfig,
        MediatorConfig,
        OrganicMediaChannelConfig,
        PromoEventConfig,
        RFChannelConfig,
        SeasonalityComponent,
        SimulationConfig,
    )

    media, rf = [], []
    for c in spec["channels"]:
        vol = float(c["volume"])
        common = dict(
            name=c["name"],
            target_roi=float(c["true_roi"]),
            alpha=float(c["adstock"]),
            ec=float(c["saturation_ec"]),
            slope=1.0,
            max_lag=8,
            cpm_low=unit_costs[c["name"]],
            cpm_high=unit_costs[c["name"]],
            impression_mean_channel=0.40 * vol,
            impression_mean_time=0.60 * vol,
            impression_std=0.28 * vol,
            seasonal_flighting=float(c["seasonal_flighting"]),
            geo_intensity_cv=float(c["geo_intensity_cv"]),
            geo_intensity_pop_corr=float(c["geo_intensity_pop_corr"]),
        )
        if c["kind"] == "rf":
            rf.append(RFChannelConfig(beta_rf_std=0.15, **common))
        else:
            media.append(MediaChannelConfig(beta_m_std=0.15, **common))

    organic = [
        OrganicMediaChannelConfig(
            name=o["name"],
            beta_om_mean=float(o["beta_mean"]),
            beta_om_std=0.15,
            alpha=float(o["adstock"]),
            ec=float(o["saturation_ec"]),
            slope=1.0,
            max_lag=8,
        )
        for o in spec["organic_channels"]
    ]

    controls = [
        ContextVariableConfig(
            name=cv["name"],
            gamma_c_mean=float(cv["effect"]),
            gamma_c_std=0.4,
            xi_c_std=0.3,
            series_mean=0.0,
            series_std=1.0,
            ar1_coef=float(cv["ar1"]),
            trend=float(cv["trend"]),
        )
        for cv in spec["controls"]
    ]

    collinear = [
        CollinearVariableConfig(
            name=d["name"],
            source=d["source"],
            coefficient=float(d["coefficient"]),
            intercept=float(d["intercept"]),
            noise_std=float(d["noise_std"]),
            round_decimals=d["round_decimals"],
        )
        for d in spec["collinear_distractors"]
    ]

    endogenous = [
        EndogenousVariableConfig(
            name=d["name"], driver=d["driver"], lag=int(d["lag"]),
            weight=float(d["weight"]), base=float(d["base"]),
            scale=float(d["scale"]),
        )
        for d in spec["endogenous_distractors"]
    ]

    promos = [
        PromoEventConfig(
            name=p["name"], weeks=list(p["weeks"]), lift_pct=float(p["lift_pct"]),
            lift_geo_std=float(p["lift_geo_std"]),
            include_flag_in_output=bool(p["include_flag_in_output"]),
            baseline_only=bool(p["baseline_only"]),
            allow_negative_lift=bool(p["allow_negative_lift"]),
        )
        for p in spec["promo_events"]
    ]

    experiments = [
        ExperimentConfig(
            name=e["name"], channel=e["channel"], start_week=e["start_week"],
            end_week=e["end_week"], se_pct=float(e["se_pct"]),
            bias_pct=float(e["bias_pct"]),
        )
        for e in spec["experiments"]
    ]

    med_spec = spec.get("brand_mediator")
    mediator = None
    if med_spec is not None:
        mediator = MediatorConfig(
            name=med_spec["name"],
            indirect_share=dict(med_spec["indirect_share"]),
            alpha=float(med_spec["adstock"]),
            max_lag=int(med_spec["max_lag"]),
            base=float(med_spec["base"]),
            target_cv=float(med_spec["target_cv"]),
            noise_pct=float(med_spec["noise_pct"]),
            include_in_output=bool(med_spec["include_in_output"]),
        )

    b = spec["baseline"]
    seasonality = []
    if float(b["annual_amplitude"]) > 0:
        seasonality.append(SeasonalityComponent(float(b["annual_amplitude"]), 52.0, 0.0))
    if float(b["semiannual_amplitude"]) > 0:
        seasonality.append(SeasonalityComponent(float(b["semiannual_amplitude"]), 26.0, 6.0))

    return SimulationConfig(
        n_times=spec["_n_times"],
        n_geos=spec["geography"]["n_geos"],
        start_date=spec["_start_date"],
        seed=int(spec["seed"]),
        media_channels=media,
        rf_channels=rf,
        organic_media_channels=organic,
        context_variables=controls,
        collinear_variables=collinear,
        endogenous_variables=endogenous,
        promo_events=promos,
        experiments=experiments,
        mediator=mediator,
        kpi_noise_pct=float(spec["kpi"]["noise_pct"]),
        baseline=BaselineConfig(
            tau_mean=15.0, tau_std=1.0,
            n_knots=int(b["knots"]), knot_std=1.5,
            trend_slope=float(b["trend"]),
            noise_std=float(b["noise_std"]),
            seasonality=seasonality,
            heterogeneous_population=bool(
                spec["geography"]["heterogeneous_population"]),
            population_cv=float(spec["geography"]["population_cv"]),
            population_values=spec["geography"].get("population_values"),
        ),
    )


def _spend_col(df: pd.DataFrame, name: str) -> str:
    return f"{name}_spend"


def _units(df: pd.DataFrame, name: str) -> pd.Series:
    """The billable units a channel's spend is computed from.

    `media.py` builds `cost_gtm = all_imp * cpm`, where `all_imp` for an R&F
    channel is its IMPRESSIONS -- reach x frequency -- not its reach. Dividing
    by reach alone overstates the units, so the solved cost comes out low and
    the channel overshoots its spend share (observed: 33.7% against a requested
    18%). Return impressions in both cases.
    """
    if f"{name}_impression" in df.columns:
        return df[f"{name}_impression"].astype(float)
    if f"{name}_reach" in df.columns and f"{name}_frequency" in df.columns:
        return df[f"{name}_reach"].astype(float) * df[f"{name}_frequency"].astype(float)
    raise KeyError(f"No volume column found for channel '{name}'.")


def calibrate(spec: dict, iters: int = 4, verbose: bool = True):
    """Solve per-unit costs for the target spend mix and media revenue share."""
    from meridian_simulator import MeridianSimulator  # noqa: PLC0415

    names = [c["name"] for c in spec["channels"]]
    shares = {c["name"]: float(c["spend_share"]) for c in spec["channels"]}
    rois = {c["name"]: float(c["true_roi"]) for c in spec["channels"]}
    wavg_roi = sum(shares[n] * rois[n] for n in names)   # revenue per $1 of spend
    target_media = float(spec["kpi"]["media_revenue_share"])

    unit_costs = {n: 0.01 for n in names}
    for it in range(iters):
        res = MeridianSimulator(build_config(spec, unit_costs)).run()
        df = res.geo_df
        revenue = float((df["conversions"] * df["revenue_per_conversion"]).sum())
        spend = float(sum(df[_spend_col(df, n)].sum() for n in names))
        base_revenue = revenue - wavg_roi * spend
        if base_revenue <= 0:
            raise RuntimeError(
                "Calibration diverged: the requested media_revenue_share cannot be "
                "reached with these ROIs. Lower kpi.media_revenue_share."
            )
        target_spend = target_media * base_revenue / (wavg_roi * (1 - target_media))
        units = {n: float(_units(df, n).sum()) for n in names}
        unit_costs = {n: shares[n] * target_spend / units[n] for n in names}
        if verbose:
            print(f"  calibration pass {it + 1}/{iters}: "
                  f"spend {spend:,.0f} -> target {target_spend:,.0f}")

    res = MeridianSimulator(build_config(spec, unit_costs)).run()
    return res, unit_costs


def finalize(spec: dict, res, unit_costs: dict) -> tuple[pd.DataFrame, dict]:
    """Rename geos to real labels and assemble the truth report."""
    geo_names = spec["_geo_names"]
    sim_geos = list(res.geo_names)
    mapping = dict(zip(sim_geos, geo_names))

    df = res.geo_df.copy()
    df["geo"] = df["geo"].map(mapping).fillna(df["geo"])
    df = df.sort_values(["geo", "time"]).reset_index(drop=True)

    names = [c["name"] for c in spec["channels"]]
    spend = {n: float(df[_spend_col(df, n)].sum()) for n in names}
    total_spend = sum(spend.values())
    revenue = float((df["conversions"] * df["revenue_per_conversion"]).sum())

    gt = res.ground_truth
    paid_order = list(res.channel_names) + list(res.rf_channel_names)

    # With a brand mediator, `roi_m` / `roi_rf` are the REMAINING (direct)
    # ROIs -- they come from coefficients back-solved against only the
    # non-mediated share. The channel's headline truth is `roi_total`.
    #
    # Comparing the direct ROI against a total target produces nonsense: on a
    # 55%-mediated channel with a 2.20 total target it reported "realised 1.00,
    # 54% off" when the run was in fact correct (1.00 direct + 1.21 indirect =
    # 2.21). Media revenue share was understated the same way.
    roi_decomp = {}
    if "roi_total" in gt:
        tot = np.asarray(gt["roi_total"]).ravel()
        rem = np.asarray(gt["roi_remaining"]).ravel()
        ind = np.asarray(gt["roi_indirect"]).ravel()
        roi_true = {n: float(tot[i]) for i, n in enumerate(paid_order)}
        roi_decomp = {n: {"remaining": float(rem[i]), "indirect": float(ind[i])}
                      for i, n in enumerate(paid_order)}
    else:
        roi_true = dict(zip(paid_order,
                            [float(x) for x in np.concatenate([
                                np.asarray(gt["roi_m"]).ravel(),
                                np.asarray(gt["roi_rf"]).ravel()])]))
    media_revenue = sum(spend[n] * roi_true[n] for n in names)

    channels = []
    for c in spec["channels"]:
        n = c["name"]
        channels.append({
            "channel": n,
            "unit": c["unit"],
            "spend": spend[n],
            "spend_share": spend[n] / total_spend,
            "target_spend_share": float(c["spend_share"]),
            "target_roi": float(c["true_roi"]),
            "TRUE_ROI": roi_true[n],
            **({"TRUE_ROI_indirect": roi_decomp[n]["indirect"],
                "TRUE_ROI_remaining": roi_decomp[n]["remaining"]}
               if n in roi_decomp else {}),
            "cost_per_unit": float(unit_costs[n]),
            "true_adstock": float(c["adstock"]),
            "true_saturation_ec": float(c["saturation_ec"]),
        })

    report = {
        "name": spec["name"],
        "business": spec["business"],
        "weeks": spec["_n_times"],
        "start_date": spec["_start_date"],
        "geos": geo_names,
        "seed": int(spec["seed"]),
        "total_spend": total_spend,
        "total_revenue": revenue,
        "media_revenue_share_realised": media_revenue / revenue,
        "media_revenue_share_target": float(spec["kpi"]["media_revenue_share"]),
        "channels": channels,
        "organic_channels": list(res.organic_channel_names),
        "controls": list(res.context_variable_names),
        "collinear_distractors": list(res.collinear_variable_names),
        "endogenous_distractors": list(res.endogenous_variable_names),
        "promo_events": list(res.promo_event_names),
        "experiments": [
            {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
             for k, v in e.items()}
            for e in (gt.get("experiments") or [])
        ],
        "kpi_noise_pct": float(spec["kpi"]["noise_pct"]),
        "warnings": [],
    }

    # Honest reporting: say when a realised value drifted from the request.
    for c in channels:
        drift = abs(c["spend_share"] - c["target_spend_share"])
        if drift > 0.01:
            report["warnings"].append(
                f"{c['channel']}: spend share {c['spend_share']:.1%} vs requested "
                f"{c['target_spend_share']:.1%}")
        roi_drift = abs(c["TRUE_ROI"] / c["target_roi"] - 1)
        if roi_drift > 0.15:
            report["warnings"].append(
                f"{c['channel']}: realised TRUE_ROI {c['TRUE_ROI']:.2f} is "
                f"{roi_drift:.0%} from the requested {c['target_roi']:.2f}. "
                "target_roi fixes the EXPECTED ROI; this draw landed off it. "
                "Change `seed` if you need it closer."
                + (" (TRUE_ROI is the TOTAL: indirect "
                   f"{c['TRUE_ROI_indirect']:.2f} + remaining "
                   f"{c['TRUE_ROI_remaining']:.2f}.)"
                   if "TRUE_ROI_indirect" in c else ""))
    ms = report["media_revenue_share_realised"]
    if abs(ms - report["media_revenue_share_target"]) > 0.02:
        report["warnings"].append(
            f"media revenue share {ms:.1%} vs requested "
            f"{report['media_revenue_share_target']:.1%}")
    if spec.get("_spend_share_renormalised"):
        report["warnings"].append(
            f"Channel spend shares summed to {spec['_spend_share_renormalised']}; "
            "they were renormalised to 1.0.")
    return df, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--iters", type=int, default=4,
                    help="calibration passes (default 4; 3 is usually enough, "
                         "R&F channels want 4)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    try:
        spec = spec_lib.load(args.spec)
    except (spec_lib.SpecError, ValueError, KeyError, TypeError) as e:
        print(f"SPEC ERROR: {e}", file=sys.stderr)
        return 2

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    verbose = not args.quiet

    if verbose:
        print(f"Simulating '{spec['name']}': {spec['_n_times']} weeks from "
              f"{spec['_start_date']}, {spec['geography']['n_geos']} geo(s), "
              f"{len(spec['channels'])} paid channels")

    res, unit_costs = calibrate(spec, iters=args.iters, verbose=verbose)
    df, report = finalize(spec, res, unit_costs)

    stem = spec["name"]
    geo_csv = out / f"{stem}_geo.csv"
    df.to_csv(geo_csv, index=False)

    nat = res.national_df.copy()
    nat.to_csv(out / f"{stem}_national.csv", index=False)

    truth = dict(res.ground_truth)
    truth["channel_names"] = list(res.channel_names)
    truth["rf_channel_names"] = list(res.rf_channel_names)
    truth["geo_names"] = spec["_geo_names"]
    truth["time_names"] = list(res.time_names)
    with open(out / f"{stem}_GROUND_TRUTH.pkl", "wb") as f:
        pickle.dump(truth, f)

    with open(out / f"{stem}_truth_summary.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    with open(out / f"{stem}_spec.resolved.json", "w") as f:
        json.dump(spec, f, indent=2)

    if verbose:
        print()
        t = pd.DataFrame(report["channels"]).set_index("channel")
        print(t[["unit", "spend", "spend_share", "target_spend_share",
                 "target_roi", "TRUE_ROI"]
                 + (["TRUE_ROI_indirect", "TRUE_ROI_remaining"]
                    if "TRUE_ROI_indirect" in t.columns else [])].to_string(
                     float_format=lambda v: f"{v:,.3f}"))
        print(f"\ntotal spend            {report['total_spend']:,.0f}")
        print(f"total revenue          {report['total_revenue']:,.0f}")
        print(f"media revenue share    {report['media_revenue_share_realised']:.1%}")
        print(f"rows x cols            {df.shape[0]} x {df.shape[1]}")
        if report["warnings"]:
            print("\nWARNINGS (report these to the user):")
            for w in report["warnings"]:
                print(f"  - {w}")
        print(f"\nWrote {geo_csv} and 4 companion files to {out}/")
        print("NOTE: *_GROUND_TRUTH.pkl is instructor-only. Never hand it to "
              "someone who is meant to fit the model blind.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
