"""Shared spec handling for the mmm-dataset-simulator skill.

A *spec* is a small JSON file describing the market a user asked for in plain
language. Everything else in this skill is a deterministic function of the spec,
so the agent's only creative job is natural language -> spec.

Nothing in this module imports TensorFlow or Meridian, so it stays fast to
import for validation.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------
# Real labels make a deliverable readable. Populations are still SIMULATED
# draws (Uniform over the configured bounds) -- these are names, not Census
# data, and the generated notebook says so explicitly.

US_STATES = [
    "California", "Texas", "Florida", "New York", "Pennsylvania", "Illinois",
    "Ohio", "Georgia", "North Carolina", "Michigan", "New Jersey", "Virginia",
    "Washington", "Arizona", "Massachusetts", "Tennessee", "Indiana",
    "Maryland", "Missouri", "Wisconsin", "Colorado", "Minnesota",
    "South Carolina", "Alabama", "Louisiana", "Kentucky", "Oregon", "Oklahoma",
    "Connecticut", "Utah", "Iowa", "Nevada", "Arkansas", "Mississippi",
    "Kansas", "New Mexico", "Nebraska", "Idaho", "West Virginia", "Hawaii",
    "New Hampshire", "Maine", "Rhode Island", "Montana", "Delaware",
    "South Dakota", "North Dakota", "Alaska", "Vermont", "Wyoming",
]

MX_STATES = [
    "Estado de Mexico", "Ciudad de Mexico", "Jalisco", "Nuevo Leon", "Puebla",
    "Guanajuato", "Veracruz", "Chiapas", "Michoacan", "Oaxaca", "Chihuahua",
    "Guerrero", "Tamaulipas", "Baja California", "Sinaloa", "Coahuila",
    "Hidalgo", "Sonora", "San Luis Potosi", "Tabasco", "Yucatan", "Queretaro",
    "Morelos", "Durango", "Zacatecas", "Quintana Roo", "Aguascalientes",
    "Tlaxcala", "Nayarit", "Campeche", "Baja California Sur", "Colima",
]

UK_REGIONS = [
    "London", "South East", "North West", "East of England", "West Midlands",
    "South West", "Yorkshire and the Humber", "East Midlands", "North East",
    "Scotland", "Wales", "Northern Ireland",
]

GEO_SETS = {
    "us_states": US_STATES,
    "mx_states": MX_STATES,
    "uk_regions": UK_REGIONS,
}

# ---------------------------------------------------------------------------
# Channel defaults by archetype
# ---------------------------------------------------------------------------
# Keyed on substrings of the channel name, checked longest-first. These encode
# the funnel position a planner would expect, so a user who says only
# "Google Search, true ROI 2.5" still gets a short adstock and a late
# saturation point rather than the package's uninformative defaults.
#
#   adstock  = alpha_m, geometric decay per week
#   ec       = Hill half-saturation on the scaled media
#   volume   = relative weekly units per capita (clicks are ~50x rarer than
#              impressions, which is what makes a search CPC look like a CPC)
#   unit     = what one unit means, for labelling only

CHANNEL_ARCHETYPES = [
    ("search",    {"adstock": 0.20, "ec": 1.6, "volume": 0.045, "unit": "clicks"}),
    ("sem",       {"adstock": 0.20, "ec": 1.6, "volume": 0.045, "unit": "clicks"}),
    ("shopping",  {"adstock": 0.20, "ec": 1.5, "volume": 0.060, "unit": "clicks"}),
    ("pmax",      {"adstock": 0.35, "ec": 1.3, "volume": 0.800, "unit": "impressions"}),
    ("affiliate", {"adstock": 0.15, "ec": 1.6, "volume": 0.050, "unit": "clicks"}),
    ("youtube",   {"adstock": 0.55, "ec": 1.1, "volume": 1.800, "unit": "impressions"}),
    ("video",     {"adstock": 0.55, "ec": 1.1, "volume": 1.800, "unit": "impressions"}),
    ("display",   {"adstock": 0.45, "ec": 1.2, "volume": 2.600, "unit": "impressions"}),
    ("meta",      {"adstock": 0.45, "ec": 1.0, "volume": 2.400, "unit": "impressions"}),
    ("facebook",  {"adstock": 0.45, "ec": 1.0, "volume": 2.400, "unit": "impressions"}),
    ("instagram", {"adstock": 0.45, "ec": 1.0, "volume": 2.400, "unit": "impressions"}),
    ("tiktok",    {"adstock": 0.40, "ec": 1.0, "volume": 2.200, "unit": "impressions"}),
    ("social",    {"adstock": 0.45, "ec": 1.0, "volume": 2.400, "unit": "impressions"}),
    ("audio",     {"adstock": 0.50, "ec": 1.0, "volume": 1.500, "unit": "impressions"}),
    ("radio",     {"adstock": 0.55, "ec": 0.9, "volume": 2.000, "unit": "impressions"}),
    ("podcast",   {"adstock": 0.50, "ec": 1.0, "volume": 1.200, "unit": "impressions"}),
    ("ooh",       {"adstock": 0.65, "ec": 0.9, "volume": 3.000, "unit": "impressions"}),
    ("print",     {"adstock": 0.60, "ec": 0.9, "volume": 1.000, "unit": "impressions"}),
    ("cinema",    {"adstock": 0.60, "ec": 1.0, "volume": 0.600, "unit": "impressions"}),
    ("tv",        {"adstock": 0.70, "ec": 0.9, "volume": 3.200, "unit": "impressions"}),
]

DEFAULT_ARCHETYPE = {"adstock": 0.45, "ec": 1.1, "volume": 1.500, "unit": "impressions"}


def archetype_for(name: str) -> dict:
    """Best-matching funnel defaults for a channel name."""
    key = name.lower().replace("-", "_").replace(" ", "_")
    best = None
    for token, vals in CHANNEL_ARCHETYPES:
        if token in key and (best is None or len(token) > len(best[0])):
            best = (token, vals)
    return dict(best[1] if best else DEFAULT_ARCHETYPE)


# Control-variable defaults. Macro series are persistent (high AR1); demand
# proxies such as query volume are moderately persistent.
CONTROL_ARCHETYPES = [
    ("gqv",            {"effect": 2.8, "ar1": 0.70, "trend": 0.000}),
    ("query",          {"effect": 2.8, "ar1": 0.70, "trend": 0.000}),
    ("search_volume",  {"effect": 2.8, "ar1": 0.70, "trend": 0.000}),
    ("gdp",            {"effect": 2.0, "ar1": 0.85, "trend": 0.004}),
    ("cpi",            {"effect": -1.5, "ar1": 0.90, "trend": 0.003}),
    ("inflation",      {"effect": -1.5, "ar1": 0.90, "trend": 0.003}),
    ("unemployment",   {"effect": -1.8, "ar1": 0.88, "trend": 0.000}),
    ("consumer",       {"effect": 1.8, "ar1": 0.80, "trend": 0.000}),
    ("confidence",     {"effect": 1.8, "ar1": 0.80, "trend": 0.000}),
    ("price",          {"effect": -2.2, "ar1": 0.75, "trend": 0.000}),
    ("competitor",     {"effect": -1.6, "ar1": 0.65, "trend": 0.000}),
    ("distribution",   {"effect": 2.2, "ar1": 0.80, "trend": 0.002}),
    ("weather",        {"effect": 1.0, "ar1": 0.30, "trend": 0.000}),
    ("temperature",    {"effect": 1.0, "ar1": 0.30, "trend": 0.000}),
]

DEFAULT_CONTROL = {"effect": 2.0, "ar1": 0.70, "trend": 0.000}


def control_archetype_for(name: str) -> dict:
    key = name.lower().replace("-", "_").replace(" ", "_")
    best = None
    for token, vals in CONTROL_ARCHETYPES:
        if token in key and (best is None or len(token) > len(best[0])):
            best = (token, vals)
    return dict(best[1] if best else DEFAULT_CONTROL)


class SpecError(ValueError):
    """A spec that cannot be simulated. The message is shown to the user."""


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

def monday_on_or_after(iso: str) -> datetime.date:
    d = datetime.date.fromisoformat(iso)
    return d + datetime.timedelta(days=(7 - d.weekday()) % 7)


def weeks_between(start_iso: str, end_iso: str) -> tuple[str, int]:
    """Weekly grid from `start` to `end`, snapped to Mondays.

    Returns the first Monday as an ISO string and the number of whole weeks
    that fit inside the requested range.
    """
    start = monday_on_or_after(start_iso)
    end = datetime.date.fromisoformat(end_iso)
    if end <= start:
        raise SpecError(
            f"date_range.end ({end_iso}) must be after date_range.start "
            f"({start_iso})."
        )
    n = ((end - start).days // 7) + 1
    return start.isoformat(), int(n)


# ---------------------------------------------------------------------------
# Normalisation + validation
# ---------------------------------------------------------------------------

def _slug(name: str) -> str:
    out = []
    for ch in name.lower().strip():
        out.append(ch if (ch.isalnum() or ch == "_") else "_")
    s = "".join(out)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "x"


def normalize(spec: dict[str, Any]) -> dict[str, Any]:
    """Fill defaults, derive the weekly grid and geo names, and validate.

    Raises SpecError with an actionable message on anything unsimulatable.
    """
    s = json.loads(json.dumps(spec))  # deep copy, and rejects non-JSON values

    s.setdefault("name", "simulated_market")
    s["name"] = _slug(s["name"])
    s.setdefault("business", "")
    s.setdefault("seed", 2026)

    # -- dates ------------------------------------------------------------
    dr = s.get("date_range")
    if not dr or "start" not in dr or "end" not in dr:
        raise SpecError("date_range with 'start' and 'end' (YYYY-MM-DD) is required.")
    start, n_times = weeks_between(dr["start"], dr["end"])
    s["_start_date"] = start
    s["_n_times"] = n_times
    if n_times < 52:
        raise SpecError(
            f"The requested range is only {n_times} weeks. Meridian needs at least "
            "~52 weeks, and 104-156 is the usual ask. Widen date_range."
        )

    # -- geography --------------------------------------------------------
    geo = s.setdefault("geography", {"level": "national"})
    level = geo.get("level", "national")
    # Write the resolved level back, so the resolved spec is self-describing.
    # Without this a spec like {"geography": {"n_geos": 20}} leaves no "level"
    # key at all, and every consumer that reads geography["level"] crashes.
    geo["level"] = level
    if level == "national":
        # A spec that asks for many geos but names no level used to resolve
        # SILENTLY to one national geo, discarding n_geos. That produced
        # single-geo datasets for people who had plainly asked for a panel.
        if int(geo.get("n_geos", 1)) > 1:
            raise SpecError(
                f"geography.n_geos={geo['n_geos']} was given but "
                "geography.level is 'national', which has exactly one geo. "
                "Name the level you want, e.g. "
                '{"level": "us_states", "n_geos": %s}, or drop n_geos.'
                % geo["n_geos"]
            )
        geo["n_geos"] = 1
        s["_geo_names"] = ["National"]
    elif level == "custom":
        names = geo.get("geo_names") or []
        if len(names) < 1:
            raise SpecError("geography.level='custom' requires a non-empty geo_names list.")
        geo["n_geos"] = len(names)
        s["_geo_names"] = list(names)
    elif level in GEO_SETS:
        pool = GEO_SETS[level]
        n = int(geo.get("n_geos", 20))
        if not 1 <= n <= len(pool):
            raise SpecError(
                f"geography.n_geos={n} is out of range for '{level}' "
                f"(1..{len(pool)} available)."
            )
        geo["n_geos"] = n
        s["_geo_names"] = pool[:n]
    else:
        raise SpecError(
            f"Unknown geography.level '{level}'. Use 'national', 'custom', "
            f"or one of {sorted(GEO_SETS)}."
        )
    # Population realism. Both default to the simulator's historical
    # behaviour, so an existing spec reproduces bit-for-bit.
    geo.setdefault("heterogeneous_population", False)
    geo.setdefault("population_cv", 1.1)
    if float(geo["population_cv"]) <= 0:
        raise SpecError("geography.population_cv must be > 0.")
    if geo.get("population_values") is not None:
        vals = list(geo["population_values"])
        if len(vals) != geo["n_geos"]:
            raise SpecError(
                f"geography.population_values has {len(vals)} entries but "
                f"n_geos is {geo['n_geos']}."
            )
        if any(float(v) <= 0 for v in vals):
            raise SpecError(
                "every entry of geography.population_values must be positive."
            )
    if geo["n_geos"] == 1 and geo["heterogeneous_population"]:
        raise SpecError(
            "geography.heterogeneous_population has no meaning for a national "
            "(single-geo) model. Remove it or use a geo-level model."
        )

    if geo["n_geos"] > 1 and geo["n_geos"] < 5:
        raise SpecError(
            f"A geo-level model with {geo['n_geos']} geos is badly identified. "
            "Use >= 5 geos, or geography.level='national'."
        )

    # -- kpi --------------------------------------------------------------
    kpi = s.setdefault("kpi", {})
    kpi.setdefault("type", "non_revenue")      # 'non_revenue' + revenue_per_kpi
    kpi.setdefault("label", "conversions")
    kpi.setdefault("media_revenue_share", 0.30)
    kpi.setdefault("noise_pct", 0.03)
    if kpi["type"] not in ("non_revenue", "revenue"):
        raise SpecError("kpi.type must be 'non_revenue' or 'revenue'.")
    if not 0.02 <= kpi["media_revenue_share"] <= 0.75:
        raise SpecError(
            f"kpi.media_revenue_share={kpi['media_revenue_share']} is outside the "
            "plausible 0.02-0.75 range. Typical real businesses sit at 0.10-0.40."
        )
    if not 0.0 <= kpi["noise_pct"] <= 0.30:
        raise SpecError("kpi.noise_pct must be between 0.0 and 0.30.")

    # -- paid channels ----------------------------------------------------
    chans = s.get("channels") or []
    if not chans:
        raise SpecError("At least one entry in 'channels' is required.")
    seen: set[str] = set()
    for c in chans:
        if "name" not in c:
            raise SpecError("Every channel needs a 'name'.")
        c["name"] = _slug(c["name"])
        if c["name"] in seen:
            raise SpecError(f"Duplicate channel name '{c['name']}'.")
        seen.add(c["name"])
        if "true_roi" not in c:
            raise SpecError(f"Channel '{c['name']}' needs a 'true_roi'.")
        if not 0.01 <= float(c["true_roi"]) <= 50:
            raise SpecError(
                f"Channel '{c['name']}' true_roi={c['true_roi']} is implausible; "
                "use 0.1-10 for a realistic plan."
            )
        if "spend_share" not in c:
            raise SpecError(f"Channel '{c['name']}' needs a 'spend_share'.")
        arch = archetype_for(c["name"])
        c.setdefault("kind", "media")
        c.setdefault("adstock", arch["adstock"])
        c.setdefault("saturation_ec", arch["ec"])
        c.setdefault("volume", arch["volume"])
        c.setdefault("unit", arch["unit"])
        c.setdefault("seasonal_flighting", 0.0)
        # Cross-geo variation in per-capita media intensity. 0.0 is an exact
        # no-op (consumes no randomness), which keeps existing specs stable.
        c.setdefault("flighting_cv", 0.0)
        c.setdefault("flighting_rho", 0.85)
        if float(c["flighting_cv"]) < 0:
            raise SpecError(
                f"channel '{c.get('name')}': flighting_cv must be >= 0, got "
                f"{c['flighting_cv']}."
            )
        if not 0.0 <= float(c["flighting_rho"]) < 1.0:
            raise SpecError(
                f"channel '{c.get('name')}': flighting_rho must be in [0, 1), "
                f"got {c['flighting_rho']}."
            )
        c.setdefault("geo_intensity_cv", 0.0)
        c.setdefault("geo_intensity_pop_corr", 0.0)
        if float(c["geo_intensity_cv"]) < 0:
            raise SpecError(
                f"channel '{c['name']}': geo_intensity_cv must be >= 0."
            )
        if not -1.0 <= float(c["geo_intensity_pop_corr"]) <= 1.0:
            raise SpecError(
                f"channel '{c['name']}': geo_intensity_pop_corr must be in "
                f"[-1, 1]."
            )
        if float(c["geo_intensity_cv"]) > 0 and s["geography"]["n_geos"] == 1:
            raise SpecError(
                f"channel '{c['name']}': geo_intensity_cv has no meaning for "
                f"a national (single-geo) model."
            )
        # Time-varying media effects (Meridian 2.3 changepoints).
        c.setdefault("changepoints", None)
        c.setdefault("interval_multipliers", None)
        _cps, _mul = c["changepoints"], c["interval_multipliers"]
        if _cps:
            if not isinstance(_cps, list):
                raise SpecError(
                    f"channel '{c['name']}': changepoints must be a list of "
                    "dates or period indices."
                )
            if not _mul:
                raise SpecError(
                    f"channel '{c['name']}': changepoints needs "
                    "interval_multipliers -- the TRUE effect of each interval, "
                    f"so {len(_cps)} changepoint(s) need {len(_cps) + 1} "
                    "multipliers, e.g. [1.0, 1.5]."
                )
            if len(_mul) != len(_cps) + 1:
                raise SpecError(
                    f"channel '{c['name']}': {len(_cps)} changepoint(s) create "
                    f"{len(_cps) + 1} intervals but interval_multipliers has "
                    f"{len(_mul)} entries."
                )
            if any(float(m) <= 0 for m in _mul):
                raise SpecError(
                    f"channel '{c['name']}': interval_multipliers must all be "
                    "positive."
                )
            if s["geography"]["n_geos"] == 1:
                raise SpecError(
                    f"channel '{c['name']}': changepoints on a national "
                    "(single-geo) model are fragile -- Meridian errors when a "
                    "changepoint coincides with a knot there, and one "
                    "observation per period gives little power to separate a "
                    "media-effect shift from a baseline shift. Use a geo model."
                )
        elif _mul:
            raise SpecError(
                f"channel '{c['name']}': interval_multipliers was given without "
                "changepoints."
            )
        if c["kind"] not in ("media", "rf"):
            raise SpecError(f"Channel '{c['name']}' kind must be 'media' or 'rf'.")
        if not 0.0 <= float(c["adstock"]) < 1.0:
            raise SpecError(f"Channel '{c['name']}' adstock must be in [0, 1).")
        if float(c["saturation_ec"]) <= 0:
            raise SpecError(f"Channel '{c['name']}' saturation_ec must be > 0.")
        if not 0.0 <= float(c["seasonal_flighting"]) <= 1.0:
            raise SpecError(f"Channel '{c['name']}' seasonal_flighting must be in [0, 1].")

    total = sum(float(c["spend_share"]) for c in chans)
    if total <= 0:
        raise SpecError("Channel spend_share values must sum to something positive.")
    if abs(total - 1.0) > 0.02:
        # Shares given as percentages, or simply not normalised. Renormalise
        # and record it so the agent can tell the user.
        s["_spend_share_renormalised"] = round(total, 4)
    for c in chans:
        c["spend_share"] = float(c["spend_share"]) / total

    # -- organic channels -------------------------------------------------
    for oc in s.setdefault("organic_channels", []):
        if "name" not in oc:
            raise SpecError("Every organic channel needs a 'name'.")
        oc["name"] = _slug(oc["name"])
        arch = archetype_for(oc["name"])
        oc.setdefault("beta_mean", 0.5)
        oc.setdefault("adstock", arch["adstock"])
        oc.setdefault("saturation_ec", arch["ec"])

    # -- controls ---------------------------------------------------------
    for cv in s.setdefault("controls", []):
        if "name" not in cv:
            raise SpecError("Every control needs a 'name'.")
        cv["name"] = _slug(cv["name"])
        arch = control_archetype_for(cv["name"])
        cv.setdefault("effect", arch["effect"])
        cv.setdefault("ar1", arch["ar1"])
        cv.setdefault("trend", arch["trend"])

    # Paid and organic channels share the `{name}_impression` column namespace,
    # so a collision would silently point two Meridian inputs at one column.
    chan_names = [c["name"] for c in chans] + [o["name"] for o in s["organic_channels"]]
    dupes = {n for n in chan_names if chan_names.count(n) > 1}
    if dupes:
        raise SpecError(
            f"Channel name(s) {sorted(dupes)} used more than once across "
            "'channels' and 'organic_channels'. Paid and organic channels share "
            "the same output column namespace, so names must be unique across "
            "both (e.g. 'search' paid and 'organic_search' organic)."
        )

    ctrl_names = {c["name"] for c in s["controls"]}

    # -- distractors ------------------------------------------------------
    for d in s.setdefault("collinear_distractors", []):
        if "name" not in d:
            raise SpecError("Every collinear distractor needs a 'name'.")
        d["name"] = _slug(d["name"])
        d.setdefault("source", "population")
        d.setdefault("coefficient", 1.0)
        d.setdefault("intercept", 0.0)
        d.setdefault("noise_std", 0.05)
        d.setdefault("round_decimals", None)
        if d["source"] != "population" and d["source"] not in ctrl_names:
            raise SpecError(
                f"Collinear distractor '{d['name']}' has source '{d['source']}', "
                f"which is neither 'population' nor one of the controls "
                f"({sorted(ctrl_names)})."
            )

    paid_names = {c["name"] for c in chans}
    for d in s.setdefault("endogenous_distractors", []):
        if "name" not in d:
            raise SpecError("Every endogenous distractor needs a 'name'.")
        d["name"] = _slug(d["name"])
        d.setdefault("driver", "kpi")
        d.setdefault("lag", 1)
        d.setdefault("weight", 0.65)
        d.setdefault("base", 50.0)
        d.setdefault("scale", 10.0)
        if d["driver"] != "kpi":
            d["driver"] = _slug(d["driver"])
            if d["driver"] not in paid_names:
                raise SpecError(
                    f"Endogenous distractor '{d['name']}' has driver "
                    f"'{d['driver']}', which is neither 'kpi' nor a paid channel "
                    f"({sorted(paid_names)})."
                )

    # -- brand mediator (full funnel) --------------------------------------
    # Present only when the user asks for brand/upper-funnel effects. When set,
    # each mediated channel's `true_roi` becomes its TOTAL ROI and is split
    # into indirect (via brand equity) and remaining (direct) parts.
    med = s.get("brand_mediator")
    if med is not None:
        med.setdefault("name", "branded_gqv")
        med["name"] = _slug(med["name"])
        # Meridian's own convention suffixes the mediator column `_control`;
        # the simulator emits whatever name is given, so keep it explicit.
        med.setdefault("adstock", 0.85)       # brand decays slower than response
        med.setdefault("max_lag", 13)
        med.setdefault("base", 100.0)
        med.setdefault("target_cv", 0.15)
        med.setdefault("noise_pct", 0.0)
        med.setdefault("include_in_output", True)

        if not 0.0 <= float(med["adstock"]) < 1.0:
            raise SpecError(
                f"brand_mediator.adstock must be in [0, 1), got "
                f"{med['adstock']}."
            )
        if int(med["max_lag"]) < 0:
            raise SpecError("brand_mediator.max_lag must be >= 0.")
        if float(med["target_cv"]) <= 0:
            raise SpecError("brand_mediator.target_cv must be > 0.")
        dyn = med.get("baseline_dynamics_cv")
        if dyn is not None:
            if float(dyn) < 0:
                raise SpecError(
                    f"brand_mediator.baseline_dynamics_cv must be >= 0, got "
                    f"{dyn}."
                )
            med["baseline_dynamics_cv"] = float(dyn)
        seas = med.get("baseline_seasonal_share")
        if seas is not None:
            if not 0.0 <= float(seas) <= 1.0:
                raise SpecError(
                    f"brand_mediator.baseline_seasonal_share must be in "
                    f"[0, 1], got {seas}."
                )
            med["baseline_seasonal_share"] = float(seas)
        q = med.get("quality")
        if q is not None:
            if not 0.0 <= float(q) <= 1.0:
                raise SpecError(
                    f"brand_mediator.quality must be in [0, 1], got {q}."
                )
            med["quality"] = float(q)
        for _f in ("demand_contamination",
                   "performance_media_contamination", "measurement_noise"):
            v = med.get(_f)
            if v is not None:
                if float(v) < 0:
                    raise SpecError(
                        f"brand_mediator.{_f} must be >= 0, got {v}."
                    )
                med[_f] = float(v)
        lag = med.get("kpi_lag")
        if lag is not None:
            if int(lag) < 0:
                raise SpecError(
                    f"brand_mediator.kpi_lag must be >= 0, got {lag}."
                )
            med["kpi_lag"] = int(lag)
        rho = med.get("baseline_ar_rho")
        if rho is not None:
            if not -1.0 < float(rho) < 1.0:
                raise SpecError(
                    f"brand_mediator.baseline_ar_rho must be in (-1, 1), got "
                    f"{rho}."
                )
            med["baseline_ar_rho"] = float(rho)
        msi = med.get("media_share_of_index")
        if msi is not None:
            if not 0.0 < float(msi) < 1.0:
                raise SpecError(
                    f"brand_mediator.media_share_of_index must be in (0, 1), "
                    f"got {msi}. At or above 1.0 the index's non-media "
                    f"baseline goes negative and a two-stage model cannot "
                    f"recover the indirect effect."
                )
            med["media_share_of_index"] = float(msi)
        if float(med["noise_pct"]) < 0:
            raise SpecError("brand_mediator.noise_pct must be >= 0.")
        if float(med["base"]) <= 0:
            raise SpecError("brand_mediator.base must be > 0.")

        shares = med.get("indirect_share")
        if not shares:
            raise SpecError(
                "brand_mediator needs a non-empty 'indirect_share' map of "
                "channel name -> fraction of that channel's TOTAL effect that "
                "travels through brand equity, e.g. "
                '{"youtube": 0.55, "display": 0.2}.'
            )
        clean = {}
        for raw_name, share in shares.items():
            ch = _slug(raw_name)
            if ch not in paid_names:
                raise SpecError(
                    f"brand_mediator.indirect_share names '{ch}', which is "
                    f"not a paid channel ({sorted(paid_names)})."
                )
            sh = float(share)
            if not 0.0 <= sh < 1.0:
                raise SpecError(
                    f"brand_mediator.indirect_share['{ch}'] must be in "
                    f"[0, 1), got {sh}. A share of exactly 1.0 would leave no "
                    f"direct effect for the channel's coefficient to be "
                    f"solved against."
                )
            clean[ch] = sh
        med["indirect_share"] = clean

        by_name = {c["name"]: c for c in s["channels"]}
        missing = sorted(ch for ch, sh in clean.items()
                         if sh > 0 and by_name[ch].get("true_roi") is None)
        if missing:
            raise SpecError(
                f"brand_mediator: channels {missing} have a non-zero "
                f"indirect_share but no true_roi. The split is a fraction of "
                f"the channel's total ROI, so true_roi is required."
            )

        taken = (paid_names
                 | {c["name"] for c in s.get("organic_channels", [])}
                 | {c["name"] for c in s.get("controls", [])}
                 | {d["name"] for d in s.get("collinear_distractors", [])}
                 | {d["name"] for d in s.get("endogenous_distractors", [])})
        if med["name"] in taken:
            raise SpecError(
                f"brand_mediator.name '{med['name']}' collides with another "
                f"channel or variable name."
            )
        if s["geography"]["n_geos"] == 1 and med["max_lag"] >= s["_n_times"]:
            raise SpecError(
                f"brand_mediator.max_lag ({med['max_lag']}) must be shorter "
                f"than the simulation ({s['_n_times']} weeks)."
            )

    # -- promos -----------------------------------------------------------
    for p in s.setdefault("promo_events", []):
        if "name" not in p:
            raise SpecError("Every promo event needs a 'name'.")
        p["name"] = _slug(p["name"])
        p.setdefault("lift_pct", 0.25)
        p.setdefault("lift_geo_std", 0.05)
        p.setdefault("baseline_only", True)
        p.setdefault("include_flag_in_output", True)
        p.setdefault("allow_negative_lift", float(p["lift_pct"]) < 0)
        weeks = p.get("weeks")
        if weeks is None:
            dates = p.get("dates")
            if not dates:
                raise SpecError(
                    f"Promo '{p['name']}' needs either 'weeks' (0-based indices) "
                    "or 'dates' (list of YYYY-MM-DD)."
                )
            base = datetime.date.fromisoformat(start)
            weeks = sorted({
                (datetime.date.fromisoformat(d) - base).days // 7 for d in dates
            })
            p["weeks"] = weeks
        bad = [w for w in p["weeks"] if not 0 <= w < n_times]
        if bad:
            raise SpecError(
                f"Promo '{p['name']}' has week indices {bad} outside "
                f"0..{n_times - 1} (the simulated range is {start} + {n_times} weeks)."
            )

    # -- experiments ------------------------------------------------------
    for e in s.setdefault("experiments", []):
        if "channel" not in e:
            raise SpecError("Every experiment needs a 'channel'.")
        e["channel"] = _slug(e["channel"])
        if e["channel"] not in paid_names:
            raise SpecError(
                f"Experiment on '{e['channel']}' does not match a paid channel "
                f"({sorted(paid_names)})."
            )
        e.setdefault("name", f"{e['channel']}_lift_study")
        e.setdefault("se_pct", 0.15)
        e.setdefault("bias_pct", 0.0)
        e.setdefault("start_week", None)
        e.setdefault("end_week", None)
        if (e["start_week"] is None) != (e["end_week"] is None):
            raise SpecError(
                f"Experiment '{e['name']}': start_week and end_week must both be "
                "set (windowed) or both be null (full duration)."
            )

    # -- baseline ---------------------------------------------------------
    b = s.setdefault("baseline", {})
    b.setdefault("knots", min(26, max(6, n_times // 6)))
    b.setdefault("trend", 0.004)
    b.setdefault("annual_amplitude", 2.0)
    b.setdefault("semiannual_amplitude", 0.6)
    b.setdefault("noise_std", 0.4)
    if not 2 <= int(b["knots"]) <= n_times:
        raise SpecError(f"baseline.knots must be between 2 and n_times ({n_times}).")

    return s


def load(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return normalize(json.load(f))
