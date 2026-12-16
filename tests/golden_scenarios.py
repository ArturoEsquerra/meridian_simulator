"""Scenario definitions and digest logic for the golden-master suite.

Why this exists
---------------
Before this module, the only reproducibility test in the suite ran the same
code twice *in one process* and asserted the two runs matched
(``test_reproducibility_with_advanced_features``). That catches accidental
nondeterminism, but it cannot catch a *silent change in output values* across
a refactor, a dependency bump, or a backend switch -- both runs simply change
together.

The golden masters close that hole: they pin the actual numbers a given
``(config, seed)`` produces, so any change to the generative process has to be
declared deliberately by re-blessing the fixtures.

Design notes
------------
* Scenarios are small (few geos/weeks) so the whole suite runs in seconds --
  these fit no models, they only exercise the simulator's forward process.
* Every scenario is tied to a fixed seed. The point is byte-level stability,
  so nothing here may depend on wall-clock time, dict iteration order, or
  unseeded randomness.
* The digest records both a hash *and* human-readable summary statistics. A
  bare hash tells you something changed but not what; the stats make a failure
  diagnosable without re-running by hand.
* Floats are rounded before hashing (``ROUND_DECIMALS``). Bit-exact float
  comparison would make the fixtures fragile against harmless last-bit
  differences from e.g. a BLAS or CPU change, which is not what we are
  guarding. 6 decimals is far tighter than any change we would consider
  acceptable while still being robust to that noise.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from meridian_simulator import (
    MeridianSimulator,
    SimulationConfig,
    MediaChannelConfig,
    RFChannelConfig,
    OrganicMediaChannelConfig,
    NonMediaChannelConfig,
    ContextVariableConfig,
    BaselineConfig,
    SeasonalityComponent,
)
from meridian_simulator.config import (
    CollinearVariableConfig,
    EndogenousVariableConfig,
    MediatorConfig,
    PromoEventConfig,
)

# Rounding applied to every float before hashing. See "Design notes" above.
ROUND_DECIMALS = 6


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
#
# Each entry is name -> zero-argument factory returning a SimulationConfig.
# Factories (not module-level instances) keep scenarios independent: a mutable
# default or an in-place edit in one cannot leak into another.


def _minimal() -> SimulationConfig:
    """Smallest useful run: one paid channel, one control."""
    return SimulationConfig(
        n_times=20,
        n_geos=2,
        seed=0,
        media_channels=[MediaChannelConfig(name="search", target_roi=3.0)],
        context_variables=[ContextVariableConfig(name="gdp", ar1_coef=0.5)],
        baseline=BaselineConfig(n_knots=5, trend_slope=1.0),
    )


def _media_and_rf() -> SimulationConfig:
    """Paid media + reach/frequency, the mix most notebooks use.

    R&F matters here because its spend is computed from reach x frequency,
    which has been a source of real bugs in the calibration path.
    """
    return SimulationConfig(
        n_times=24,
        n_geos=3,
        seed=7,
        media_channels=[
            MediaChannelConfig(name="search", target_roi=2.5),
            MediaChannelConfig(name="social", target_roi=2.0),
        ],
        rf_channels=[RFChannelConfig(name="youtube", target_roi=2.1)],
        context_variables=[ContextVariableConfig(name="gdp", ar1_coef=0.8,
                                                 series_mean=100.0)],
        baseline=BaselineConfig(n_knots=4, trend_slope=0.5),
    )


def _organic_and_non_media() -> SimulationConfig:
    """Organic media and non-media treatments: the non-paid roles."""
    return SimulationConfig(
        n_times=24,
        n_geos=3,
        seed=11,
        media_channels=[MediaChannelConfig(name="search", target_roi=2.0)],
        organic_media_channels=[OrganicMediaChannelConfig(name="newsletter")],
        non_media_channels=[NonMediaChannelConfig(name="price_index")],
        context_variables=[ContextVariableConfig(name="gdp", ar1_coef=0.6)],
        baseline=BaselineConfig(n_knots=4),
    )


def _traps() -> SimulationConfig:
    """Collinear distractors and an endogenous variable.

    These are the deliberate traps: a collinear variable that mimics a real
    control, and an endogenous variable driven by media but with no causal
    effect on the KPI. Their values must stay pinned or the traps change
    difficulty without anyone noticing.
    """
    return SimulationConfig(
        n_times=30,
        n_geos=3,
        seed=7,
        media_channels=[MediaChannelConfig(name="search", target_roi=2.0)],
        context_variables=[ContextVariableConfig(name="gdp", ar1_coef=0.8,
                                                 series_mean=100.0)],
        collinear_variables=[
            CollinearVariableConfig(name="consumer_confidence", source="gdp",
                                    coefficient=0.6, intercept=40.0,
                                    noise_std=0.5),
            CollinearVariableConfig(name="store_count", source="population",
                                    coefficient=0.03, noise_std=10.0,
                                    round_decimals=0),
        ],
        endogenous_variables=[
            EndogenousVariableConfig(name="branded_gqv", driver="search"),
        ],
    )


def _promo_and_seasonality() -> SimulationConfig:
    """Promo events plus an explicit seasonality component."""
    return SimulationConfig(
        n_times=30,
        n_geos=3,
        seed=13,
        media_channels=[MediaChannelConfig(name="search", target_roi=2.0)],
        context_variables=[ContextVariableConfig(name="gdp", ar1_coef=0.8)],
        promo_events=[PromoEventConfig(name="blackfriday", weeks=[5, 17])],
        baseline=BaselineConfig(
            n_knots=4,
            seasonality=[SeasonalityComponent(amplitude=0.15, period_weeks=52)],
        ),
    )


def _national() -> SimulationConfig:
    """National (single-geo) model: a distinct code path from geo models."""
    return SimulationConfig(
        n_times=24,
        n_geos=1,
        seed=3,
        media_channels=[MediaChannelConfig(name="search", target_roi=2.0)],
        context_variables=[ContextVariableConfig(name="gdp", ar1_coef=0.5)],
        baseline=BaselineConfig(n_knots=4),
    )


def _full_funnel() -> SimulationConfig:
    """Brand-equity mediator: the full-funnel ROI decomposition.

    Pins the indirect/remaining split, which is the quantity Meridian's
    full-funnel analysis estimates and which is unobservable in real data.
    Includes an endogenous decoy alongside the real mediator, because telling
    those two apart is the discriminating task.
    """
    return SimulationConfig(
        n_times=60,
        n_geos=4,
        seed=42,
        media_channels=[
            MediaChannelConfig(name="search", target_roi=3.0),
            MediaChannelConfig(name="social", target_roi=2.0),
        ],
        rf_channels=[RFChannelConfig(name="youtube", target_roi=2.1)],
        context_variables=[
            ContextVariableConfig(name="gdp", ar1_coef=0.8, series_mean=100.0)
        ],
        endogenous_variables=[
            EndogenousVariableConfig(name="decoy_gqv", driver="search", lag=1)
        ],
        mediator=MediatorConfig(
            name="branded_gqv",
            indirect_share={"youtube": 0.40, "social": 0.25},
            alpha=0.85,
            max_lag=13,
            base=100.0,
            target_cv=0.15,
        ),
    )


SCENARIOS = {
    "minimal": _minimal,
    "media_and_rf": _media_and_rf,
    "organic_and_non_media": _organic_and_non_media,
    "traps": _traps,
    "promo_and_seasonality": _promo_and_seasonality,
    "national": _national,
    "full_funnel": _full_funnel,
}


# ---------------------------------------------------------------------------
# Digest
# ---------------------------------------------------------------------------


def _canon(x):
    """Reduce a value to a canonical, JSON-serializable, hashable form.

    Everything numeric is routed to rounded Python floats so that the digest
    is invariant to float32-vs-float64 storage and to whether a value arrived
    as a TF tensor, a JAX array or a numpy array -- which is exactly the kind
    of difference a backend port introduces and which must NOT be treated as
    a change in the generative process.
    """
    if hasattr(x, "numpy"):          # TF tensor / anything tensor-like
        x = x.numpy()
    if isinstance(x, np.ndarray):
        if x.dtype.kind in "fc":
            return np.round(x.astype(np.float64), ROUND_DECIMALS).tolist()
        return x.tolist()
    if isinstance(x, (np.floating, float)):
        return round(float(x), ROUND_DECIMALS)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, str) or x is None:
        return x
    if isinstance(x, dict):
        # Sort keys: dict insertion order must not affect the digest.
        return {str(k): _canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    return str(x)


def digest(result) -> dict:
    """Build the recorded fingerprint of a simulation result.

    Returns three things, each serving a different guard:

    ``sha256``
        Exact fingerprint. Catches *any* change, however small. This is the
        right gate within a fixed environment: it detects an unintended shift
        in the generative process from a refactor.
    ``values``
        The actual numbers, so a comparison can be made within a tolerance.
        This is the right gate *across* environments. Measured fact: moving
        from Meridian 1.7.0 to 2.2.2 on the same TensorFlow backend changes
        one KPI cell out of 72 by a relative 9.0e-8 -- below float32 epsilon
        (1.19e-7), i.e. a single last-bit rounding difference from an op-order
        change inside Meridian. Exact equality is therefore *not* achievable
        across versions and never was; demanding it would make the fixtures
        useless rather than strict.
    ``stats``
        Human-readable summaries, so a failure is diagnosable from the report
        alone without re-running anything by hand.
    """
    gt = result.ground_truth

    payload = {
        # The KPI is the end of the whole generative chain: if anything
        # upstream shifts, this moves.
        "kpi_gt": _canon(result.kpi_gt),
        "unit_value_gt": _canon(result.unit_value_gt),
        "population_g": _canon(result.population_g),
        # Realized ROI is the headline ground truth the grader scores against.
        "roi_m": _canon(gt.get("roi_m")),
        "roi_rf": _canon(gt.get("roi_rf")),
        # Full-funnel decomposition (None unless a mediator is configured).
        "roi_total": _canon(gt.get("roi_total")),
        "roi_remaining": _canon(gt.get("roi_remaining")),
        "roi_indirect": _canon(gt.get("roi_indirect")),
        # Baseline components.
        "mu_t": _canon(gt.get("mu_t")),
        "tau_g": _canon(gt.get("tau_g")),
        # Names and ordering: channel order drives ROI attribution downstream,
        # so a reordering is a breaking change even if the values are intact.
        "names": {
            "geo": list(result.geo_names),
            "time": list(result.time_names),
            "channel": list(result.channel_names),
            "rf_channel": list(result.rf_channel_names),
            "organic": list(result.organic_channel_names),
            "organic_rf": list(result.organic_rf_channel_names),
            "non_media": list(result.non_media_channel_names),
            "context": list(result.context_variable_names),
            "collinear": list(result.collinear_variable_names),
            "endogenous": list(result.endogenous_variable_names),
            "promo": list(result.promo_event_names),
        },
        # The participant-facing table: column set, order and every value.
        "geo_df_columns": list(result.geo_df.columns),
        "geo_df_values": _canon(
            result.geo_df.select_dtypes(include=[np.number]).to_numpy()
        ),
    }

    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(blob.encode()).hexdigest()

    kpi = np.asarray(_canon(result.kpi_gt), dtype=np.float64)
    stats = {
        "kpi_shape": list(np.shape(kpi)),
        "kpi_sum": round(float(kpi.sum()), 4),
        "kpi_mean": round(float(kpi.mean()), 6),
        "kpi_min": round(float(kpi.min()), 6),
        "kpi_max": round(float(kpi.max()), 6),
        "roi_m": _canon(gt.get("roi_m")),
        "roi_rf": _canon(gt.get("roi_rf")),
        "n_geo_df_rows": int(len(result.geo_df)),
        "n_geo_df_cols": int(len(result.geo_df.columns)),
    }

    # Numeric payload for tolerance-based comparison across environments.
    values = {
        "kpi_gt": payload["kpi_gt"],
        "unit_value_gt": payload["unit_value_gt"],
        "population_g": payload["population_g"],
        "roi_m": payload["roi_m"],
        "roi_rf": payload["roi_rf"],
        "roi_total": payload["roi_total"],
        "roi_remaining": payload["roi_remaining"],
        "roi_indirect": payload["roi_indirect"],
        "mu_t": payload["mu_t"],
        "tau_g": payload["tau_g"],
        "geo_df_values": payload["geo_df_values"],
    }
    structure = {
        "names": payload["names"],
        "geo_df_columns": payload["geo_df_columns"],
    }
    return {"sha256": sha, "stats": stats, "values": values,
            "structure": structure}


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

# Default tolerance for cross-environment comparison. Set just above float32
# epsilon (1.19e-7): tight enough that any real change in the generative
# process fails, loose enough to absorb last-bit op-order differences. See the
# measurement quoted in `digest`.
DEFAULT_RTOL = 1e-6

# Tolerance when the running environment differs from the one the fixtures were
# recorded in (a different Meridian version or backend).
#
# Measured cause, not a guess: Meridian computes inside its own backend's float
# width -- float32 on TensorFlow, float64 on JAX (which enables x64 by default
# since 2.0). Its `CenteringAndScalingTransformer` standardizes a series by
# subtracting its mean, so a control with a large mean and small variation
# (e.g. a GDP index around 100) produces standardized values near zero whose
# relative precision is poor. Measured cross-backend drift there is up to
# 7.9e-4 on the standardized values, which propagates to ~8e-6 on the KPI.
#
# Every input the simulator itself produces is bit-identical across backends
# (population, unit value, trend, seasonality, knots, spend all compare exactly),
# and ground-truth ROI -- the quantity graders score against -- agrees to 6e-8.
# So this tolerance covers Meridian's internal precision, not any looseness in
# the simulator.
CROSS_ENV_RTOL = 1e-4


def environments_match(recorded_env: dict, current_env: dict) -> bool:
    """True when fixtures were recorded under the same Meridian setup."""
    keys = ("meridian", "meridian_backend")
    return all(recorded_env.get(k) == current_env.get(k) for k in keys)


def compare(recorded: dict, current: dict, rtol: float = DEFAULT_RTOL) -> list[str]:
    """Compare two digests numerically. Returns a list of problem strings.

    An empty list means equivalent within ``rtol``. Structure (names, column
    order) is always compared exactly: a reordering of channels silently
    misattributes ROI downstream, so it is a breaking change regardless of
    whether the underlying values moved.
    """
    problems: list[str] = []

    rec_struct = recorded.get("structure", {})
    cur_struct = current.get("structure", {})
    if rec_struct and rec_struct != cur_struct:
        for key in set(rec_struct) | set(cur_struct):
            r, c = rec_struct.get(key), cur_struct.get(key)
            if r != c:
                problems.append(f"structure.{key}: recorded={r} current={c}")

    rec_vals = recorded.get("values")
    cur_vals = current.get("values")
    if not rec_vals:
        # Fixture predates `values`; fall back to the exact hash.
        if recorded.get("sha256") != current.get("sha256"):
            problems.append("sha256 differs (fixture has no `values` to compare)")
        return problems

    for key, rec in rec_vals.items():
        cur = cur_vals.get(key)
        if rec is None and cur is None:
            continue
        if (rec is None) != (cur is None):
            problems.append(f"{key}: recorded={'None' if rec is None else 'set'} "
                            f"current={'None' if cur is None else 'set'}")
            continue
        a = np.asarray(rec, dtype=np.float64)
        b = np.asarray(cur, dtype=np.float64)
        if a.shape != b.shape:
            problems.append(f"{key}: shape recorded={a.shape} current={b.shape}")
            continue
        if a.size == 0:
            continue
        denom = np.maximum(np.abs(a), np.finfo(np.float64).tiny)
        rel = np.abs(a - b) / denom
        worst = float(rel.max())
        if worst > rtol:
            n_bad = int((rel > rtol).sum())
            idx = np.unravel_index(int(rel.argmax()), rel.shape)
            problems.append(
                f"{key}: {n_bad}/{a.size} cells exceed rtol={rtol:g}; "
                f"worst rel={worst:.3e} at {idx} "
                f"(recorded={a[idx]:.10g} current={b[idx]:.10g})"
            )
    return problems


def run_scenario(name: str):
    """Build and run one scenario by name."""
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario {name!r}; have {sorted(SCENARIOS)}")
    return MeridianSimulator(SCENARIOS[name]()).run()
