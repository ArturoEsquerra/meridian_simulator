"""Simulate baseline KPI components: geo intercepts, trend, seasonality, noise.

The baseline per-capita KPI at geo g and time t is:

    baseline_gt = tau_g + mu_t + trend_t + seasonality_t + epsilon_gt

where:
  - tau_g    ~ N(tau_mean, tau_std)              [geo-level intercept]
  - mu_t                                          [smooth time-varying baseline
                                                   parameterized via B-spline
                                                   knots; n_knots controls
                                                   smoothness]
  - trend_t  = trend_slope * t / n_times         [linear drift]
  - seasonality_t = Σ_k amp_k * sin(2π*t/T_k + φ_k)
  - epsilon_gt ~ N(0, noise_std)                 [iid observation noise]

All randomness comes from the caller's ``np.random.Generator``. See
``meridian_simulator.priors`` for why the simulator does not draw from
TensorFlow Probability: the draws must not depend on which backend Meridian
selects.
"""

from __future__ import annotations

import numpy as np

from meridian_simulator.config import BaselineConfig, SeasonalityComponent
from meridian_simulator.utils import FLOAT_DTYPE, as_float



def draw_population(cfg: BaselineConfig, n_geos: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Draw per-geo population.

    Three modes, in precedence order:

    ``population_values`` set
        Use them verbatim. Consumes NO randomness, so the rest of the
        simulation is unaffected by supplying explicit populations... with one
        caveat worth stating plainly: because the legacy path *does* consume a
        draw, an explicit-population run is not RNG-comparable to a drawn one.

    ``heterogeneous_population=True``
        Lognormal, matched to ``population_cv``, with the same MEAN as the
        legacy uniform range so totals stay comparable and only the spread
        changes. Real geo populations are heavily right-skewed; a uniform draw
        is not (measured: legacy Gini 0.29 against 0.52 for the 50 US states).

    default (``heterogeneous_population=False``)
        The historical ``rng.uniform(low, high, n_geos)``.

    The legacy branch is deliberately a single `rng.uniform` call with exactly
    the arguments it always had: it must consume the same randomness in the
    same order, or every downstream value in the simulation shifts and the
    golden masters break. Do not add draws to that branch, and do not reorder
    it relative to the rest of `run()`.
    """
    if cfg.population_values is not None:
        vals = np.asarray(list(cfg.population_values), dtype=np.float64)
        if vals.shape != (n_geos,):
            raise ValueError(
                f"BaselineConfig.population_values has {vals.shape[0]} "
                f"entries but n_geos is {n_geos}."
            )
        return as_float(vals)

    if cfg.heterogeneous_population:
        # Lognormal, but with its SHAPE pinned in log space rather than left
        # to the draw.
        #
        # Moment-matching sigma^2 = ln(1 + cv^2) and sampling directly gives a
        # distribution whose cv is correct in expectation but wild in any one
        # sample: lognormals are heavy-tailed, so the sample cv is a noisy,
        # upward-biased estimator at realistic geo counts. Measured at 30 geos
        # with population_cv=1.1, a direct draw realised cv 1.76 and a
        # max/min of 188 -- against 1.14 and 67 for the 50 US states. A knob
        # that overshoots its target by 60% is worse than no knob.
        #
        # Instead: draw, then standardise the LOG values to the target log-sd
        # and rescale so the arithmetic mean is exact. That fixes the skew
        # parameter and the mean while keeping the draw's random ordering, and
        # guarantees positivity (which an affine rescale in level space would
        # not).
        #
        # The realised arithmetic cv is close to `population_cv` but not
        # exactly it -- for a heavy-tailed variable it still depends on where
        # the draws land. Use `population_values` when you need exact control.
        mean = 0.5 * (float(cfg.population_low) + float(cfg.population_high))
        cv = float(cfg.population_cv)
        sigma_target = np.sqrt(np.log1p(cv * cv))

        raw = rng.lognormal(0.0, sigma_target, size=n_geos)
        logs = np.log(raw)
        sd = logs.std()
        if n_geos > 1 and sd > 0:
            logs = (logs - logs.mean()) / sd * sigma_target
        else:
            logs = np.zeros_like(logs)
        vals = np.exp(logs)
        vals *= mean / vals.mean()      # exact arithmetic mean
        return as_float(vals)

    # Legacy path -- byte-identical to the historical behaviour.
    return as_float(rng.uniform(
        float(cfg.population_low), float(cfg.population_high), size=n_geos
    ))

def _build_seasonality(
    n_times: int,
    components: list[SeasonalityComponent],
) -> np.ndarray:
    """Return a 1-D array of shape (n_times,) with stacked seasonal waves."""
    t = np.arange(n_times, dtype=FLOAT_DTYPE)
    seasonal = np.zeros(n_times, dtype=FLOAT_DTYPE)
    for c in components:
        phase_rad = 2.0 * np.pi * c.phase_weeks / c.period_weeks
        seasonal += c.amplitude * np.sin(
            2.0 * np.pi * t / c.period_weeks + phase_rad
        )
    return seasonal


def _build_mu_t(
    n_times: int,
    n_knots: int,
    knot_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return time-varying baseline mu_t via Meridian's knot interpolation.

    When n_knots == n_times this reduces to sampling mu_t directly from
    N(0, knot_std).  Fewer knots produce a smoother curve.

    Args:
        n_times: Number of time periods.
        n_knots: Number of B-spline knots.
        knot_std: Standard deviation of the Normal prior on knot values.
        rng: Source of randomness.

    Returns:
        Array of shape (n_times,).
    """
    # Import here to avoid import-time GPU requirement failures if Meridian
    # is not installed; callers handle ImportError gracefully.
    from meridian.model import knots as meridian_knots  # type: ignore

    knots_k = rng.normal(0.0, knot_std, size=n_knots)
    knot_info = meridian_knots.get_knot_info(n_times, n_knots, False)
    # Meridian builds these weights with `dtype=backend.np_float_dtype`, which
    # is float64 under the JAX backend that Meridian >= 2.0 selects by default.
    # `as_float` normalises whatever Meridian returns -- numpy, TF tensor or
    # JAX array -- to the simulator's working dtype.
    weights = as_float(knot_info.weights)  # (n_knots, n_times)
    return np.einsum("k,kt->t", as_float(knots_k), weights)


def simulate_baseline(
    cfg: BaselineConfig,
    n_times: int,
    n_geos: int,
    rng: np.random.Generator,
) -> dict:
    """Simulate all baseline components.

    Args:
        cfg: BaselineConfig instance.
        n_times: Number of time periods.
        n_geos: Number of geos.
        rng: Source of randomness (``np.random.default_rng``).

    Returns:
        Dict with keys:
          ``tau_g``          – shape (n_geos,)
          ``mu_t``           – shape (n_times,)
          ``trend_t``        – shape (n_times,)
          ``seasonality_t``  – shape (n_times,)
          ``eps_gt``         – shape (n_geos, n_times)
          ``baseline_gt``    – shape (n_geos, n_times)  [sum of all components]
    """
    n_knots = cfg.n_knots if cfg.n_knots is not None else n_times

    tau_g = as_float(rng.normal(cfg.tau_mean, cfg.tau_std, size=n_geos))

    mu_t = _build_mu_t(n_times, n_knots, cfg.knot_std, rng)

    t = np.arange(n_times, dtype=FLOAT_DTYPE)
    trend_t = as_float(cfg.trend_slope * t / np.float64(n_times))

    seasonality_t = as_float(_build_seasonality(n_times, cfg.seasonality))

    sigma = cfg.noise_std
    eps_gt = as_float(rng.normal(0.0, sigma, size=(n_geos, n_times)))

    baseline_gt = (
        tau_g[:, np.newaxis]
        + mu_t[np.newaxis, :]
        + trend_t[np.newaxis, :]
        + seasonality_t[np.newaxis, :]
        + eps_gt
    )

    return {
        "tau_g": tau_g,
        "mu_t": mu_t,
        "trend_t": trend_t,
        "seasonality_t": seasonality_t,
        "eps_gt": eps_gt,
        "baseline_gt": baseline_gt,
    }
