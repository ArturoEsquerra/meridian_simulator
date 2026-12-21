"""Configuration dataclasses for the Meridian simulator.

All parameters that govern the simulation are declared here, with sensible
defaults that mirror or extend the logic from Meridian's official demo notebook
(demo/RF_Data_Simulation_for_Meridian.ipynb).
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Channel-level configs
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class MediaChannelConfig:
    """Configuration for a single paid impression-based media channel.

    Attributes:
        name: Human-readable channel label (e.g. ``"paid_search"``).
        target_roi: Desired ground-truth ROI (incremental revenue / spend).
            When set, ``beta_m`` is back-solved so that E[ROI] ≈ target_roi.
            Mutually exclusive with ``beta_m_mean``.
        beta_m_mean: Mean of the hierarchical log-normal prior for geo-level
            media coefficients.  Only used when ``target_roi`` is None.
        beta_m_std: Std of the hierarchical distribution (eta_m).
        alpha: Adstock decay parameter in [0, 1].  If None, sampled from
            Meridian's default prior.
        ec: Hill saturation half-saturation point (ec > 0).  If None, sampled.
        slope: Hill slope parameter (> 0).  If None, sampled.
        cpm_low: Lower bound for cost-per-thousand impressions uniform draw.
        cpm_high: Upper bound for cost-per-thousand impressions uniform draw.
        max_lag: Maximum lag for adstock carry-over effect (in time periods).
        impression_mean_channel: Mean channel effect used to draw impressions.
        impression_mean_time: Mean time effect used to draw impressions.
        impression_std: Std of the geo-time idiosyncratic impression noise.
        seasonal_flighting: Strength in [0, 1] of demand-synchronized media
            flighting.  0.0 (default) draws media activity independently of
            the baseline seasonality — the historical behavior.  Positive
            values modulate the channel's weekly activity with the baseline
            seasonal wave (media planners buying INTO high season), creating
            realistic media–seasonality confounding that tests whether an
            analyst's knot/control choices can separate media from demand.
        flighting_cv: Persistent geo x time variation in this channel's
            activity, as a coefficient of variation. 0.0 (default) leaves the
            channel always-on apart from white ``impression_std`` noise.
            Positive values draw an AR(1) burst pattern that differs by market,
            which -- unlike white noise -- SURVIVES ADSTOCK and so puts real
            within-geo variation into the channel's adstocked contribution.
            This matters most for a mediator's brand channels: with always-on
            media the mediator's causal contribution is nearly flat within geo,
            so geo intercepts absorb it (measured: 99.4% absorbed by geo
            intercepts alone) and a two-stage model cannot identify the
            mediated path. Multipliers are normalised to mean 1, so total
            volume and the spend calibration are unchanged. Typical real brand
            flighting is 0.3-0.8.
        flighting_rho: AR(1) persistence of the flighting pattern, default
            0.85, giving bursts that last several weeks rather than white
            noise. Only used when ``flighting_cv > 0``.
        changepoints: Time periods at which this channel's media effect
            CHANGES, mirroring Meridian 2.3's ``ModelSpec(changepoints=...)``.
            Either integer period indices or ``"YYYY-MM-DD"`` date strings
            matching the simulation's own time coordinates. Each entry starts a
            new interval; index 0 is implicit and must NOT be listed, exactly as
            Meridian requires. ``None`` (default) means a static coefficient --
            what every pre-2.3 simulation had.

            Meridian models this as a piecewise-constant step function, not a
            random walk or a spline: the coefficient is
            ``beta_gt = beta_g * exp(zeta * varphi_k)`` for the interval ``k``
            containing ``t`` (log-normal effects), with ``varphi_k`` standard
            normal and SHARED ACROSS GEOS. A changepoint therefore shifts every
            geo's coefficient by the same proportion. This simulator takes that
            proportion directly, via ``interval_multipliers``, because a
            validation simulator needs an exact truth rather than a draw.
        interval_multipliers: The TRUE multiplicative effect of each interval,
            length ``len(changepoints) + 1``. ``[1.0, 1.6]`` means the channel
            became 60% more effective after its single changepoint. This equals
            ``exp(zeta * varphi_k)`` in Meridian's parameterisation, so
            ``interval_multipliers[k] / interval_multipliers[0]`` is exactly the
            "coefficient shift" its docs tell you to read off the posterior --
            the quantity a recovery test should be scored against.
            Required when ``changepoints`` is set.

            ``target_roi`` keeps its meaning: the WHOLE-WINDOW ROI. The
            coefficient is back-solved against multiplier-weighted media so the
            total incremental outcome still hits the target, which is what
            Meridian's ``_calculate_time_varying_beta_x`` does for an ROI prior
            on a changepoint channel. Realised ROI then differs per interval and
            is reported as ``roi_by_interval``.
            geo_intensity_cv: Cross-geo variation in this channel's media
            intensity (spend and impressions PER CAPITA), as a coefficient of
            variation. **Default 0.0, which is an exact no-op** -- it consumes
            no randomness, so existing seeds and golden masters reproduce
            bit-for-bit.

            Why you may want it non-zero: impressions are built as
            ``ipc x population`` from an ``ipc`` distribution shared across
            geos, which makes media volume almost a deterministic function of
            population. Measured on a default 20-geo run:

                corr(population, spend) = +0.996
                per-capita spend CV     = 3.7%   (population CV = 43%)

            So every geo is the same market scaled, and the geo dimension
            behaves closer to replication than to 20 distinct markets. Real
            DMAs differ substantially -- regional campaigns, test markets,
            uneven allocation. Geo-level MMM identifies response curves largely
            from that cross-geo contrast, so with 0.0 the geo dimension carries
            little independent information about media response.

            A value around 0.3-0.4 gives realistic spread. The multiplier is
            mean-1 normalised, so total volume (and therefore the spend
            calibration) is unaffected.
        geo_intensity_pop_corr: Correlation between this channel's per-capita
            intensity and log population, in [-1, 1]. Non-zero creates genuine
            population-media confounding: positive means larger geos are
            targeted harder per capita (urban skew), which is realistic and is
            a confounder the simulator otherwise cannot produce. Only has an
            effect when ``geo_intensity_cv > 0``.
    """

    name: str = "channel"
    target_roi: Optional[float] = None
    beta_m_mean: float = 0.9
    beta_m_std: float = 0.1
    alpha: Optional[float] = None          # adstock decay
    ec: Optional[float] = None             # half-saturation
    slope: Optional[float] = None          # Hill slope
    cpm_low: float = 0.011
    cpm_high: float = 0.012
    max_lag: int = 8
    impression_mean_channel: float = 1.0
    impression_mean_time: float = 0.8
    impression_std: float = 0.5
    seasonal_flighting: float = 0.0
    flighting_cv: float = 0.0
    flighting_rho: float = 0.85
    geo_intensity_cv: float = 0.0
    geo_intensity_pop_corr: float = 0.0
    changepoints: Optional[list] = None
    interval_multipliers: Optional[list] = None


@dataclasses.dataclass
class RFChannelConfig:
    """Configuration for a single reach-and-frequency media channel.

    All adstock/Hill parameters apply to the frequency dimension.

    Attributes:
        name: Human-readable channel label (e.g. ``"youtube"``).
        target_roi: Desired ground-truth ROI.  When set, beta_rf is back-solved.
        beta_rf_mean: Hierarchical mean for log-normal beta prior.
        beta_rf_std: Hierarchical std (eta_rf).
        alpha: Adstock decay in [0, 1].  If None, sampled.
        ec: Half-saturation.  If None, sampled.
        slope: Hill slope.  If None, sampled.
        cpm_low: Lower bound for CPM uniform draw.
        cpm_high: Upper bound for CPM uniform draw.
        max_lag: Maximum adstock lag.
        impression_mean_channel: Channel-level impression mean.
        impression_mean_time: Time-level impression mean.
        impression_std: Geo-time idiosyncratic impression std.
        flighting_cv: Persistent geo x time variation in this channel's
            activity, as a coefficient of variation. 0.0 (default) leaves the
            channel always-on apart from white ``impression_std`` noise.
            Positive values draw an AR(1) burst pattern that differs by market,
            which -- unlike white noise -- SURVIVES ADSTOCK and so puts real
            within-geo variation into the channel's adstocked contribution.
            This matters most for a mediator's brand channels: with always-on
            media the mediator's causal contribution is nearly flat within geo,
            so geo intercepts absorb it (measured: 99.4% absorbed by geo
            intercepts alone) and a two-stage model cannot identify the
            mediated path. Multipliers are normalised to mean 1, so total
            volume and the spend calibration are unchanged. Typical real brand
            flighting is 0.3-0.8.
        flighting_rho: AR(1) persistence of the flighting pattern, default
            0.85, giving bursts that last several weeks rather than white
            noise. Only used when ``flighting_cv > 0``.
        changepoints: Time periods at which this channel's media effect
            CHANGES, mirroring Meridian 2.3's ``ModelSpec(changepoints=...)``.
            Either integer period indices or ``"YYYY-MM-DD"`` date strings
            matching the simulation's own time coordinates. Each entry starts a
            new interval; index 0 is implicit and must NOT be listed, exactly as
            Meridian requires. ``None`` (default) means a static coefficient --
            what every pre-2.3 simulation had.

            Meridian models this as a piecewise-constant step function, not a
            random walk or a spline: the coefficient is
            ``beta_gt = beta_g * exp(zeta * varphi_k)`` for the interval ``k``
            containing ``t`` (log-normal effects), with ``varphi_k`` standard
            normal and SHARED ACROSS GEOS. A changepoint therefore shifts every
            geo's coefficient by the same proportion. This simulator takes that
            proportion directly, via ``interval_multipliers``, because a
            validation simulator needs an exact truth rather than a draw.
        interval_multipliers: The TRUE multiplicative effect of each interval,
            length ``len(changepoints) + 1``. ``[1.0, 1.6]`` means the channel
            became 60% more effective after its single changepoint. This equals
            ``exp(zeta * varphi_k)`` in Meridian's parameterisation, so
            ``interval_multipliers[k] / interval_multipliers[0]`` is exactly the
            "coefficient shift" its docs tell you to read off the posterior --
            the quantity a recovery test should be scored against.
            Required when ``changepoints`` is set.

            ``target_roi`` keeps its meaning: the WHOLE-WINDOW ROI. The
            coefficient is back-solved against multiplier-weighted media so the
            total incremental outcome still hits the target, which is what
            Meridian's ``_calculate_time_varying_beta_x`` does for an ROI prior
            on a changepoint channel. Realised ROI then differs per interval and
            is reported as ``roi_by_interval``.
            geo_intensity_cv: Cross-geo variation in this channel's media
            intensity (spend and impressions PER CAPITA), as a coefficient of
            variation. **Default 0.0, which is an exact no-op** -- it consumes
            no randomness, so existing seeds and golden masters reproduce
            bit-for-bit.

            Why you may want it non-zero: impressions are built as
            ``ipc x population`` from an ``ipc`` distribution shared across
            geos, which makes media volume almost a deterministic function of
            population. Measured on a default 20-geo run:

                corr(population, spend) = +0.996
                per-capita spend CV     = 3.7%   (population CV = 43%)

            So every geo is the same market scaled, and the geo dimension
            behaves closer to replication than to 20 distinct markets. Real
            DMAs differ substantially -- regional campaigns, test markets,
            uneven allocation. Geo-level MMM identifies response curves largely
            from that cross-geo contrast, so with 0.0 the geo dimension carries
            little independent information about media response.

            A value around 0.3-0.4 gives realistic spread. The multiplier is
            mean-1 normalised, so total volume (and therefore the spend
            calibration) is unaffected.
        geo_intensity_pop_corr: Correlation between this channel's per-capita
            intensity and log population, in [-1, 1]. Non-zero creates genuine
            population-media confounding: positive means larger geos are
            targeted harder per capita (urban skew), which is realistic and is
            a confounder the simulator otherwise cannot produce. Only has an
            effect when ``geo_intensity_cv > 0``.
    """

    name: str = "rf_channel"
    target_roi: Optional[float] = None
    beta_rf_mean: float = 0.9
    beta_rf_std: float = 0.1
    alpha: Optional[float] = None
    ec: Optional[float] = None
    slope: Optional[float] = None
    cpm_low: float = 0.011
    cpm_high: float = 0.012
    max_lag: int = 8
    impression_mean_channel: float = 1.0
    impression_mean_time: float = 0.8
    impression_std: float = 0.5
    seasonal_flighting: float = 0.0
    flighting_cv: float = 0.0
    flighting_rho: float = 0.85
    geo_intensity_cv: float = 0.0
    geo_intensity_pop_corr: float = 0.0
    changepoints: Optional[list] = None
    interval_multipliers: Optional[list] = None


@dataclasses.dataclass
class OrganicMediaChannelConfig:
    """Configuration for an organic (unpaid) impression-based media channel.

    Organic channels affect KPI but have no associated spend/CPM.

    Attributes:
        name: Channel label.
        beta_om_mean: Hierarchical mean of organic media coefficient.
        beta_om_std: Hierarchical std (eta_om).
        alpha: Adstock decay.  If None, sampled from prior.
        ec: Half-saturation.  If None, sampled.
        slope: Hill slope.  If None, sampled.
        max_lag: Maximum adstock lag.
        impression_mean_channel: Channel impression mean.
        impression_mean_time: Time impression mean.
        impression_std: Geo-time noise std.
    """

    name: str = "organic_channel"
    beta_om_mean: float = 0.5
    beta_om_std: float = 0.1
    alpha: Optional[float] = None
    ec: Optional[float] = None
    slope: Optional[float] = None
    max_lag: int = 8
    impression_mean_channel: float = 0.8
    impression_mean_time: float = 0.6
    impression_std: float = 0.4
    geo_intensity_cv: float = 0.0
    geo_intensity_pop_corr: float = 0.0


@dataclasses.dataclass
class OrganicRFChannelConfig:
    """Configuration for an organic reach-and-frequency channel."""

    name: str = "organic_rf_channel"
    beta_orf_mean: float = 0.5
    beta_orf_std: float = 0.1
    alpha: Optional[float] = None
    ec: Optional[float] = None
    slope: Optional[float] = None
    max_lag: int = 8
    impression_mean_channel: float = 0.8
    impression_mean_time: float = 0.6
    impression_std: float = 0.4
    geo_intensity_cv: float = 0.0
    geo_intensity_pop_corr: float = 0.0


@dataclasses.dataclass
class NonMediaChannelConfig:
    """Configuration for a non-media time-series channel.

    These are exogenous variables that affect KPI but are not media
    (e.g. price index, distribution score, promotion flags).

    Attributes:
        name: Channel label.
        gamma_n_mean: Mean of the normal prior on the coefficient.
        gamma_n_std: Std of the normal prior on the coefficient.
        xi_n_std: Std of the geo-level deviation (HalfNormal).
        series_mean: Mean of the raw time series.
        series_std: Std of the raw time series.
    """

    name: str = "non_media_channel"
    gamma_n_mean: float = 1.0
    gamma_n_std: float = 0.5
    xi_n_std: float = 0.3
    series_mean: float = 0.0
    series_std: float = 1.0


@dataclasses.dataclass
class ContextVariableConfig:
    """Configuration for a context/control variable.

    Context variables (e.g. GDP index, exchange rate, competitor spend) are
    geo-time varying variables that control for confounders.

    Attributes:
        name: Variable label (e.g. ``"gdp_index"``).
        gamma_c_mean: Mean of normal prior on the coefficient.
        gamma_c_std: Std of normal prior on the coefficient.
        xi_c_std: Std of geo-level deviation (HalfNormal).
        series_mean: Mean of the simulated raw series.
        series_std: Std of the simulated raw series.
        ar1_coef: Auto-regressive AR(1) coefficient for temporal correlation.
            Set to 0.0 for iid draws, up to ~0.9 for persistent series.
        trend: Optional linear drift added to the series over time.
    """

    name: str = "context_var"
    gamma_c_mean: float = 3.5
    gamma_c_std: float = 0.5
    xi_c_std: float = 0.3
    series_mean: float = 0.0
    series_std: float = 3.0
    ar1_coef: float = 0.0
    trend: float = 0.0


@dataclasses.dataclass
class CollinearVariableConfig:
    """Configuration for a collinear distractor variable.

    Collinear variables are derived from an existing series (population or a
    context variable) via a linear map plus noise::

        value = coefficient * source + intercept + N(0, noise_std)

    They appear in the output dataset but have ZERO causal effect on the KPI —
    their purpose is to test whether an analyst detects and handles
    multicollinearity (e.g. via VIF) instead of throwing every column into the
    model.

    Attributes:
        name: Output column label (e.g. ``"store_count"``).
        source: What the variable is collinear with.  Either the literal
            string ``"population"`` or the ``name`` of a configured
            ``ContextVariableConfig``.
        coefficient: Linear multiplier applied to the source series.
        intercept: Constant offset added after the multiplication.
        noise_std: Std of the additive Gaussian noise.  Relative to the scale
            of ``coefficient * source``; small values give near-perfect
            collinearity (VIF → ∞), larger values weaken it.
        round_decimals: If not None, round the final series to this many
            decimals (use 0 for integer-like variables such as store counts).
    """

    name: str = "collinear_var"
    source: str = "population"
    coefficient: float = 1.0
    intercept: float = 0.0
    noise_std: float = 1.0
    round_decimals: Optional[int] = None


@dataclasses.dataclass
class EndogenousVariableConfig:
    """Configuration for an endogenous distractor variable.

    Endogenous variables are *symptoms* of the system, not causes: they are
    driven by a lagged media channel's activity (e.g. Google query volume
    rising after YouTube bursts) or by the KPI itself (reverse causality).
    Including them as controls in an MMM soaks up media credit and biases ROI
    downward — the classic mediator/endogeneity trap.

    The series is built as::

        z = weight * normalize(lagged driver) + (1 - weight) * N(0, 1)
        value = base + scale * z

    They have ZERO direct causal effect on the KPI.

    Attributes:
        name: Output column label (e.g. ``"gqv_index"``).
        driver: Name of the paid media / R&F channel whose SPEND drives the
            series, or the literal string ``"kpi"`` for reverse causality.
        lag: Number of time periods the driver is lagged by (>= 0).
        weight: Share of variance explained by the driver, in [0, 1].
            0.65 gives a clearly detectable but not degenerate correlation.
        base: Additive level of the output series.
        scale: Multiplier applied to the standardized mixed series.
    """

    name: str = "endogenous_var"
    driver: str = "kpi"
    lag: int = 1
    weight: float = 0.65
    base: float = 50.0
    scale: float = 10.0


@dataclasses.dataclass
class PromoEventConfig:
    """Configuration for a promotional event that structurally lifts the KPI.

    Promo events model commercial actions (deep discounts, special payment
    terms, in-store events) that lift sales independently of media — the
    textbook use case for Meridian's ``non_media_treatments``.  The lift is
    applied MULTIPLICATIVELY to the final KPI on the configured weeks::

        kpi[:, week] *= (1 + lift_pct + N(0, lift_geo_std))   per geo

    Attributes:
        name: Event label (e.g. ``"hot_sale_2024"``).  When
            ``include_flag_in_output`` is True, a binary ``{name}`` column is
            added to the output DataFrames.
        weeks: Time-period indices (0-based) on which the event is active.
        lift_pct: Fractional KPI lift on event weeks (0.25 = +25%).
        lift_geo_std: Std of geo-level jitter added to the lift, so regions
            respond heterogeneously.  0.0 applies a uniform lift.
        include_flag_in_output: Whether to include the binary event flag as a
            column in the output DataFrames.  Set False to force analysts to
            engineer the flags from domain knowledge.
        baseline_only: Controls what the multiplicative lift applies to.
            False (default): the lift scales the TOTAL KPI on event weeks —
            media contributions are lifted too, so true channel ROI on those
            weeks runs slightly above the recorded ``roi_m`` (media works
            harder during promos; realistic synergy).
            True: the lift scales only the non-media-driven (baseline +
            context + non-media) portion of the KPI.  Media contributions are
            untouched, so the recorded ground-truth ROIs remain exactly true.
        allow_negative_lift: Permit ``lift_pct < 0`` to model NEGATIVE
            structural shocks — stockouts, supply disruptions, store
            closures, demand collapses.  When True, per-geo realized lifts
            are floored at -0.95 (KPI can drop up to 95% but never below 0).
            When False (default, historical behavior) negative realized
            lifts are clamped to 0.
    """

    name: str = "promo_event"
    weeks: list[int] = dataclasses.field(default_factory=list)
    lift_pct: float = 0.25
    lift_geo_std: float = 0.0
    include_flag_in_output: bool = True
    baseline_only: bool = False
    allow_negative_lift: bool = False


@dataclasses.dataclass
class ExperimentConfig:
    """Configuration for a simulated incrementality experiment.

    Simulates a randomized lift study (geo holdout, conversion lift) run on a
    paid channel. The experiment measures the channel's TRUE ROI over its
    window from the recorded ground-truth contributions, then reports a noisy
    — and optionally biased — point estimate with a standard error, exactly
    the two numbers a real experiment vendor delivers. Results are converted
    to Meridian-ready LogNormal ``roi_m`` prior parameters by moment matching,
    and windowed experiments additionally produce the
    ``ModelSpec(roi_calibration_period=...)`` mask.

    Attributes:
        name: Experiment label (e.g. ``"youtube_geo_holdout_q3"``).
        channel: Name of the paid channel under test. Must match a configured
            media or R&F channel.
        start_week: First week (0-based) of the experiment window, or None
            for a full-duration experiment.
        end_week: Last week (inclusive) of the window, or None for
            full-duration. ``start_week``/``end_week`` must be set together.
        se_pct: Relative precision of the study — the standard error as a
            fraction of the true ROI. 0.10 is a tight, well-powered geo
            experiment; 0.30 is a small or noisy study.
        bias_pct: Systematic bias of the study as a fraction of true ROI.
            0.0 = unbiased. Negative values model the common real-world case
            of short-horizon experiments missing long-term/adstocked effects
            (e.g. -0.20 = the study captures only 80% of true incrementality).
            A deliberately biased experiment is a calibration TRAP: analysts
            who calibrate hard on it pull the posterior toward the wrong ROI.
    """

    name: str = "experiment"
    channel: str = ""
    start_week: Optional[int] = None
    end_week: Optional[int] = None
    se_pct: float = 0.15
    bias_pct: float = 0.0


# ---------------------------------------------------------------------------
# Baseline / time-series structure
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SeasonalityComponent:
    """A single sinusoidal seasonality component.

    Attributes:
        amplitude: Peak-to-mean amplitude of the wave.
        period_weeks: Period of the cycle in time periods (weeks if weekly data).
        phase_weeks: Phase offset in time periods.
    """

    amplitude: float = 2.0
    period_weeks: float = 52.0
    phase_weeks: float = 0.0


@dataclasses.dataclass
class BaselineConfig:
    """Configuration for the baseline (intercept + trend + seasonality) component.

    Attributes:
        tau_mean: Mean of the geo-level intercept N(tau_mean, tau_std).
        tau_std: Std of the geo-level intercept.
        n_knots: Number of knots for the time-varying intercept mu_t.
            Set to n_times for full-flexibility, or a smaller integer for
            smoother trends.  ``None`` defaults to n_times (full knots).
        knot_std: Std of the Normal prior on knot values.
        trend_slope: Additive linear trend per time period (in KPI-per-capita
            units).  Positive values give upward trend.
        seasonality: List of SeasonalityComponent instances stacked additively.
        noise_std: Std of the iid residual error term epsilon_gt.
        unit_value_low: Lower bound for revenue-per-KPI unit.
        unit_value_high: Upper bound for revenue-per-KPI unit.
        population_low: Lower bound for geo population (drawn Uniform when
            ``heterogeneous_population`` is False).
        population_high: Upper bound for geo population (drawn Uniform when
            ``heterogeneous_population`` is False).
        heterogeneous_population: Opt in to a realistically skewed population
            distribution. **Default False, which preserves the historical
            Uniform draw exactly** -- same values, same RNG consumption, so
            existing seeds and golden masters reproduce bit-for-bit.

            Real geo populations are heavily right-skewed; a Uniform draw is
            not. Measured (averaged over 12 seeds, 50 geos,
            ``population_cv=1.1``):

            | distribution | max/min | CV | Gini |
            |---|---|---|---|
            | ``Uniform(1e5, 1e6)`` (legacy) | 9.6 | 0.47 | 0.27 |
            | **this option** | **67.3** | **1.00** | **0.46** |
            | real, 50 US states | 67.2 | 1.14 | 0.52 |

            The max/min ratio matches real data closely; CV and Gini land
            slightly low, because pinning the log-scale shape reaches the
            target arithmetic CV only asymptotically. Raise ``population_cv``
            to roughly 1.3 if you want CV and Gini to match instead of the
            ratio.

            Population is drawn with the same MEAN as the legacy uniform
            range, ``(low + high) / 2``, so totals stay comparable and only
            the spread changes. The gap is smaller at small geo counts: for the
            20 largest US states the real CV is 0.68, so this matters most for
            runs with many geos.
        population_cv: Target coefficient of variation of the population
            distribution when ``heterogeneous_population`` is True. The default
            1.1 reproduces the 50-state max/min ratio; see the table above for
            what it delivers on each statistic. The realised CV is close to
            but not exactly this value -- for a heavy-tailed variable it still
            depends on where the draws land, so use ``population_values`` when
            you need exact control. Ignored when the flag is False.
        population_values: Explicit per-geo populations, length ``n_geos``.
            Overrides both the uniform and lognormal draws, and consumes no
            randomness -- use it to mirror a real client footprint. Ignored
            when None.
    """

    tau_mean: float = 15.0
    tau_std: float = 1.2
    n_knots: Optional[int] = None          # defaults to n_times
    knot_std: float = 2.0
    trend_slope: float = 0.0
    seasonality: list[SeasonalityComponent] = dataclasses.field(
        default_factory=list
    )
    noise_std: float = 0.5
    unit_value_low: float = 0.0345
    unit_value_high: float = 0.0355
    population_low: float = 1e5
    population_high: float = 1e6
    heterogeneous_population: bool = False
    population_cv: float = 1.1
    population_values: Optional[list] = None


# ---------------------------------------------------------------------------
# Top-level simulation config
# ---------------------------------------------------------------------------




    def __post_init__(self):
        if self.population_cv <= 0:
            raise ValueError(
                f"BaselineConfig: population_cv must be > 0, got "
                f"{self.population_cv}."
            )
        if self.population_values is not None:
            vals = list(self.population_values)
            if not vals:
                raise ValueError(
                    "BaselineConfig: population_values is empty; pass None to "
                    "draw populations instead."
                )
            if any(float(v) <= 0 for v in vals):
                raise ValueError(
                    "BaselineConfig: every entry in population_values must be "
                    "positive."
                )
        if self.population_low <= 0 or self.population_high <= 0:
            raise ValueError(
                "BaselineConfig: population bounds must be positive."
            )
        if self.population_high < self.population_low:
            raise ValueError(
                f"BaselineConfig: population_high ({self.population_high}) is "
                f"below population_low ({self.population_low})."
            )

@dataclasses.dataclass
class MediatorConfig:
    """Configuration for a brand-equity mediator (full-funnel modeling).

    A mediator is an intermediate outcome that media moves and that in turn
    moves the KPI -- brand equity measured by branded search volume being the
    canonical case. It is the structure behind Meridian's full-funnel feature,
    where total media effect decomposes into:

        total = indirect  (media -> mediator -> KPI)
              + remaining (media -> KPI directly)

    Contrast with :class:`EndogenousVariableConfig`, which builds a
    structurally similar series but with **zero** causal effect on the KPI --
    that one is a trap, where conditioning on it destroys ROI estimates. A
    mediator is the opposite: a real causal pathway that a correctly specified
    full-funnel model should recover and a single-stage model will understate.
    Both can coexist in one dataset, which is a sharp test of whether a
    modeller can tell them apart -- they look nearly identical in the data.

    How the series is built
    -----------------------
    The mediator is **linear** in each driver's adstocked media, which is what
    makes the ground-truth decomposition exact rather than approximate::

        A_j      = adstock(transformed_media_j; alpha)     [carryover only]
        mediator = base + index_scale * (sum_j theta_j * A_j) + noise

    ``theta_j`` is not set by hand: it is solved so that channel ``j``
    contributes exactly ``indirect_share[j]`` of its own total ROI through the
    mediator. The channel's direct coefficient is then back-solved against the
    remaining ``1 - indirect_share[j]``, so ``target_roi`` keeps meaning the
    channel's TOTAL ROI. This is the semantics a research design wants: "YouTube
    truly returns 2.1x in total, of which 40% is brand-mediated."

    Attributes:
        name: Output column label. Defaults to a branded-search style name.
            Emitted as a control column, since that is how a modeller receives
            it; Meridian's own recipe then enters it as ``organic_media`` with
            ``saturation_spec={name: "none"}`` in stage 2.
        indirect_share: Mapping of paid channel name -> fraction of that
            channel's total effect that flows through the mediator, each in
            [0, 1). A channel absent from the mapping has no indirect path.
            Exactly 1.0 is rejected: it would leave no direct effect to
            back-solve and makes the channel's direct coefficient undefined.
        alpha: Adstock (carryover) rate for the media -> mediator path, in
            [0, 1). Brand effects usually decay more slowly than response
            effects, so this is typically higher than a channel's own alpha.
        max_lag: Adstock window for the media -> mediator path.
        base: Additive level of the emitted series (an index-like level).
        index_scale: Multiplier on the media-driven part of the series. Changes
            the units the mediator is reported in without altering the causal
            decomposition, because the KPI coefficient absorbs it exactly.
        media_share_of_index: Optional share of the emitted index's LEVEL that
            is media-driven, in (0, 1). When set, ``index_scale`` is solved as
            ``share * base / mean(signal)`` and both ``index_scale`` and
            ``target_cv`` are ignored.

            Prefer this to ``target_cv`` when the indirect effect has to be
            RECOVERABLE. The two knobs are linked by an identity that does not
            involve ``base``::

                media_share = target_cv / CV(signal)

            so asking for a realistic-looking index (``target_cv`` 0.15-0.25)
            while the media-driven signal is smooth (``CV(signal)`` ~ 0.13)
            forces a share above 1 -- a negative non-media baseline, meaning
            media drives more than the entire index. The emitted series still
            looks plausible, so nothing downstream complains, but stage 1 is
            then asked to attribute more than the whole index to media and the
            two-stage indirect effect collapses. A warning is raised whenever
            the resolved share reaches 1.0, and the realised value is recorded
            in ground truth as ``mediator["media_share_of_index"]``.

            CORRECTED December 2026: an earlier version of this docstring said
            a share of 1.42 "recovered 4.3% of the true indirect effect against
            92-98% for a coherent design". That comparison was confounded --
            both arms were also always-on. Holding the design fixed and
            changing ONLY the share leaves ``roi_total``, ``roi_indirect``,
            ``roi_remaining`` and ``mediator_contribution_gt`` bit-identical,
            because the share rescales the emitted index and the mediator's KPI
            coefficient inversely. An incoherent share is an interpretability
            defect; it is not what breaks recovery. Flighting is.
        target_cv: Optional target coefficient of variation for the emitted
            series, measured on the POST-WARM-UP window (see the note on
            adstock warm-up below). When set, ``index_scale`` is SOLVED so the series has this
            much relative variation, and the configured ``index_scale`` is
            ignored. Use this rather than tuning ``index_scale`` by hand: the
            media-driven signal is small in KPI-per-capita units, so a raw
            ``index_scale`` of 1.0 yields an implausibly flat index (e.g. 100.1
            to 100.9). A real branded-search index moves on the order of
            0.10-0.25. Because the KPI coefficient absorbs the scale exactly,
            this changes only how the series is reported, never the ROI
            decomposition.
        baseline_dynamics_cv: Relative size of the mediator's NON-MEDIA
            dynamics, as a coefficient of variation of ``base``. Default 0.0
            reproduces the original behaviour, where the emitted index is a
            deterministic function of adstocked brand media plus a constant.
            Real branded-search volume is not like that: it carries
            seasonality, category demand and competitive shocks that no media
            plan explains.

            CORRECTED December 2026: this docstring previously claimed these
            dynamics "are what IDENTIFIES the mediator's coefficient". They are
            not, and the claim was tested and refuted. Dynamics enter the
            EMITTED series while the causal contribution is unchanged by
            construction, so they add variation to the wrong term. Measured at
            ``baseline_dynamics_cv=0.08``: indirect recovery moved 1.7->3.7%
            (not fixed) while stage 1's channel attribution error roughly
            DOUBLED. Use this for realism only. What identifies the mediator is
            within-geo variation in its CAUSAL CONTRIBUTION, supplied by
            ``MediaChannelConfig.flighting_cv``. These dynamics
            enter the EMITTED series only; the recorded causal decomposition is
            computed from the media-driven signal alone, so the ROI ground
            truth is unchanged. A value of 0.03-0.08 is a reasonable starting
            point alongside a ``media_share_of_index`` around 0.3-0.4.
        baseline_seasonal_share: Fraction of the non-media dynamics' VARIANCE
            carried by a shared annual seasonal cycle, the remainder by
            geo-specific AR(1) shocks. Default 0.5. Only used when
            ``baseline_dynamics_cv > 0``.
        baseline_ar_rho: AR(1) persistence of the geo-specific part of the
            non-media dynamics. Default 0.7, which gives shocks that decay over
            a few weeks rather than white noise. Only used when
            ``baseline_dynamics_cv > 0``.
        quality: Convenience dial in [0, 1] for overall mediator quality,
            where 1.0 is a pristine index and 0.0 is a heavily contaminated one
            of the kind a raw branded-GQV export actually looks like. When set,
            it fills in any of the three contamination terms below that were
            left at their defaults::

                demand_contamination             = (1 - quality) * 2.0
                performance_media_contamination  = (1 - quality) * 1.0
                measurement_noise                = (1 - quality) * 0.5

            An explicitly set term always wins over the dial. ``None`` (the
            default) leaves every term at 0.0, i.e. a pristine mediator.

            The three terms are deliberately NOT interchangeable. They are
            three different causal structures that happen to look alike in a
            plot, and they bias a two-stage model in three different
            directions. This is the whole reason "the GQV is noisy" is too
            vague a statement to act on.
        demand_contamination: Size of the DEMAND-DRIVEN component of the
            emitted index, as a multiple of the brand signal's within-geo
            standard deviation. This is the "amazon login" term: navigational,
            support and jobs queries that the standard branded-GQV algorithm
            counts as brand interest, but which are really a function of how
            many customers you already have. It is driven by the KPI's own
            baseline demand.

            This is the DANGEROUS one. It opens a backdoor: the observed
            mediator moves with baseline demand, and so does the KPI, for
            reasons that have nothing to do with brand equity. Stage 2 reads
            that shared movement as a mediated effect, so the indirect path is
            biased UPWARD -- the model reports brand building that did not
            happen. Cleaning it out is the single highest-value thing a
            semantic GQV project can do.
        performance_media_contamination: Size of the component driven by paid
            channels that have NO indirect path (``indirect_share`` 0 or
            absent), as a multiple of the brand signal's within-geo standard
            deviation. Real mechanism: performance and brand-search ads
            generate branded queries directly, without moving brand equity.

            This breaks the exclusion structure the two-stage model assumes.
            Stage 1 regresses the index on brand media and credits brand
            channels for movement that performance media actually caused, so
            the upper funnel is over-credited and the same spend is counted
            twice.
        measurement_noise: Size of an independent, serially uncorrelated noise
            component, as a multiple of the brand signal's within-geo standard
            deviation. Query volume is indexed and sampled, so some of this is
            unavoidable.

            This is the BENIGN one, and the one people worry about most. It is
            classical measurement error: it attenuates the stage-2 coefficient
            toward zero by a predictable factor and widens intervals, but it
            does not invent an effect that is not there. A mediator can be
            visibly noisy and still be perfectly usable.
        kpi_lag: Periods by which the mediator's effect on the KPI LAGS the
            index a modeller observes. Default 0 keeps the historical
            behaviour, where the contribution is contemporaneous.

            Real brand equity builds before sales follow, so a genuine
            mediator should LEAD the KPI. That lead is also the most useful
            observable test for whether a candidate index is a mediator at
            all: an index whose peak correlation with the KPI sits at lag 0 or
            behind it is probably tracking current demand (navigational and
            support queries) rather than brand equity. Set this to make a
            simulated mediator exhibit a real lead, which is what
            :func:`~meridian_simulator.mediator_quality.diagnose_mediator`
            tests for. 2-6 weeks is a reasonable range.

            The ROI decomposition stays exact: the mediator's coefficient is
            solved against the SHIFTED path, so `roi_indirect` still means
            what it says. Note that a two-stage model fitted without the lag
            will under-recover the mediated effect, which is a real modelling
            hazard this lets you study rather than a simulator artifact.
        noise_pct: Multiplicative observation noise on the mediator,
            ``mediator *= (1 + N(0, noise_pct))``. Noise enters the *measured*
            series only; the recorded ground-truth decomposition is computed
            from the noiseless signal, which is what a model is trying to
            recover.
        include_in_output: Emit the mediator column in the participant-facing
            table. Set False to withhold it, which makes the mediated effect
            unobservable and is a useful control condition.

    Adstock warm-up
    ---------------
    The media -> mediator path carries over, so the series ramps up over its
    first ``max_lag`` periods before settling: a 13-lag, alpha=0.85 mediator
    climbs from roughly 19% to 100% of its steady level across weeks 0-12.
    This is a genuine property of adstock, not an artifact to be hidden, and
    Meridian's own models show it. Two consequences worth knowing:

      * ``target_cv`` and ``base`` are both resolved on the post-warm-up
        window, so they describe the part of the series a model will actually
        learn from.
      * The first ``max_lag`` periods are still a ramp. Treat them as burn-in
        when analysing, or configure a longer simulation so they are a small
        share of it.
    """

    name: str = "branded_search_index"
    indirect_share: dict[str, float] = dataclasses.field(default_factory=dict)
    alpha: float = 0.8
    max_lag: int = 13
    base: float = 100.0
    index_scale: float = 1.0
    media_share_of_index: Optional[float] = None
    target_cv: Optional[float] = 0.15
    kpi_lag: int = 0
    quality: Optional[float] = None
    demand_contamination: float = 0.0
    performance_media_contamination: float = 0.0
    measurement_noise: float = 0.0
    baseline_dynamics_cv: float = 0.0
    baseline_seasonal_share: float = 0.5
    baseline_ar_rho: float = 0.7
    noise_pct: float = 0.0
    include_in_output: bool = True

    def __post_init__(self):
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError(
                f"MediatorConfig '{self.name}': alpha must be in [0, 1), "
                f"got {self.alpha}."
            )
        if self.max_lag < 0:
            raise ValueError(
                f"MediatorConfig '{self.name}': max_lag must be >= 0."
            )
        if self.kpi_lag < 0:
            raise ValueError(
                f"MediatorConfig '{self.name}': kpi_lag must be >= 0."
            )
        if self.noise_pct < 0:
            raise ValueError(
                f"MediatorConfig '{self.name}': noise_pct must be >= 0."
            )
        if self.quality is not None and not 0.0 <= self.quality <= 1.0:
            raise ValueError(
                f"MediatorConfig '{self.name}': quality must be in [0, 1] or "
                f"None, got {self.quality}."
            )
        for _f in ("demand_contamination",
                   "performance_media_contamination", "measurement_noise"):
            if getattr(self, _f) < 0:
                raise ValueError(
                    f"MediatorConfig '{self.name}': {_f} must be >= 0."
                )
        # The dial fills only the terms the caller left alone, so an explicit
        # setting always wins. Applied here rather than at build time so that
        # the resolved values are visible on the config object itself.
        if self.quality is not None:
            _slack = 1.0 - float(self.quality)
            for _f, _k in (("demand_contamination", 2.0),
                           ("performance_media_contamination", 1.0),
                           ("measurement_noise", 0.5)):
                if getattr(self, _f) == 0.0:
                    object.__setattr__(self, _f, _slack * _k)
        if self.index_scale <= 0:
            raise ValueError(
                f"MediatorConfig '{self.name}': index_scale must be > 0."
            )
        if self.target_cv is not None and self.target_cv <= 0:
            raise ValueError(
                f"MediatorConfig '{self.name}': target_cv must be > 0 or None, "
                f"got {self.target_cv}."
            )
        if self.baseline_dynamics_cv < 0:
            raise ValueError(
                f"MediatorConfig '{self.name}': baseline_dynamics_cv must be "
                f">= 0, got {self.baseline_dynamics_cv}."
            )
        if not 0.0 <= self.baseline_seasonal_share <= 1.0:
            raise ValueError(
                f"MediatorConfig '{self.name}': baseline_seasonal_share must "
                f"be in [0, 1], got {self.baseline_seasonal_share}."
            )
        if not -1.0 < self.baseline_ar_rho < 1.0:
            raise ValueError(
                f"MediatorConfig '{self.name}': baseline_ar_rho must be in "
                f"(-1, 1), got {self.baseline_ar_rho}."
            )
        if self.media_share_of_index is not None:
            if not 0.0 < self.media_share_of_index < 1.0:
                raise ValueError(
                    f"MediatorConfig '{self.name}': media_share_of_index must "
                    f"be in (0, 1), got {self.media_share_of_index}. At or "
                    f"above 1.0 the non-media baseline of the index goes "
                    f"negative and the indirect effect is not recoverable."
                )
            if self.base <= 0:
                raise ValueError(
                    f"MediatorConfig '{self.name}': media_share_of_index "
                    f"needs a positive base, got base={self.base}."
                )
        if self.target_cv is not None and self.base <= 0:
            raise ValueError(
                f"MediatorConfig '{self.name}': target_cv needs a positive "
                f"base to scale against, got base={self.base}."
            )
        for ch, share in self.indirect_share.items():
            if not 0.0 <= share < 1.0:
                raise ValueError(
                    f"MediatorConfig '{self.name}': indirect_share['{ch}'] "
                    f"must be in [0, 1), got {share}. A share of exactly 1.0 "
                    f"would leave no direct effect for the channel's "
                    f"coefficient to be solved against."
                )


@dataclasses.dataclass
class SimulationConfig:
    """Top-level configuration for the Meridian dataset simulator.

    Attributes:
        n_times: Number of time periods (weeks).
        n_geos: Number of geographic units.  Set to 1 for a national model.
        start_date: First time period as a ``YYYY-MM-DD`` string.
        seed: Random seed for reproducibility.
        media_channels: List of impression-based paid channel configs.
        rf_channels: List of reach-and-frequency channel configs.
        organic_media_channels: List of organic impression channel configs.
        organic_rf_channels: List of organic RF channel configs.
        non_media_channels: List of non-media channel configs.
        context_variables: List of context/control variable configs.
        collinear_variables: List of collinear distractor variable configs.
            These appear in the output data but have no causal effect on KPI.
        endogenous_variables: List of endogenous distractor variable configs.
            Driven by lagged media activity or the KPI itself; no causal
            effect on KPI.
        promo_events: List of promotional event configs.  Each applies a
            multiplicative structural lift to the KPI on its event weeks.
        experiments: List of incrementality experiment configs.  Each
            simulates a lift study measuring a paid channel's true window
            ROI, reported with configurable noise/bias and converted to
            Meridian-ready calibration priors in the ground truth.
        mediator: Optional brand-equity mediator for full-funnel modeling.
            When set, each paid channel's ``target_roi`` is its TOTAL ROI and
            is split into indirect (via the mediator) and remaining (direct)
            parts per ``MediatorConfig.indirect_share``.
        kpi_noise_pct: Coefficient of variation of multiplicative observation
            noise applied to the FINAL KPI: ``kpi *= (1 + N(0, kpi_noise_pct))``.
            0.0 disables it.  This is the main knob for how noisy sales data
            are relative to signal; ``baseline.noise_std`` remains available
            as additive per-capita noise inside the baseline.  Typical values:
            0.01 (very clean) to 0.10 (noisy real-world data).
        baseline: Baseline (intercept + trend + seasonality) config.
    """

    n_times: int = 156
    n_geos: int = 20
    start_date: str = "2021-01-25"
    seed: int = 1320
    media_channels: list[MediaChannelConfig] = dataclasses.field(
        default_factory=list
    )
    rf_channels: list[RFChannelConfig] = dataclasses.field(
        default_factory=list
    )
    organic_media_channels: list[OrganicMediaChannelConfig] = dataclasses.field(
        default_factory=list
    )
    organic_rf_channels: list[OrganicRFChannelConfig] = dataclasses.field(
        default_factory=list
    )
    non_media_channels: list[NonMediaChannelConfig] = dataclasses.field(
        default_factory=list
    )
    context_variables: list[ContextVariableConfig] = dataclasses.field(
        default_factory=list
    )
    collinear_variables: list[CollinearVariableConfig] = dataclasses.field(
        default_factory=list
    )
    endogenous_variables: list[EndogenousVariableConfig] = dataclasses.field(
        default_factory=list
    )
    promo_events: list[PromoEventConfig] = dataclasses.field(
        default_factory=list
    )
    experiments: list[ExperimentConfig] = dataclasses.field(
        default_factory=list
    )
    mediator: Optional[MediatorConfig] = None
    kpi_noise_pct: float = 0.0
    baseline: BaselineConfig = dataclasses.field(
        default_factory=BaselineConfig
    )

    def __post_init__(self):
        if self.n_geos < 1:
            raise ValueError("n_geos must be >= 1.")
        if self.n_times < 2:
            raise ValueError("n_times must be >= 2.")
        if self.kpi_noise_pct < 0:
            raise ValueError("kpi_noise_pct must be >= 0.")

        valid_ctx = {c.name for c in self.context_variables}
        for cv in self.collinear_variables:
            if cv.source != "population" and cv.source not in valid_ctx:
                raise ValueError(
                    f"CollinearVariableConfig '{cv.name}' has source "
                    f"'{cv.source}', which is neither 'population' nor a "
                    f"configured context variable name ({sorted(valid_ctx)})."
                )

        paid_names = (
            {c.name for c in self.media_channels}
            | {c.name for c in self.rf_channels}
        )

        if self.mediator is not None:
            med = self.mediator
            unknown = sorted(set(med.indirect_share) - paid_names)
            if unknown:
                raise ValueError(
                    f"MediatorConfig '{med.name}' has indirect_share keys "
                    f"{unknown}, which are not configured paid channels "
                    f"({sorted(paid_names)})."
                )
            # A mediated channel must have a target ROI: the indirect/remaining
            # split is defined as a fraction OF that total, so without it there
            # is nothing to split.
            by_name = {c.name: c for c in
                       list(self.media_channels) + list(self.rf_channels)}
            missing = sorted(
                ch for ch, sh in med.indirect_share.items()
                if sh > 0 and by_name[ch].target_roi is None
            )
            if missing:
                raise ValueError(
                    f"MediatorConfig '{med.name}': channels {missing} have a "
                    f"non-zero indirect_share but no target_roi. The split is "
                    f"a fraction of the channel's total ROI, so target_roi "
                    f"must be set for every mediated channel."
                )
            # Name collisions would silently overwrite a column downstream.
            taken = (
                {c.name for c in self.context_variables}
                | {c.name for c in self.collinear_variables}
                | {c.name for c in self.endogenous_variables}
                | paid_names
                | {c.name for c in self.organic_media_channels}
                | {c.name for c in self.non_media_channels}
            )
            if med.name in taken:
                raise ValueError(
                    f"MediatorConfig name '{med.name}' collides with another "
                    f"configured variable or channel name."
                )

        valid_drivers = paid_names | {"kpi"}
        for ev in self.endogenous_variables:
            if ev.driver not in valid_drivers:
                raise ValueError(
                    f"EndogenousVariableConfig '{ev.name}' has driver "
                    f"'{ev.driver}', which is neither 'kpi' nor a configured "
                    f"paid channel name ({sorted(valid_drivers - {'kpi'})})."
                )
            if ev.lag < 0:
                raise ValueError(f"EndogenousVariableConfig '{ev.name}': lag must be >= 0.")
            if not 0.0 <= ev.weight <= 1.0:
                raise ValueError(f"EndogenousVariableConfig '{ev.name}': weight must be in [0, 1].")

        for pe in self.promo_events:
            bad = [w for w in pe.weeks if not 0 <= w < self.n_times]
            if bad:
                raise ValueError(
                    f"PromoEventConfig '{pe.name}' has week indices {bad} "
                    f"outside [0, {self.n_times - 1}]."
                )
            if pe.lift_pct < 0 and not pe.allow_negative_lift:
                raise ValueError(
                    f"PromoEventConfig '{pe.name}' has lift_pct={pe.lift_pct} "
                    f"< 0. Set allow_negative_lift=True to model negative "
                    f"structural shocks (stockouts, disruptions)."
                )

        paid_names = {c.name for c in self.media_channels} | {
            c.name for c in self.rf_channels
        }
        for ex in self.experiments:
            if ex.channel not in paid_names:
                raise ValueError(
                    f"ExperimentConfig '{ex.name}' targets channel "
                    f"'{ex.channel}', which is not a configured paid channel "
                    f"({sorted(paid_names)})."
                )
            if (ex.start_week is None) != (ex.end_week is None):
                raise ValueError(
                    f"ExperimentConfig '{ex.name}': start_week and end_week "
                    "must both be set (windowed) or both be None (full "
                    "duration)."
                )
            if ex.start_week is not None:
                if not 0 <= ex.start_week <= ex.end_week < self.n_times:
                    raise ValueError(
                        f"ExperimentConfig '{ex.name}': window "
                        f"[{ex.start_week}, {ex.end_week}] invalid for "
                        f"n_times={self.n_times}."
                    )
            if ex.se_pct <= 0:
                raise ValueError(
                    f"ExperimentConfig '{ex.name}': se_pct must be > 0."
                )

        for mc in list(self.media_channels) + list(self.rf_channels):
            if not 0.0 <= mc.seasonal_flighting <= 1.0:
                raise ValueError(
                    f"Channel '{mc.name}': seasonal_flighting must be in "
                    f"[0, 1], got {mc.seasonal_flighting}."
                )
            if getattr(mc, "flighting_cv", 0.0) < 0:
                raise ValueError(
                    f"Channel '{mc.name}': flighting_cv must be >= 0, got "
                    f"{mc.flighting_cv}."
                )
            if not 0.0 <= getattr(mc, "flighting_rho", 0.85) < 1.0:
                raise ValueError(
                    f"Channel '{mc.name}': flighting_rho must be in [0, 1), "
                    f"got {mc.flighting_rho}."
                )

    @property
    def is_national(self) -> bool:
        return self.n_geos == 1

    @property
    def n_media_channels(self) -> int:
        return len(self.media_channels)

    @property
    def n_rf_channels(self) -> int:
        return len(self.rf_channels)

    @property
    def n_organic_media_channels(self) -> int:
        return len(self.organic_media_channels)

    @property
    def n_organic_rf_channels(self) -> int:
        return len(self.organic_rf_channels)

    @property
    def n_non_media_channels(self) -> int:
        return len(self.non_media_channels)

    @property
    def n_context_variables(self) -> int:
        return len(self.context_variables)

    @property
    def n_collinear_variables(self) -> int:
        return len(self.collinear_variables)

    @property
    def n_endogenous_variables(self) -> int:
        return len(self.endogenous_variables)

    @property
    def n_promo_events(self) -> int:
        return len(self.promo_events)

    @property
    def n_total_paid_channels(self) -> int:
        return self.n_media_channels + self.n_rf_channels
