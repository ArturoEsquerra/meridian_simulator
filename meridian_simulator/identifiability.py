"""Design-time identifiability screen for two-stage (full-funnel) datasets.

Why this module exists
----------------------
A two-stage MMM estimates the mediated path as

    indirect = (stage 1 incremental mediator) x (stage 2 mediator coefficient)

and the second factor is the fragile one. Meridian always fits geo intercepts
and a time spline, so the ONLY variation that identifies the stage-2 mediator
coefficient is what survives them. When brand media is always-on, its adstocked
contribution is nearly flat within each geo and its variation is almost
entirely cross-geo scale (population x intensity) -- exactly the dimension a
geo intercept removes.

The failure is silent. Every usual diagnostic passes: the sampler converges
(R-hat 1.0-1.1), stage 1 recovers the right brand-channel mix, the lower-funnel
ROIs come out fine, and nothing warns. The indirect effect simply collapses to
a few percent of truth with an interval spanning two orders of magnitude,
because the model is correctly reporting that the data does not identify the
parameter.

Measured on an always-on design (25 geos, 156 weeks, mediator carrying 7.0% of
conversions):

    R^2 of the TRUE contribution on geo intercepts alone   0.9940
    + 40-knot time spline                                  0.9959
    + direct media                                         0.9968
    + controls                                             0.9969
    free variation left to identify the coefficient          5.6%
    t-stat on the TRUE coefficient (unclustered)            -0.54

(That t is the unclustered one, from before this module was recalibrated. It
is far below any threshold either way, so the conclusion is unaffected.)

That last line is the point: handed the exact causal contribution, with no
estimation error anywhere, the effect is still undetectable. No amount of
mediator cleaning, prior tuning, knot tuning or extra draws can fix it --
it is a property of the DESIGN, not of the fit.

This screen computes those numbers from ground truth in seconds, so an
underpowered design can be caught before spending hours on MCMC. Use it
whenever you build a full-funnel dataset.

Reading the result
------------------
``free_variation_pct`` and ``t_stat`` are the numbers to act on. As a rule of
thumb, from a flighting dose-response (25 geos, 156 weeks, 5 seeds per point,
mediator carrying ~4.6% of conversions):

    flighting_cv   free variation   slope range over 5 seeds   geo-clustered t
        0.0              1.8%        -1.16 .. 6.69             -0.7 .. 3.8
        0.3              9.7%        -0.19 .. 2.17             -0.3 .. 3.6
        0.6             22.4%         0.37 .. 1.70              1.3 .. 5.1
        1.0             36.8%         0.62 .. 1.38              4.2 .. 7.0
        1.5             49.2%         0.75 .. 1.22              8.0 .. 9.8

Read the SLOPE column, not the t column. The truth is 1.0 by construction, so
the slope's spread is the design's accuracy. At ``flighting_cv`` 0 the estimate
is essentially random -- it flips sign across seeds -- and it only tightens to
about +/-25% at 1.5. **Recommended minimum is 1.0, not 0.6.** An earlier
version of this module recommended 0.6 on the strength of an unclustered
t-statistic; that was wrong (see below).

Two calibration facts, both measured, that this screen exists to respect:

1. **The unclustered t-statistic is not a valid test.** The regressor and the
   errors are serially correlated and clustered within geo. Tested against a
   placebo regressor -- the true contribution from an unrelated simulation,
   which by construction cannot affect this KPI -- the unclustered |t| cleared
   2.0 in 2-4 of every 10 draws at every flighting level. The geo-clustered
   t cleared it in 0-1 of 10. The verdict therefore uses the clustered one.

2. **Detectable is not the same as accurate.** An always-on design returned a
   clustered t of 3.7 with a slope of 2.38 on one seed and 6.69 on another.
   The screen requires the slope to be near 1.0 as well.

Known approximation: the screen partials out raw impressions, while stage 2
fits adstock and saturation. Substituting the TRUE transformed media is
design-dependent -- on a 20-geo design it raised R^2 on the full basis from
0.976 to 0.990 (so the screen over-reported free variation), while on the
25-geo design in the table above it moved R^2 by less than 0.0001. The
direction of the error is not guaranteed, so treat a marginal pass as a fail.

If a design fails, the fix is to give the mediator's brand channels within-geo
variation in their CONTRIBUTION -- ``MediaChannelConfig.flighting_cv``
(persistent campaign bursts that differ by market). Note that adding variation
to the OBSERVED mediator instead (``MediatorConfig.baseline_dynamics_cv``, or
observation noise) does NOT help: it makes the index realistic but leaves the
contribution untouched, and the contribution is what must vary. That
distinction was measured the hard way.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np


@dataclasses.dataclass
class IdentifiabilityReport:
    """Result of :func:`screen_mediator_identifiability`."""

    r2_geo_only: float
    r2_geo_and_time: float
    r2_full: float
    free_variation_pct: float
    slope: float
    se: float
    t_stat: float
    se_naive: float
    t_stat_naive: float
    contribution_share_of_kpi_pct: float
    identified: bool
    verdict: str

    def __str__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"mediator identifiability: {self.verdict}\n"
            f"  contribution is {self.contribution_share_of_kpi_pct:.2f}% of KPI\n"
            f"  R^2 on geo intercepts      {self.r2_geo_only:.4f}\n"
            f"  R^2 on geo + time spline   {self.r2_geo_and_time:.4f}\n"
            f"  R^2 on all stage-2 terms   {self.r2_full:.4f}\n"
            f"  free variation             {self.free_variation_pct:.1f}%\n"
            f"  slope {self.slope:.3f} (truth 1.0)\n"
            f"  geo-clustered se {self.se:.3f}  t {self.t_stat:.2f}\n"
            f"  (unclustered t {self.t_stat_naive:.2f} -- NOT a valid test; "
            f"kept for reference only)"
        )


def _time_spline_basis(n_times: int, n_knots: int) -> np.ndarray:
    """Piecewise-linear basis, matching Meridian's time-effect parameterisation."""
    if n_knots >= n_times:
        return np.eye(n_times)
    kn = np.linspace(0, n_times - 1, n_knots)
    t = np.arange(n_times, dtype=np.float64)
    basis = np.zeros((n_times, n_knots), dtype=np.float64)
    for i, centre in enumerate(kn):
        if i == 0:
            w = (kn[1] - t) / (kn[1] - kn[0])
        elif i == n_knots - 1:
            w = (t - kn[-2]) / (kn[-1] - kn[-2])
        else:
            w = np.where(
                t <= centre,
                (t - kn[i - 1]) / (centre - kn[i - 1]),
                (kn[i + 1] - t) / (kn[i + 1] - centre),
            )
        basis[:, i] = np.clip(w, 0.0, 1.0)
    return basis


def _residualise(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    proj = basis @ np.linalg.pinv(basis)
    return x - proj @ x


def _r2_on(basis: np.ndarray, v: np.ndarray) -> float:
    resid = _residualise(v, basis)
    denom = float(np.var(v))
    if denom <= 0:
        return 0.0
    return float(1.0 - np.var(resid) / denom)


def screen_mediator_identifiability(
    result,
    n_knots: int = 40,
    t_threshold: float = 2.0,
    slope_tol: tuple = (0.5, 2.0),
) -> IdentifiabilityReport:
    """Can a stage-2 model identify this dataset's mediator coefficient?

    Runs no MCMC. Regresses the KPI on the mediator's TRUE causal contribution
    after partialling out everything stage 2 also fits (geo intercepts, a time
    spline, the direct media channels, and the controls). Because the regressor
    is the true contribution, the slope's truth is 1.0 by construction -- so a
    slope far from 1, or a large ``se``, is a property of the design.

    Args:
        result: a :class:`SimulationResult` from a config with a mediator.
        n_knots: time-spline knots to assume for stage 2. Default 40. The
            screen is not very sensitive to this (measured: t stayed below 1.4
            for every knot count from 5 to 156 on a failing design), because
            geo intercepts do most of the absorbing.
        t_threshold: the bar for calling the effect detectable. Applied to the
            GEO-CLUSTERED t-statistic, not the unclustered one.
        slope_tol: inclusive (low, high) bounds the slope must fall inside for
            the design to count as identified. The truth is 1.0 by
            construction, so this is a direct accuracy requirement; a design
            can be detectable and still land the magnitude 3x out.

    Returns:
        IdentifiabilityReport.

    Raises:
        ValueError: if the result has no mediator.
    """
    gt = result.ground_truth
    if "mediator" not in gt:
        raise ValueError(
            "this result has no mediator; the screen only applies to "
            "two-stage (full-funnel) designs."
        )

    contribution_pc = np.asarray(
        gt["mediator"]["contribution_gt"], dtype=np.float64
    )
    kpi = np.asarray(result.kpi_gt, dtype=np.float64)
    population = np.asarray(result.population_g, dtype=np.float64).reshape(-1, 1)
    contribution = contribution_pc * population

    n_geos, n_times = kpi.shape
    geo_intercepts = np.repeat(np.eye(n_geos), n_times, axis=0)
    spline = np.tile(_time_spline_basis(n_times, n_knots), (n_geos, 1))

    # Everything else stage 2 fits, so the screen is not flattered by
    # variation the real model would have explained away. Taken from geo_df by
    # the simulator's own column conventions, reindexed to ground-truth geo and
    # time order -- never positionally, which silently misaligns geos.
    df = result.geo_df
    geos = list(result.geo_names)
    times = list(result.time_names)

    def _grid(col: str) -> Optional[np.ndarray]:
        if col not in df.columns:
            return None
        wide = df.pivot_table(index="geo", columns="time", values=col)
        return wide.reindex(index=geos, columns=times).values.astype(np.float64)

    mediator_name = gt["mediator"].get("name")
    extra = []
    organic = [n for n in result.organic_channel_names if n != mediator_name]
    for name in list(result.channel_names) + organic:
        g = _grid(f"{name}_impression")
        if g is not None:
            extra.append(g.reshape(-1, 1))
    for name in list(result.rf_channel_names) + list(
        result.organic_rf_channel_names
    ):
        reach, freq = _grid(f"{name}_reach"), _grid(f"{name}_frequency")
        if reach is not None and freq is not None:
            extra.append((reach * freq).reshape(-1, 1))
    for name in (
        list(result.context_variable_names)
        + list(result.collinear_variable_names)
        + list(result.endogenous_variable_names)
    ):
        g = _grid(f"{name}_control")
        if g is None:
            g = _grid(name)
        if g is not None:
            extra.append(g.reshape(-1, 1))
    for name in list(result.non_media_channel_names) + list(
        result.promo_event_names
    ):
        g = _grid(name)
        if g is not None:
            extra.append(g.reshape(-1, 1))
    # The mediator's own observed series is deliberately NOT included: it is
    # the observable proxy for the regressor under test, so partialling it out
    # would remove the very effect being screened.
    x = contribution.ravel()
    y = kpi.ravel()

    basis_geo = geo_intercepts
    basis_geo_time = np.hstack([geo_intercepts, spline])
    basis_full = (
        np.hstack([basis_geo_time] + extra) if extra else basis_geo_time
    )

    xr = _residualise(x, basis_full)
    yr = _residualise(y, basis_full)
    xx = float(xr @ xr)
    if xx <= 0:
        slope = 0.0
        se = se_naive = float("inf")
        t_stat = t_stat_naive = 0.0
    else:
        slope = float((xr @ yr) / xx)
        resid = yr - slope * xr
        rank = np.linalg.matrix_rank(basis_full)
        dof = max(len(y) - rank - 1, 1)

        # Unclustered ("naive") se, kept only for reference. It is badly
        # understated here: the regressor and the errors are both serially
        # correlated and clustered within geo, so it treats n_geos*n_times
        # correlated rows as independent. Measured false-positive rate against
        # a placebo regressor: 2-4 of every 10 draws cleared |t| >= 2.
        s2 = float((resid ** 2).sum() / dof)
        se_naive = float(np.sqrt(s2 / xx))
        t_stat_naive = slope / se_naive if se_naive > 0 else 0.0

        # Geo-clustered (CR1) se -- the one the verdict uses. Each geo is one
        # cluster, which is the dimension the correlation actually runs along.
        # Same placebo test: 0-1 of every 10 draws cleared |t| >= 2.
        scores = (xr * resid).reshape(n_geos, n_times).sum(axis=1)
        adj = (n_geos / max(n_geos - 1, 1)) * ((len(y) - 1) / dof)
        se = float(np.sqrt(adj * float((scores ** 2).sum())) / xx)
        t_stat = slope / se if se > 0 else 0.0

    raw_sd = float(np.std(x))
    free_pct = 100.0 * float(np.std(xr)) / raw_sd if raw_sd > 0 else 0.0
    # Detectability (is there signal?) and accuracy (is the MAGNITUDE right?)
    # are separate questions, and a design can pass the first while failing the
    # second. Measured: an always-on design returned t 3.7 with a slope of 2.38
    # on one seed and 6.69 on another, against a truth of 1.0 -- detectable and
    # useless. The verdict therefore requires both.
    detectable = abs(t_stat) >= t_threshold
    accurate = slope_tol[0] <= slope <= slope_tol[1]
    identified = detectable and accurate

    if identified and abs(t_stat) >= 2 * t_threshold:
        verdict = "IDENTIFIED (comfortable)"
    elif identified:
        verdict = "IDENTIFIED (marginal)"
    elif detectable and not accurate:
        verdict = (
            f"NOT IDENTIFIED -- the effect is detectable (t {t_stat:.2f}) but "
            f"the slope is {slope:.2f} against a truth of 1.0, so stage 2 "
            f"would recover the wrong MAGNITUDE. Raise flighting_cv: the "
            f"slope's spread across seeds narrows to roughly +/-25% only "
            f"around flighting_cv 1.5."
        )
    else:
        verdict = (
            "NOT IDENTIFIED -- stage 2 cannot recover the mediated path. "
            "Give the mediator's brand channels flighting_cv > 0; adding "
            "variation to the observed mediator will not help."
        )

    return IdentifiabilityReport(
        r2_geo_only=_r2_on(basis_geo, x),
        r2_geo_and_time=_r2_on(basis_geo_time, x),
        r2_full=_r2_on(basis_full, x),
        free_variation_pct=free_pct,
        slope=slope,
        se=se,
        t_stat=t_stat,
        se_naive=se_naive,
        t_stat_naive=t_stat_naive,
        contribution_share_of_kpi_pct=(
            100.0 * float(contribution.sum()) / float(kpi.sum())
            if float(kpi.sum()) != 0 else 0.0
        ),
        identified=identified,
        verdict=verdict,
    )
