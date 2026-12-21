"""What a mediator must satisfy to carry upper-funnel effect, and how to test it.

A two-stage (full-funnel) MMM estimates

    indirect = (stage 1: brand media -> mediator) x (stage 2: mediator -> KPI)

and every way this goes wrong is a property the mediator either has or lacks.
This module states those properties as five testable criteria and implements
both versions of the test: one for a simulated dataset, where ground truth is
available, and one for a real branded-GQV export, where it is not.

The five criteria
-----------------
Listed in the order they should be checked, because the early ones are fatal
and make the later ones moot.

1. VARIATION (fatal). The mediator's causal contribution must vary WITHIN geo,
   after the geo intercepts and time spline stage 2 always fits. Always-on
   brand media fails this: its adstocked contribution is nearly flat inside
   each market and almost all of its variation is cross-market scale, which a
   geo intercept removes. Measured on an always-on design, geo intercepts alone
   absorbed 96-99% of the true contribution. No amount of mediator cleaning
   repairs this, because it is a property of the MEDIA PLAN, not the index.

2. RELEVANCE (fatal). Brand media must actually move the mediator, strongly
   enough to estimate. If stage 1 cannot detect the media -> mediator path, the
   first factor of the product is noise and their product is noise.

3. EXOGENEITY (fatal when violated hard). The mediator must not be a
   descendant of the KPI. This is the one that makes branded GQV dangerous in
   practice: queries like "amazon login", "amazon customer service" and
   "amazon jobs" scale with the customer base you ALREADY have, so the index
   moves with demand for reasons that have nothing to do with brand equity.
   Stage 2 reads that shared movement as a mediated effect and reports brand
   building that did not happen. The bias is UPWARD, which is the worst
   direction: it argues for shifting budget into upper funnel.

4. EXCLUSION (serious). Non-brand channels must not drive the mediator except
   through brand equity. Performance and brand-search ads generate branded
   queries directly. When they do, stage 1 credits brand channels for movement
   performance media caused, and the same spend is counted twice.

5. PRECISION (advisory). Independent measurement error attenuates the stage-2
   coefficient toward zero by a predictable factor and widens intervals. It is
   the least dangerous failure and the one people worry about most: a visibly
   noisy mediator can be perfectly usable, while a smooth one that fails
   criteria 1 or 3 is worthless.

Why the ordering matters
------------------------
"The GQV is noisy" names criterion 5 but the damage usually sits in 1 and 3,
which are different problems with different fixes:

    criterion   failure mode                 bias direction   fix
    1 VARIATION unidentified                 none (collapse)  flight the media
    2 RELEVANCE stage 1 is noise             none (collapse)  more brand spend
    3 EXOGENEITY backdoor from demand        UP               clean the index
    4 EXCLUSION double counting              UP               clean the index
    5 PRECISION classical attenuation        DOWN             more data

Only 3 and 4 are fixed by semantically cleaning the query mix. That is a real
and valuable project -- those are the two biases that point upward, and upward
bias on the mediated path is what drives budget into upper funnel on false
evidence -- but it cannot rescue a design that fails 1.

Using this on real data
-----------------------
:func:`diagnose_mediator` needs only a dataframe: the candidate mediator, the
KPI, and which media columns are brand versus performance. It runs criteria
1-5 in their observable form, including the lead-lag test that detects the
demand backdoor. See its docstring for what each statistic means.
"""
from __future__ import annotations

import dataclasses
from typing import Optional, Sequence

import numpy as np

from meridian_simulator.identifiability import (
    _residualise,
    _r2_on,
    _time_spline_basis,
)

_FATAL = "fatal"
_SERIOUS = "serious"
_ADVISORY = "advisory"


@dataclasses.dataclass
class MediatorCriterion:
    """One criterion's verdict, with the number it was decided on."""

    key: str
    name: str
    statistic: float
    units: str
    threshold: str
    passed: bool
    severity: str
    detail: str

    def __str__(self) -> str:  # pragma: no cover - presentation only
        mark = "PASS" if self.passed else f"FAIL ({self.severity})"
        return (
            f"  [{mark:>15}] {self.name}\n"
            f"       {self.statistic:.4g} {self.units}  (need {self.threshold})\n"
            f"       {self.detail}"
        )


@dataclasses.dataclass
class MediatorQualityReport:
    """Verdict over all criteria."""

    criteria: list
    usable: bool
    headline: str

    def __getitem__(self, key: str) -> MediatorCriterion:
        for c in self.criteria:
            if c.key == key:
                return c
        raise KeyError(key)

    @property
    def failures(self) -> list:
        return [c for c in self.criteria if not c.passed]

    def __str__(self) -> str:  # pragma: no cover - presentation only
        head = f"mediator quality: {self.headline}"
        return head + "\n" + "\n".join(str(c) for c in self.criteria)


# --------------------------------------------------------------------------
# shared machinery
# --------------------------------------------------------------------------
def _panel_basis(n_geos: int, n_times: int, n_knots: int) -> np.ndarray:
    """Geo intercepts + a shared time spline: what stage 2 always fits."""
    geo = np.repeat(np.eye(n_geos), n_times, axis=0)
    spline = np.tile(_time_spline_basis(n_times, n_knots), (n_geos, 1))
    return np.hstack([geo, spline])


def _partial_r2(y: np.ndarray, extra: np.ndarray, basis: np.ndarray) -> float:
    """R^2 of `extra` for `y`, over and above `basis`."""
    if extra.size == 0:
        return 0.0
    yr = _residualise(y, basis)
    denom = float(yr @ yr)
    if denom <= 0:
        return 0.0
    er = _residualise(extra, basis)
    coef, *_ = np.linalg.lstsq(er, yr, rcond=None)
    resid = yr - er @ coef
    return float(1.0 - (resid @ resid) / denom)


def _adstock(x: np.ndarray, alpha: float, max_lag: int) -> np.ndarray:
    """Geometric carryover along axis 1, normalised to preserve level."""
    if alpha <= 0:
        return x
    w = alpha ** np.arange(max_lag + 1, dtype=np.float64)
    w = w / w.sum()
    out = np.zeros_like(x, dtype=np.float64)
    for lag, wt in enumerate(w):
        if lag == 0:
            out += wt * x
        else:
            out[:, lag:] += wt * x[:, :-lag]
            out[:, :lag] += wt * x[:, :1]
    return out


def _xcorr_profile(
    a: np.ndarray, b: np.ndarray, max_lag: int
) -> tuple[np.ndarray, np.ndarray]:
    """Within-geo correlation of `a` with `b` shifted by each lag.

    A positive lag means `a` LEADS `b` -- a[t] is compared with b[t + lag].
    Both inputs are (n_geos, n_times) and already within-geo demeaned.
    """
    lags = np.arange(-max_lag, max_lag + 1)
    out = np.zeros(len(lags), dtype=np.float64)
    for i, L in enumerate(lags):
        if L >= 0:
            x, y = a[:, : a.shape[1] - L], b[:, L:]
        else:
            x, y = a[:, -L:], b[:, : b.shape[1] + L]
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
        den = np.sqrt(float((x * x).sum()) * float((y * y).sum()))
        out[i] = float((x * y).sum()) / den if den > 0 else 0.0
    return lags, out


def _grade(criteria: list) -> tuple:
    fatal = [c for c in criteria if not c.passed and c.severity == _FATAL]
    serious = [c for c in criteria if not c.passed and c.severity == _SERIOUS]
    if fatal:
        return False, (
            f"NOT USABLE -- {len(fatal)} fatal failure(s): "
            + ", ".join(c.name for c in fatal)
        )
    if serious:
        return False, (
            f"USE WITH CORRECTION -- {len(serious)} serious failure(s): "
            + ", ".join(c.name for c in serious)
            + ". The mediated path will be biased upward."
        )
    advisory = [c for c in criteria if not c.passed]
    if advisory:
        return True, (
            "USABLE, with attenuation -- "
            + ", ".join(c.name for c in advisory)
        )
    return True, "USABLE -- all criteria pass"


# --------------------------------------------------------------------------
# real data: no ground truth
# --------------------------------------------------------------------------
def diagnose_mediator(
    df,
    mediator: str,
    kpi: str,
    brand_media: Sequence[str],
    performance_media: Sequence[str] = (),
    geo: str = "geo",
    time: str = "time",
    n_knots: int = 40,
    adstock_alpha: float = 0.8,
    adstock_max_lag: int = 13,
    max_lead_lag: int = 8,
    min_free_variation_pct: float = 25.0,
    min_relevance_r2: float = 0.02,
    max_leakage_ratio: float = 0.05,
    min_lead_advantage: float = 0.0,
    max_trailing_kpi_r2: Optional[float] = None,
) -> MediatorQualityReport:
    """Screen a candidate mediator using only observable data.

    Runs the five criteria in their observable form. Nothing here needs ground
    truth, a fitted model, or MCMC, so it can be pointed straight at a real
    branded-GQV export before committing to a two-stage design.

    Args:
        df: long panel with one row per geo-time.
        mediator: column holding the candidate mediator (e.g. branded GQV).
        kpi: column holding the outcome.
        brand_media: columns for channels believed to build brand equity. Pass
            raw impressions or spend; they are adstocked here.
        performance_media: columns for channels with no intended brand path.
            Leave empty to skip the EXCLUSION test.
        geo, time: key columns.
        n_knots: time-spline knots, matching what stage 2 would fit.
        adstock_alpha, adstock_max_lag: carryover applied to media before
            testing. The brand -> mediator path is slow, so the defaults are
            higher than a response channel's. RELEVANCE is somewhat sensitive
            to these; try a couple of values if it is marginal.
        max_lead_lag: how many periods either side to search in the lead-lag
            test.
        min_free_variation_pct: VARIATION bar, as a percentage of the
            mediator's raw standard deviation surviving geo + time.
        min_relevance_r2: RELEVANCE bar, partial R^2 of brand media.
        max_leakage_ratio: EXCLUSION bar. Performance media's partial R^2 as a
            fraction of brand media's. Above this, stage 1 is crediting brand
            for movement performance media caused. Being a ratio, this one
            does transfer across panels. Calibrated against a known
            contamination sweep: a clean index scored 0.0007-0.02 and indices
            with 4-15% performance contamination scored 0.06-0.43.
        min_lead_advantage: lead-lag bar. ADVISORY ONLY -- see the criterion's
            own note for why this test is unreliable at realistic effect
            sizes.
        max_trailing_kpi_r2: EXOGENEITY bar -- partial R^2 of TRAILING KPI
            (the customer base you already have) for the mediator, after brand
            media. ``None`` (the default) reports the statistic as ADVISORY
            and does not fail on it. Pass a number to make it a fatal bar.

            It is deliberately not given a default value. The statistic has
            clear directional signal: on a 25-geo, 156-week design it rose
            0.0007 -> 0.0080 as demand contamination went from none to 60% of
            within-geo variance. But its absolute level does NOT transfer
            across panel geometry -- a CLEAN mediator scored 0.0007 on that
            design and 0.0124 on a 20-geo, 104-week one. The reason is
            mechanical rather than fixable: the mediator genuinely drives the
            KPI, so past KPI contains the mediator's own past, and adstock
            persistence links that to its present. Shipping a fixed threshold
            would therefore fail clean mediators on some panels and pass
            contaminated ones on others.

            To use it as a bar, calibrate it: simulate a CLEAN analogue of
            your panel (same geo count, length and mediator share, with
            ``quality=1.0``), read this statistic off it, and pass a small
            multiple of that value here.

    Returns:
        MediatorQualityReport.

    Note:
        A pass here is necessary, not sufficient. These tests see only what is
        observable; in particular VARIATION is measured on the mediator's
        OBSERVED series, which contamination inflates. A contaminated index can
        clear VARIATION on variation that carries no brand information at all,
        which is exactly why EXOGENEITY is tested separately.
    """
    geos = list(dict.fromkeys(df[geo]))
    times = list(dict.fromkeys(df[time]))
    ng, nt = len(geos), len(times)

    def grid(col: str) -> np.ndarray:
        wide = df.pivot_table(index=geo, columns=time, values=col)
        return wide.reindex(index=geos, columns=times).values.astype(np.float64)

    med, out = grid(mediator), grid(kpi)
    basis = _panel_basis(ng, nt, n_knots)
    med_f, out_f = med.ravel(), out.ravel()

    def stack(cols) -> np.ndarray:
        if not len(cols):
            return np.zeros((ng * nt, 0))
        return np.hstack([
            _adstock(grid(c), adstock_alpha, adstock_max_lag).reshape(-1, 1)
            for c in cols
        ])

    brand_x, perf_x = stack(brand_media), stack(performance_media)
    criteria = []

    # --- 1. VARIATION -----------------------------------------------------
    raw_sd = float(np.std(med_f))
    free = (100.0 * float(np.std(_residualise(med_f, basis))) / raw_sd
            if raw_sd > 0 else 0.0)
    criteria.append(MediatorCriterion(
        "variation", "VARIATION: survives geo intercepts and time spline",
        free, "% of raw sd", f">= {min_free_variation_pct:g}%",
        free >= min_free_variation_pct, _FATAL,
        "Stage 2 fits geo intercepts and a time spline, so only what is left "
        "after them can identify the mediator's coefficient. Low here means "
        "the brand media is effectively always-on and the fix is the media "
        "plan (flighting), not the index. WARNING: this is measured on the "
        "OBSERVED series, which contamination inflates. Measured: across a "
        "contamination sweep from pristine to 60% demand-driven, this "
        "statistic stayed flat at 91-93% while the brand signal's share fell "
        "from 100% to 15%. Passing it means the index moves; it does NOT mean "
        "the index moves for brand reasons. That is what EXOGENEITY is for.",
    ))

    # --- 2. RELEVANCE -----------------------------------------------------
    r2_brand = _partial_r2(med_f, brand_x, basis)
    criteria.append(MediatorCriterion(
        "relevance", "RELEVANCE: brand media moves the mediator",
        r2_brand, "partial R^2", f">= {min_relevance_r2:g}",
        r2_brand >= min_relevance_r2, _FATAL,
        "This is stage 1's whole job. If brand media does not detectably move "
        "the index within geo, the first factor of the indirect product is "
        "noise, and so is the product.",
    ))

    # --- 3. EXOGENEITY (a) lead-lag ---------------------------------------
    med_d = med - med.mean(axis=1, keepdims=True)
    out_d = out - out.mean(axis=1, keepdims=True)
    lags, prof = _xcorr_profile(med_d, out_d, max_lead_lag)
    peak = int(lags[int(np.argmax(prof))])
    criteria.append(MediatorCriterion(
        "leadlag", "LEAD-LAG: peak correlation with the KPI (advisory)",
        float(peak), "periods of lead", f"> {min_lead_advantage:g}",
        peak > min_lead_advantage, _ADVISORY,
        "Brand equity builds before sales follow, so in principle a true "
        "mediator leads. DO NOT RELY ON THIS. Tested against a simulator with "
        "a known 4-period lag built in, the statistic read 0: the mediated "
        "path was 4.7% of the KPI, so the raw index-KPI correlation (max "
        "0.07) is dominated by direct media, which is contemporaneous. The "
        "test only becomes informative when the mediator carries a large "
        "share of the outcome. Use EXOGENEITY: not explained by PAST KPI "
        "instead, which is the test that worked.",
    ))

    # --- 3. EXOGENEITY (b) trailing-KPI coupling --------------------------
    trail = np.zeros_like(out)
    lagw = max(adstock_max_lag // 2, 1)
    trail[:, lagw:] = out[:, :-lagw]
    trail[:, :lagw] = out[:, :1]
    base_plus_brand = np.hstack([basis, brand_x]) if brand_x.size else basis
    r2_trail = _partial_r2(med_f, trail.reshape(-1, 1), base_plus_brand)
    _calibrated = max_trailing_kpi_r2 is not None
    criteria.append(MediatorCriterion(
        "exogeneity_demand", "EXOGENEITY: not explained by PAST KPI",
        r2_trail, "partial R^2",
        f"<= {max_trailing_kpi_r2:g}" if _calibrated
        else "advisory (pass max_trailing_kpi_r2 to enforce)",
        True if not _calibrated else r2_trail <= max_trailing_kpi_r2,
        _FATAL if _calibrated else _ADVISORY,
        "Past sales proxy the customer base you already have. If they predict "
        "the index after brand media is accounted for, the index is counting "
        "existing customers rather than measuring brand equity. This is the "
        "most actionable target for a semantic GQV cleaning project. "
        "Directional only unless you calibrate it: the absolute level depends "
        "on panel geometry (a clean index scored 0.0007 on one design and "
        "0.0124 on another), so pass max_trailing_kpi_r2 to enforce it.",
    ))

    # --- 4. EXCLUSION -----------------------------------------------------
    if perf_x.size:
        r2_perf = _partial_r2(med_f, perf_x, np.hstack([basis, brand_x])
                              if brand_x.size else basis)
        ratio = r2_perf / r2_brand if r2_brand > 0 else float("inf")
        criteria.append(MediatorCriterion(
            "exclusion", "EXCLUSION: performance media does not drive it",
            ratio, "x brand's partial R^2", f"<= {max_leakage_ratio:g}",
            ratio <= max_leakage_ratio, _SERIOUS,
            "Performance and brand-search ads generate branded queries "
            "directly, without moving brand equity. When they do, stage 1 "
            "credits brand channels for their work and the same spend is "
            "counted twice.",
        ))

    # --- 5. PRECISION -----------------------------------------------------
    resid_share = 1.0 - _r2_on(
        np.hstack([basis, brand_x]) if brand_x.size else basis, med_f
    )
    criteria.append(MediatorCriterion(
        "precision", "PRECISION: unexplained share of the index",
        100.0 * resid_share, "% of variance", "advisory only",
        resid_share <= 0.9, _ADVISORY,
        "Whatever neither the panel structure nor brand media explains. Some "
        "is real non-media demand, some is indexing noise. Classical "
        "measurement error attenuates the stage-2 coefficient toward zero and "
        "widens intervals -- the benign direction. Do not treat a high value "
        "here as disqualifying on its own.",
    ))

    usable, headline = _grade(criteria)
    return MediatorQualityReport(criteria, usable, headline)


# --------------------------------------------------------------------------
# simulated data: ground truth available
# --------------------------------------------------------------------------
def assess_mediator(
    result,
    n_knots: int = 40,
    min_brand_signal_share: float = 0.40,
    max_demand_share: float = 0.10,
    max_performance_share: float = 0.10,
) -> MediatorQualityReport:
    """Score a simulated mediator against the five criteria, using ground truth.

    Where :func:`diagnose_mediator` infers, this measures. Use it to calibrate
    the observable tests: build a mediator whose contamination you set, then
    check that the real-data battery detects it.

    Criterion 1 (VARIATION) is delegated to
    :func:`~meridian_simulator.identifiability.screen_mediator_identifiability`,
    which tests the mediator's CAUSAL CONTRIBUTION rather than its observed
    series -- a distinction that matters, because contamination adds variation
    to the observed series without adding any to the contribution.

    Args:
        result: a :class:`SimulationResult` from a config with a mediator.
        n_knots: time-spline knots to assume for stage 2.
        min_brand_signal_share: bar for the brand signal's share of the emitted
            index's within-geo variance.
        max_demand_share: bar for the demand-driven (backdoor) share.
        max_performance_share: bar for the performance-media (exclusion) share.

    Returns:
        MediatorQualityReport.

    Raises:
        ValueError: if the result has no mediator.
    """
    from meridian_simulator.identifiability import (
        screen_mediator_identifiability,
    )

    gt = result.ground_truth
    if "mediator" not in gt:
        raise ValueError("this result has no mediator.")
    med = gt["mediator"]
    shares = med.get("contamination_variance_share") or {}
    criteria = []

    # --- 1. VARIATION, on the causal contribution -------------------------
    screen = screen_mediator_identifiability(result, n_knots=n_knots)
    criteria.append(MediatorCriterion(
        "variation", "VARIATION: contribution survives geo + time",
        screen.free_variation_pct, "% of raw sd", ">= 25% and slope near 1",
        bool(screen.identified), _FATAL,
        f"Identifiability screen says: {screen.verdict.splitlines()[0]} "
        f"(slope {screen.slope:.2f} against a truth of 1.0, geo-clustered "
        f"t {screen.t_stat:.2f}). Measured on the CAUSAL CONTRIBUTION, not "
        f"the observed series.",
    ))

    # --- 2. RELEVANCE, as the coherent media share ------------------------
    share_level = float(med.get("media_share_of_index", 0.0))
    brand_share = float(shares.get("brand_signal", 1.0))
    criteria.append(MediatorCriterion(
        "relevance", "RELEVANCE: brand signal carries the index",
        brand_share, "within-geo variance share",
        f">= {min_brand_signal_share:g}",
        brand_share >= min_brand_signal_share, _FATAL,
        f"Share of the emitted index's within-geo variance that is the brand "
        f"signal. The index LEVEL is {share_level:.1%} media-driven"
        + ("" if share_level < 1.0 else
           " -- above 1.0, implying a negative non-media baseline")
        + ".",
    ))

    # --- 3. EXOGENEITY ----------------------------------------------------
    demand_share = float(shares.get("demand", 0.0))
    criteria.append(MediatorCriterion(
        "exogeneity_demand", "EXOGENEITY: no demand backdoor",
        demand_share, "within-geo variance share",
        f"<= {max_demand_share:g}",
        demand_share <= max_demand_share, _FATAL,
        "Share driven by baseline demand -- navigational and support queries "
        "that scale with the customer base. Biases the mediated path UPWARD, "
        "because stage 2 reads demand the KPI shares as a brand effect.",
    ))

    # --- 4. EXCLUSION -----------------------------------------------------
    perf_share = float(shares.get("performance_media", 0.0))
    criteria.append(MediatorCriterion(
        "exclusion", "EXCLUSION: no performance-media path",
        perf_share, "within-geo variance share",
        f"<= {max_performance_share:g}",
        perf_share <= max_performance_share, _SERIOUS,
        "Share driven by channels with no brand path. Stage 1 credits brand "
        "channels for this movement, double-counting the same spend.",
    ))

    # --- 5. PRECISION -----------------------------------------------------
    noise_share = float(shares.get("measurement_noise", 0.0))
    attenuation = (brand_share / (brand_share + noise_share)
                   if (brand_share + noise_share) > 0 else 1.0)
    criteria.append(MediatorCriterion(
        "precision", "PRECISION: classical measurement error",
        noise_share, "within-geo variance share", "advisory only",
        noise_share <= 0.5, _ADVISORY,
        f"Independent noise. Predicted attenuation of the stage-2 coefficient "
        f"is about {attenuation:.2f}x -- toward zero, the benign direction. "
        f"This does not invent an effect that is not there.",
    ))

    usable, headline = _grade(criteria)
    return MediatorQualityReport(criteria, usable, headline)
