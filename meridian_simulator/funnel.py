"""Brand-equity mediator for full-funnel modeling.

Full funnel, in one paragraph
-----------------------------
Media does not only drive sales directly; it also builds brand equity, which
drives sales in turn. Meridian's full-funnel feature models that as two
sequential stages: stage 1 fits brand media -> a mediator (branded search
volume being the canonical proxy), and stage 2 fits all media *plus* the
mediator -> KPI, with the mediator entered as ``organic_media`` carrying
``saturation_spec={mediator: "none"}``. Total media effect then decomposes as

    total ROI = indirect ROI  (media -> mediator -> KPI)
              + remaining ROI (media -> KPI directly)

Why simulating this is worth doing
----------------------------------
Two reasons, both about verification rather than novelty for its own sake.

First, ``AnalyzerFullFunnel`` -- the class that computes the decomposition --
is **not part of the Meridian library**. Google's documentation instructs users
to copy the class into their own code. Every full-funnel number anyone reports
therefore comes from user-copied analysis code that nothing validates.

Second, and more fundamentally: the indirect/remaining split is
**unobservable in real data**. There is no experiment that reveals how much of
YouTube's effect arrived via brand equity, because you cannot run the
counterfactual where brand equity is held fixed. A simulator that *constructs*
the split is the only way to check whether an estimator recovers it.

How this module keeps the ground truth exact
--------------------------------------------
The mediator is deliberately **linear** in each driver's adstocked media:

    A_j      = adstock(transformed_media_j; alpha, max_lag)
    signal   = sum_j theta_j * A_j
    mediator = base + index_scale * signal, then optional noise

Linearity is the whole trick. Because the mediator is a weighted sum of
adstocked media with no saturation on that path, each channel's contribution to
it is separable, so the indirect revenue attributable to channel ``j`` is known
in closed form rather than estimated. This also matches what stage 2 of
Meridian's recipe assumes, since it sets the mediator's saturation to "none".

``theta_j`` is solved, not configured: it is chosen so channel ``j`` delivers
exactly ``indirect_share[j]`` of its own total ROI through the mediator. The
channel's direct coefficient is then back-solved against the remainder, which
keeps ``target_roi`` meaning the channel's TOTAL ROI.

Traps this enables
------------------
Pairing a mediator with an :class:`~meridian_simulator.config.MediatorConfig`
and an ``EndogenousVariableConfig`` in the same dataset is a sharp test: the
two series look almost identical, but conditioning on the endogenous one
destroys ROI estimates while conditioning on the mediator is required to
decompose them. Nothing in model fit distinguishes the two -- only knowing the
generative process does.
"""

from __future__ import annotations

import warnings

from typing import Optional

import numpy as np

from meridian_simulator.config import MediatorConfig
from meridian_simulator.utils import FLOAT_DTYPE, as_float


# Smallest value the emitted mediator series may take, as a fraction of
# `base`. Keeps a brand index strictly positive through the adstock warm-up
# without clipping (which would break linearity) -- see `solve_mediator`.
_POSITIVE_FLOOR_FRACTION = 0.05


def _dynamics_variance_share(measured, dynamics) -> float:
    """Share of the emitted series' WITHIN-GEO variance carried by non-media
    dynamics.

    Within-geo, because a geo main effect is absorbed by a geo intercept and so
    identifies nothing. This is the diagnostic that predicts whether a stage-2
    model can separate the mediated path from the direct one: at 0 the mediator
    is a deterministic function of media that also enters stage 2 directly.
    """
    import numpy as _np

    dyn = _np.asarray(dynamics, dtype=_np.float64)
    if not _np.any(dyn):
        return 0.0
    obs = _np.asarray(measured, dtype=_np.float64)
    dyn_w = dyn - dyn.mean(axis=1, keepdims=True)
    obs_w = obs - obs.mean(axis=1, keepdims=True)
    denom = float(_np.var(obs_w))
    if denom <= 0:
        return 0.0
    return float(_np.var(dyn_w) / denom)


def adstock_for_mediator(
    transformed_media: np.ndarray,   # (n_geos, n_times, n_ch)
    alpha: float,
    max_lag: int,
    n_times: int,
) -> np.ndarray:
    """Adstock (carryover only, no saturation) along the media->mediator path.

    Uses Meridian's own ``AdstockTransformer`` so the carryover kernel matches
    the one Meridian's stage-1 model assumes. ``alpha`` is shared across
    channels: the brand-building decay is a property of how memory works, not
    of the individual channel, and a per-channel version would add parameters
    without adding a research question anyone is asking yet.
    """
    if transformed_media.shape[-1] == 0:
        return np.zeros_like(transformed_media)

    # Meridian 2.0 moved these out of `model.transformers`; try the new home
    # first and fall back, so one import line is not a version gate.
    try:
        from meridian.model import adstock_hill  # type: ignore
    except ImportError:  # pragma: no cover - very old Meridian
        from meridian.model import transformers as adstock_hill  # type: ignore

    n_ch = transformed_media.shape[-1]
    alpha_vec = np.full((n_ch,), float(alpha), dtype=FLOAT_DTYPE)

    # Warm the adstock with pre-period media history.
    #
    # Without it the series ramps up over its first `max_lag` periods (measured:
    # a 13-lag, alpha=0.85 mediator climbs from ~19% to 100% of its steady level
    # across weeks 0-12). That ramp dominates the series' spread, so scaling the
    # mediator to a realistic brand-index variation would drive the early weeks
    # deeply negative -- a negative brand index is not something anyone should
    # be handed.
    #
    # The fix is the one Meridian itself uses: supply more media periods than
    # output periods. `AdstockTransformer` returns the LAST `n_times_output`
    # periods, so prefixing `max_lag` periods of history and asking for
    # `n_times` back yields a fully warmed series with the adstock kernel
    # completely intact -- no renormalisation, no clipping, no offset.
    #
    # The prefix repeats each geo-channel's own early-period mean, so the
    # history is consistent with the channel's actual activity level rather
    # than inventing a different one.
    media = as_float(transformed_media)
    if max_lag > 0:
        head = media[:, : min(max_lag, media.shape[1]), :]
        prefix = np.repeat(
            head.mean(axis=1, keepdims=True), max_lag, axis=1
        )
        media = np.concatenate([prefix, media], axis=1)

    tr = adstock_hill.AdstockTransformer(
        alpha=alpha_vec, max_lag=max_lag, n_times_output=n_times
    )
    return as_float(tr.forward(media))


def solve_mediator(
    cfg: MediatorConfig,
    paid_channel_names: list[str],
    transformed_paid: np.ndarray,    # (n_geos, n_times, n_paid)
    population_g: np.ndarray,        # (n_geos,)
    unit_value_gt: np.ndarray,       # (n_geos, n_times)
    cost_gtm: np.ndarray,            # (n_geos, n_times, n_paid)
    target_roi: list[Optional[float]],
    n_times: int,
    rng: np.random.Generator,
    baseline_demand_gt: Optional[np.ndarray] = None,  # (n_geos, n_times)
    multiplier_tj: Optional[np.ndarray] = None,       # (n_times, n_paid)
) -> dict:
    """Build the mediator series and the exact ROI decomposition.

    Returns a dict with the mediator series, the solved ``theta`` per channel,
    and per-channel indirect revenue and ROI. The caller is responsible for
    adding ``mediator_contribution_gt`` into the KPI and for reducing each
    channel's direct ROI target by its indirect share.

    The mediator's KPI coefficient is fixed at ``1 / index_scale`` so that
    ``index_scale`` changes only the units the series is reported in, never the
    causal structure: the contribution to KPI is ``signal``, whatever scale the
    emitted column uses.
    """
    n_geos = int(population_g.shape[0])
    n_paid = len(paid_channel_names)

    # --- Adstock the media -> mediator path --------------------------------
    adstocked = adstock_for_mediator(
        transformed_paid, cfg.alpha, cfg.max_lag, n_times
    )  # (n_geos, n_times, n_paid)

    # --- Time-varying brand->mediator coefficients (Meridian 2.3) ----------
    # A changepoint on a brand channel shifts that channel's coefficient in
    # EVERY model it appears in, stage 1 included: the brand-building effect
    # itself changes, not only the direct sales effect. So the multiplier is
    # applied here, to the adstocked path, BEFORE theta is solved and before
    # the kpi_lag shift. Two consequences, both deliberate:
    #   * the EMITTED index carries the shift, because the index is built from
    #     this same array -- a creative or media change that alters brand
    #     building is visible in the mediator, which is what makes the
    #     changepoint estimable in stage 1 at all;
    #   * theta is solved against the SHIFTED efficiency, so each channel's
    #     whole-window indirect revenue still hits its target exactly. The
    #     per-interval indirect ROI moves; the whole-window number does not.
    # When no brand channel has a changepoint this is a no-op and the static
    # path stays bit-identical.
    if multiplier_tj is not None:
        m_tj = np.asarray(multiplier_tj, dtype=np.float64)
        if m_tj.shape != (n_times, n_paid):
            raise ValueError(
                f"multiplier_tj has shape {m_tj.shape}, expected "
                f"{(n_times, n_paid)} (n_times, n_paid)."
            )
        adstocked = np.asarray(adstocked, dtype=np.float64) * m_tj[np.newaxis]

    # --- Solve theta_j to hit each channel's indirect revenue target -------
    # Channel j's indirect revenue, in KPI units, is
    #     theta_j * sum_{g,t} population_g * unit_value_gt * A_gtj
    # because the mediator enters the KPI per-capita equation linearly with
    # coefficient 1 (index_scale is absorbed, see docstring).
    weight_gt = as_float(population_g)[:, np.newaxis] * as_float(unit_value_gt)
    theta = np.zeros((n_paid,), dtype=np.float64)
    indirect_revenue = np.zeros((n_paid,), dtype=np.float64)
    spend = np.sum(np.asarray(cost_gtm, dtype=np.float64), axis=(0, 1))

    # The path that reaches the KPI may lag the path that is OBSERVED as the
    # index: brand equity builds first and sales follow. Efficiency (and so
    # theta, and so every ROI) is solved on the SHIFTED path, which keeps the
    # ROI decomposition exact; the emitted index uses the unshifted one, so it
    # leads the KPI by `kpi_lag` periods.
    kpi_lag = int(getattr(cfg, "kpi_lag", 0) or 0)
    if kpi_lag > 0:
        adstocked_kpi = np.empty_like(np.asarray(adstocked, dtype=np.float64))
        a64 = np.asarray(adstocked, dtype=np.float64)
        adstocked_kpi[:, kpi_lag:, :] = a64[:, :-kpi_lag, :]
        adstocked_kpi[:, :kpi_lag, :] = a64[:, :1, :]
    else:
        adstocked_kpi = np.asarray(adstocked, dtype=np.float64)

    for j, name in enumerate(paid_channel_names):
        share = float(cfg.indirect_share.get(name, 0.0))
        if share <= 0.0:
            continue
        roi_j = target_roi[j]
        if roi_j is None:
            # Guarded in SimulationConfig.__post_init__; repeated here because
            # this function is independently callable.
            raise ValueError(
                f"channel '{name}' has indirect_share={share} but no "
                f"target_roi; the split is a fraction of total ROI."
            )
        want_rev = float(share) * float(roi_j) * float(spend[j])
        efficiency = float(np.sum(weight_gt * adstocked_kpi[:, :, j]))
        if efficiency <= 0:
            raise ValueError(
                f"channel '{name}' has zero adstocked media on the mediator "
                f"path, so no indirect effect can be constructed. Check that "
                f"the channel has non-zero volume."
            )
        theta[j] = want_rev / efficiency
        indirect_revenue[j] = want_rev

    # --- Build the series ---------------------------------------------------
    # signal is the mediator's contribution to per-capita KPI.
    signal_gt = np.einsum("gtj,j->gt", adstocked_kpi, theta)
    # What the index REPORTS, which is the unshifted path. Identical to
    # signal_gt when kpi_lag is 0, which is the default.
    index_signal_gt = np.einsum(
        "gtj,j->gt", np.asarray(adstocked, dtype=np.float64), theta
    )

    # --- Resolve the reporting scale ----------------------------------------
    # index_scale only changes the units of the emitted column; the KPI
    # coefficient is 1/index_scale, so the product -- the causal contribution --
    # is invariant. That is what makes solving for it safe.
    # Resolve the post-warm-up window once: both the scale solve and the
    # media-share diagnostic below are defined on it.
    _warm = min(int(cfg.max_lag), index_signal_gt.shape[1] - 1)
    _steady = (index_signal_gt[:, _warm:] if _warm > 0
               else index_signal_gt)
    _sig_mean = float(np.mean(_steady))
    _sig_std = float(np.std(_steady))

    index_scale = float(cfg.index_scale)
    if getattr(cfg, "media_share_of_index", None) is not None:
        # Specify the design by the share of the emitted index level that is
        # media-driven. This is the coherent knob: `target_cv` fixes the
        # series' variation but leaves the implied media share as a derived
        # quantity that can exceed 1 (see the diagnostic below).
        if _sig_mean <= 0:
            raise ValueError(
                f"mediator '{cfg.name}': the media-driven signal has a "
                f"non-positive steady-state mean, so media_share_of_index "
                f"cannot be solved."
            )
        index_scale = (
            float(cfg.media_share_of_index) * float(cfg.base) / _sig_mean
        )
    elif cfg.target_cv is not None:
        # Measure variation on the POST-WARM-UP window only. Adstock ramps up
        # over its first `max_lag` periods (measured: a 13-lag, alpha=0.85
        # mediator climbs from ~19% to ~100% of its steady level across weeks
        # 0-12). Including that ramp in the spread would let it supply most of
        # the "variation", so the usable part of the series would come out far
        # flatter than requested -- measured 0.055 actual against 0.15 asked.
        sig_std = _sig_std
        cv = float(cfg.target_cv)
        if sig_std <= 0:
            raise ValueError(
                f"mediator '{cfg.name}': the media-driven signal has zero "
                f"variance, so target_cv cannot be met. Give at least one "
                f"channel a non-zero indirect_share."
            )

        # The emitted series centres the signal (see below), so its mean is
        # `base` exactly and the scale solves simply as:
        #     cv = s*std / base   =>   s = cv*base / std
        # with std taken on the steady-state window.
        index_scale = cv * float(cfg.base) / sig_std

    # The emitted series is centred on `base`. Subtracting the signal's mean is
    # an additive constant, which a model absorbs into its intercept, so it
    # changes neither the causal contribution (`mediator_contribution_gt`,
    # which stays uncentred) nor the ROI decomposition. Without centring, the
    # series' level would be `base + index_scale * mean(signal)` -- which for a
    # solved index_scale drifts far from `base` and makes a "brand index around
    # 100" land at 300+.
    # Centre on the steady-state mean so `base` is the level the series settles
    # at, rather than an average dragged down by the warm-up ramp.
    _centre = _sig_mean
    measured = float(cfg.base) + index_scale * (index_signal_gt - _centre)

    # --- Coherence diagnostic ----------------------------------------------
    # How much of the emitted index's LEVEL is media-driven:
    #
    #     media_share = index_scale * mean(signal) / base
    #                 = target_cv / CV(signal)      [when solved from target_cv]
    #
    # Note what that identity means: the share does not depend on `base` at
    # all. Asking for a realistic-looking index (target_cv ~ 0.15-0.25) when
    # the media-driven signal is itself smooth (CV ~ 0.13) forces a share
    # ABOVE 1 -- i.e. a negative non-media baseline, which says media drives
    # more than the whole index. The emitted series still looks plausible, so
    # nothing downstream complains, but a stage-1 model is then asked to
    # recover a media contribution its prior deems impossible, and the
    # two-stage indirect effect collapses toward zero. Measured: share 1.42
    # recovered 4.3% of the true indirect effect.
    media_share_of_index = (
        index_scale * _sig_mean / float(cfg.base)
        if float(cfg.base) != 0.0
        else float("inf")
    )
    if media_share_of_index >= 1.0:
        warnings.warn(
            f"mediator '{cfg.name}': media drives "
            f"{media_share_of_index:.1%} of the emitted index level, which "
            f"implies a NEGATIVE non-media baseline of "
            f"{float(cfg.base) - index_scale * _sig_mean:.1f}. The emitted "
            f"series looks plausible, but a two-stage model cannot recover "
            f"this indirect effect: stage 1 is being asked to attribute more "
            f"than the whole index to media. Either set "
            f"media_share_of_index (<1) instead of target_cv, or lower "
            f"target_cv to at most "
            f"{(_sig_std / _sig_mean):.4f} * (desired share).",
            UserWarning,
            stacklevel=2,
        )

    # The adstock warm-up ramp can drive early periods below zero once the
    # series is scaled up to the requested variation, and a negative brand
    # index is not something a modeller would ever be handed. Shift the whole
    # series up so it stays strictly positive.
    #
    # A constant offset is the right instrument here: a model absorbs it into
    # its intercept, so it changes neither `mediator_contribution_gt` nor the
    # ROI decomposition. The alternative -- renormalising adstock to remove the
    # ramp -- would make the series no longer match the adstock kernel that
    # Meridian's own stage-1 model assumes, trading fidelity for cosmetics.
    # Clipping would be worse still: it would make the observed series a
    # nonlinear function of the true signal.
    # --- Non-media dynamics -------------------------------------------------
    # Real branded-search volume carries seasonality, category demand and
    # competitive shocks that no media plan explains. Without them the emitted
    # index is a deterministic function of the same adstocked media that also
    # enters stage 2 as direct channels, and stage 2 cannot separate the
    # mediated path from the direct one -- the indirect effect collapses toward
    # zero regardless of how clean the mediator is (measured: 1.5% of truth
    # recovered, flat across a 7x sweep of the stage-1 prior).
    #
    # These dynamics enter the EMITTED series only. `mediator_contribution_gt`
    # stays the media-driven signal alone, so the ROI ground truth and the
    # indirect decomposition are untouched: this adds variation a model can
    # use, not causal effect it must attribute.
    dynamics_gt = np.zeros_like(measured)
    baseline_dynamics_cv = float(getattr(cfg, "baseline_dynamics_cv", 0.0) or 0.0)
    if baseline_dynamics_cv > 0:
        n_geos, n_times = measured.shape
        seasonal_share = float(getattr(cfg, "baseline_seasonal_share", 0.5))
        rho = float(getattr(cfg, "baseline_ar_rho", 0.7))

        # Shared annual cycle. Weekly data is the simulator's unit, so a
        # 52-period year; a random phase keeps the peak from always landing in
        # the same calendar week across seeds.
        phase = rng.uniform(0.0, 2.0 * np.pi)
        t = np.arange(n_times, dtype=np.float64)
        seasonal = np.sin(2.0 * np.pi * t / 52.0 + phase)
        seasonal = seasonal / max(np.std(seasonal), 1e-12)
        seasonal_gt = np.broadcast_to(seasonal, (n_geos, n_times)).copy()

        # Geo-specific AR(1) shocks: persistent enough to look like real demand
        # swings rather than measurement noise, and independent across geos so
        # they supply within-geo variation the spline baseline cannot absorb.
        innov = rng.normal(0.0, 1.0, size=(n_geos, n_times))
        ar_gt = np.zeros((n_geos, n_times), dtype=np.float64)
        ar_gt[:, 0] = innov[:, 0] / np.sqrt(max(1.0 - rho * rho, 1e-12))
        for i in range(1, n_times):
            ar_gt[:, i] = rho * ar_gt[:, i - 1] + innov[:, i]
        ar_gt = ar_gt / max(float(np.std(ar_gt)), 1e-12)

        # Mix on VARIANCE, so seasonal_share is the share of the dynamics'
        # variance the annual cycle carries.
        mixed = (
            np.sqrt(seasonal_share) * seasonal_gt
            + np.sqrt(1.0 - seasonal_share) * ar_gt
        )
        mixed = mixed - np.mean(mixed)
        mixed = mixed / max(float(np.std(mixed)), 1e-12)
        dynamics_gt = baseline_dynamics_cv * float(cfg.base) * mixed
        measured = measured + dynamics_gt

    # --- Contamination of the OBSERVED index --------------------------------
    # Everything here changes what a modeller SEES and nothing about what is
    # true: `signal_gt` (and therefore every ROI in ground truth) is already
    # fixed above. That separation is the point -- it lets a study vary
    # mediator quality while holding the causal structure exactly constant.
    #
    # Three sources, because "the GQV is noisy" conflates three different
    # causal structures that bias a two-stage model in three directions:
    #   demand      -> backdoor, biases the indirect path UP
    #   performance -> exclusion violation, double-counts upper funnel
    #   noise       -> classical measurement error, attenuates toward zero
    def _within_geo_sd(a):
        return float(np.std(a - a.mean(axis=1, keepdims=True)))

    scale_ref = _within_geo_sd(index_scale * index_signal_gt)
    if scale_ref <= 0:
        scale_ref = max(abs(float(cfg.base)) * 1e-3, 1e-9)

    def _standardised(a):
        """Zero-mean, unit within-geo sd, so each term's size is its weight."""
        a = a - a.mean(axis=1, keepdims=True)
        sd = _within_geo_sd(a)
        return a / sd if sd > 0 else a

    contamination_gt = np.zeros_like(measured)
    realised = {}

    w_demand = float(getattr(cfg, "demand_contamination", 0.0) or 0.0)
    demand_gt = np.zeros_like(measured)
    if w_demand > 0:
        if baseline_demand_gt is None:
            raise ValueError(
                f"mediator '{cfg.name}': demand_contamination > 0 requires "
                f"baseline_demand_gt, which the simulator supplies. This "
                f"term models navigational and support queries that scale "
                f"with the existing customer base."
            )
        # Drive this from the GEO-SPECIFIC part of baseline demand, not the
        # raw level. Stage 2 fits a shared time spline, so any demand
        # contamination common to every geo is absorbed by it and is close to
        # harmless. What opens the backdoor is demand that moves differently
        # by market, because that is what survives alongside the mediator.
        # Measured: driving this from the raw level instead left the observable
        # trailing-KPI test completely flat (partial R^2 0.0003 at every
        # quality level), because the spline had already removed it.
        _b = np.asarray(baseline_demand_gt, dtype=np.float64)
        if _b.shape[0] < 2:
            warnings.warn(
                f"mediator '{cfg.name}': demand_contamination has no effect "
                f"on a single-geo (national) model. The contaminant is built "
                f"from the GEO-SPECIFIC part of baseline demand, which is "
                f"identically zero when there is one geo. Use a geo model to "
                f"study the demand backdoor, or set measurement_noise "
                f"instead.",
                UserWarning,
                stacklevel=2,
            )
        _geo_specific = _b - _b.mean(axis=0, keepdims=True)
        # ACCUMULATE it. Navigational and support query volume tracks the
        # customer base, which is a stock built up over months, not this
        # week's demand shock. Without this the contaminant inherits the
        # baseline's white-noise geo-specific component and no trailing test
        # can see it (measured: partial R^2 0.0000-0.0007 at every quality
        # level, i.e. a dead test).
        _win = max(int(cfg.max_lag), 1)
        _acc = np.empty_like(_geo_specific)
        _csum = np.cumsum(_geo_specific, axis=1)
        for _t in range(_geo_specific.shape[1]):
            _lo = max(_t - _win + 1, 0)
            _acc[:, _t] = (
                _csum[:, _t] - (_csum[:, _lo - 1] if _lo > 0 else 0.0)
            ) / (_t - _lo + 1)
        demand_gt = w_demand * scale_ref * _standardised(_acc)
        contamination_gt = contamination_gt + demand_gt

    w_perf = float(getattr(cfg, "performance_media_contamination", 0.0) or 0.0)
    perf_gt = np.zeros_like(measured)
    if w_perf > 0:
        # Channels with no indirect path: real brand-search / performance ads
        # that generate branded queries without moving brand equity.
        perf_idx = [
            i for i, n in enumerate(paid_channel_names)
            if float(cfg.indirect_share.get(n, 0.0)) <= 0.0
        ]
        if perf_idx:
            raw = adstocked[:, :, perf_idx].sum(axis=-1)
            perf_gt = w_perf * scale_ref * _standardised(raw)
            contamination_gt = contamination_gt + perf_gt

    w_noise = float(getattr(cfg, "measurement_noise", 0.0) or 0.0)
    noise_gt = np.zeros_like(measured)
    if w_noise > 0:
        noise_gt = w_noise * scale_ref * _standardised(
            rng.normal(0.0, 1.0, size=measured.shape)
        )
        contamination_gt = contamination_gt + noise_gt

    measured = measured + contamination_gt

    # Realised within-geo variance shares of the FINAL emitted series. These
    # are what the quality battery is checked against.
    _tot = _within_geo_sd(measured) ** 2
    for _k, _v in (("demand", demand_gt), ("performance_media", perf_gt),
                   ("measurement_noise", noise_gt)):
        realised[_k] = (
            float(_within_geo_sd(_v) ** 2 / _tot) if _tot > 0 else 0.0
        )
    realised["brand_signal"] = (
        float(_within_geo_sd(index_scale * index_signal_gt) ** 2 / _tot)
        if _tot > 0 else 0.0
    )

    level_offset = 0.0
    floor = _POSITIVE_FLOOR_FRACTION * abs(float(cfg.base))
    observed_min = float(np.min(measured))
    if observed_min < floor:
        level_offset = floor - observed_min
        measured = measured + level_offset
    if cfg.noise_pct > 0:
        measured = measured * (
            1.0 + rng.normal(0.0, cfg.noise_pct, size=measured.shape)
        )

    indirect_roi = np.where(
        spend > 0, indirect_revenue / np.maximum(spend, 1e-9), 0.0
    )

    return {
        # The emitted (observable) series, with noise and offset applied.
        "mediator_gt": as_float(measured),
        # The noiseless causal contribution to per-capita KPI. Ground truth is
        # computed from this, because it is what a model is trying to recover.
        "mediator_contribution_gt": as_float(signal_gt),
        "mediator_coefficient": 1.0 / index_scale,
        "index_scale": index_scale,
        # Share of the emitted index LEVEL that is media-driven. >= 1 means a
        # negative non-media baseline and an unrecoverable indirect effect.
        "media_share_of_index": float(media_share_of_index),
        # Non-media dynamics actually realised in the emitted series, as a
        # CV of `base`, and the share of the emitted series' within-geo
        # variance they carry. The latter is the quantity that governs whether
        # stage 2 can identify the mediator's coefficient.
        # Contamination of the OBSERVED series. `*_weight` is what was asked
        # for (a multiple of the brand signal's within-geo sd);
        # `variance_share` is what the emitted series actually carries.
        "quality": (None if getattr(cfg, "quality", None) is None
                    else float(cfg.quality)),
        "demand_contamination": w_demand,
        "performance_media_contamination": w_perf,
        "measurement_noise": w_noise,
        "contamination_variance_share": realised,
        "contamination_gt": as_float(contamination_gt),
        "demand_contamination_gt": as_float(demand_gt),
        "baseline_dynamics_cv": baseline_dynamics_cv,
        "baseline_dynamics_variance_share": float(
            _dynamics_variance_share(measured, dynamics_gt)
        ),
        # Constant added to keep the emitted series positive through the
        # adstock warm-up; absorbed by a model's intercept.
        "level_offset": level_offset,
        "kpi_lag": kpi_lag,
        "warmup_periods": int(
            min(int(cfg.max_lag), signal_gt.shape[1] - 1)
        ),
        "theta": theta.copy(),
        "multiplier_tj": (
            None if multiplier_tj is None
            else np.asarray(multiplier_tj, dtype=np.float64).copy()
        ),
        "indirect_revenue": indirect_revenue.copy(),
        "indirect_roi": np.asarray(indirect_roi, dtype=np.float64),
        "adstocked_mediator_path": as_float(adstocked),
        "indirect_share": [
            float(cfg.indirect_share.get(n, 0.0)) for n in paid_channel_names
        ],
    }


def direct_roi_targets(
    cfg: Optional[MediatorConfig],
    paid_channel_names: list[str],
    target_roi: list[Optional[float]],
) -> list[Optional[float]]:
    """Reduce each channel's ROI target by the share routed via the mediator.

    With a mediator present, ``target_roi`` is the channel's TOTAL ROI, so the
    direct coefficient must be solved against ``(1 - indirect_share)`` of it.
    Without a mediator the targets pass through unchanged, which is what keeps
    every existing config behaving exactly as before.
    """
    if cfg is None:
        return list(target_roi)
    out: list[Optional[float]] = []
    for name, roi in zip(paid_channel_names, target_roi):
        share = float(cfg.indirect_share.get(name, 0.0))
        out.append(None if roi is None else float(roi) * (1.0 - share))
    return out
