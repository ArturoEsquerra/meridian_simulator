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

from typing import Optional

import numpy as np

from meridian_simulator.config import MediatorConfig
from meridian_simulator.utils import FLOAT_DTYPE, as_float


# Smallest value the emitted mediator series may take, as a fraction of
# `base`. Keeps a brand index strictly positive through the adstock warm-up
# without clipping (which would break linearity) -- see `solve_mediator`.
_POSITIVE_FLOOR_FRACTION = 0.05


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

    # --- Solve theta_j to hit each channel's indirect revenue target -------
    # Channel j's indirect revenue, in KPI units, is
    #     theta_j * sum_{g,t} population_g * unit_value_gt * A_gtj
    # because the mediator enters the KPI per-capita equation linearly with
    # coefficient 1 (index_scale is absorbed, see docstring).
    weight_gt = as_float(population_g)[:, np.newaxis] * as_float(unit_value_gt)
    theta = np.zeros((n_paid,), dtype=np.float64)
    indirect_revenue = np.zeros((n_paid,), dtype=np.float64)
    spend = np.sum(np.asarray(cost_gtm, dtype=np.float64), axis=(0, 1))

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
        efficiency = float(np.sum(weight_gt * adstocked[:, :, j]))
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
    signal_gt = np.einsum(
        "gtj,j->gt", np.asarray(adstocked, dtype=np.float64), theta
    )

    # --- Resolve the reporting scale ----------------------------------------
    # index_scale only changes the units of the emitted column; the KPI
    # coefficient is 1/index_scale, so the product -- the causal contribution --
    # is invariant. That is what makes solving for it safe.
    index_scale = float(cfg.index_scale)
    if cfg.target_cv is not None:
        # Measure variation on the POST-WARM-UP window only. Adstock ramps up
        # over its first `max_lag` periods (measured: a 13-lag, alpha=0.85
        # mediator climbs from ~19% to ~100% of its steady level across weeks
        # 0-12). Including that ramp in the spread would let it supply most of
        # the "variation", so the usable part of the series would come out far
        # flatter than requested -- measured 0.055 actual against 0.15 asked.
        warmup = min(int(cfg.max_lag), signal_gt.shape[1] - 1)
        steady = signal_gt[:, warmup:] if warmup > 0 else signal_gt
        sig_std = float(np.std(steady))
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
    _warm = min(int(cfg.max_lag), signal_gt.shape[1] - 1)
    _centre = float(np.mean(signal_gt[:, _warm:] if _warm > 0 else signal_gt))
    measured = float(cfg.base) + index_scale * (signal_gt - _centre)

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
        # Constant added to keep the emitted series positive through the
        # adstock warm-up; absorbed by a model's intercept.
        "level_offset": level_offset,
        "warmup_periods": int(min(int(cfg.max_lag), signal_gt.shape[1] - 1)),
        "theta": theta.copy(),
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
