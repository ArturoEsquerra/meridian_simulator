"""Time-varying media effects, mirroring Meridian 2.3's changepoints.

A paid channel may have **changepoints**: periods at which its media effect
changes. The changepoints split the window into intervals, and the channel's
coefficient is constant inside each interval. Meridian 2.3 writes it as

    beta_gt = exp(beta + eta * beta_g_dev + zeta * varphi_k)   (log-normal)
    beta_gt =     beta + eta * beta_g_dev + zeta * varphi_k    (normal)

for the interval ``k`` containing ``t``, with ``varphi_k ~ Normal(0, 1)``
*shared across geos* -- so a changepoint moves every geo's coefficient by the
same proportion (log-normal) or the same amount (normal). Verified against
``meridian/model/changepoints.py`` and ``meridian/model/equations.py`` in
2.3.0: ``time_varying_coefficients`` multiplies ``beta_gx`` by
``exp(zeta * phi)``, and the coefficient multiplies the media **after** adstock
and Hill, not before.

This module takes the multiplier ``exp(zeta * varphi_k)`` **directly**, as
``MediaChannelConfig.interval_multipliers``, rather than drawing ``zeta`` and
``varphi``. A validation simulator needs the truth to be exact and chosen, not
sampled: ``interval_multipliers[k] / interval_multipliers[0]`` is then exactly
the *coefficient shift* that Meridian's own docs tell you to read off the
posterior, so a recovery test has something unambiguous to be scored against.

Three design decisions worth knowing, each taken to match Meridian rather than
to be convenient:

1. **The step function is piecewise constant.** Meridian's math page states it
   does not model smooth time-varying coefficients. We do not interpolate.
2. **``target_roi`` stays the WHOLE-WINDOW ROI.** Meridian puts the treatment
   prior on the whole training window and back-solves ``beta`` so the total
   incremental outcome matches, including the time effect
   (``_calculate_time_varying_beta_x``). We solve the identical equation, so a
   simulated channel's ``target_roi`` means the same thing with changepoints as
   without. The per-interval ROI then falls out and is reported separately.
3. **``target_roi`` targets the EXPECTED whole-window ROI, not the realised
   one.** This is the pre-existing contract, unchanged: ``beta_m`` is solved so
   that ``E[ROI] == target_roi`` under ``beta_gm ~ LogNormal(beta_m, eta)``, and
   the realised ROI differs by the draw of ``beta_gm_dev``. Changepoints
   interact with that gap, because an interval multiplier reweights which
   periods dominate the spend-weighted average while ``beta_gm`` varies by geo.
   Measured on a 12-geo RF channel: at ``beta_rf_std=0`` the realised ROI is the
   target to 4e-7 and completely invariant to the multiplier; at
   ``beta_rf_std=0.1`` it moves 3.5e-4 at a 1.5x shift and 5.8e-4 at 2.0x. The
   solver is therefore exact, and the drift is geo heterogeneity rather than a
   defect -- but do not assert bit-equality of realised ROI across multipliers.
4. **Lagged media is evaluated at the coefficient of the period it lands in**,
   because the coefficient multiplies the already-adstocked media. Meridian
   documents this as exact when the change acts at outcome time and an
   approximation when it affects only media execution, with the overlap
   confined to ``max_lag`` periods after each changepoint. We inherit both the
   behaviour and the caveat.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .utils import as_float  # noqa: F401  (kept for callers)

__all__ = [
    "resolve_interval_starts",
    "build_interval_multipliers",
    "coefficient_shifts",
    "roi_by_interval",
    "any_changepoints",
    "posterior_coefficient_shift",
    "score_changepoint_recovery",
]


def any_changepoints(channel_cfgs: Sequence) -> bool:
    """True if any config in ``channel_cfgs`` declares changepoints.

    Used to keep the static code path byte-for-byte unchanged when nothing
    needs the time-varying one -- which is what keeps the golden masters exact.
    """
    return any(
        getattr(c, "changepoints", None) for c in channel_cfgs
    )


def resolve_interval_starts(
    cfg,
    n_times: int,
    time_names: Optional[Sequence] = None,
) -> list[int]:
    """Resolve one channel's changepoints to interval start indices.

    Returns ``[0, *changepoint_indices]``, strictly increasing, which is the
    layout ``meridian.model.changepoints.interval_weights`` requires.

    Args:
        cfg: a channel config with ``changepoints`` and ``interval_multipliers``.
        n_times: number of simulated periods.
        time_names: the simulation's time coordinates, needed only to resolve
            date-string changepoints. Compared as strings.

    Raises:
        ValueError: on an unresolvable date, an out-of-range or duplicate
            index, a changepoint at period 0, or a multiplier list of the
            wrong length. Meridian raises on the same conditions.
    """
    cps = getattr(cfg, "changepoints", None)
    if not cps:
        return [0]

    labels = [str(t) for t in time_names] if time_names is not None else None
    idx: list[int] = []
    for cp in cps:
        if isinstance(cp, (int, np.integer)) and not isinstance(cp, bool):
            idx.append(int(cp))
            continue
        key = str(cp)
        if labels is None:
            raise ValueError(
                f"channel {getattr(cfg, 'name', '?')!r}: changepoint {cp!r} is "
                "a date, but this simulation has no date coordinates to "
                "resolve it against. Use integer period indices, or give the "
                "config a date_range."
            )
        if key not in labels:
            raise ValueError(
                f"channel {getattr(cfg, 'name', '?')!r}: changepoint {cp!r} is "
                "not one of the simulation's time coordinates. Meridian "
                "requires changepoint dates to match a modelling period "
                f"exactly; the nearest available are "
                f"{labels[:2]} ... {labels[-2:]}."
            )
        idx.append(labels.index(key))

    name = getattr(cfg, "name", "?")
    if any(i == 0 for i in idx):
        raise ValueError(
            f"channel {name!r}: period 0 cannot be a changepoint. Interval 0 "
            "starts there implicitly, exactly as in Meridian, so listing it "
            "would create an empty interval."
        )
    if any(i < 0 or i >= n_times for i in idx):
        raise ValueError(
            f"channel {name!r}: changepoint index out of range for "
            f"n_times={n_times}: {sorted(idx)}."
        )
    if len(set(idx)) != len(idx):
        raise ValueError(f"channel {name!r}: duplicate changepoints {sorted(idx)}.")

    starts = [0, *sorted(idx)]
    mults = getattr(cfg, "interval_multipliers", None)
    if mults is None:
        raise ValueError(
            f"channel {name!r} sets changepoints but no interval_multipliers. "
            "The simulator needs the TRUE effect of each interval: pass a list "
            f"of {len(starts)} multipliers, e.g. "
            f"{[1.0] + [1.5] * (len(starts) - 1)}."
        )
    if len(mults) != len(starts):
        raise ValueError(
            f"channel {name!r}: interval_multipliers has {len(mults)} entries "
            f"but {len(idx)} changepoint(s) create {len(starts)} intervals."
        )
    if any(float(m) <= 0.0 for m in mults):
        raise ValueError(
            f"channel {name!r}: interval_multipliers must all be positive "
            "(they are exp(zeta * varphi) in Meridian's log-normal "
            f"parameterisation); got {list(mults)}."
        )
    return starts


def build_interval_multipliers(
    channel_cfgs: Sequence,
    n_times: int,
    time_names: Optional[Sequence] = None,
) -> tuple[np.ndarray, list[list[int]]]:
    """Per-period effect multiplier for every channel.

    Returns:
        ``(multiplier_tm, interval_starts)`` where ``multiplier_tm`` has shape
        ``(n_times, n_channels)`` and is exactly 1.0 for channels without
        changepoints, and ``interval_starts[i]`` lists channel ``i``'s interval
        start indices.
    """
    n = len(channel_cfgs)
    # float64 deliberately, not the package's FLOAT_DTYPE: this array only ever
    # feeds the time-varying path, so it cannot affect existing simulations, and
    # float32 would round a multiplier like 1.6 to 1.600000023841858 and leak
    # that error into the back-solved ROI.
    mult = np.ones((n_times, n), dtype=np.float64)
    starts_all: list[list[int]] = []
    for i, cfg in enumerate(channel_cfgs):
        starts = resolve_interval_starts(cfg, n_times, time_names)
        starts_all.append(starts)
        if len(starts) == 1:
            continue
        mults = [float(m) for m in cfg.interval_multipliers]
        ends = [*starts[1:], n_times]
        for k, (lo, hi) in enumerate(zip(starts, ends)):
            mult[lo:hi, i] = mults[k]
    return mult, starts_all


def coefficient_shifts(channel_cfgs: Sequence) -> list[Optional[list[float]]]:
    """The TRUE coefficient shift of each interval against interval 0.

    This is the ground-truth counterpart of the diagnostic Meridian's docs
    describe as ``exp(zeta * (varphi[k] - varphi[0]))``. ``None`` for a channel
    with no changepoints, since a static channel has no shift to recover.
    """
    out: list[Optional[list[float]]] = []
    for cfg in channel_cfgs:
        if not getattr(cfg, "changepoints", None):
            out.append(None)
            continue
        m = [float(x) for x in cfg.interval_multipliers]
        out.append([x / m[0] for x in m])
    return out


def roi_by_interval(
    *,
    p_g: np.ndarray,
    unit_value: np.ndarray,
    media_transformed: np.ndarray,
    beta_gm: np.ndarray,
    multiplier_tm: np.ndarray,
    cost_gtm: np.ndarray,
    interval_starts: Sequence[Sequence[int]],
    n_times: int,
) -> list[Optional[list[float]]]:
    """Realised ROI within each interval, per channel.

    Defined as Meridian defines it: an interval's total incremental outcome
    divided by its total spend, over all geos and all periods in the interval.
    An interval with zero spend gets ``None`` -- Meridian leaves it blank.
    """
    out: list[Optional[list[float]]] = []
    for i, starts in enumerate(interval_starts):
        if len(starts) == 1:
            out.append(None)
            continue
        ends = [*starts[1:], n_times]
        vals: list[Optional[float]] = []
        for lo, hi in zip(starts, ends):
            contrib = float(np.sum(
                p_g[:, np.newaxis]
                * unit_value[:, lo:hi]
                * media_transformed[:, lo:hi, i]
                * beta_gm[:, i][:, np.newaxis]
                * multiplier_tm[lo:hi, i][np.newaxis, :]
            ))
            spend = float(np.sum(cost_gtm[:, lo:hi, i]))
            vals.append(contrib / spend if spend > 0 else None)
        out.append(vals)
    return out


# ---------------------------------------------------------------------------
# Scoring a fitted Meridian 2.3 model against the simulated truth
# ---------------------------------------------------------------------------


def posterior_coefficient_shift(
    mmm,
    channel: str,
    *,
    interval: int = 1,
    reference: int = 0,
    channel_type: str = "media",
) -> np.ndarray:
    """Posterior draws of a channel's coefficient shift, from a fitted model.

    This is the diagnostic Meridian's documentation tells you to read, computed
    the way its own example computes it:
    ``exp(zeta * (varphi[interval] - varphi[reference]))`` for log-normal
    effects. There is no Meridian function for it -- the docs show manual numpy
    over ``inference_data.posterior`` -- so this wraps that.

    Two traps the docs call out, both of which this honours:

    * **Read the shift, not ``varphi``.** The model can fit "no change" by
      shrinking ``zeta`` toward zero, which leaves ``varphi`` only weakly
      constrained near its standard-normal prior. A wide ``varphi`` posterior
      therefore means nothing on its own.
    * **Ignore padding.** ``varphi`` is padded to the maximum interval count
      across channels, and the padded entries are unused standard-normal draws.
      Asking for an interval this channel does not have would silently return
      noise, so that raises instead.

    Args:
        mmm: a fitted ``meridian.model.model.Meridian`` with changepoints.
        channel: the channel name, as Meridian knows it.
        interval: interval index to compare, 1-based in the sense that interval
            0 is the first one.
        reference: the interval to compare against, normally 0.
        channel_type: ``"media"`` or ``"rf"``.

    Returns:
        A flat array of posterior draws of the shift.

    Raises:
        ValueError: if the model has no changepoints, the channel has none, or
            ``interval`` is beyond this channel's own interval count.
    """
    if channel_type not in ("media", "rf"):
        raise ValueError(f"channel_type must be 'media' or 'rf', got {channel_type!r}")
    suffix = "m" if channel_type == "media" else "rf"
    dim = f"changepoint_{'media' if channel_type == 'media' else 'rf'}_channel"
    post = mmm.inference_data.posterior
    if f"zeta_{suffix}" not in post:
        raise ValueError(
            "this model has no changepoints: its posterior carries no "
            f"'zeta_{suffix}'. Fit with ModelSpec(changepoints={{...}})."
        )
    names = [str(v) for v in post[dim].values]
    if channel not in names:
        raise ValueError(
            f"channel {channel!r} has no changepoints in this model; channels "
            f"with changepoints are {names}."
        )
    spec_cp = getattr(mmm.model_spec, "changepoints", None) or {}
    n_intervals = len(spec_cp.get(channel, [])) + 1
    if not 0 <= interval < n_intervals or not 0 <= reference < n_intervals:
        raise ValueError(
            f"channel {channel!r} has {n_intervals} interval(s), so indices "
            f"{interval} and {reference} are not both valid. Higher indices "
            "exist in the padded tensor but hold unused prior draws."
        )
    zeta = post[f"zeta_{suffix}"].sel(**{dim: channel})
    varphi = post[f"varphi_{suffix}"].sel(**{dim: channel})
    shift = np.exp(
        np.asarray(zeta)
        * (
            np.asarray(varphi.sel(changepoint_interval=interval))
            - np.asarray(varphi.sel(changepoint_interval=reference))
        )
    )
    return np.asarray(shift).ravel()


def score_changepoint_recovery(
    result,
    mmm,
    *,
    ci: tuple = (5, 95),
) -> dict:
    """Score a fitted Meridian 2.3 model's coefficient shifts against truth.

    Pairs every changepoint channel in the simulation with the same channel in
    the fitted model and compares the recovered shift to the one the simulator
    actually used.

    Args:
        result: a ``SimulationResult`` whose config declared changepoints.
        mmm: a fitted ``Meridian`` model with matching ``changepoints``.
        ci: the credible-interval percentiles to report.

    Returns:
        ``{channel: {interval: {...}}}``, each leaf holding ``true_shift``,
        ``est_mean``, ``est_median``, ``ci_low``, ``ci_high``, ``covered`` and
        ``error_pct``.

    Raises:
        ValueError: if the simulation declared no changepoints.
    """
    gt = result.ground_truth.get("changepoints")
    if not gt or not gt.get("has_changepoints"):
        raise ValueError(
            "this simulation has no changepoints; nothing to score. Set "
            "MediaChannelConfig(changepoints=..., interval_multipliers=...)."
        )
    rf_names = set(getattr(result, "rf_channel_names", []) or [])
    out: dict = {}
    for name, shifts in zip(gt["channel_names"], gt["coefficient_shift"]):
        if shifts is None:
            continue
        kind = "rf" if name in rf_names else "media"
        per_interval: dict = {}
        for k in range(1, len(shifts)):
            draws = posterior_coefficient_shift(
                mmm, name, interval=k, channel_type=kind
            )
            lo, hi = (float(np.percentile(draws, p)) for p in ci)
            true_k = float(shifts[k])
            per_interval[k] = {
                "true_shift": true_k,
                "est_mean": float(draws.mean()),
                "est_median": float(np.median(draws)),
                "ci_low": lo,
                "ci_high": hi,
                "covered": bool(lo <= true_k <= hi),
                "error_pct": float(100.0 * (draws.mean() / true_k - 1.0)),
            }
        out[name] = per_interval
    return out


# ---------------------------------------------------------------------------
# Changepoint identifiability screen
# ---------------------------------------------------------------------------
#
# Measured motivation. The recovery table in
# ``docs/time-varying-media-effects.md`` reports -0.2% to +2.4% error for
# shifts 0.6-2.0. That is a property of the DESIGN it was measured on, not of
# changepoint estimation. On a different design -- same shift (1.6), same date,
# same seed, same geo count -- MCMC returned 1.112 [1.025, 1.202] with max
# R-hat 1.015 and every ROI covered. Nothing in the fit output warned that the
# shift was unrecoverable.
#
# This screen is the cheap pre-flight check. It refits the shift by OLS on the
# simulated KPI using the TRUE transformed media, which is the best case the
# sampler could ever face: perfect knowledge of adstock and Hill, and (with
# ``kpi_noise_pct=0.0``, the default) no observation noise. If the shift does
# not come back here, it will not come back from MCMC.
#
# *** EXPERIMENTAL -- DO NOT USE AS A GATE. ***
#
# RETRACTED, 21 December 2026. This screen was previously described as
# "validated against MCMC at three designs". That claim is withdrawn. On the
# shipped example ``time_varying_changepoint.json`` the screen returned
# "NOT IDENTIFIED" with a surrogate shift of 2.063, while a full MCMC fit of
# the same data recovered **1.547 [1.433, 1.675]**, covering the true 1.600
# with max R-hat 1.023. That is a false positive on a design that works.
#
# Ablation located the trigger and it is not noise or population: adding a
# THIRD media channel flips the surrogate from 1.721 to 0.981 on otherwise
# identical data (4 channels gives 1.282, so it is not even monotone in channel
# count). Giving each geo its own coefficient, matching the true model, does not
# fix it (0.968). The earlier "validated failure" case also had three channels,
# so that success was confounded with channel count.
#
# The screen is therefore only known to behave on TWO-channel designs, and no
# boundary has been characterised. Read ``surrogate_shift`` as a weak
# diagnostic, corroborate anything it says with an actual fit, and never block
# on it. Do NOT read the summary statistics as a verdict either:
#
#   * ``free_variation_share`` is NOT a sufficient statistic. Two designs
#     matched at ~16% behaved completely differently (surrogate 1.721 against
#     0.581), and one design recovered at 9.9% while another failed at 12.4%.
#     It is reported for diagnosis, never as a pass/fail.
#   * ``cluster_t`` is NOT trustworthy here. The surrogate runs on a noiseless
#     KPI, so its residual is not estimation error -- it is whatever the
#     regressor basis fails to span. The t ranged -1.9 to +4.0 with no clean
#     correspondence to the recovered shift.
#
# The diagnostic that actually localised the failure was ``beta_main_error_pct``
# together with ``x_relative_variation``: the design that failed had its MAIN
# coefficient off by +122% because the channel's transformed media sat at 0.74
# with a max of 0.97, pressed against the Hill ceiling where it barely moves
# (relative variation 0.195 against the working design's 0.370). A near-constant
# regressor times a step indicator is close to the step itself, so the main
# effect and the shift trade off freely. A large ``beta_main_error_pct`` means
# the channel's coefficient is not identified at all, and the shift cannot be.


def _knot_basis(n_times: int, n_knots):
    """Meridian's knot basis: piecewise-linear interpolation between knots.

    ``n_knots=None`` (or >= ``n_times``) gives time dummies, the most flexible
    absorber. One column is dropped against the geo intercepts.
    """
    import numpy as np

    if n_knots is None or n_knots >= n_times:
        return np.eye(n_times)[:, 1:]
    kn = np.linspace(0, n_times - 1, n_knots)
    basis = np.zeros((n_times, n_knots))
    for t in range(n_times):
        j = min(max(int(np.searchsorted(kn, t, side="right")) - 1, 0), n_knots - 2)
        w = (t - kn[j]) / (kn[j + 1] - kn[j])
        basis[t, j] = 1.0 - w
        basis[t, j + 1] = w
    return basis[:, 1:]


def _true_transformed_media(result):
    """Rebuild the transformed media exactly as the simulator produced it.

    Two scaling traps, both of which silently produce a plausible-looking but
    wrong answer:
      * the KPI is assembled PER CAPITA and then multiplied by population;
      * ``ground_truth['beta_gtm']`` is stored divided by ``kpi_std``.
    ``screen_changepoint_recovery`` validates the reconstruction against the
    simulated KPI before regressing anything, and raises if it does not match.
    """
    import numpy as np

    from meridian_simulator.media import _apply_adstock_hill, transform_media
    from meridian_simulator.utils import as_float

    gt = result.ground_truth
    names = list(gt["changepoints"]["channel_names"])
    df = result.geo_df
    gcol = "geo" if "geo" in df.columns else df.columns[0]
    tcol = "time" if "time" in df.columns else df.columns[1]
    imp = np.empty(
        (len(result.geo_names), len(result.time_names), len(names)), np.float64
    )
    for m, name in enumerate(names):
        piv = df.pivot(index=gcol, columns=tcol, values=f"{name}_impression")
        imp[:, :, m] = (
            piv.reindex(index=result.geo_names, columns=result.time_names)
            .to_numpy(dtype=np.float64)
        )
    trans = transform_media(imp, np.asarray(result.population_g, np.float64))
    max_lag = max(
        (c.max_lag for c in result.config.media_channels), default=8
    )
    # Cast through the simulator's own helper: under the TensorFlow backend a
    # float64 media tensor against float32 Hill parameters raises on Pow, while
    # JAX silently promotes. Going through as_float keeps both backends agreeing
    # with each other AND with how the simulator produced the series.
    return np.asarray(
        _apply_adstock_hill(
            as_float(trans["transformed_ipc_gtm"]),
            as_float(gt["alpha_m"]),
            as_float(gt["ec_m"]),
            as_float(gt["slope_m"]),
            int(max_lag),
            imp.shape[1],
        ),
        dtype=np.float64,
    ), names


def screen_changepoint_recovery(
    result,
    channel: str,
    interval: int = 1,
    fit_knots=None,
    tolerance: float = 0.25,
):
    """Can this design's changepoint shift be recovered at all? No MCMC.

    Refits the shift by OLS on the simulated KPI using the true transformed
    media -- the best case any sampler could face. Returns a dict; read
    ``surrogate_shift`` and ``verdict``, and see the module notes above for why
    the summary statistics must not be read as a verdict.

    Args:
      result: a ``SimulationResult`` from a config with changepoints.
      channel: the channel carrying the changepoint.
      interval: which interval's shift to screen, against interval 0.
      fit_knots: knots in the time basis you intend to FIT with (the absorber
        you control). ``None`` uses time dummies, the most flexible absorber and
        so the most conservative screen.
      tolerance: relative error on the shift's excess over 1.0 within which the
        design counts as identified.

    Raises:
      ValueError: if the config has no changepoints on ``channel``, or if the
        reconstruction of the transformed media fails its self-check.
    """
    import numpy as np

    gt = result.ground_truth
    cps = gt.get("changepoints") or {}
    if not cps.get("has_changepoints"):
        raise ValueError("This simulation has no changepoints to screen.")
    names = list(cps["channel_names"])
    if channel not in names:
        raise ValueError(f"{channel!r} is not a paid channel: {names}")
    j = names.index(channel)
    shifts = cps["coefficient_shift"][j]
    if shifts is None:
        raise ValueError(f"{channel!r} carries no changepoint.")
    if not 1 <= interval < len(shifts):
        raise ValueError(
            f"interval must be in 1..{len(shifts) - 1}, got {interval}."
        )
    true_shift = float(shifts[interval]) / float(shifts[0])

    x, _ = _true_transformed_media(result)
    n_geos, n_times, n_media = x.shape
    pop = np.asarray(result.population_g, np.float64)[:, None]
    beta_raw = np.asarray(cps["beta_gtm"], np.float64) * float(gt["kpi_std"])

    # Per-capita reconstruction, validated before use.
    contrib = np.einsum("gtm,gtm->gt", x, beta_raw)
    base_pc = np.asarray(gt["baseline_kpi_gt"], np.float64) / pop
    med_pc = np.zeros_like(base_pc)
    mediator = gt.get("mediator")
    if mediator is not None:
        med_pc = np.asarray(mediator["contribution_gt"], np.float64)
    recon_pc = base_pc + contrib + med_pc
    obs_pc = np.asarray(result.kpi_gt, np.float64) / pop
    recon_err = float(
        np.abs(recon_pc - obs_pc).mean() / np.abs(obs_pc).mean()
    )
    noise_cv = float(gt.get("kpi_noise_realized_cv", 0.0) or 0.0)
    if recon_err > max(3.0 * noise_cv, 0.02):
        raise ValueError(
            "Transformed-media reconstruction failed its self-check "
            f"(relative error {recon_err:.4f} against noise CV {noise_cv:.4f}). "
            "The screen would be meaningless; this is a bug, not a design result."
        )

    starts = list(cps["interval_starts"][j])
    lo = int(starts[interval])
    hi = int(starts[interval + 1]) if interval + 1 < len(starts) else n_times
    in_interval = np.zeros(n_times, dtype=np.float64)
    in_interval[lo:hi] = 1.0

    geo_d = np.repeat(np.eye(n_geos), n_times, axis=0)
    time_d = np.tile(_knot_basis(n_times, fit_knots), (n_geos, 1))
    media = x.reshape(n_geos * n_times, n_media)
    inter = (x[:, :, j] * in_interval[None, :]).reshape(-1, 1)
    design = np.hstack([geo_d, time_d, media, inter])
    y = recon_pc.ravel()

    def _ols(a, b):
        coef, *_ = np.linalg.lstsq(a, b, rcond=None)
        return coef

    coef = _ols(design, y)
    k_main = n_geos + time_d.shape[1] + j
    b_main, b_inter = float(coef[k_main]), float(coef[-1])
    shift = (b_main + b_inter) / b_main if b_main != 0 else float("nan")

    # True media-weighted population-average coefficients, for localisation.
    w = x[:, :, j]
    sel = in_interval.astype(bool)
    tw_pre = w[:, ~sel].sum()
    tw_post = w[:, sel].sum()
    true_pre = float((beta_raw[:, ~sel, j] * w[:, ~sel]).sum() / tw_pre)
    true_post = float((beta_raw[:, sel, j] * w[:, sel]).sum() / tw_post)

    iv = inter.ravel()
    absorbers = np.hstack([geo_d, time_d, media])
    free = float((iv - absorbers @ _ols(absorbers, iv)).var() / iv.var())

    excess = true_shift - 1.0
    ok = bool(
        abs(shift - true_shift) <= tolerance * max(abs(excess), 1e-9)
    )
    n_channels = n_media
    # Known false positive outside two-channel designs -- see the module notes.
    reliable = n_channels <= 2
    if ok:
        verdict = "LIKELY IDENTIFIED"
    elif reliable:
        verdict = "LIKELY NOT IDENTIFIED"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "channel": channel,
        "interval": interval,
        "true_shift": true_shift,
        "surrogate_shift": float(shift),
        "verdict": verdict,
        "reliability": "known-behaviour" if reliable else "UNVALIDATED",
        "caveat": (
            "Experimental. Only known to behave on two-channel designs; it "
            "returned a false 'not identified' on a three-channel design that "
            "MCMC recovered correctly. Corroborate with a fit; never gate on it."
        ),
        "n_media_channels": int(n_channels),
        "beta_main": b_main,
        "beta_interaction": b_inter,
        "true_beta_pre": true_pre,
        "true_beta_post": true_post,
        "beta_main_error_pct": float(100.0 * (b_main / true_pre - 1.0)),
        "x_mean": float(w.mean()),
        "x_max": float(w.max()),
        "x_relative_variation": float(w.std() / w.mean()),
        "free_variation_share": free,
        "fit_knots": fit_knots,
        "reconstruction_rel_err": recon_err,
    }


# ---------------------------------------------------------------------------
# Knot/changepoint collision
# ---------------------------------------------------------------------------
#
# Meridian places integer knots at ``np.linspace(0, n_times-1, n_knots)`` cast
# to int (``meridian/model/knots.py:144``). A changepoint that lands exactly on
# a knot makes the baseline and the coefficient shift compete for the same
# movement. Meridian's response depends on the model:
#
#   * geo model      -> a warning; sampling proceeds.
#   * national model -> ``ModelFittingError`` at ``sample_posterior``:
#     "There are overlapping knots (for mu_t) and changepoints (for beta) in a
#     national model. The model is unidentifiable and hurts convergence."
#
# MEASURED, and it reverses the usual advice: with ``n_geos=1`` and a
# changepoint, ``enable_aks=True`` SELECTED a colliding knot and the fit died
# at ``sample_posterior``, while an explicit ``knots=12`` sampled cleanly on the
# same data. In national models, do not reach for AKS to avoid a collision --
# choose the knot count yourself and check it.
#
# The prediction rule below was validated against Meridian 2.3.0 on six knot
# counts (28, 30, 32, 34 predicted to collide and all four did; 21 and 27
# predicted clear and both sampled).


def knots_collide(n_times: int, n_knots: int, changepoint_indices) -> bool:
    """Would ``n_knots`` put a knot exactly on one of these changepoints?"""
    import numpy as np

    if n_knots is None or n_knots < 2:
        return False
    knots = set(int(k) for k in np.linspace(0, n_times - 1, n_knots, dtype=int))
    return any(int(i) in knots for i in changepoint_indices)


def changepoint_safe_knots(n_times: int, changepoint_indices,
                           preferred=None, lo: int = 4, hi=None):
    """Knot counts that put no knot on a changepoint.

    Use this for national models, where a collision is fatal, and whenever you
    want a deterministic knot count instead of AKS.

    Args:
      n_times: periods in the window.
      changepoint_indices: period indices carrying a changepoint, any channel.
      preferred: a knot count you would rather use; returned first if it is
        safe.
      lo, hi: inclusive search range (``hi`` defaults to ``n_times - 1``).

    Returns:
      A dict with ``safe`` (sorted safe counts), ``preferred_ok`` and
      ``recommended`` (``preferred`` if safe, else the safe count nearest to
      it, else the median safe count; ``None`` if nothing is safe).
    """
    idx = [int(i) for i in changepoint_indices]
    if hi is None:
        hi = max(lo, int(n_times) - 1)
    safe = [k for k in range(int(lo), int(hi) + 1)
            if not knots_collide(int(n_times), k, idx)]
    preferred_ok = (preferred is not None
                    and not knots_collide(int(n_times), int(preferred), idx))
    if preferred_ok:
        recommended = int(preferred)
    elif not safe:
        recommended = None
    elif preferred is not None:
        recommended = min(safe, key=lambda k: (abs(k - int(preferred)), k))
    else:
        recommended = safe[len(safe) // 2]
    return {"safe": safe, "preferred_ok": preferred_ok,
            "recommended": recommended,
            "changepoint_indices": idx, "n_times": int(n_times)}
