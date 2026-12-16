"""Simulate paid media channels (impression-based and reach-and-frequency).

For each channel the simulation proceeds in these steps:

  1. Draw raw impressions using a three-level random-effects model identical
     to Meridian's demo notebook:
         ipc_gtm = max(u_m + u_tm + u_gtm, 0)   [impressions per capita]
         impression_gtm = round(ipc_gtm * p_gtm)

  2. For R&F channels, derive reach and frequency from impressions via the
     Poisson arrival model from the demo notebook.

  3. Transform impressions / reach through Meridian's MediaTransformer
     (population-scaling and standardisation).

  4. Apply the HillAdstock transformation using either user-specified or
     prior-sampled alpha / ec / slope parameters.

  5. Simulate media coefficients (beta_gm / beta_grf).  When a target_roi is
     provided the hierarchical mean beta_m is back-solved so that E[ROI] equals
     the target.  Otherwise beta_m is drawn from a Normal(beta_m_mean, ...).

  6. Simulate spend from impressions and CPM.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from meridian_simulator.config import MediaChannelConfig, RFChannelConfig
from meridian_simulator import priors
from meridian_simulator.utils import FLOAT_DTYPE, as_float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------



def _geo_intensity_multipliers(channel_cfgs, p_g, rng) -> "np.ndarray | None":
    """Per-geo, per-channel multipliers on media intensity, or None.

    Returns None -- consuming NO randomness -- when every channel has
    ``geo_intensity_cv == 0``, which is the default. That is what keeps
    existing seeds and golden masters reproducible: an unconditional draw here
    would shift the whole downstream RNG stream.

    Without this, impressions are ``ipc x population`` from an ``ipc``
    distribution shared across geos, so media volume is almost a deterministic
    function of population (measured: corr 0.996, per-capita spend CV 3.7%).
    Geo-level MMM identifies response curves largely from cross-geo contrast in
    media intensity, so that leaves the geo dimension carrying little
    independent information.

    Each multiplier is lognormal, moment-matched to the requested CV and
    **normalised to mean 1**, so total media volume is unchanged and the spend
    calibration is unaffected. ``geo_intensity_pop_corr`` correlates intensity
    with log population, which produces genuine population-media confounding.
    """
    cvs = [float(getattr(c, "geo_intensity_cv", 0.0) or 0.0)
           for c in channel_cfgs]
    if not any(cv > 0 for cv in cvs):
        return None   # no draws: the default path must not touch the stream

    pop = np.asarray(p_g, dtype=np.float64).ravel()
    n_geos = pop.shape[0]
    # Standardised log population: deterministic, consumes no randomness.
    lp = np.log(np.maximum(pop, 1e-12))
    sd = lp.std()
    z_pop = (lp - lp.mean()) / sd if sd > 0 else np.zeros_like(lp)

    out = np.ones((n_geos, len(channel_cfgs)), dtype=np.float64)
    for i, (c, cv) in enumerate(zip(channel_cfgs, cvs)):
        if cv <= 0:
            continue   # skip without drawing, so one channel cannot shift another
        rho = float(np.clip(getattr(c, "geo_intensity_pop_corr", 0.0) or 0.0,
                            -1.0, 1.0))
        sigma = np.sqrt(np.log1p(cv * cv))
        eps = rng.normal(0.0, 1.0, size=n_geos)
        z = rho * z_pop + np.sqrt(max(1.0 - rho * rho, 0.0)) * eps
        # -sigma^2/2 makes E[exp(.)] == 1 exactly.
        out[:, i] = np.exp(sigma * z - 0.5 * sigma * sigma)
    return out


def _sample_adstock_hill_params(prior, n_channels: int):
    """Sample alpha, ec, slope from Meridian's default prior or return None."""
    # Meridian's prior samples follow its backend's float width; coerce so the
    # simulator's float32 graph stays consistent (see utils.as_float).
    alpha = as_float(prior.alpha_m.sample()) if n_channels > 0 else None
    ec = as_float(prior.ec_m.sample()) if n_channels > 0 else None
    slope = as_float(prior.slope_m.sample()) if n_channels > 0 else None
    return alpha, ec, slope


def _apply_adstock_hill(
    transformed_media,    # (n_geos, n_times, n_channels)
    alpha,                # (n_channels,)
    ec,                   # (n_channels,)
    slope,                # (n_channels,)
    max_lag: int,
    n_times: int,
    is_rf: bool = False,
    freq_gtm=None,        # only for RF
):
    """Apply HillAdstock to transformed media tensor.

    For impression channels: Adstock first, then Hill.
    For RF channels: Hill on frequency first, then Adstock on reach.
    """
    from meridian.model import adstock_hill  # type: ignore

    hill_tr = adstock_hill.HillTransformer(ec=ec, slope=slope)
    adstock_tr = adstock_hill.AdstockTransformer(
        alpha=alpha, max_lag=max_lag, n_times_output=n_times
    )

    if not is_rf:
        media_out = hill_tr.forward(adstock_tr.forward(as_float(transformed_media)))
    else:
        # RF: hill applied to frequency, adstock to reach × adjusted_frequency
        adj_freq = hill_tr.forward(as_float(freq_gtm))
        media_out = adstock_tr.forward(as_float(transformed_media) * as_float(adj_freq))

    # Meridian's transformers return tensors in its backend's float width.
    return as_float(media_out)


def _solve_beta_m_for_roi(
    target_roi: float,
    p_g: np.ndarray,           # (n_geos,)
    unit_value: np.ndarray,    # (n_geos, n_times)
    media_transformed: np.ndarray,  # (n_geos, n_times)  – single channel
    cost_m: float,             # scalar – total spend for channel
    eta_m: float,             # geo-level std for LogNormal
) -> float:
    """Back-solve the hierarchical mean beta_m so that E[ROI] == target_roi.

    ROI_m = Σ_{g,t}(p_g * unit_value_gt * media_tf_gtm * beta_gm_g) / C_m

    Since beta_gm_g ~ LogNormal(beta_m, eta_m):
        E[beta_gm_g] = exp(beta_m + eta_m² / 2)

    So:
        E[ROI_m] = exp(beta_m + eta_m²/2) * eff_m / C_m

    where eff_m = Σ_{g,t}(p_g * unit_value_gt * media_tf_gtm).

    Solving for beta_m:
        beta_m = log(target_roi * C_m / eff_m) - eta_m² / 2
    """
    eff_m = float(np.sum(p_g[:, np.newaxis] * unit_value * media_transformed))
    c_m = float(cost_m)

    if eff_m <= 0 or c_m <= 0:
        raise ValueError(
            "Cannot back-solve beta_m: media efficiency or spend is zero."
        )

    expected_beta_gm = target_roi * c_m / eff_m
    if expected_beta_gm <= 0:
        raise ValueError(
            f"Target ROI {target_roi} implies a non-positive beta. "
            "Check that impressions, unit_value, and spend are consistent."
        )

    beta_m = np.log(expected_beta_gm) - 0.5 * eta_m ** 2
    return float(beta_m)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def simulate_impressions(
    channel_cfgs: list[MediaChannelConfig] | list[RFChannelConfig],
    n_geos: int,
    n_times: int,
    p_g: np.ndarray,  # (n_geos,)
    rng: np.random.Generator,
    seasonality_t: Optional[np.ndarray] = None,  # (n_times,), optional
) -> dict:
    """Simulate raw impressions for all channels (paid or organic).

    Args:
        seasonality_t: Optional baseline seasonality wave, shape (n_times,).
            Channels with ``seasonal_flighting > 0`` have their weekly
            activity mean modulated by this wave (normalized to unit peak),
            simulating demand-synchronized media buying.  ``None`` or a
            zero flighting value reproduces the historical iid behavior.

    Returns dict with:
      ``ipc_gtm``       – impressions per capita  (n_geos, n_times, n_ch)
      ``impression_gtm``– total impressions       (n_geos, n_times, n_ch)
    """
    n_ch = len(channel_cfgs)
    if n_ch == 0:
        shape = (n_geos, n_times, 0)
        return {
            "ipc_gtm": np.zeros(shape, dtype=FLOAT_DTYPE),
            "impression_gtm": np.zeros(shape, dtype=FLOAT_DTYPE),
        }

    p_gtm = as_float(p_g).reshape(-1, 1, 1)

    # Broadcast channel-level means from per-channel config
    u_m_vals = [c.impression_mean_channel for c in channel_cfgs]
    u_tm_mean = [c.impression_mean_time for c in channel_cfgs]
    imp_std = [c.impression_std for c in channel_cfgs]

    u_m = as_float(u_m_vals)   # (n_ch,)

    # Normalized seasonality wave for demand-synchronized flighting
    s_norm = None
    if seasonality_t is not None:
        s = as_float(seasonality_t)
        peak = float(np.max(np.abs(s)))
        if peak > 0:
            s_norm = s / peak  # (n_times,) in [-1, 1]

    # Time random effects — shape (n_times, n_ch)
    u_tm_parts = []
    for i, c in enumerate(channel_cfgs):
        u_tm_i = as_float(
            rng.normal(c.impression_mean_time, c.impression_std, size=n_times)
        )
        flight = getattr(c, "seasonal_flighting", 0.0)
        if s_norm is not None and flight > 0.0:
            # Modulate the weekly activity mean with the demand wave:
            # planners buy INTO high season (media-seasonality confounding).
            u_tm_i = u_tm_i + c.impression_mean_time * flight * s_norm
        u_tm_parts.append(u_tm_i)
    u_tm = as_float(np.stack(u_tm_parts, axis=-1))  # (n_times, n_ch)

    # Geo-time random effects — shape (n_geos, n_times, n_ch)
    u_gtm_parts = []
    for c in channel_cfgs:
        u_gtm_parts.append(
            as_float(rng.normal(0.0, c.impression_std, size=(n_geos, n_times)))
        )
    u_gtm = as_float(np.stack(u_gtm_parts, axis=-1))  # (n_geos, n_times, n_ch)

    ipc_gtm = as_float(np.maximum(u_m + u_tm[np.newaxis, :, :] + u_gtm, 0.0))

    # Optional cross-geo variation in media intensity. Returns None and draws
    # nothing when every channel leaves `geo_intensity_cv` at its 0.0 default,
    # so the legacy RNG stream is untouched.
    intensity = _geo_intensity_multipliers(channel_cfgs, p_g, rng)
    if intensity is not None:
        ipc_gtm = as_float(ipc_gtm * intensity[:, np.newaxis, :])

    impression_gtm = as_float(np.round(ipc_gtm * p_gtm))

    return {"ipc_gtm": ipc_gtm, "impression_gtm": impression_gtm}


def simulate_reach_frequency(
    ipc_gtm: np.ndarray,         # (n_geos, n_times, n_rf_ch)
    impression_gtm: np.ndarray,  # (n_geos, n_times, n_rf_ch)
    p_g: np.ndarray,             # (n_geos,)
    rng: np.random.Generator,
) -> dict:
    """Derive reach and frequency from impressions via Poisson arrival model.

    Returns dict with keys ``reach_gtm`` and ``freq_gtm``.
    """
    p_gtm = as_float(p_g).reshape(-1, 1, 1)

    reach_mean = p_gtm * (1.0 - np.exp(-ipc_gtm))
    # The variance can be a hair negative from float rounding when ipc is ~0;
    # clip before the sqrt so it cannot produce NaN.
    reach_var = p_gtm * (np.exp(-ipc_gtm) - np.exp(-2.0 * ipc_gtm))
    reach_scale = np.sqrt(np.maximum(reach_var, 0.0))
    reach_gtm = np.round(rng.normal(reach_mean, reach_scale))
    reach_gtm = as_float(np.maximum(reach_gtm, 0.0))

    freq_gtm = as_float(
        np.where(
            impression_gtm == 0,
            np.zeros_like(impression_gtm),
            impression_gtm / np.maximum(reach_gtm, 1.0),
        )
    )

    return {"reach_gtm": reach_gtm, "freq_gtm": freq_gtm}


def transform_media(
    impression_gtm: np.ndarray,
    p_g: np.ndarray,
    reach_gtm: Optional[np.ndarray] = None,
) -> dict:
    """Apply Meridian's MediaTransformer (population-scale + standardise).

    Returns dict with ``transformed_ipc_gtm`` (and optionally ``transformed_rpc_gtm``).
    """
    from meridian.model import transformers as meridian_tr  # type: ignore

    result = {}

    if impression_gtm.shape[-1] > 0:
        imp_tr = meridian_tr.MediaTransformer(media=impression_gtm, population=p_g)
        result["transformed_ipc_gtm"] = as_float(imp_tr.forward(impression_gtm))

    if reach_gtm is not None and reach_gtm.shape[-1] > 0:
        reach_tr = meridian_tr.MediaTransformer(media=reach_gtm, population=p_g)
        result["transformed_rpc_gtm"] = as_float(reach_tr.forward(reach_gtm))

    return result


def simulate_paid_media(
    media_cfgs: list[MediaChannelConfig],
    rf_cfgs: list[RFChannelConfig],
    p_g: np.ndarray,
    unit_value: np.ndarray,
    n_times: int,
    prior,  # PriorDistribution broadcast object
    rng: np.random.Generator,
    seasonality_t: Optional[np.ndarray] = None,  # (n_times,), optional
    roi_target_override: Optional[list] = None,
) -> dict:
    """Simulate all paid media channels end-to-end.

    Steps: impressions → R&F derivation → transform → HillAdstock →
           beta back-solve or draw → spend.

    Args:
        roi_target_override: Optional per-channel ROI targets replacing each
            config's ``target_roi``, ordered media channels then R&F channels.
            Used for full-funnel simulation, where ``target_roi`` is the
            channel's TOTAL ROI and the *direct* coefficient must be solved
            against only the non-mediated share. ``None`` entries keep the
            "draw beta from the prior" behaviour. When this argument is None,
            every config's own ``target_roi`` is used unchanged.

    Returns a rich dict with raw and transformed tensors, coefficients, spend,
    adstock/Hill parameters, and ROI diagnostics.
    """
    n_geos = int(p_g.shape[0])
    n_m = len(media_cfgs)
    n_rf = len(rf_cfgs)

    # ---- Impression-based channels ----------------------------------------
    imp_sim = simulate_impressions(
        media_cfgs, n_geos, n_times, p_g, rng, seasonality_t=seasonality_t
    )
    imp_gtm = imp_sim["impression_gtm"]       # (n_geos, n_times, n_m)
    ipc_gtm = imp_sim["ipc_gtm"]

    # ---- RF channels ----------------------------------------------------------
    rf_sim = simulate_impressions(
        rf_cfgs, n_geos, n_times, p_g, rng, seasonality_t=seasonality_t
    )
    rf_imp_gtm = rf_sim["impression_gtm"]     # (n_geos, n_times, n_rf)
    rf_ipc_gtm = rf_sim["ipc_gtm"]

    rf_derived = simulate_reach_frequency(rf_ipc_gtm, rf_imp_gtm, p_g, rng)
    reach_gtm = rf_derived["reach_gtm"]       # (n_geos, n_times, n_rf)
    freq_gtm = rf_derived["freq_gtm"]

    # ---- Transform ----------------------------------------------------------
    tr = transform_media(imp_gtm, p_g, reach_gtm if n_rf > 0 else None)
    trans_ipc = tr.get(
        "transformed_ipc_gtm",
        np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE),
    )
    trans_rpc = tr.get(
        "transformed_rpc_gtm",
        np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE),
    )

    # ---- Adstock/Hill params ------------------------------------------------
    # Impression channels
    if n_m > 0:
        alpha_m = as_float(
            [c.alpha for c in media_cfgs]
        ) if all(c.alpha is not None for c in media_cfgs) else priors.sample(
            prior.alpha_m, rng)

        ec_m = as_float(
            [c.ec for c in media_cfgs]
        ) if all(c.ec is not None for c in media_cfgs) else priors.sample(
            prior.ec_m, rng)

        slope_m = as_float(
            [c.slope for c in media_cfgs]
        ) if all(c.slope is not None for c in media_cfgs) else priors.sample(
            prior.slope_m, rng)

        # Fall back to prior for channels where only some params are set
        if any(c.alpha is None for c in media_cfgs):
            alpha_m_sampled = priors.sample(prior.alpha_m, rng)
            fixed_idx = [
                i for i, c in enumerate(media_cfgs) if c.alpha is not None
            ]
            if fixed_idx:
                alpha_m = alpha_m_sampled.copy()
                alpha_m[fixed_idx] = [
                    c.alpha for c in media_cfgs if c.alpha is not None
                ]
            else:
                alpha_m = alpha_m_sampled

        max_lag_m = max((c.max_lag for c in media_cfgs), default=8)
        media_transformed = _apply_adstock_hill(
            trans_ipc, alpha_m, ec_m, slope_m, max_lag_m, n_times
        )
    else:
        alpha_m = ec_m = slope_m = np.zeros((0,), dtype=FLOAT_DTYPE)
        media_transformed = np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE)

    # RF channels
    if n_rf > 0:
        alpha_rf = as_float(
            [c.alpha for c in rf_cfgs]
        ) if all(c.alpha is not None for c in rf_cfgs) else priors.sample(
            prior.alpha_rf, rng)

        ec_rf = as_float(
            [c.ec for c in rf_cfgs]
        ) if all(c.ec is not None for c in rf_cfgs) else priors.sample(
            prior.ec_rf, rng)

        slope_rf = as_float(
            [c.slope for c in rf_cfgs]
        ) if all(c.slope is not None for c in rf_cfgs) else priors.sample(
            prior.slope_rf, rng)

        max_lag_rf = max((c.max_lag for c in rf_cfgs), default=8)
        rf_transformed = _apply_adstock_hill(
            trans_rpc, alpha_rf, ec_rf, slope_rf, max_lag_rf, n_times,
            is_rf=True, freq_gtm=freq_gtm,
        )
    else:
        alpha_rf = ec_rf = slope_rf = np.zeros((0,), dtype=FLOAT_DTYPE)
        rf_transformed = np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE)

    all_media_transformed = as_float(
        np.concatenate([media_transformed, rf_transformed], axis=-1)
    )  # (n_geos, n_times, n_m + n_rf)

    # ---- Spend --------------------------------------------------------------
    all_cfgs = list(media_cfgs) + list(rf_cfgs)
    all_imp = as_float(np.concatenate([imp_gtm, rf_imp_gtm], axis=-1))

    cpm_vals = as_float(
        [rng.uniform(c.cpm_low, c.cpm_high) for c in all_cfgs]
    )  # (n_total,)
    cost_gtm = all_imp * cpm_vals[np.newaxis, np.newaxis, :]

    # ---- Beta coefficients --------------------------------------------------
    all_media_cfgs_merged = list(media_cfgs) + list(rf_cfgs)
    n_total = n_m + n_rf

    beta_m_vals = []    # hierarchical means
    eta_m_vals = []     # geo-level stds

    if roi_target_override is not None and len(roi_target_override) != n_total:
        raise ValueError(
            f"roi_target_override has {len(roi_target_override)} entries but "
            f"there are {n_total} paid channels (media then R&F)."
        )

    for i, c in enumerate(all_media_cfgs_merged):
        roi_target_i = (
            c.target_roi if roi_target_override is None
            else roi_target_override[i]
        )
        # HalfNormal(scale) is |Normal(0, scale)|.
        eta_i = float(abs(rng.normal(
            0.0, getattr(c, "beta_m_std", getattr(c, "beta_rf_std", 0.1))
        )))
        eta_m_vals.append(eta_i)

        if roi_target_i is not None:
            # Back-solve beta_m from target ROI
            total_cost_ch = float(np.sum(cost_gtm[..., i]))
            beta_m_i = _solve_beta_m_for_roi(
                target_roi=roi_target_i,
                p_g=p_g,
                unit_value=unit_value,
                media_transformed=all_media_transformed[..., i],
                cost_m=total_cost_ch,
                eta_m=eta_i,
            )
        else:
            mean_attr = getattr(c, "beta_m_mean", getattr(c, "beta_rf_mean", 0.9))
            beta_m_i = float(rng.normal(mean_attr, 0.1))
        beta_m_vals.append(beta_m_i)

    beta_m = as_float(beta_m_vals)   # (n_total,)
    eta_m = as_float(eta_m_vals)     # (n_total,)

    beta_gm_dev = as_float(rng.normal(0.0, 1.0, size=(n_geos, n_total)))
    beta_gm = as_float(np.exp(beta_m + eta_m * beta_gm_dev))  # (n_geos, n_total)

    # ---- Ground-truth ROI (on raw KPI per-capita scale) --------------------
    # roi_m = Σ_{g,t}(p_g * unit_value_gt * media_transformed_gtm * beta_gm_g)
    #         / Σ_{g,t}(cost_gtm)
    if n_total > 0:
        incr_rev_m = np.einsum(
            "g,gt,gtm,gm->m", as_float(p_g), as_float(unit_value),
            all_media_transformed, beta_gm
        )
        total_cost_m = np.sum(cost_gtm, axis=(0, 1))
        roi_m = as_float(incr_rev_m / np.maximum(total_cost_m, 1e-9))
    else:
        roi_m = np.zeros((0,), dtype=FLOAT_DTYPE)

    return {
        # Raw media
        "impression_gtm": imp_gtm,
        "ipc_gtm": ipc_gtm,
        "rf_impression_gtm": rf_imp_gtm,
        "reach_gtm": reach_gtm,
        "freq_gtm": freq_gtm,
        # Transformed
        "transformed_ipc_gtm": trans_ipc,
        "transformed_rpc_gtm": trans_rpc,
        "all_media_transformed": all_media_transformed,
        # Adstock/Hill
        "alpha_m": alpha_m,
        "ec_m": ec_m,
        "slope_m": slope_m,
        "alpha_rf": alpha_rf,
        "ec_rf": ec_rf,
        "slope_rf": slope_rf,
        # Coefficients
        "beta_m": beta_m[:n_m],
        "beta_rf": beta_m[n_m:],
        "eta_m": eta_m[:n_m],
        "eta_rf": eta_m[n_m:],
        "beta_gm": beta_gm[:, :n_m],
        "beta_grf": beta_gm[:, n_m:],
        # Spend
        "cost_gtm": cost_gtm,
        "cpm_m": cpm_vals,
        # ROI diagnostics
        "roi_m": roi_m[:n_m],
        "roi_rf": roi_m[n_m:],
    }
