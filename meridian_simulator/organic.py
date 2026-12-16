"""Simulate organic media channels (impression-based and reach-and-frequency).

Organic channels influence KPI but have no associated spend.  They are
structurally identical to paid media channels, minus cost simulation.
"""

from __future__ import annotations

import numpy as np

from meridian_simulator.config import OrganicMediaChannelConfig, OrganicRFChannelConfig
from meridian_simulator import priors
from meridian_simulator.utils import FLOAT_DTYPE, as_float
from meridian_simulator.media import (
    simulate_impressions,
    simulate_reach_frequency,
    transform_media,
    _apply_adstock_hill,
)


def simulate_organic_media(
    media_cfgs: list[OrganicMediaChannelConfig],
    rf_cfgs: list[OrganicRFChannelConfig],
    p_g: np.ndarray,
    n_times: int,
    prior,  # PriorDistribution broadcast object (for sampling missing params)
    rng: np.random.Generator,
) -> dict:
    """Simulate organic impression-based and R&F channels.

    Returns dict with:
      ``organic_impression_gtm``   – raw impressions, (n_geos, n_times, n_om)
      ``organic_reach_gtm``        – reach for R&F channels, (n_geos, n_times, n_orf)
      ``organic_freq_gtm``         – frequency, (n_geos, n_times, n_orf)
      ``organic_media_transformed``– HillAdstock output, (n_geos, n_times, n_om)
      ``organic_rf_transformed``   – HillAdstock output, (n_geos, n_times, n_orf)
      ``beta_om``                  – hierarchical means, (n_om,)
      ``eta_om``                   – hierarchical stds, (n_om,)
      ``beta_gom``                 – geo-level coefficients, (n_geos, n_om)
      ``beta_orf``                 – hierarchical means for R&F, (n_orf,)
      ``eta_orf``                  – hierarchical stds, (n_orf,)
      ``beta_gorf``                – geo-level coefficients, (n_geos, n_orf)
      ``alpha_om``, ``ec_om``, ``slope_om``  – impression adstock/Hill params
      ``alpha_orf``, ``ec_orf``, ``slope_orf``– R&F adstock/Hill params
    """
    n_geos = int(p_g.shape[0])
    n_om = len(media_cfgs)
    n_orf = len(rf_cfgs)

    # ---- Impression-based organic channels ----------------------------------
    if n_om > 0:
        imp_sim = simulate_impressions(media_cfgs, n_geos, n_times, p_g, rng)
        org_imp_gtm = imp_sim["impression_gtm"]

        tr = transform_media(org_imp_gtm, p_g)
        trans_oipc = tr.get(
            "transformed_ipc_gtm",
            np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE),
        )

        alpha_om = (
            as_float([c.alpha for c in media_cfgs])
            if all(c.alpha is not None for c in media_cfgs)
            else priors.sample(prior.alpha_om, rng)
        )
        ec_om = (
            as_float([c.ec for c in media_cfgs])
            if all(c.ec is not None for c in media_cfgs)
            else priors.sample(prior.ec_om, rng)
        )
        slope_om = (
            as_float([c.slope for c in media_cfgs])
            if all(c.slope is not None for c in media_cfgs)
            else priors.sample(prior.slope_om, rng)
        )
        max_lag_om = max((c.max_lag for c in media_cfgs), default=8)
        org_media_transformed = _apply_adstock_hill(
            trans_oipc, alpha_om, ec_om, slope_om, max_lag_om, n_times
        )

        beta_om_vals = [
            float(
                rng.normal(c.beta_om_mean, 0.1)
            )
            for c in media_cfgs
        ]
        eta_om_vals = [
            float(
                abs(rng.normal(0.0, c.beta_om_std))
            )
            for c in media_cfgs
        ]
        beta_om = as_float(beta_om_vals)
        eta_om = as_float(eta_om_vals)
        dev_om = as_float(rng.normal(0.0, 1.0, size=(n_geos, n_om)))
        beta_gom = np.exp(beta_om + eta_om * dev_om)
    else:
        org_imp_gtm = np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE)
        trans_oipc = org_imp_gtm
        org_media_transformed = org_imp_gtm
        alpha_om = ec_om = slope_om = np.zeros((0,), dtype=FLOAT_DTYPE)
        beta_om = eta_om = np.zeros((0,), dtype=FLOAT_DTYPE)
        beta_gom = np.zeros((n_geos, 0), dtype=FLOAT_DTYPE)

    # ---- Organic R&F channels -----------------------------------------------
    if n_orf > 0:
        orf_sim = simulate_impressions(rf_cfgs, n_geos, n_times, p_g, rng)
        orf_imp_gtm = orf_sim["impression_gtm"]
        orf_ipc_gtm = orf_sim["ipc_gtm"]

        orf_derived = simulate_reach_frequency(orf_ipc_gtm, orf_imp_gtm, p_g, rng)
        org_reach_gtm = orf_derived["reach_gtm"]
        org_freq_gtm = orf_derived["freq_gtm"]

        tr_orf = transform_media(np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE), p_g, org_reach_gtm)
        trans_orpc = tr_orf.get(
            "transformed_rpc_gtm",
            np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE),
        )

        alpha_orf = (
            as_float([c.alpha for c in rf_cfgs])
            if all(c.alpha is not None for c in rf_cfgs)
            else priors.sample(prior.alpha_orf, rng)
        )
        ec_orf = (
            as_float([c.ec for c in rf_cfgs])
            if all(c.ec is not None for c in rf_cfgs)
            else priors.sample(prior.ec_orf, rng)
        )
        slope_orf = (
            as_float([c.slope for c in rf_cfgs])
            if all(c.slope is not None for c in rf_cfgs)
            else priors.sample(prior.slope_orf, rng)
        )
        max_lag_orf = max((c.max_lag for c in rf_cfgs), default=8)
        org_rf_transformed = _apply_adstock_hill(
            trans_orpc, alpha_orf, ec_orf, slope_orf, max_lag_orf, n_times,
            is_rf=True, freq_gtm=org_freq_gtm,
        )

        beta_orf_vals = [
            float(
                rng.normal(c.beta_orf_mean, 0.1)
            )
            for c in rf_cfgs
        ]
        eta_orf_vals = [
            float(
                abs(rng.normal(0.0, c.beta_orf_std))
            )
            for c in rf_cfgs
        ]
        beta_orf_t = as_float(beta_orf_vals)
        eta_orf_t = as_float(eta_orf_vals)
        dev_orf = as_float(rng.normal(0.0, 1.0, size=(n_geos, n_orf)))
        beta_gorf = np.exp(beta_orf_t + eta_orf_t * dev_orf)
    else:
        org_reach_gtm = np.zeros((n_geos, n_times, 0), dtype=FLOAT_DTYPE)
        org_freq_gtm = org_reach_gtm
        org_rf_transformed = org_reach_gtm
        alpha_orf = ec_orf = slope_orf = np.zeros((0,), dtype=FLOAT_DTYPE)
        beta_orf_t = eta_orf_t = np.zeros((0,), dtype=FLOAT_DTYPE)
        beta_gorf = np.zeros((n_geos, 0), dtype=FLOAT_DTYPE)

    return {
        "organic_impression_gtm": org_imp_gtm,
        "organic_reach_gtm": org_reach_gtm,
        "organic_freq_gtm": org_freq_gtm,
        "organic_media_transformed": org_media_transformed,
        "organic_rf_transformed": org_rf_transformed,
        "alpha_om": alpha_om,
        "ec_om": ec_om,
        "slope_om": slope_om,
        "alpha_orf": alpha_orf,
        "ec_orf": ec_orf,
        "slope_orf": slope_orf,
        "beta_om": beta_om,
        "eta_om": eta_om,
        "beta_gom": beta_gom,
        "beta_orf": beta_orf_t,
        "eta_orf": eta_orf_t,
        "beta_gorf": beta_gorf,
    }
