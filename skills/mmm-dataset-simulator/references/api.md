# meridian_simulator API

Read this when the spec cannot express what a user wants, so you can extend
`spec_lib.py` and `simulate.py` properly. The authoritative source is
`meridian_simulator/config.py` and the repo's `docs/api-reference.md`.

## Entry point

```python
import os
os.environ['MERIDIAN_BACKEND'] = 'tensorflow'      # before anything imports meridian

from meridian_simulator import MeridianSimulator, SimulationConfig
result = MeridianSimulator(config).run()           # -> SimulationResult
```

`MeridianSimulator` and `SimulationResult` are imported lazily from the package
root, so `from meridian_simulator.config import ...` does not pull in
TensorFlow. `run()` calls `check_meridian_compat()` first and raises on an
unsupported Meridian/backend pairing.

## `SimulationConfig`

| Field | Default | Notes |
|---|---|---|
| `n_times` | `156` | Weeks. ≥ 2 enforced, but < 52 is useless for MMM. |
| `n_geos` | `20` | `1` = national. |
| `start_date` | `"2021-01-25"` | ISO; weekly labels generated from here. |
| `seed` | `1320` | Seeds both `tf.random` and a `np.random.default_rng`. |
| `media_channels` | `[]` | `MediaChannelConfig` |
| `rf_channels` | `[]` | `RFChannelConfig` |
| `organic_media_channels` | `[]` | `OrganicMediaChannelConfig` |
| `organic_rf_channels` | `[]` | `OrganicRFChannelConfig` |
| `non_media_channels` | `[]` | `NonMediaChannelConfig` |
| `context_variables` | `[]` | `ContextVariableConfig` |
| `collinear_variables` | `[]` | `CollinearVariableConfig` |
| `endogenous_variables` | `[]` | `EndogenousVariableConfig` |
| `promo_events` | `[]` | `PromoEventConfig` |
| `experiments` | `[]` | `ExperimentConfig` |
| `kpi_noise_pct` | `0.0` | Multiplicative CV on the final KPI. |
| `baseline` | `BaselineConfig()` | |

`__post_init__` validates cross-references eagerly: collinear sources must be
`"population"` or a configured context variable; endogenous drivers must be
`"kpi"` or a configured paid channel; promo weeks must be in range; experiment
channels must exist and windows must be well-formed; `seasonal_flighting` must
be in `[0, 1]`. Properties: `is_national`, `n_media_channels`,
`n_total_paid_channels`, and one `n_*` per list.

## `MediaChannelConfig` / `RFChannelConfig`

| Field | Default | Notes |
|---|---|---|
| `name` | `"channel"` | Drives output column names. |
| `target_roi` | `None` | When set, back-solves `beta_m` so `E[ROI] ≈ target_roi`. Mutually exclusive with `beta_m_mean`. |
| `beta_m_mean` / `beta_rf_mean` | `0.9` | Only used when `target_roi is None`. |
| `beta_m_std` / `beta_rf_std` | `0.1` | `eta_m`, the hierarchical geo spread. |
| `alpha` | `None` | Adstock decay in `[0, 1]`. `None` → sampled from Meridian's `Uniform(0,1)` prior. |
| `ec` | `None` | Hill half-saturation. `None` → sampled from `TruncatedNormal(0.8, 0.8, 0.1, 10)`. |
| `slope` | `None` | Hill slope. `None` → `Deterministic(1.0)`. |
| `cpm_low` / `cpm_high` | `0.011` / `0.012` | **Cost per unit**, despite the name — `cost = impressions * cpm`, no /1000. Set both equal to fix it. |
| `max_lag` | `8` | Adstock window in periods. |
| `impression_mean_channel` | `1.0` | Per-capita level. |
| `impression_mean_time` | `0.8` | Per-capita weekly mean. |
| `impression_std` | `0.5` | Geo-time noise. |
| `seasonal_flighting` | `0.0` | `[0, 1]`. Modulates weekly activity by the baseline seasonal wave → media/seasonality confounding. |

Impressions per capita are `max(u_m + u_tm + u_gtm, 0)`, i.e. **additive
normal** — so mean per-capita volume ≈ `impression_mean_channel +
impression_mean_time`, and relative spend is linear in volume × cost. That
linearity is what makes the calibration loop converge in 2–3 passes.

R&F channels apply adstock/Hill to the **frequency** dimension.

## `OrganicMediaChannelConfig` / `OrganicRFChannelConfig`

`name`, `beta_om_mean` (`0.5`), `beta_om_std` (`0.1`), `alpha`, `ec`, `slope`,
`max_lag`, `impression_mean_channel` (`0.8`), `impression_mean_time` (`0.6`),
`impression_std` (`0.4`). No cost, so no ROI.

## `ContextVariableConfig`

`name`, `gamma_c_mean` (`3.5`), `gamma_c_std` (`0.5`), `xi_c_std` (`0.3`),
`series_mean` (`0.0`), `series_std` (`3.0`), `ar1_coef` (`0.0`), `trend` (`0.0`).

Exported as `{name}_control`. `gamma_c_mean` may be negative for suppressors.

## `NonMediaChannelConfig`

`name`, `gamma_n_mean` (`1.0`), `gamma_n_std` (`0.5`), `xi_n_std` (`0.3`),
`series_mean`, `series_std`. For exogenous non-media treatments (price indices,
distribution scores, promo flags) → Meridian's `non_media_treatments`.

## `CollinearVariableConfig`

`name`, `source` (`"population"` or a context variable name), `coefficient`,
`intercept`, `noise_std`, `round_decimals`. Built as
`coefficient * source + intercept + N(0, noise_std)`. **Zero causal effect.**

## `EndogenousVariableConfig`

`name`, `driver` (`"kpi"` or a paid channel), `lag` (`1`), `weight` (`0.65`),
`base` (`50.0`), `scale` (`10.0`). Built as
`base + scale * [weight * normalize(lagged driver) + (1 - weight) * N(0,1)]`.
**Zero causal effect.**

## `PromoEventConfig`

`name`, `weeks`, `lift_pct` (`0.25`), `lift_geo_std` (`0.0`),
`include_flag_in_output` (`True`), `baseline_only` (`False`),
`allow_negative_lift` (`False`).

Composition: `KPI' = B·M_base·M_full + M·M_full`, where `baseline_only=True`
leaves the media term untouched, so recorded ROIs stay exactly true. With
`allow_negative_lift`, per-geo realised lifts are floored at −0.95.

## `ExperimentConfig`

`name`, `channel`, `start_week`, `end_week`, `se_pct` (`0.15`), `bias_pct`
(`0.0`). Measures the channel's true window ROI from recorded contributions,
then reports `point = roi_true * (1 + bias_pct) + N(0, se)` floored at 0.05,
with `se = se_pct * roi_true`.

Moment matching: `sigma² = ln(1 + SE²/PE²)`, `mu = ln(PE) − sigma²/2`.

## `BaselineConfig`

`tau_mean` (`15.0`), `tau_std` (`1.2`), `n_knots` (`None` → `n_times`),
`knot_std` (`2.0`), `trend_slope` (`0.0`), `seasonality` (list of
`SeasonalityComponent(amplitude, period_weeks, phase_weeks)`), `noise_std`
(`0.5`), `unit_value_low/high` (`0.0345`/`0.0355`), `population_low/high`
(`1e5`/`1e6`).

## `SimulationResult`

| Attribute | Contents |
|---|---|
| `config` | the `SimulationConfig` used |
| `ground_truth` | dict, see below |
| `geo_df` | wide geo × time DataFrame, Meridian-ready |
| `national_df` | the same aggregated to one geo |
| `xr_dict` | one `xr.DataArray` per variable type |
| `kpi_gt`, `unit_value_gt`, `population_g` | raw tensors |
| `geo_names`, `time_names` | labels |
| `channel_names`, `rf_channel_names`, `organic_channel_names`, `organic_rf_channel_names`, `non_media_channel_names`, `context_variable_names`, `collinear_variable_names`, `endogenous_variable_names`, `promo_event_names` | ordered name lists |

Methods: `save(output_dir)` (writes `geo_data.csv`, `national_data.csv`,
`ground_truth.pkl`) and `summary()` (prints a readable digest).

## `ground_truth` keys

**Use these for scoring.** Arrays are ordered to match the corresponding
`*_names` list.

* **ROI (raw scale)** — `roi_m`, `roi_rf`. *This is the scoring key.*
* **Media coefficients (Meridian's transformed scale)** — `beta_m`, `beta_rf`
  (both `− log(kpi_std)`), `eta_m`, `eta_rf`, `beta_gm`, `beta_grf`
  (both `/ kpi_std`).
* **Adstock / Hill** — `alpha_m`, `ec_m`, `slope_m`, `alpha_rf`, `ec_rf`,
  `slope_rf`.
* **Organic** — `beta_om`, `eta_om`, `beta_gom`, `alpha_om`, `ec_om`,
  `slope_om`, `beta_orf`, `eta_orf`, `beta_gorf`.
* **Baseline / controls** — `intercept_gt`, `gamma_c`, `xi_c`, `gamma_gc`,
  `gamma_n`, `xi_n`, `gamma_gn`, `baseline_kpi_gt`.
* **Spend** — `cost_gtm`, `total_spend`.
* **Promos** — `promo_events` (spec), `promo_multiplier_gt`,
  `promo_baseline_multiplier_gt`, `promo_flags_tc`.
* **Noise** — `kpi_noise_pct`, `kpi_noise_multiplier_gt`,
  `kpi_noise_realized_cv`.
* **Distractors** — `collinear_variables`, `endogenous_variables` (specs).
* **Experiments** — `experiments` (list of per-study dicts with
  `roi_true_window`, `point_estimate`, `standard_error`, `prior_mu`,
  `prior_sigma`, …) and `experiment_calibration` (`roi_mu`, `roi_sigma`,
  `calibrated`, `roi_calibration_period`, `channel_names`).

`simulate.py` adds `channel_names`, `rf_channel_names`, `geo_names` and
`time_names` to the pickle so the grader can align arrays without the result
object.

## Helper utilities

```python
from meridian_simulator.utils import as_float, check_meridian_compat
from meridian_simulator.experiments import (
    lognormal_from_point_and_se, simulate_experiments, build_calibration_priors)
```

`as_float(x)` is the single conversion point for anything produced *inside*
Meridian before it is combined with simulator tensors — it normalises numpy
(any precision), TF tensors, JAX arrays and Python scalars to `float32`. Route
Meridian-produced arrays through it; that is what makes the 2.x TensorFlow
backend work.

---

## MediatorConfig (full funnel)

Set via the spec's `brand_mediator` block; `simulate.py` maps it onto this
dataclass. Fields: `name`, `indirect_share` (channel → fraction in `[0, 1)`),
`alpha`, `max_lag`, `base`, `index_scale`, `target_cv`, `noise_pct`,
`include_in_output`.

With a mediator present, each channel's `target_roi` is its **TOTAL** ROI and
the direct coefficient is back-solved against `1 - indirect_share`.

### Ground-truth keys it adds

| Key | Meaning |
|---|---|
| `roi_total` | True TOTAL ROI per paid channel — **the headline** |
| `roi_remaining` | Direct (non-mediated) ROI. Equals `roi_m` / `roi_rf`. |
| `roi_indirect` | ROI routed through the mediator |
| `indirect_revenue` | Indirect incremental revenue |
| `indirect_share_realized` | `roi_indirect / roi_total` |
| `mediator` | Metadata dict: solved `theta`, `channel_names`, `coefficient`, `series_gt` (emitted, noisy) and `contribution_gt` (noiseless) |

`roi_total == roi_remaining + roi_indirect` exactly (`atol=0`).

**Scoring trap:** `roi_m` / `roi_rf` are the *remaining* ROIs in a mediated
run. Comparing them against the configured total target reports a large false
miss — on a 55%-mediated channel it read "54% off" when the run was exactly
right. Use `roi_total`.

## Population and geo intensity

`BaselineConfig.heterogeneous_population`, `population_cv`,
`population_values`; and `geo_intensity_cv` / `geo_intensity_pop_corr` on each
channel config. All default to the simulator's historical behaviour and consume
no extra randomness when left alone, so existing specs reproduce exactly. See
`resources/spec.reference.md` for the spec-level fields and measured effects.
