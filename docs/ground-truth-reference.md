# Ground Truth Reference

`result.ground_truth` is a plain dict recording everything needed to verify recovery. Array shapes use `G` = geos, `T` = times, `M` = paid impression channels, `RF` = R&F channels, `OM`/`ORF` = organic counterparts, `C` = context variables, `N` = non-media channels, `E` = promo events.

## Baseline

| Key | Shape | Meaning |
|---|---|---|
| `tau_g` | `(G,)` | Geo intercepts (per-capita KPI units) |
| `mu_t` | `(T,)` | Knot-interpolated time-varying baseline |
| `trend_t` | `(T,)` | Linear trend component |
| `seasonality_t` | `(T,)` | Stacked seasonal waves |
| `kpi_mean`, `kpi_std` | scalar | Meridian `KpiTransformer` scaling constants |
| `intercept_gt` | `(G, T)` | Combined intercept on Meridian's transformed scale |
| `baseline_kpi_gt` | `(G, T)` | Non-media-driven KPI portion (baseline + context + non-media), pre-promo/noise — the `B` in promo mode math |

## Media (paid)

| Key | Shape | Meaning |
|---|---|---|
| `roi_m`, `roi_rf` | `(M,)`, `(RF,)` | **True ROI per channel** (raw scale) |
| `beta_m`, `beta_rf` | `(M,)`, `(RF,)` | Hierarchical effect means (Meridian's transformed scale) |
| `eta_m`, `eta_rf` | `(M,)`, `(RF,)` | Hierarchical stds |
| `beta_gm`, `beta_grf` | `(G, M)`, `(G, RF)` | Geo-level coefficients (transformed scale) |
| `alpha_m`, `alpha_rf` | `(M,)`, `(RF,)` | **True adstock decays** |
| `ec_m`, `slope_m`, `ec_rf`, `slope_rf` | `(M,)`, … | True Hill parameters |
| `cost_gtm` | `(G, T, M+RF)` | Spend tensor |
| `total_spend` | scalar | Total media spend |

## Organic media

`beta_om`, `eta_om`, `beta_gom`, `alpha_om`, `ec_om`, `slope_om` and the `_orf` equivalents — same semantics as paid, no spend.

## Controls & non-media

| Key | Shape | Meaning |
|---|---|---|
| `gamma_c`, `xi_c` | `(C,)` | Context coefficient means and geo-deviation stds |
| `gamma_gc` | `(G, C)` | Geo-level context coefficients (transformed scale) |
| `gamma_n`, `xi_n`, `gamma_gn` | `(N,)`, `(N,)`, `(G, N)` | Non-media equivalents |

## Promo events

| Key | Shape | Meaning |
|---|---|---|
| `promo_events` | list of dicts | Per-event recipe: `name`, `weeks`, `lift_pct`, `lift_geo_std`, `include_flag_in_output`, `baseline_only`, `allow_negative_lift` |
| `promo_multiplier_gt` | `(G, T)` | Realized total-KPI multipliers (`M_full`) |
| `promo_baseline_multiplier_gt` | `(G, T)` | Realized baseline-only multipliers (`M_base`) |
| `promo_flags_tc` | `(T, E)` | Binary event flags (even when hidden from outputs) |

## Observation noise

| Key | Meaning |
|---|---|
| `kpi_noise_pct` | Configured CV |
| `kpi_noise_multiplier_gt` | `(G, T)` realized noise multipliers |
| `kpi_noise_realized_cv` | Realized CV of the multipliers |

## Distractor variables

| Key | Meaning |
|---|---|
| `collinear_variables` | List of recipes: `name`, `source`, `coefficient`, `intercept`, `noise_std`, `realized_correlation` |
| `endogenous_variables` | List of recipes: `name`, `driver`, `lag`, `weight`, `realized_correlation_with_lagged_driver` |

Both lists exist so graders can verify trap handling **without hand-maintaining trap registries** — [`meridian_grader`](../../meridian_grader/README.md)'s `A2_trap_exclusion` check consumes them directly.

## Scale notes

- `roi_m` / `roi_rf` are on the raw revenue scale — directly comparable to Meridian's `Analyzer.roi()` posteriors.
- `beta_*` / `gamma_*` keys are stored on **Meridian's internally transformed scale** (divided by `kpi_std`, log-shifted for medias), matching what Meridian's posteriors estimate. Compare like with like.
- `alpha_*`, `ec_*`, `slope_*` are scale-free and directly comparable to posteriors.

## Full funnel (present only when `mediator` is configured)

See [Full-funnel modelling](full-funnel.md) for the construction.

| Key | Shape | Meaning |
|---|---|---|
| `roi_total` | `(M+RF,)` | **True total ROI** per paid channel |
| `roi_remaining` | `(M+RF,)` | Direct (non-mediated) ROI |
| `roi_indirect` | `(M+RF,)` | ROI routed through the mediator |
| `indirect_revenue` | `(M+RF,)` | Indirect incremental revenue (KPI units) |
| `indirect_share_realized` | `(M+RF,)` | `roi_indirect / roi_total` |
| `mediator` | dict | Mediator metadata and series — see below |

`roi_total == roi_remaining + roi_indirect` holds **exactly** (`atol=0`), by
construction: the mediator is linear in adstocked media, so each channel's
contribution separates in closed form.

Note that `roi_m` / `roi_rf` are the **remaining** (direct) ROIs in a mediated
run — they come from the back-solved direct coefficients. Use `roi_total` when
you want the quantity a single-stage model estimates.

Ordering is **media channels then R&F channels**, matching Meridian's own
channel order rather than config order. Align by name using
`ground_truth["mediator"]["channel_names"]`, never by position.

### `ground_truth["mediator"]`

| Key | Meaning |
|---|---|
| `name` | Emitted column name |
| `alpha`, `max_lag` | Adstock on the media → mediator path |
| `base`, `target_cv` | Requested reporting level and variation |
| `index_scale` | **Solved** scale; `index_scale_requested` is what was configured |
| `noise_pct`, `observed` | Measurement noise; whether the column was emitted |
| `coefficient` | Mediator coefficient in the per-capita KPI equation (`1 / index_scale`) |
| `coefficient_scaled` | Same, on Meridian's transformed KPI scale |
| `theta` | `(M+RF,)` solved per-channel weights into the mediator |
| `channel_names` | Authoritative channel order for every array above |
| `indirect_share_requested` | `(M+RF,)` configured shares |
| `level_offset` | Constant added to keep the series positive (normally `0.0`) |
| `warmup_periods` | Periods treated as adstock warm-up |
| `series_gt` | `(G, T)` **emitted** series, including noise |
| `contribution_gt` | `(G, T)` **noiseless** causal contribution to per-capita KPI |

Ground truth is computed from `contribution_gt`, so mediator *measurement*
noise never pollutes the recorded decomposition — a model must contend with the
noise without the truth being contaminated by it.
