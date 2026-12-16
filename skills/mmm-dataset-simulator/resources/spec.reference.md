# Spec reference

A spec is a JSON object. Only `date_range` and `channels` are required;
everything else defaults sensibly. Run `scripts/validate_spec.py` after writing
one.

Omitted values are filled by **archetypes** keyed on the name you give. That is
deliberate: a user who says only "Google Search, ROI 2.5x" should still get a
short carryover and click-scale volume. Set a field explicitly only when the
user asked for that specific behaviour.

## Minimal example

```json
{
  "name": "us_retailer_2024_2026",
  "date_range": {"start": "2024-01-01", "end": "2026-08-31"},
  "channels": [
    {"name": "google_search", "spend_share": 0.20, "true_roi": 2.5},
    {"name": "tv",            "spend_share": 0.80, "true_roi": 0.7}
  ]
}
```

## Top level

| Field | Default | Meaning |
|---|---|---|
| `name` | `"simulated_market"` | Slugged; used for every output filename. |
| `business` | `""` | One-line description; appears in the notebook title block. |
| `seed` | `2026` | Change this to get a different draw of the *same* design. The fastest fix when a realised `TRUE_ROI` lands far from its target. |
| `date_range` | **required** | `{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}`. Snapped to the first Monday on/after `start`; whole weeks only. Minimum 52 weeks. |
| `geography` | `{"level": "national"}` | See below. |
| `kpi` | see below | |
| `channels` | **required** | Paid media. At least one. |
| `organic_channels` | `[]` | Unpaid media: affects KPI, has no spend, so no ROI. |
| `controls` | `[]` | Real control variables, with genuine causal effect. |
| `collinear_distractors` | `[]` | Zero causal effect; collinear with population or a control. |
| `endogenous_distractors` | `[]` | Zero causal effect; driven by media or by the KPI. |
| `promo_events` | `[]` | Structural multiplicative KPI lifts. |
| `experiments` | `[]` | Simulated incrementality studies → Meridian calibration priors. |
| `baseline` | see below | Trend, seasonality, knots, noise. |

## `geography`

| Field | Default | Meaning |
|---|---|---|
| `level` | `"national"` | `"national"` (1 geo), `"us_states"`, `"mx_states"`, `"uk_regions"`, or `"custom"`. |
| `n_geos` | `20` | For a named set: how many to take, largest-first. Ignored for `national`. |
| `geo_names` | — | Required when `level` is `"custom"`. |

Geo-level models need **≥ 5 geos**; 2–4 is rejected as badly identified. Real
place names are used as labels, but **populations are simulated draws**, not
census figures. The generated notebook states this.

## `kpi`

| Field | Default | Meaning |
|---|---|---|
| `type` | `"non_revenue"` | `"non_revenue"` (unit count + `revenue_per_kpi`, the usual choice) or `"revenue"`. |
| `label` | `"conversions"` | Display label. The CSV column stays `conversions` so the Meridian builder keeps working. |
| `media_revenue_share` | `0.30` | Fraction of total revenue that media causes. Solved by calibration. Allowed 0.02–0.75; real businesses sit at 0.10–0.40. |
| `noise_pct` | `0.03` | Multiplicative observation noise CV on the final KPI. `0.01` very clean, `0.10` messy real-world. |

Raising `media_revenue_share` too far makes calibration diverge — there is not
enough baseline to support the implied spend. The error says so.

## `channels[]` (paid)

| Field | Default | Meaning |
|---|---|---|
| `name` | **required** | Slugged. Also selects the archetype. |
| `spend_share` | **required** | Share of total investment. Renormalised if the set does not sum to 1 (a warning is emitted). |
| `true_roi` | **required** | Target **expected** ROI. See the warning below. |
| `kind` | `"media"` | `"media"` (impressions) or `"rf"` (reach & frequency). |
| `adstock` | archetype | `alpha_m`, geometric weekly decay, `[0, 1)`. |
| `saturation_ec` | archetype | Hill half-saturation point on scaled media. Higher = saturates later. |
| `volume` | archetype | Relative weekly units per capita. Clicks are ~50× rarer than impressions, which is what makes a Search cost-per-unit look like a CPC. |
| `unit` | archetype | `"clicks"` or `"impressions"`. **Label only** — the column is always `{name}_impression`. |
| `seasonal_flighting` | `0.0` | `[0, 1]`. Above 0, weekly activity is modulated by the baseline seasonal wave — planners buying *into* high season. This is the media/seasonality confound; it makes a dataset meaningfully harder. |

> **`true_roi` sets the EXPECTED ROI.** The coefficient is back-solved so
> `E[ROI] ≈ true_roi`; the realised ROI of the sampled dataset is `TRUE_ROI` in
> the truth summary, and can differ by 5–20%. Always score models against
> `TRUE_ROI` and always report it to the user alongside what they asked for.

### Archetypes

Matched on the longest substring of the channel name. Recognised tokens:

`search`, `sem`, `shopping`, `pmax`, `affiliate`, `youtube`, `video`,
`display`, `meta`, `facebook`, `instagram`, `tiktok`, `social`, `audio`,
`radio`, `podcast`, `ooh`, `print`, `cinema`, `tv`.

Roughly: search-type → adstock 0.20, late saturation, click volume;
social/video → adstock 0.45–0.55, impression volume; TV/OOH → adstock
0.65–0.70, early saturation, huge volume. Anything unrecognised gets adstock
0.45 / ec 1.1 / impressions.

## `organic_channels[]`

| Field | Default | Meaning |
|---|---|---|
| `name` | **required** | Must not collide with a paid channel name — both export `{name}_impression`. |
| `beta_mean` | `0.5` | Effect size on the KPI. |
| `adstock` | archetype | |
| `saturation_ec` | archetype | |

No spend, so no ROI. Use for organic search, organic social, email, PR.

## `controls[]`

| Field | Default | Meaning |
|---|---|---|
| `name` | **required** | Exported as `{name}_control`. |
| `effect` | archetype | Coefficient mean. **Negative for things that suppress sales** (price, CPI, unemployment). |
| `ar1` | archetype | Temporal persistence `[0, 0.95]`. Macro series ≈ 0.85; weather ≈ 0.3. |
| `trend` | archetype | Linear drift per week. |

Recognised names: `gqv*`/`query*`/`search_volume`, `gdp`, `cpi`, `inflation`,
`unemployment`, `consumer*`/`confidence`, `price`, `competitor`,
`distribution`, `weather`/`temperature`.

## `collinear_distractors[]`

Built as `coefficient * source + intercept + N(0, noise_std)`. **Zero causal
effect on the KPI.** They test whether an analyst checks VIF instead of
throwing every column into the model.

| Field | Default | Meaning |
|---|---|---|
| `name` | **required** | Exported under this exact name (no suffix). |
| `source` | `"population"` | `"population"` or the name of one of your `controls`. |
| `coefficient` | `1.0` | |
| `intercept` | `0.0` | |
| `noise_std` | `0.05` | Small → near-perfect collinearity (VIF → ∞). Larger weakens it. |
| `round_decimals` | `null` | `0` for integer-like counts (store counts, households). |

## `endogenous_distractors[]`

Built as `base + scale * [weight * normalize(lagged driver) + (1-weight) * noise]`.
**Zero causal effect.** These are *symptoms*, not causes — query volume rising
after a YouTube burst, or anything driven by the KPI itself. Including them as
controls soaks up media credit and biases ROI down. The nastier trap, because
VIF often will not flag them.

| Field | Default | Meaning |
|---|---|---|
| `name` | **required** | |
| `driver` | `"kpi"` | `"kpi"` (reverse causality) or a paid channel name (mediator). |
| `lag` | `1` | Weeks the driver is lagged by. |
| `weight` | `0.65` | Share of variance from the driver, `[0, 1]`. |
| `base` | `50.0` | |
| `scale` | `10.0` | |

## `promo_events[]`

| Field | Default | Meaning |
|---|---|---|
| `name` | **required** | |
| `weeks` *or* `dates` | **one required** | 0-based week indices, or `["YYYY-MM-DD", ...]` converted against the simulation start. |
| `lift_pct` | `0.25` | Fractional KPI lift. |
| `lift_geo_std` | `0.05` | Geo-level jitter on the lift. |
| `baseline_only` | `true` | `true`: lift applies only to the non-media KPI, so recorded ROIs stay **exactly** true. `false`: lift scales total KPI, so true ROI on those weeks runs above the recorded value. Prefer `true` unless the user wants media/promo synergy. |
| `include_flag_in_output` | `true` | `false` withholds the flag column — use for a blind challenge, so analysts must engineer it. |
| `allow_negative_lift` | auto | Set automatically when `lift_pct < 0`. Models stockouts and demand collapses. |

## `experiments[]`

Simulates a lift study: measures the channel's true ROI over a window, then
reports a noisy (optionally biased) point estimate and standard error — the two
numbers a vendor actually delivers. Moment-matched into a LogNormal `roi_m`
prior, with a `roi_calibration_period` mask for windowed studies.

| Field | Default | Meaning |
|---|---|---|
| `channel` | **required** | Must match a paid channel. |
| `name` | `"{channel}_lift_study"` | |
| `start_week` / `end_week` | `null` / `null` | Both null = full duration. Both set = windowed. Setting only one is an error. |
| `se_pct` | `0.15` | SE as a fraction of true ROI. `0.10` well-powered; `0.30` noisy. |
| `bias_pct` | `0.0` | Systematic bias. **Negative models the common real case** of a short-horizon test missing long-term effects (`-0.20` captures 80% of truth). A deliberately biased experiment is a calibration trap. |

## `baseline`

| Field | Default | Meaning |
|---|---|---|
| `knots` | `min(26, n_times/6)` | Time-varying intercept flexibility. More knots fit the baseline tighter and can starve media of variation. |
| `trend` | `0.004` | Linear drift per week. |
| `annual_amplitude` | `2.0` | 52-week seasonal wave. `0` disables. |
| `semiannual_amplitude` | `0.6` | 26-week wave. `0` disables. |
| `noise_std` | `0.4` | Additive per-capita noise inside the baseline (distinct from `kpi.noise_pct`). |

## Recipes

**Clean teaching dataset** — no distractors, `noise_pct: 0.01`, no flighting.
Models should recover ROI within a few percent.

**Realistic client-like dataset** — 3 controls, 2–3 collinear distractors, 1
endogenous distractor, `noise_pct: 0.05`, `seasonal_flighting: 0.25` on TV.

**Hard challenge** — the above plus an endogenous distractor driven by the
best-performing channel, a promo with `include_flag_in_output: false`, and an
experiment with `bias_pct: -0.25` so naive calibration pulls the wrong way.

**Incrementality demo** — one windowed experiment with `se_pct: 0.10`, plus a
second with `bias_pct: -0.3` to contrast good and bad calibration.

---

## `brand_mediator` (optional object) — full funnel

Builds a brand-equity mediator so each channel's ROI splits into
`indirect` (media → brand equity → KPI) and `remaining` (direct).
**When present, every channel's `true_roi` is its TOTAL ROI.**

| Field | Default | Notes |
|---|---|---|
| `name` | `"branded_gqv"` | Emitted column name. Must not collide with any channel or variable. |
| `indirect_share` | **required** | Map of paid channel name → fraction of that channel's total effect routed through brand equity. Each in `[0, 1)`; exactly 1.0 is rejected because it leaves no direct effect to solve against. Channels omitted have **no** brand pathway, and a correct model must estimate their indirect ROI as 0. |
| `adstock` | `0.85` | Carryover on the media → mediator path, in `[0, 1)`. Brand effects decay slower than response effects, so this is usually above a channel's own adstock. |
| `max_lag` | `13` | Adstock window for that path. |
| `base` | `100.0` | Level the emitted index sits at. |
| `target_cv` | `0.15` | Relative variation of the emitted series. Solved, not hand-tuned. Real branded-search indices move ~0.10–0.25. |
| `noise_pct` | `0.0` | Multiplicative measurement noise on the emitted column. Ground truth is computed from the noiseless signal, so this does not pollute the scoring key. |
| `include_in_output` | `true` | Set `false` to withhold the column, making the mediated effect unobservable — a useful control condition. |

Every channel in `indirect_share` must have a `true_roi`, since the split is a
fraction of it. Requires Meridian 2.x to *fit* (the analyzer class is 2.x-only);
simulating works on any supported version.

---

## Geo realism fields

Opt-in; defaults reproduce the simulator's historical behaviour exactly.

### `geography`

| Field | Default | Notes |
|---|---|---|
| `heterogeneous_population` | `false` | Right-skewed populations instead of uniform. Default uniform gives max/min ≈ 9.6; real US states ≈ 67. Rejected for national (single-geo) models. |
| `population_cv` | `1.1` | Target spread when the above is on. Reproduces the 50-state max/min ratio; use ≈1.3 to match CV and Gini instead. |
| `population_values` | `null` | Explicit per-geo populations, length `n_geos`. Overrides both draws and consumes no randomness. |

### Per-channel (paid and organic)

| Field | Default | Notes |
|---|---|---|
| `geo_intensity_cv` | `0.0` | Cross-geo variation in per-capita media intensity. `0.0` is an exact no-op. **Without it, spend is almost a deterministic function of population** (measured corr +0.998, per-capita spend CV 3.7%), so the geo dimension carries little independent information about media response. ≈0.35 is realistic. Total volume is preserved, so the spend calibration is unaffected. |
| `geo_intensity_pop_corr` | `0.0` | Correlation between per-capita intensity and log population, in `[-1, 1]`. Positive = larger geos targeted harder per head (urban skew), which creates genuine population-media confounding. Only active when `geo_intensity_cv > 0`. |

Both are rejected for national (single-geo) models, where they have no meaning.
