# Fitting and grading a Meridian model

The generated notebook already does all of this. Read this when asked for
modelling work beyond it, or when a user's own model is behaving oddly.

## The correct sequence

```python
import os
os.environ['MERIDIAN_BACKEND'] = 'tensorflow'      # FIRST, before any meridian import
```

### 1. Categorise every column

This is the step that decides whether the model is right, and no downstream
diagnostic will tell you if you get it wrong. Each column is exactly one of:

| Category | Builder method | Typical |
|---|---|---|
| Paid impression media | `with_media` | search, social, video, TV |
| Paid reach & frequency | `with_reach` | YouTube, CTV when R&F is available |
| Organic media | `with_organic_media` | organic search/social, email, PR |
| Controls | `with_controls` | GDP, CPI, price, weather, competitor spend |
| Non-media treatments | `with_non_media_treatments` | promo flags, distribution changes |
| **Excluded** | — | collinear and endogenous distractors |

```python
from meridian.data.data_frame_input_data_builder import DataFrameInputDataBuilder

input_data = (DataFrameInputDataBuilder(kpi_type='non_revenue')
    .with_kpi(df, kpi_col='conversions')
    .with_revenue_per_kpi(df, revenue_per_kpi_col='revenue_per_conversion')
    .with_population(df, population_col='population')
    .with_media(df,
                media_cols=[f'{c}_impression' for c in MEDIA],
                media_spend_cols=[f'{c}_spend' for c in MEDIA],
                media_channels=MEDIA)
    .with_controls(df, control_cols=[f'{c}_control' for c in CONTROLS])
    .build())
```

`kpi_type='non_revenue'` + `with_revenue_per_kpi` is the normal pairing: the KPI
is a unit count, revenue is derived, and ROI comes out in currency. The time
column must be named `time`.

**Exclusion rules.** Drop a candidate control when any of these holds:

* It is a **mediator** — downstream of media. Query volume rising after a video
  burst is media's effect, not a confounder. Controlling for it removes the
  effect you are trying to measure.
* It is **reverse-caused by the KPI** — anything that moves because sales moved.
* It is **collinear** with something already in the model (VIF ≳ 10) and adds no
  independent information.

VIF catches the third. The first two need causal reasoning, and VIF will often
look innocent — which is what makes endogenous distractors the harder trap.

### 2. Set priors, then prove they attached

Meridian's default `alpha_m ~ Uniform(0, 1)` is uninformative. Funnel knowledge
is real information: say it.

```python
# Beta(a, b) from mean mu and concentration kappa: a = mu*kappa, b = (1-mu)*kappa
# kappa = 10 -> sd ~ 0.12-0.15
alpha_means = np.array([0.20, 0.45, 0.55, 0.70], dtype=np.float32)
KAPPA = 10.0
alpha_prior = tfp.distributions.Beta(
    concentration1=(alpha_means * KAPPA).astype(np.float32),
    concentration0=((1 - alpha_means) * KAPPA).astype(np.float32), name='alpha_m')

prior = prior_distribution.PriorDistribution(alpha_m=alpha_prior)
mmm_spec = model_spec.ModelSpec(knots=26, prior=prior)   # <- the easy line to forget

assert type(mmm_spec.prior.alpha_m).__name__ == 'Beta', 'prior did NOT attach'
```

See `pitfalls.md` §2 for why that assertion matters more than it looks.

**Never set a prior from the realised ground truth and then claim recovery.**
Priors come from domain knowledge. The truth is the scoring key, and using it
twice makes the score meaningless.

### 3. Calibrate on experiments when you have them

An incrementality study gives a point estimate and a standard error. Moment-match
to a LogNormal `roi_m` prior — `sigma² = ln(1 + SE²/PE²)`, `mu = ln(PE) − sigma²/2`:

```python
cal = result.ground_truth['experiment_calibration']
roi_prior = tfp.distributions.LogNormal(
    cal['roi_mu'].astype(np.float32), cal['roi_sigma'].astype(np.float32), name='roi_m')
mmm_spec = model_spec.ModelSpec(
    knots=26,
    prior=prior_distribution.PriorDistribution(alpha_m=alpha_prior, roi_m=roi_prior),
    roi_calibration_period=cal['roi_calibration_period'],   # None for full-duration
)
```

`roi_calibration_period` is a boolean `(n_media_times, n_media_channels)` mask
restricting the ROI prior to the study window — the right choice for a windowed
test, since calibrating a whole-duration prior on a six-week study assumes the
test period is representative.

**The trap:** a study with `bias_pct < 0` (short-horizon, missing long-term
effects) will pull the posterior toward the wrong answer if you calibrate hard
on it. A tight `se_pct` on a biased study is the worst combination.

### 4. Sample

```python
mmm = meridian_model.Meridian(input_data=input_data, model_spec=mmm_spec)
mmm.sample_prior(500)
mmm.sample_posterior(n_chains=2, n_adapt=300, n_burnin=300, n_keep=600, seed=42)
```

Then check R-hat with the schema-robust helper from `pitfalls.md` §3. Under 1.1
is the bar. If it is marginal, raise `n_adapt` and `n_keep` and refit — do not
interpret a model that has not converged.

## Diagnostics, and what each one can actually detect

| Check | Detects | Does **not** detect |
|---|---|---|
| R-hat < 1.1 | sampler trouble | any specification error |
| R², MAPE | whether the model reproduces the KPI | miscategorised variables, wrong ROI |
| Posterior predictive band coverage | mis-stated uncertainty | bias absorbed by the baseline |
| Prior-vs-posterior movement | parameters the data informed | whether the posterior is *right* |
| `negative_baseline_probability()` | implausible baseline | |
| Residual autocorrelation | missing seasonality / trend structure | |
| ROI recovery vs truth | everything — but only in simulation | |

The headline: **fit is necessary and nowhere near sufficient.** A model with a
distractor in the controls fits about as well as a correct one, because the
baseline absorbs whatever media loses. Only the media parameters move.

Useful calls:

```python
an = analyzer.Analyzer(mmm)
an.predictive_accuracy().to_dataframe()
an.expected_outcome(aggregate_geos=False, aggregate_times=False, use_kpi=True)
an.roi(use_kpi=False)            # (chain, draw, channel)
an.marginal_roi()
an.negative_baseline_probability()
```

Report ROI as the **posterior mean** with the median beside it — see
`pitfalls.md` §4.

## Scoring recovery

```python
roi = np.asarray(an.roi(use_kpi=False)).reshape(-1, n_channels)
for i, ch in enumerate(PAID):
    d = roi[:, i]
    lo, hi = np.percentile(d, [5, 95])
    covered = lo <= TRUE[ch] <= hi
```

Three numbers worth reporting, in this order:

1. **Coverage** — how many true ROIs fall inside their 90% credible interval.
   This is the honest test, because it accounts for uncertainty.
2. **Mean absolute error** on the posterior mean.
3. **Direction** — a systematic one-directional miss indicates bias; a scattered
   one indicates noise.

A single exclusion at 90% nominal coverage is expected, not a bug. Say so rather
than over-reading it.

## `meridian_grader`

Private package (Google Drive, not on GitHub or PyPI). Install from wherever it
lives:

```python
from meridian_grader import MeridianGrader
gt = dict(result.ground_truth)
gt['channel_names'] = list(result.channel_names)
report = MeridianGrader(mmm, ground_truth=gt).run_all()
report.summary()
```

`ground_truth` is optional; without it the recovery and trap checks are skipped
and the rest still run. `run(check_ids)` runs a subset; a crashing check scores
zero and records the traceback rather than aborting the report.

The 15 registered checks:

| Area | Checks |
|---|---|
| Data handling | `multicollinearity`, `trap_variables_excluded`, `variable_categorization` |
| Sampler & fit | `convergence`, `prior_posterior_learning`, `model_fit`, `ppp`, `baseline`, `residuals` |
| Results | `media_impact`, `roi_estimates` |
| Ground truth | `roi_recovery` (GT1, reports both mean and median), `adstock_recovery`, `adstock_priors` (B6), `experiment_calibration` (GT3) |
