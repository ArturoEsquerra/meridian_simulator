# Verified failure modes

Every item here was hit and diagnosed in real use. Read this before debugging.

## 1. Meridian version / backend matrix

Meridian 2.0 changed `backend/config.py` so `_DEFAULT_BACKEND = Backend.JAX`
(1.x was TensorFlow). `meridian_simulator` builds TensorFlow tensors.

| Meridian | Backend | Status |
|---|---|---|
| 1.x | TensorFlow | ✅ works |
| 2.x | TensorFlow (forced) | ✅ works — verified bit-identical output to 1.x |
| 2.x | JAX (its default) | ❌ broken |

Symptoms on 2.x + JAX:

```
InvalidArgumentError: cannot compute Einsum as input #1 was expected to be a
float tensor but is a double tensor
```
or an error about interpreting an argument "as an abstract array … EagerTensor".
Under JAX, `np_float_dtype` is `float64` unless `jax_enable_x64` is unset, and
JAX ops reject TF EagerTensors outright — a dtype cast alone does not fix it.

**The fix, in every script and notebook:**

```python
import os
os.environ['MERIDIAN_BACKEND'] = 'tensorflow'   # BEFORE `import meridian`
```

It must run **before** Meridian is imported, including transitively via
`meridian_simulator`. If Meridian is already imported the variable has no
effect — restart the kernel. `meridian_simulator.utils.check_meridian_compat()`
raises a `RuntimeError` with remediation text on the broken combination, and
`SimulationConfig.run()` calls it, so you get a clear error rather than a dtype
mystery.

The package pins `google-meridian>=1.6,<2`, so a fresh install avoids this. It
bites when something else in the environment pulled 2.x.

## 2. The unwired-prior bug — the most important one

Computing prior values into a variable and never passing them to
`ModelSpec(prior=...)`:

```python
alpha_prior = tfp.distributions.Beta(...)          # computed
mmm_spec = model_spec.ModelSpec(knots=26)          # ...and never used
```

Meridian silently falls back to `alpha_m ~ Uniform(0, 1)` and **nothing in the
output says so**. This was present in every solution notebook for months while
the notebook printed "Adstock priors were placed in the model: ✅".

Measured impact of fixing it on one dataset: posterior alphas went from
~0.46–0.72 (credible-interval width 0.83) to 0.228 / 0.534 / 0.181 / 0.433 /
0.675 / 0.608 against true values 0.25 / 0.55 / 0.20 / 0.45 / 0.70 / 0.60 — CI
width down 47%. ROI was essentially unchanged (6/6 coverage either way), which
is exactly why nobody noticed.

**Always assert, never assume:**

```python
assert type(mmm_spec.prior.alpha_m).__name__ == 'Beta', 'prior did NOT attach'
_a = np.atleast_1d(np.asarray(mmm_spec.prior.alpha_m.parameters['concentration1']))
_b = np.atleast_1d(np.asarray(mmm_spec.prior.alpha_m.parameters['concentration0']))
np.testing.assert_allclose(_a / (_a + _b), alpha_means, atol=1e-5)
```

Related: do not fabricate priors (`np.random.beta(2, 2)` is not a prior) and do
not hardcode prior moments in printed summaries — derive them from the
distribution object you actually passed.

## 3. `KeyError: 'max_rhat'`

`analyzer.rhat_summary()`'s DataFrame schema has changed across Meridian
releases, so `pd.DataFrame(an.rhat_summary())['max_rhat']` breaks on some
versions. Match on the substring and fall back to the raw tensors:

```python
def max_rhat(an):
    try:
        s = an.rhat_summary()
        if hasattr(s, 'columns'):
            col = next((c for c in s.columns if 'rhat' in str(c).lower()), None)
            if col is not None:
                return float(pd.to_numeric(s[col], errors='coerce').max())
    except Exception:
        pass
    return float(max(np.nanmax(np.asarray(v)) for v in an.get_rhat().values()))
```

## 4. Mean vs median ROI

ROI posteriors are right-skewed, so posterior **mean > median**. Two reasons the
mean is the right headline:

* The simulator back-solves `beta_m` to hit a target **E[ROI]** — an
  expectation. Comparing a target mean to an estimated median is not
  like-for-like.
* Meridian's own `_central_tendency_and_ci_by_prior_and_posterior` uses the mean
  as primary (`include_median=False` by default), so its summary tables and the
  optimiser are mean-based.

Report both; headline the mean; use the credible interval for coverage tests.

## 5. Spend shares and the media revenue share are not config fields

Neither is settable directly. Spend is `units × cost_per_unit`:

* **cost per unit** sets the channel's share of the mix,
* **total spend** sets media's share of revenue.

Both are solved by the fixed-point loop in `simulate.py:calibrate()`. It
converges because changing a cost only re-solves that channel's back-solved
media coefficient, leaving the target ROIs intact.

Note `cost_gtm = impressions * cpm` in `media.py` — there is **no division by
1000**, despite the field being named `cpm_*`. It is a cost *per unit*. Getting
this wrong puts total spend off by 1000×.

## 6. `target_roi` is an expectation, `TRUE_ROI` is the realisation

`beta_m = ln(ROI_target · C_m / eff_m) − η_m²/2` targets `E[ROI]`. The recorded
`ground_truth['roi_m']` is the realised scalar for the sampled dataset, and can
sit 5–20% off the target on an unlucky draw.

Score against `TRUE_ROI`. Scoring against `target_roi` charges the model for the
simulator's own sampling noise. `simulate.py` emits a warning whenever the drift
exceeds 15% — pass it on rather than quietly presenting the requested number.

## 7. Colab install failures

Two distinct ones, both seen:

* **`CalledProcessError` from pip** — the repo had modules at the root with no
  `pyproject.toml`.
* **Silent `ModuleNotFoundError` after a successful pip** — setuptools'
  `[tool.setuptools.packages.find] include = ["meridian_simulator*"]` finds zero
  packages if the modules are not inside a `meridian_simulator/` directory, and
  **builds an empty wheel while exiting 0**.

So never trust pip's exit code. Verify the import landed, and fall back:

```python
def _importable(mod):
    importlib.invalidate_caches()
    return importlib.util.find_spec(mod) is not None
```

## 8. Analyzer API shapes and names

Mistakes made and corrected:

* `expected_outcome()` **aggregates geos and times by default** — returns
  `(chains, draws, 1)`, not a time series. Pass
  `aggregate_geos=False, aggregate_times=False, use_kpi=True` for the
  geo×time array.
* A `tau + mu` "fit" is **baseline only** and produces nonsense R²/MAPE
  (−13.5 was observed). Use the real posterior predictive.
* Posterior predictive p-values must compare like with like: observed *total* vs
  the posterior predictive of the *total*. A mismatched statistic gives PPP =
  0.00.
* `P(baseline < 0)`: `tau_g` lives in **transformed** space, so thresholding it
  directly is meaningless. Use `analyzer.negative_baseline_probability()`.
* `BudgetBounds`, `mroi()` and `n_time_periods` **do not exist**. The real API is
  `optimizer.BudgetOptimizer(mmm).optimize(fixed_budget=..., budget=...,
  spend_constraint_lower=..., spend_constraint_upper=...)`,
  `analyzer.marginal_roi()`, and `DataTensors` for `new_data`.

## 9. Column naming

The simulator's output convention, which the Meridian `DataFrameInputDataBuilder`
expects:

| Variable | Column |
|---|---|
| Paid impressions | `{channel}_impression` |
| Paid spend | `{channel}_spend` |
| R&F | `{channel}_reach`, `{channel}_frequency`, `{channel}_spend` |
| **Organic media** | `{channel}_impression` — **same suffix as paid**, not `_organic_impression` |
| Controls | `{var}_control` |
| Distractors / promo flags | the bare name, no suffix |
| KPI | `conversions`, `revenue_per_conversion`, `population`, `geo`, `time` |

Because paid and organic share the `_impression` namespace, their names must be
unique across both lists. `spec_lib.normalize()` enforces this.

The time column must be named `time` — the builder's default `time_col`.
Renaming it to `week` produces
`DataFrame is missing one or more columns from [..., 'time']`.

## 10. Reach & frequency channels: three separate traps

All three were found by testing a spec that mixed an R&F channel in among
impression channels. None of them surface when every channel is impression-based.

**(a) R&F spend is billed on impressions, not reach.** `media.py` computes
`cost_gtm = all_imp * cpm`, and `all_imp` for an R&F channel is **reach x
frequency**. Calibrating a cost-per-unit against the reach sum alone overstates
the units, so the solved cost comes out low and the channel overshoots its
budget — observed: 33.7% of spend against a requested 18%. Divide by
`reach * frequency`.

**(b) Meridian orders paid channels media-then-R&F, not in your order.**
`analyzer.roi()` columns follow Meridian's ordering, so a spec listing
`[search, youtube(rf), meta, ooh, tv]` yields ROI columns ordered
`[search, meta, ooh, tv, youtube]`. Zipping your own channel list against those
columns silently attributes every ROI to the wrong channel. Build the label list
as `MEDIA + RF`.

**(c) `alpha_m` does not cover R&F channels.** Carryover for R&F lives in a
separate `alpha_rf` parameter. A single Beta prior array sized to *all* paid
channels is the wrong shape. Build one prior per parameter, each sized and
ordered to its own channel group, and assert both attached.

## 11. Convergence is not optional, and the default settings must earn it

Measured on a 20-geo x 140-week, 4-channel dataset:

| Settings | max R-hat | Worst ROI error |
|---|---|---|
| 2 chains x 600 draws, 300 adapt | **2.614** | 49% |
| 4 chains x 1000 draws, 500 adapt | **1.027** | 42% |

Two lessons, not one. The light settings do not converge on a geo model of this
size, so they are not a reasonable default — but note that convergence alone did
**not** fix the worst channel. R-hat is a necessary gate, not a correctness
proof. Check it first and stop reading if it fails; then diagnose recovery
separately.

The whole notebook (4 calibration simulation passes + a 4-chain fit) runs in
about 6 minutes on an Apple Silicon laptop. Budget 15-30 minutes on a free Colab
CPU runtime.

## 12. `seasonal_flighting` makes media genuinely unidentifiable

A channel with `seasonal_flighting > 0` has its weekly activity modulated by the
baseline seasonal wave — a planner buying into high season. That is realistic
and it is also a real confound: the time-varying intercept and the knots absorb
part of the channel's effect, and the lost credit transfers to whichever channel
correlates with it.

Observed: TV at `seasonal_flighting: 0.25` recovered 17.5% low while YouTube
came out 42% high and outside its 90% interval — a transfer, visible as one
channel being high by roughly as much as another is low.

So: **do not add `seasonal_flighting` to a dataset that is meant to demonstrate
clean recovery**, and do not add it at all unless the user asked for a harder
dataset. When it is present, lower `baseline.knots` to leave media some variance
to explain, and expect imperfect recovery by design.

## 13. Fit does not detect a miscategorised variable

A model with a distractor left in the controls will fit the KPI about as well as
a correct one, because the baseline and controls absorb whatever media loses.
R², MAPE and the predictive bands all look fine. The only things that move are
the **media parameters**.

So: never conclude "the model is fine" from fit statistics. Check ROI recovery
against truth when you have it, and when you do not, check the Search/media
volume metrics' correlation with your demand controls, the implied unit
economics, and an incrementality test.

## 14. `population_scaled_controls` breaks identification of index controls

Meridian recommends population-scaling query-volume controls, and for real data
that is correct: GQV is a *count* that grows with population. The simulator's
context variables are **indices** -- an AR(1) series around a fixed mean (e.g.
100), on the same scale in every geo. Population-scaling them imposes a
geo-varying rescaling the generative process never had, and `gamma_c` / `xi_c`
stop being identified.

Measured (156 weeks x 20 geos, 4 chains x 1000 draws), max R-hat:

| config | with `population_scaled_controls` | without |
|---|---|---|
| full-funnel Stage 2 | 4.15 | **1.010** |
| single-stage (no mediator) | 8.33 | **1.013** |

The worst parameter is the control coefficient, which is what points at the
cause. **Do not copy `population_scaled_controls` from Google's demo notebooks
when fitting simulated data**, unless you have configured the control to be
count-like rather than index-like.

## 15. Too few knots is ruinous, and R-hat will not warn you

Fitting the Stage 2 model at several knot counts against a true simulated
baseline of 10 knots (156 weeks x 20 geos, 4 chains x 1000 draws):

| model knots | max R-hat | mean abs ROI error |
|---|---|---|
| 5 | 1.011 | **91.0 %** |
| 10 (= truth) | 1.010 | 32.8 % |
| 20 | 1.088 | **20.7 %** |
| 36 | 1.019 | 21.7 % |

Three things follow:

1. **Err high, not low.** Baseline variation the spline cannot represent is
   absorbed by the media coefficients instead, which is what produces the 91%
   error at 5 knots. Over-parameterising costs almost nothing.
2. **Matching the true knot count is not optimal** -- 20 beat 10.
3. **Convergence is not a specification check.** The 5-knot model converged
   beautifully (R-hat 1.011) while being 91% wrong. A clean R-hat says nothing
   about whether the baseline is flexible enough.

Knot count has essentially no effect on convergence once pitfall 14 is fixed
(all configurations <= 1.09), so do not reach for knots when diagnosing R-hat.

## 16. Full funnel is not the fragile part

A common assumption is that two-stage (full-funnel) modelling is harder to
converge than single-stage. Measured on the same data, same sampling budget:

| model | max R-hat |
|---|---|
| full funnel (mediator as `organic_media`, saturation `none`) | 1.010 |
| single-stage, mediator dropped | 1.013 |

They are indistinguishable. When a full-funnel model will not converge, look
first at pitfalls 14 and 11 -- not at the two-stage structure.

Note also that some Stage 2 parameters are **structurally unused** and have
flat posteriors by construction, so a naive `max(R-hat)` over all parameters
will condemn a converged model:

- `ec_om`, `slope_om` -- the mediator's saturation parameters, unused precisely
  because `saturation_spec` sets it to `"none"`;
- `slope_m` -- fixed by a `Deterministic` prior by default.

They appear as all-NaN, which is also what raises Meridian's own "All-NaN axis
encountered" warning. Drop parameters whose R-hat is entirely NaN before
taking the maximum.
