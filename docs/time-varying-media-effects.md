# Time-varying media effects (Meridian 2.3)

Meridian 2.3.0 (released 2026-12-15) added **changepoints**: a paid channel's
media coefficient may step to a new level at dates you specify. This document
records what the feature actually does — read off the 2.3.0 source, not only the
docs — and how `meridian_simulator` reproduces it so recovery can be tested
against a known truth.

## The math, verified against source

From `meridian/model/changepoints.py` and `meridian/model/equations.py` in
2.3.0. A channel's changepoints split the window into `J+1` intervals; `j(t)` is
the interval containing period `t`. The coefficient is

```
beta_{g,t,i} = exp(beta_i + eta_i * Z_{g,i} + zeta_i * varphi_{i,j(t)})   # log_normal (default)
beta_{g,t,i} =     beta_i + eta_i * Z_{g,i} + zeta_i * varphi_{i,j(t)}    # normal
```

with `Z_{g,i} ~ Normal(0,1)` the geo deviation, `varphi_{i,j} ~ Normal(0,1)` the
interval deviation, and `zeta_i >= 0` its scale. Five properties follow, and each
one constrains how a simulator must implement it:

1. **Piecewise constant, not smooth.** `interval_weights` builds a binary
   indicator matrix whose columns each sum to 1 — every period belongs to
   exactly one interval. It is not a random walk, spline, or Gaussian process;
   Meridian's math page says explicitly that it does not model smooth
   time-varying coefficients.
2. **The interval deviation is shared across geos.** `varphi` is indexed by
   `(channel, interval)` only. So a changepoint moves *every* geo's coefficient
   by the same proportion (log-normal) or the same amount (normal). A change
   that truly hit only some geos is therefore misspecified, and pooled across
   all of them.
3. **The coefficient multiplies media AFTER adstock and Hill.**
   `time_varying_coefficients` scales `beta_gx`, which multiplies the
   transformed media. Adstock and Hill parameters themselves are *not*
   time-varying. The practical consequence: media carried over from before a
   changepoint is valued at the *new* interval's coefficient. Meridian
   documents this as exact when the change acts at outcome time and an
   approximation when it affects only media execution, with overlap confined to
   `max_lag` periods after each changepoint.
4. **The treatment prior stays on the whole window.**
   `_calculate_time_varying_beta_x` back-solves `beta_i` so that total
   incremental outcome *including* the time effect matches the ROI, mROI or
   contribution prior. There is no per-interval prior, and Meridian says to use
   separate channels if you need one.
5. **Changepoint dates are fixed, not estimated.** There is no posterior over
   timing, so no timing uncertainty is propagated anywhere.

New posterior parameters: `beta_m`, `beta_gm`, `zeta_m`, `varphi_m` (and the
`_rf` counterparts), over dims `changepoint_media_channel`,
`changepoint_rf_channel`, `changepoint_interval`. `zeta_m` has prior
`HalfNormal(0.5)` by default — against `eta_m`'s `HalfNormal(1.0)`, encoding
that a coefficient varies about half as much across time as across geos.

### The diagnostic, and the trap in it

Meridian's documented check is the **coefficient shift**:

```
shift_k = exp(zeta * (varphi[k] - varphi[0]))      # log_normal
```

There is no library function for it — the docs show manual numpy over
`inference_data.posterior` — so this package wraps it as
`posterior_coefficient_shift`. Two traps, both honoured by that wrapper:

* **Never read `varphi` alone.** The model fits "no change" by shrinking `zeta`
  toward zero, which leaves `varphi` only weakly constrained near its standard
  normal prior. A wide `varphi` posterior means nothing on its own.
* **Ignore the padding.** `varphi` is padded to the largest interval count
  across channels, and padded entries hold unused prior draws. Asking for an
  interval a channel does not have returns noise; the wrapper raises instead.

Meridian gives no numeric threshold for "little evidence of change" — only that
a posterior concentrated near 1 (or near 0 under normal effects) means drop the
changepoint.

### What is blocked, and what merely isn't promised

`_raise_if_changepoints` in `analysis/optimizer.py` is called from exactly four
places: `WeeklyOptimizationGrid`, `MultiModelBudgetOptimizer`,
`BudgetOptimizationProcessor` and `ReachFrequencyOptimizationProcessor`. Those
hard-fail. `Analyzer.incremental_outcome` has **no such guard**.

That distinction matters to this project, because the docs list full-funnel MMM
as unsupported with changepoints, while `AnalyzerFullFunnel` is a vendored demo
class rather than library code and nothing in 2.3.0 stops it running. Treat
"unsupported" as "not promised and not tested by Google", not as "blocked".

## Using it in the simulator

```python
MediaChannelConfig(
    name="TV", target_roi=2.0, max_lag=8, flighting_cv=0.6,
    changepoints=["2025-01-06"],      # or period indices: [52]
    interval_multipliers=[1.0, 1.6],  # TRUE effect of each interval
)
```

`interval_multipliers` is `exp(zeta * varphi_k)` given directly, rather than
`zeta` and `varphi` drawn. A validation simulator needs the truth to be exact
and chosen: `interval_multipliers[k] / interval_multipliers[0]` is then exactly
the coefficient shift the posterior is supposed to recover, so a recovery test
has an unambiguous target.

Ground truth appears under `gt["changepoints"]`:

| key | meaning |
|---|---|
| `coefficient_shift` | the TRUE shift per interval, against interval 0 — score recovery on this |
| `roi_by_interval` | realised ROI within each interval, Meridian's definition |
| `interval_multiplier_tm` | `(n_times, n_channels)`, the step function itself |
| `beta_gtm` | `(n_geos, n_times, n_channels)` coefficient, on the Meridian scale |
| `interval_starts` | per-channel interval start indices |

`roi_m` and `roi_rf` keep their existing meaning: **whole-window** ROI, which is
what Meridian's treatment prior applies to. So `target_roi` means the same thing
with changepoints as without.

### Three subtleties worth knowing before you trust a number

**Interval ROI is not the coefficient shift.** With a true multiplier of 2.0 the
measured interval ROI ratio came out 1.62, not 2.0, because interval ROI also
moves with the flighting pattern and media cost. Meridian's own docs say to
compare coefficients, not ROI. A test is pinned so that these never coincide.

**`target_roi` targets EXPECTED ROI, not realised.** `beta_m` is solved so
`E[ROI] == target_roi` under `beta_gm ~ LogNormal(beta_m, eta)`; the realised
value differs by the `beta_gm_dev` draw. An interval multiplier reweights which
periods dominate the spend-weighted average, and `beta_gm` varies by geo, so the
realised whole-window ROI shifts slightly. Measured on a 12-geo RF channel: at
`beta_rf_std=0` the realised ROI equals the target to 4e-7 and is completely
invariant to the multiplier; at `beta_rf_std=0.1` it moves 3.5e-4 at a 1.5x
shift and 5.8e-4 at 2.0x. The solver is exact; the drift is geo heterogeneity.

**A national model is refused.** The skill spec rejects changepoints at
`n_geos=1`: Meridian errors when a changepoint coincides with a knot in a
national model, and one observation per period gives almost no power to separate
a media-effect shift from a baseline shift in `mu_t`.

## Scoring a fit

```python
from meridian_simulator import score_changepoint_recovery

mmm = model.Meridian(input_data=data, model_spec=spec.ModelSpec(
    enable_aks=True,                        # docs: recommended with changepoints
    changepoints={"TV": ["2025-01-06"]},
))
mmm.sample_posterior(n_chains=4, n_adapt=1000, n_burnin=1000, n_keep=1000)
print(score_changepoint_recovery(result, mmm))
```

`enable_aks=True` matters: the default places a knot at every period, so *any*
changepoint coincides with one and Meridian warns. In a national model that is
an error at `sample_posterior`.

## Google's own guidance, condensed

Use a changepoint only for a known, dated, substantial event — a creative
overhaul, a structural targeting or bidding change, a platform algorithm change.
Rules of thumb from the recommendations page: the change should affect **>50%**
of the channel's spend, the channel should carry **>5%** of total media spend,
and intervals should be **at least a quarter (13 weeks)** and longer than
`max_lag`. Start with one changepoint on one or two channels.

Do **not** use them for recurring seasonal peaks, arbitrary regular dates,
routine campaign optimisation, budget-mix changes, or a channel launched
mid-window. Those are baseline time effects or already handled by a static
coefficient; knots or controls are the right tool.

---

## Changepoints and the full funnel

Google's 2.3 documentation lists full-funnel analysis as **unsupported** with
changepoints. That is a documentation statement, not an enforced guard:
`_raise_if_changepoints` is called from four optimiser surfaces only, and
`Analyzer.incremental_outcome` has no guard at all. The combination therefore
*runs*. Whether it is *correct* is a separate question, and we tested it.

### The library mechanism is sound

The vendored `AnalyzerFullFunnel` delegates to `get_incremental_kpi` and
obtains its parameters from `yield_batched_distribution_tensors`. That
generator expands `beta_gm` into its time-varying `(geo, time, channel)` form
internally, via `_coefficients_by_time`, whenever the model has changepoints
and `beta_gm` is in the requested parameter list -- which
`_get_causal_param_names` always puts there. Both stages get correctly
time-varying coefficients without the full-funnel class knowing changepoints
exist.

The earlier worry was the opposite: that `_get_causal_param_names` omits
`zeta_m` and `varphi_m` (it does), and that the full-funnel class would
therefore silently compute with static betas. It does not, because the
expansion happens inside the batching generator rather than in the caller.

### Two real structural limits

**1. The mediator's own coefficient cannot be time-varying.** `changepoints`
accepts a mapping from *paid media or reach-and-frequency* channels only. In
the two-stage recipe the mediator enters stage 2 as `organic_media`, and
`BETA_GOM` is not among the parameters the changepoint expansion handles. So
"brand equity started converting to sales at a different rate" is not
expressible in Meridian 2.3. Only "a brand channel started building brand
equity at a different rate" is -- and only through stage 1.

**2. A changepoint shifts a brand channel in *both* stages, and the simulator
now reflects that.** Up to this build the simulator applied a brand channel's
interval multiplier only to its direct stage-2 path. The mediator series came
out bit-identical to the static run (max difference exactly `0.0`), so a
stage-1 changepoint fit was estimating a shift that did not exist in the data
generating process -- a misspecification test wearing the costume of a
recovery test. The multiplier is now applied to the adstocked
brand-to-mediator path before `theta` is solved, so:

* the emitted index carries the shift, which is what makes the stage-1
  changepoint estimable at all;
* `theta` is re-solved against the shifted path, so each channel's
  **whole-window indirect ROI still binds exactly** -- measured `0.0`
  difference against the static run across multipliers `[1.0, 1.6, 0.7]`,
  `[1.0, 0.5, 2.5]` and `[1.0, 3.0, 3.0]`;
* the per-interval indirect ROI moves, as it should.

A changepoint on a channel with no `indirect_share` leaves the mediated path
untouched, to within `1e-9`.

Seven tests in `tests/test_changepoints.py::TestMediatedPathHonoursChangepoints`
pin this behaviour, including the regression that the mediator series must
actually move.

### Measured: the decomposition is wrong, and Google's warning is right

The combination runs. It also converges cleanly. And it produces an
**incorrect decomposition**. Measured at 20 geos x 156 weeks, a changepoint on
AwarenessVideo (a brand channel, present in both stages) with a true shift of
**1.6 in both stages**, 4 chains x 1000 draws, `enable_aks=True`, correct date:

| quantity | static run | changepoint run | truth |
|---|---|---|---|
| AwarenessVideo indirect ROI | 1.277 [1.175, 1.379] **covered** | 1.400 [1.316, 1.489] **not covered** | 1.210 |
| PerformanceDisplay indirect ROI | 0.791 [0.660, 0.936] | 0.562 [0.443, 0.690] | 0.360 |
| stage-1 coefficient shift | n/a | 1.478 [1.439, 1.519] **not covered** | 1.600 |
| stage-2 coefficient shift | n/a | **0.589** [0.517, 0.653] **not covered** | 1.600 |
| max R-hat (stage 1 / stage 2) | 1.029 / 1.022 | 1.017 / 1.017 | - |

The stage-2 estimate is not merely biased, it points **the wrong way**: 0.589
against a true 1.6. Nothing in the fit reports a problem -- R-hat is 1.017.

**The mechanism.** When a brand channel has a changepoint, stage 2 contains
two regressors that both jump at the same date: the channel's own transformed
media, and the mediator, whose contribution rises by a factor of 1.674 across
the boundary. Meridian **cannot give the mediator a time-varying
coefficient**, because `changepoints` covers paid media and R&F only and the
mediator enters as `organic_media`. So the only parameter available to express
a change at that date is the channel's own `beta`, while the mediator's
already-shifted values silently absorb much of the effect. The two paths are
perfectly confounded in time, and the split lands wrong.

This is not a defect in the vendored analyzer, and not something a larger
sample fixes: it is an identification failure created by the combination
itself. The static run reproduced our 2.2.2 numbers exactly (1.277 /
[1.175, 1.379] / 0.791), so there is no regression -- only this interaction.

**Recommendation: do not put a changepoint on a channel that appears in stage
1.** A changepoint on a stage-2-only channel does not create this confound,
because that channel has no mediated path. Google lists full funnel as
unsupported with changepoints; our measurement supports that, and locates it.

> **Practical note.** The knot-overlap warning fired in stage 1 *despite*
> `enable_aks=True` (`Changepoints on a knot: AwarenessVideo: 2022-07-25`).
> AKS reduces but does not guarantee the absence of overlap; read the warning
> rather than assuming the flag handled it.

### What still needs care

* The changepoint **date is fixed, not estimated**, in both stages. A
  recovery result where the fitted date matches truth exactly is flattering;
  date misspecification is untested.
* With three or more intervals the `(zeta, varphi)` parameterisation is
  over-parameterised -- `K + 1` parameters for `K - 1` identified ratios -- so
  read shifts only through `exp(zeta * (varphi_k - varphi_0))`, never
  `varphi` alone.
* Stage 1 and stage 2 are fitted **sequentially**, so stage-2 inference
  conditions on a point summary of stage 1 and does not propagate stage-1
  changepoint uncertainty.

## Measured: changepoint-date misspecification

The recovery table above holds the fitted changepoint date equal to the true one.
That is the assumption that most flatters it, so we measured what happens when the
date is wrong. Truth held fixed (TV shift 1.6 at period 78, `max_lag=8`,
`flighting_cv=0.6`, 20 geos x 156 weeks, seed 7, `enable_aks=True`); only the date
passed to `ModelSpec(changepoints={"TV": [...]})` varies.

| offset (weeks) | fitted shift | 90% CI | weighted-mean prediction | covers truth | `zeta` | max R-hat | TV ROI err |
|---:|---:|---|---:|:--:|---:|---:|---:|
| -26 | 1.324 | [1.297, 1.351] | 1.456 | no  | 0.372 | 1.047 | -5.81% |
|  -8 | 1.530 | [1.501, 1.560] | 1.551 | no  | 0.466 | 1.102 | -3.59% |
|  -2 | 1.602 | [1.572, 1.632] | 1.589 | yes | 0.454 | 1.010 | -2.75% |
|  -1 | 1.604 | [1.575, 1.635] | 1.594 | yes | 0.457 | 1.008 | -2.66% |
|   0 | 1.622 | [1.593, 1.651] | 1.600 | yes | 0.462 | 1.009 | -2.01% |
|  +1 | 1.575 | [1.546, 1.605] | 1.591 | yes | 0.448 | 1.011 | -2.54% |
|  +2 | 1.519 | [1.492, 1.547] | 1.578 | no  | 0.426 | 1.010 | -3.28% |
|  +8 | 1.498 | [1.469, 1.526] | 1.522 | no  | 0.416 | 1.017 | -2.95% |
| +26 | 1.325 | [1.301, 1.350] | 1.404 | no  | 0.351 | 1.008 | -2.97% |

### The mechanism

Contribution is `beta(t) * x_transformed(t)`, so when the fitted split sits at the
wrong period the least-squares-optimal interval coefficient is the **media-weighted
mean of the true coefficient path** over that interval (weights = the channel's
transformed media summed over geos). Both directions therefore attenuate toward
1.0: too early, interval 1 contains pre-change weeks; too late, interval 0 contains
post-change weeks.

The weighted-mean model explains the estimates better than "truth" does
(mean |est - prediction| 0.042 vs mean |est - truth| 0.095; coverage 6/9 vs 4/9),
so the mechanism is right in kind. It is not the whole story: at +/-26 the realised
attenuation overshoots the prediction by ~0.08-0.13, which the analytic argument
cannot produce because it ignores adstock blurring the boundary and the time spline
absorbing part of the mismatch.

### What this costs you, and what warns you

**Cost.** Two weeks off already breaks coverage of the truth. Half a year off in
either direction loses about 45% of the excess (1.6 -> 1.325, near-symmetric). The
90% intervals stay about +/-0.03 wide at every offset: they do **not** widen as the
date drifts, so the model is confidently wrong.

**Warning: none.** Across all nine fits, max R-hat is 1.008-1.102 with no trend in
the offset (the worst R-hat, at -8, is not the worst-biased fit). `zeta` falls only
from 0.462 to ~0.35 at the extremes, which is within run-to-run noise and is not a
quantity anyone reads as a date diagnostic. TV's whole-window ROI error stays at
-2.0% to -5.8%, essentially the same 2-3% gap that is present at the *correct* date
(the pre-existing realised-vs-target offset documented in the configuration
reference, not a changepoint artifact) -- the +26 fit looks perfectly healthy at
-2.97%. Meridian's own "Changepoints on a knot" warning fired at +2 and +26, but
that is about spline overlap, not date correctness: wrong signal, wrong cause.

> **Treat the changepoint date as an assumption, not a finding.** Meridian 2.3 fixes
> changepoint dates rather than estimating them, and no diagnostic it reports will
> tell you the date is wrong. Justify the date from outside the model -- a known
> relaunch, a contract start, a creative refresh -- and say in the write-up that the
> magnitude is conditional on it.

**One usable heuristic.** The recovered shift is maximised at the true date and
falls monotonically in both directions outside +/-1 week. Refitting over a grid of
candidate dates and taking the argmax of the recovered shift located the true
changepoint to within one week here. It costs one MCMC run per candidate, and it is
the only thing in this study that detects misspecification at all.

## The changepoint identifiability screen

### Why it exists

The recovery table above reports -0.2% to +2.4% error for shifts 0.6-2.0. That
is a property of **the design it was measured on**, not of changepoint
estimation. On a different design -- same shift (1.6), same date, same seed,
same 20 geos x 156 weeks -- MCMC returned **1.112 [1.025, 1.202]** against a
true 1.600, with max R-hat 1.015 (*better* than its static control's 1.032),
`zeta_m` R-hat 1.001, and every ROI in the two-stage decomposition covered.
Nothing in the fit output indicated that the shift was unrecoverable.

`screen_changepoint_recovery` is the pre-flight check. It refits the shift by
OLS on the simulated KPI using the **true** transformed media -- the best case
any sampler could face, since it has perfect knowledge of adstock and Hill and
(at the default `kpi_noise_pct=0.0`) no observation noise. If the shift does not
come back here, it will not come back from MCMC.

```python
from meridian_simulator import MeridianSimulator, screen_changepoint_recovery

result = MeridianSimulator(cfg).run()
d = screen_changepoint_recovery(result, "TV")
print(d["verdict"], d["surrogate_shift"], d["beta_main_error_pct"])
```

> ## RETRACTED, 21 December 2026 -- the screen is EXPERIMENTAL
>
> This section previously presented the screen as validated against MCMC on
> three designs and safe to gate on. **That is withdrawn.**
>
> On the shipped example `time_varying_changepoint.json` the screen returned
> **NOT IDENTIFIED** (surrogate 2.063) while a full MCMC fit of the same data
> recovered **1.547 [1.433, 1.675]**, covering the true 1.600 with max R-hat
> 1.023. A **false positive on a design that works.**
>
> Ablation located the trigger, and it is neither noise nor population:
> **adding a third media channel** flips the surrogate from 1.721 to 0.981 on
> otherwise identical data. Four channels gives 1.282, so it is not even
> monotone in channel count, and giving each geo its own coefficient (matching
> the true model) does not fix it (0.968). The earlier "validated failure" case
> also had three channels, so that success was confounded.
>
> The screen is only known to behave on **two-channel** designs and no boundary
> has been characterised. It now returns `LIKELY IDENTIFIED` /
> `LIKELY NOT IDENTIFIED` / `INCONCLUSIVE` with a `reliability` field, refuses
> to assert failure outside two channels, and carries a caveat on every result.
> **Never gate on it. Corroborate with a fit.**

### What to read, and what not to

**Read `surrogate_shift` as a weak diagnostic.** Its behaviour against MCMC:

| design | surrogate | MCMC | agree |
|---|---:|---:|:--:|
| date study (TV, `cv=0.6`, cheap CPM) | 1.721 | 1.622 | yes |
| ffs2 (PerfSearch, `cv=1.0`, default CPM) | 0.055 | 1.112 \* | yes |
| ffs2 with `n_knots=4` baseline | 1.784 † | 1.621 [1.551, 1.693] | yes |
| **shipped `time_varying_changepoint.json`** | **2.063** | **1.547 [1.433, 1.675]** | **NO -- false positive** |

† 1.784 at the default (time dummies, the most conservative absorber); 1.700
at `fit_knots=36`. Both predict recovery, and the fit recovered: 1.621, covering
the true 1.600 with max R-hat 1.030. **This is the direction the screen had not
previously been tested in** -- it now correctly predicts a recovery, not only a
failure. The surrogate carries a small positive bias (+0.08 to +0.16) because it
has no prior.

\* The surrogate says 0.055 and MCMC says 1.112 because the surrogate has no
prior. When the data carry no information about the shift, `HalfNormal(0.5)` on
`zeta` pulls the posterior to just above 1.0 and reports a **tight** interval,
because the tightness comes from the prior rather than from evidence. Both
agree on the thing that matters: the shift is not in the data.

**Do NOT read the summary statistics as a verdict.** Two of them look like
natural pass/fail criteria and are not:

> **`free_variation_share` is not a sufficient statistic.** It was our first
> candidate and it failed. Two designs matched at ~16% behaved completely
> differently (surrogate 1.721 against 0.581), and one design recovered at 9.9%
> while another failed at 12.4%. It is reported for diagnosis only.

> **The surrogate's clustered t is not trustworthy**, which is why the shipped
> function does not return one. The surrogate runs on a noiseless KPI, so its
> residual is not estimation error -- it is whatever the regressor basis fails
> to span. Across the sweep it ranged -1.9 to +4.0 with no clean correspondence
> to the recovered shift.

### What the failure actually is

The diagnostic that localised it is `beta_main_error_pct` with
`x_relative_variation`:

| design | true beta_pre | OLS beta_main | main error | x mean (max) | rel. variation |
|---|---:|---:|---:|---:|---:|
| date study | 13.903 | 11.710 | -15.8% | 0.330 (0.739) | 0.370 |
| ffs2 | 1.854 | 4.115 | **+122.0%** | **0.743 (0.974)** | **0.195** |

The broken design does not fail to identify *the shift*. It fails to identify
**the channel's coefficient at all**: the main effect is off by +122% and the
interaction comes out negative (-3.887 against a true +1.117). The cause is
visible in the last two columns. PerformanceSearch's transformed media sits at
0.74 with a maximum of 0.97, pressed against the Hill ceiling, where the series
barely moves in relative terms. A near-constant regressor multiplied by a step
indicator is close to the step itself, so the main effect and the shift trade
off freely.

**A large `beta_main_error_pct` means the shift cannot be identified, because
the coefficient it multiplies is not identified.** Check that first.

### Levers that do and do not help

Measured on the broken design via the surrogate (seconds per row):

| change | surrogate shift (true 1.6) |
|---|---:|
| baseline | 0.055 |
| drop the mediator from stage 2 | 0.057 |
| `max_lag` 2 or 13 | 0.055 / 0.051 |
| `flighting_cv` 0.3 / 0.6 / 2.0 | -0.565 / -0.222 / 0.363 |
| cheap CPM | 1.023 |
| cheap CPM + `cv=0.6` | 0.829 |
| `n_knots=4` in the **simulated** baseline | 1.784 |

Fitted knots are **not** a rescue: the broken design fails at 4, 8, 16, 24, 36,
52, 78 knots and at time dummies alike (0.581 down to 0.055), while the working
design recovers at every one of them (1.575 to 1.721). Dropping the mediator
changes nothing -- independently confirming the MCMC discriminator, which moved
only from 1.112 to 1.173 when the mediator was removed from stage 2.

> **`kpi_noise_pct` defaults to 0.0** (`config.py:1074`), so every changepoint
> result in this document was fitted on a KPI with no observation noise. All of
> them are best cases, and the real-world identifiability bar is **higher** than
> anything measured here, not lower.

### Reconstruction self-check

The screen rebuilds the transformed media from ground truth, which has two
traps that silently produce a plausible but wrong answer: the KPI is assembled
**per capita** and then multiplied by population, and `ground_truth['beta_gtm']`
is stored **divided by `kpi_std`**. Getting either wrong gave a relative
reconstruction error of 0.72-1.07 and surrogate shifts of 0.99 and -2.50 --
numbers that looked like findings. The function now validates the
reconstruction against the simulated KPI and **raises** rather than returning a
result if it does not match (observed error after the fix: 2.7e-08).

## Feature interactions (productisation audit)

A 24-combination matrix crosses changepoints and the two-stage mediator against
R&F channels, organic media, non-media treatments, promo events, heterogeneous
population, KPI noise, national geography, collinear distractors and endogenous
variables. For each it checks that the ground-truth decomposition still
reconstructs the KPI, that `coefficient_shift` is exact, and that Meridian
accepts the emitted data and builds a model. **All 24 pass.** Two real issues
came out of running it.

### National models: `enable_aks=True` is the wrong advice

| model | changepoint on a knot |
|---|---|
| geo (`n_geos > 1`) | warning; sampling proceeds |
| national (`n_geos = 1`) | **`ModelFittingError` at `sample_posterior`** |

Measured: with `n_geos=1` and a changepoint, **`enable_aks=True` selected a
colliding knot and the fit died**, while an explicit `knots=12` sampled cleanly
on the same data. This reverses the general guidance elsewhere in this document.
In a national model, choose the knot count yourself:

```python
from meridian_simulator import changepoint_safe_knots

d = changepoint_safe_knots(n_times=156, changepoint_indices=[78], preferred=36)
d["recommended"]   # a knot count with no knot on a changepoint
```

Meridian places integer knots at `np.linspace(0, n_times-1, n_knots)` cast to
int (`meridian/model/knots.py:144`), so collisions are predictable rather than
something to discover at sampling time. The rule was validated on six knot
counts: 28, 30, 32 and 34 were predicted to collide with a changepoint at index
40 of an 80-period window and all four raised `ModelFittingError`; 21 and 27
were predicted clear and both sampled.

### Fixed: reach could exceed impressions

Meridian warned that the simulator's own R&F output had `frequency < 1` where
`reach > 0`, and says it will raise in a future major version. Cause: reach is a
rounded normal draw, which on rare cells (~1 in 6,000, seed-dependent) landed
above the impression count -- impossible, since every reached user received at
least one impression. Reach is now clipped to impressions. The clip consumes no
randomness, so simulations with no offending cell are bit-identical; the golden
R&F scenario had none and all 9 golden masters stayed exact. After the fix:
**0 offending cells in 24,826 across 20 seeds**.
