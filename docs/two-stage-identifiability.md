# Why two-stage models lose the mediated path

**Status:** findings from a measurement study, December 2026. A figures-and-charts
version of this document, including the placebo calibration and the downstream
re-validation, is at
<https://claude.ai/artifact/H58BhuYpCJJ36DEL1jh7iA>. Every number here
was measured on this simulator; where a claim was tested and failed, that is
recorded too.

## The one-paragraph version

A two-stage (full-funnel) MMM can converge cleanly, recover the right brand
channels in stage 1, get the lower-funnel ROIs right, and still report an
indirect effect that is a few percent of the truth. This is not a fitting
problem and no amount of tuning fixes it. The mediated path is identified only
by variation in the mediator's causal contribution that survives the geo
intercepts and time spline Meridian always fits. With always-on brand media,
almost none of it does: measured, **geo intercepts alone absorbed 99.4% of the
mediator's true contribution**, and handed the exact causal contribution as a
regressor the effect was still undetectable. Use
`screen_mediator_identifiability` to catch this at design time, in seconds,
before spending hours on MCMC.

## The failure is silent

This is what makes it dangerous. On a design that recovered 1.5% of the true
indirect effect, every standard diagnostic looked fine:

| Diagnostic | Value | Reads as |
|---|---|---|
| Stage 1 R-hat | 1.005 | converged |
| Stage 2 R-hat | 1.134 | converged |
| Stage 1 channel attribution error | 0.107 | good |
| False brand effect on lower funnel | 0.000 | no leakage |
| Lower-funnel total ROI coverage | covered | good |
| **Indirect effect recovered** | **1.5% of truth** | **broken** |
| **Indirect interval coverage** | **0 of 4 channels** | **broken** |

Convergence is not a specification check. We confirmed that four separate
times in this study.

## The mechanism

The indirect effect is a product:

```
indirect = (stage 1 incremental mediator) x (stage 2 mediator coefficient)
```

Stage 1 is robust. Stage 2's coefficient is the fragile factor, and it is
identified only by variation in the mediator's contribution that is orthogonal
to everything else stage 2 fits. Measured absorption, on a 25-geo, 156-week
design where the mediator carried 7.0% of conversions:

| Regressors partialled out | R² of the TRUE contribution |
|---|---|
| geo intercepts only | 0.9940 |
| + 40-knot time spline | 0.9959 |
| + direct media channels | 0.9968 |
| + controls | 0.9969 |

**Geo intercepts do essentially all of the absorbing.** The time spline adds
0.2 points and the direct media 0.1. Only 5.6% of the contribution's variation
survives, and against the KPI's residual noise that gives se ≈ 0.46 on a true
coefficient of 1.0 — so the data cannot distinguish the true effect from zero.

Why: brand media is typically always-on, so at a high adstock (alpha 0.88,
13-week lag) its adstocked contribution is nearly flat *within* each geo. The
contribution's variation is then almost entirely cross-geo scale (population x
media intensity) — exactly the dimension a geo intercept removes.

## The fix: flight the brand media

`MediaChannelConfig.flighting_cv` draws a persistent (AR(1)) geo x time burst
pattern, so campaigns differ by market. Persistence is the point: adstock
averages white noise away, so `impression_std` does **not** help.

Dose-response, holding effect size fixed (the mediator contributes 7.04% of
conversions in every arm, and YouTube's true ROI stays at 2.38):

| `flighting_cv` | R² on geo intercepts | free variation | slope | t | verdict |
|---|---|---|---|---|---|
| 0.0 | 0.9940 | 5.6% | -0.248 | -0.54 | not identified |
| 0.3 | 0.9789 | 11.1% | 0.164 | 0.71 | not identified |
| 0.6 | 0.9412 | 18.3% | 0.843 | 6.13 | ~~identified~~ |
| 1.0 | 0.8697 | 27.5% | 1.120 | 12.98 | identified |
| 1.5 | 0.7753 | 36.7% | 1.204 | 20.38 | identified |

> **Superseded, December 2026.** The `t` column above is an *unclustered*
> t-statistic, and it is not a valid test: measured against a placebo
> regressor it fired on 2-4 of every 10 draws. The verdicts at 0.6 were
> wrong. The table is kept because the R² and free-variation columns are
> deterministic and still hold.

Re-measured with geo-clustered errors and 5 seeds per point (25 geos,
156 weeks). Read the **slope range**, not the t column: the truth is 1.0, so
the spread across seeds *is* the design's accuracy.

| `flighting_cv` | R² on geo | free variation | slope over 5 seeds | clustered t | placebo FP (naive / clustered) |
|---|---|---|---|---|---|
| 0.0 | 0.9565 | 13.4% | **-1.16 .. 6.69** | -0.7 .. 3.8 | 2/10 / 0/10 |
| 0.3 | 0.8362 | 30.8% | -0.19 .. 2.17 | -0.3 .. 3.6 | 3/10 / 0/10 |
| 0.6 | 0.6245 | 47.1% | 0.37 .. 1.70 | 1.3 .. 5.1 | 4/10 / 0/10 |
| 1.0 | 0.4258 | 60.6% | 0.62 .. 1.38 | 4.2 .. 7.0 | 4/10 / 0/10 |
| 1.5 | 0.3031 | 70.1% | **0.75 .. 1.22** | 8.0 .. 9.8 | 3/10 / 0/10 |

At `flighting_cv` 0 the estimate flips sign between seeds. It tightens to
about ±25% only at 1.5. **The recommended minimum is 1.0, not 0.6.** True
total ROI is unchanged across the sweep (2.195 → 2.222), confirming flighting
alters only identifiability, never the causal truth.

### Two calibration facts the screen now respects

1. **The unclustered t-statistic is invalid here.** The regressor and errors
   are serially correlated and clustered within geo, so the OLS standard error
   treats correlated rows as independent. Placebo test — the true contribution
   from an *unrelated* simulation, which cannot have caused this KPI — cleared
   `|t| >= 2` in 2-4 of every 10 draws. Geo-clustered (CR1) errors: 0-1 of 10.
2. **Detectable is not accurate.** An always-on design returned clustered
   t = 3.76 with a slope of 2.38 on one seed and 6.69 on another. The verdict
   now requires the slope to be near 1.0 as well.

### What flighting actually bought, end to end

Fitting the full two-stage pipeline at `flighting_cv = 0.6` versus always-on:

| Metric | always-on | flighted |
|---|---|---|
| mean total ROI error | ~50% | **~18%** |
| upper-funnel total ROI coverage | mostly missed | **covered** |
| indirect effect recovered | 1.7-3.7% | 2.5-10.7% |
| indirect interval coverage | 0 of 4 | 0 of 4 |

**This is no longer an open question.** The residual failure at
`flighting_cv = 0.6` was not a handoff defect: at 0.6 the design's own slope
on *perfect* information ranges 0.37 to 1.70 across seeds. The attenuated end
of that range, compounded by stage-1 estimation error, is exactly what the
pipeline reported. The design was still underpowered; the screen passed it
only because of the uncalibrated t-statistic.

So flighting substantially fixes **total** effect estimation. It does **not**
fix the indirect/direct split: the model now gets each upper-funnel channel's
total effect roughly right while attributing nearly all of it to the direct
path. Since `total = indirect + remaining`, the decomposition stays wrong even
when the totals are right.

**This is an open finding and the most important caveat for practitioners: a
two-stage decomposition can be unreliable even when convergence, stage 1
attribution, and total ROIs all look healthy.** Treat the mediated share as the
least trustworthy output of a full-funnel model, and check it against a screen
or a holdout before acting on it.

## What did NOT cause the collapse

Recorded so nobody re-tests these. Each was measured, not assumed.

| Hypothesis | How it was tested | Verdict |
|---|---|---|
| Stage 2's time spline absorbs the mediator | knot sweep 8/16/40 | **Refuted** — fewer knots were worse (0.9% at 8 knots) |
| Geo-dominant mediator variance | synthetic A/B at matched variance splits | **Refuted** — 92.5% recovery at the same 87/5 split |
| `media_share_of_index` incoherence | fixed the bug, re-measured | Real bug, **not the cause** |
| Stage 1 prior handing back the answer | 7x sweep of `p_mean` (0.10/0.35/0.70) | **Refuted** — recovery moved 1.38% to 1.56% |
| Non-convergence | R-hat throughout | **Refuted** — 1.005-1.134 |
| Mediator lacks non-media dynamics | added `baseline_dynamics_cv`, re-measured | **Refuted** — no gain, and stage 1 got worse |
| Collinearity with the direct channels | R² with and without direct media | **Refuted** — adds 0.0009 |

The dynamics result is worth dwelling on, because it is the most instructive
near-miss. `baseline_dynamics_cv` adds variation to the **observed** index
while leaving the **contribution** untouched by design. It makes the index
realistic and changes nothing about identifiability. The lesson generalises:
*variation in the mediator you can see is not the same as variation in the
effect you are trying to measure.* Only the contribution matters, and only
brand-media flighting moves it.

## A warning about measuring "mediator quality"

A natural experiment is to contaminate a clean mediator to different degrees
and ask whether cleaner mediators model better. **Do not build the
contamination from the outcome.** We did, and it produced a confident,
completely spurious result: noisier mediators appeared to recover the indirect
effect *better* (2.5% / 7.8% / 10.7% for increasing contamination).

The diagnosis:

| variant | corr with TRUE brand | corr with SALES | indirect recovered | stage-2 t |
|---|---|---|---|---|
| clean | +0.975 | +0.052 | 2.5% | 5.70 |
| partial | +0.759 | +0.257 | 7.8% | 6.83 |
| raw | +0.511 | +0.329 | 10.7% | 6.35 |

Recovery tracks the **sales** correlation, not the brand correlation, and all
three are equally identified. The contamination was built from sales, so the
noisier variants correlate with the outcome by construction and stage 2 rewards
them with an inflated coefficient. Contaminate from plausible non-outcome
sources instead — navigational, support and jobs queries driven by brand size
and their own dynamics.

## How to use the screen

```python
from meridian_simulator import MeridianSimulator, screen_mediator_identifiability

result = MeridianSimulator(cfg).run()
report = screen_mediator_identifiability(result)
print(report)

if not report.identified:
    raise SystemExit("design cannot support a two-stage model; raise flighting_cv")
```

Read `free_variation_pct` and `t_stat`. `|t| >= 2` is the minimum bar, `>= 4`
comfortable. The screen runs no MCMC and takes seconds.

It tests a **necessary** condition, not a sufficient one: it asks whether the
true contribution is identifiable at all. Passing it does not guarantee the
full pipeline recovers the mediated share — as the end-to-end results above
show.

## What makes a good mediator

The identifiability finding above is one criterion. There are five, they fail in
different directions, and conflating them is why "the brand GQV is noisy" is too
vague a statement to act on.

| # | Criterion | What it demands | Failure mode | Bias | Fix |
|---|---|---|---|---|---|
| 1 | **VARIATION** | The mediator's *causal contribution* varies within geo, after geo intercepts and the time spline | Unidentified | collapse | Flight the media |
| 2 | **RELEVANCE** | Brand media measurably moves the mediator | Stage 1 is noise | collapse | More brand spend |
| 3 | **EXOGENEITY** | The mediator is not a descendant of the KPI | Demand backdoor | **UP** | Clean the index |
| 4 | **EXCLUSION** | Non-brand channels don't drive it except through brand | Double counting | **UP** | Clean the index |
| 5 | **PRECISION** | Limited independent measurement error | Attenuation | down (severe) | Clean the index / more data |

> **Corrected, 17 December 2026.** An earlier version of this section called
> criterion 5 "the benign one", on the grounds that attenuation does not invent
> an effect. That is true as a statistical statement and wrong as a business
> one. The quality ladder below fits the full two-stage model at six
> contamination levels and finds that attenuation **destroys the mediated path
> outright**: the upper-funnel channel's indirect ROI falls from 1.277 to 0.152
> against a true 1.21, an 87% understatement, and the recovered mediated share
> of that channel collapses from 54% to 8% against a true 55%. Understating
> upper funnel moves budget *out* of it. "Does not invent an effect" is not the
> same as "harmless". Criterion 5 is now graded as serious.

"The GQV is noisy" names criterion 5. Classical measurement
error attenuates the stage-2 coefficient toward zero and widens intervals,
without inventing an effect — but see the correction above: measured, that
attenuation is severe enough to reverse a budget decision on its own. Criteria
**3 and 4** remain the ones a semantic cleaning project fixes — `brand login`,
`brand customer service` and `brand jobs` track the customer base you already
have, and brand-search ads manufacture branded queries without moving brand
equity. Both bias the mediated path *upward*, the direction that argues for
moving budget into upper funnel on false evidence. That is the real case for
the work. What cleaning cannot do is rescue a design that fails criterion 1.

### Two batteries

```python
from meridian_simulator import assess_mediator, diagnose_mediator

assess_mediator(result)      # simulated: scores against ground truth
diagnose_mediator(           # real panel: dataframe only, no MCMC
    df, mediator="branded_gqv", kpi="conversions",
    brand_media=["youtube_impression", "tv_impression"],
    performance_media=["brand_search_impression"],
)
```

### Controlling mediator quality

`MediatorConfig` models the three contamination sources separately, with a
`quality` dial from 1.0 (pristine) to 0.0 (a raw export). All of it affects the
**emitted series only**: `roi_total`, `roi_indirect`, `roi_remaining` and the
causal contribution are bit-identical across the whole range, which is what
makes a quality study valid.

| quality | brand signal | demand backdoor | perf leakage | obs VARIATION | obs RELEVANCE | obs EXCLUSION | ground truth | observable |
|---|---|---|---|---|---|---|---|---|
| 1.00 | 100% | 0% | 0% | 92% | 0.83 | 0.00 | usable | usable |
| 0.90 | 92% | 4% | 1% | 91% | 0.78 | 0.02 | usable | usable |
| 0.75 | 71% | 18% | 4% | 91% | 0.61 | 0.06 | reject | reject |
| 0.50 | 40% | 40% | 10% | 92% | 0.36 | 0.15 | reject | reject |
| 0.25 | 24% | 53% | 13% | 93% | 0.21 | 0.27 | reject | reject |
| 0.00 | 15% | 60% | 15% | 93% | 0.14 | 0.43 | reject | reject |

The two batteries agree at every point; a test pins that. Note VARIATION stays
flat at 91–93% while the brand signal falls from 100% to 15% — contamination
adds variation too, so passing it means the index moves, not that it moves for
brand reasons.

### Three tests weakened or discarded after measuring them

- **Lead-lag does not work at realistic effect sizes.** We added `kpi_lag` to
  the simulator and tested for it. Against the mediator's own contribution the
  statistic recovers the lag exactly; against the KPI it reads 0, because the
  mediated path is 4.7% of the outcome and the raw correlation (max 0.07) is
  dominated by contemporaneous direct media. Advisory only.
- **The trailing-KPI threshold does not transfer.** Clear directional signal
  (0.0007 → 0.0080 as demand contamination rises), but a *clean* mediator
  scored 0.0007 on one design and 0.0124 on another, because the mediator
  genuinely drives the KPI so past KPI contains its own past. Ships with no
  default; calibrate against a clean simulated analogue.
- **An earlier demand model was undetectable by construction.** Driving
  contamination from raw baseline demand left every observable test flat: the
  geo-common part is absorbed by the time spline and the geo-specific part was
  white noise. Real navigational volume tracks a customer base, which is a
  stock, so it is now a trailing accumulation.

## Recommended defaults for a new full-funnel design

```python
MediatorConfig(
    name="branded_gqv",
    indirect_share={...},
    media_share_of_index=0.35,   # NOT target_cv; see below
    baseline_dynamics_cv=0.05,   # realistic index, no effect on identifiability
    kpi_lag=4,                   # brand builds, then sales follow
    quality=0.9,                 # or set the three contamination terms directly
)
# and on every brand channel feeding the mediator:
MediaChannelConfig(..., flighting_cv=1.0, flighting_rho=0.85)
# 1.0 is the minimum; use 1.5 if the MAGNITUDE of the indirect effect matters.
```

Prefer `media_share_of_index` over `target_cv`. The two are linked by an
identity that does not involve `base`:

```
media_share_of_index = target_cv / CV(signal)
```

so asking for a realistic-looking index (`target_cv` 0.15-0.25) when the
media-driven signal is smooth (CV ≈ 0.13) silently forces a media share above
1.0 — a negative non-media baseline, meaning media drives more than the whole
index. The series still looks plausible and nothing downstream complains, but
stage 1 is then asked to attribute more than the entire index to media.
The simulator now warns when this happens.

**What this defect does NOT do (corrected December 2026).** We previously
implied it made downstream expected values suspect. It does not. Holding the
design fixed and making only the share coherent (1.745 → 0.35) leaves
`roi_total`, `roi_indirect`, `roi_remaining` and the mediator's causal
contribution **bit-identical**: the share rescales the emitted index and the
mediator coefficient inversely, and the product is invariant. The only thing
that changes is the realism of the emitted series (minimum 49.0 → 89.8 against
a base of 100). It is an interpretability defect, not a numerical one, and the
earlier association with 4.3% recovery was confounded with the design being
always-on. Fix it for realism; fix flighting for identifiability.

## Does cleaning the brand GQV actually improve recovery? (measured)

This is the question the whole line of work started from, and until the
contamination model existed it could not be asked honestly: the original study
confounded mediator quality with identifiability, and its contamination was
driven by the outcome, so "noisy GQV works better" was reverse causality.

**Design, single factor.** 20 geos x 156 weeks, seed 7, `flighting_cv=1.0`,
`media_share_of_index=0.35`, `kpi_lag=0`, 36 knots, 4 chains x
(1000 adapt, 1000 burn-in, 1000 kept). Only `quality` varies. Two things are
held exactly fixed and were verified before any MCMC ran:

* the identifiability screen is **identical** at every rung — free variation
  76.2%, slope 1.39, geo-clustered t 8.50, `identified=True`;
* ground truth is **bit-identical** — `roi_total` [2.9603, 1.8311, 2.2060],
  `roi_indirect` [0.00, 0.36, 1.21].

So nothing about the design or the estimand moves. Only the emitted mediator
series does. All twelve fits converged (max R-hat 1.053).

**Result — AwarenessVideo, the upper-funnel channel, true indirect ROI 1.21:**

| quality | brand share of mediator variance | indirect ROI | 90% CI | covers truth | error | recovered mediated share (true 54.9%) |
|---|---|---|---|---|---|---|
| 1.00 | 1.000 | 1.277 | [1.175, 1.379] | yes | +5.6% | 54.1% |
| 0.90 | 0.982 | 1.370 | [1.284, 1.457] | no | +13.3% | 53.7% |
| 0.75 | 0.803 | 0.832 | [0.757, 0.909] | no | −31.2% | 36.2% |
| 0.50 | 0.464 | 0.361 | [0.312, 0.414] | no | −70.1% | 17.5% |
| 0.25 | 0.268 | 0.217 | [0.178, 0.259] | no | −82.1% | 10.7% |
| 0.00 | 0.168 | 0.152 | [0.118, 0.189] | no | −87.4% | 7.6% |

**Cleaning the mediator does improve recovery, strongly and monotonically.**
The direction is *attenuation*, not the upward bias predicted from the
exogeneity/exclusion argument — classical measurement error dominates this
contamination mixture. The intervals are tight and wrong, which is the usual
and dangerous signature of errors-in-variables: at quality 0.0 the 90% CI is
[0.118, 0.189] and the truth is 1.21.

**Which stage carries it.** OLS analogues of the two stages, residualised on
geo intercepts and a 36-knot spline, relative to the clean mediator:

| quality | stage 1 (brand → mediator) | stage 2 (mediator → KPI) | product |
|---|---|---|---|
| 1.00 | 1.000 | 1.000 | 1.000 |
| 0.90 | 0.977 | — | — |
| 0.75 | 0.942 | 0.678 | 0.639 |
| 0.50 | 0.884 | 0.327 | 0.289 |
| 0.25 | 0.826 | — | — |
| 0.00 | 0.769 | **0.097** | 0.075 |

> **Corrected, 18 December 2026 — what the stage-1 column measures.**
> An earlier version of this table called the stage-1 column a *slope*. It is
> not a derivative. The quantity is the **standard deviation of the fitted
> brand-explained component** of the mediator. Because brand media is
> bit-identical across rungs, that quantity is proportional to the
> derivative, so the comparison and every conclusion drawn from it stand.
> The values above are the re-measured ones; they differ from the figures
> published earlier (1.000 / 0.971 / 0.928 / 0.862 / 0.803 / 0.753) in the
> third decimal.

Stage 1 is barely touched; stage 2 collapses to a tenth. The damage is
textbook attenuation of the mediator as a *regressor*, not a failure to
predict it. That matters for the fix: more brand spend will not help, and
neither will a better stage-1 model. Only a less contaminated index will.

### Two cautions this study also produced

**Do not read channel-level accuracy as evidence of mediator quality.**
PerformanceDisplay (true indirect 0.36) reads 0.791 at quality 1.00 — 120% too
high with a *pristine* mediator — and lands almost exactly right, 0.375, at
quality 0.75. Attenuation there happens to cancel a pre-existing overstatement.
A single channel landing on its true value is not evidence of anything.

**A test in `Full_Funnel_Validation.ipynb` was vacuous.** `AnalyzerFullFunnel`
reports indirect ROI only for channels present in the **stage 1** model; a
channel absent from stage 1 gets indirect = 0 *exactly, by construction*.
PerformanceSearch returns 0.000 against a true 0.000 at every quality level —
arithmetic, not estimation. The "does the model invent a brand pathway for the
pure-performance channel?" check can never fail as written. Looking for a false
brand effect requires either the brand channels' own indirect estimates or a
pure-performance channel placed deliberately *into* stage 1.

### Replication across seeds

The ladder above is one seed per rung, which was its weakest point. The two
extremes were re-run on three further seeds (11, 23, 41), same design, 1000
kept draws, four chains.

| quality | seed 7 | seed 11 | seed 23 | seed 41 | mean | sd |
|---|---|---|---|---|---|---|
| 1.00 | 1.277 | 1.218 | 1.169 | 1.052 | **1.179** | 0.096 |
| 0.00 | 0.152 | 0.239 | 0.222 | 0.170 | **0.196** | 0.041 |

True indirect ROI is 1.21. The clean range is 1.052–1.277 and the contaminated
range 0.152–0.239: **no overlap**, and the worst clean seed is still 4.4x the
best contaminated one. The recovered mediated share is 44.7–56.7% clean
(true 54.9%) against 7.6–12.3% contaminated. The effect is far larger than seed
noise.

Two things this replication also settles:

* **The quality-0.90 overshoot was seed noise.** The original ladder read 1.370
  at 0.90 against 1.277 at 1.00. Clean-seed sd is 0.096, so that gap is about
  one standard deviation. It is not a real non-monotonicity, as the earlier
  caveat suspected.
* **Channel-level accuracy is worse than "not evidence" — it is erratic in both
  directions.** PerformanceDisplay (true indirect 0.36) read 0.791 clean on
  seed 7 and **0.980 contaminated on seed 23**, while reading 0.060 on seed 41.
  It is not consistently biased; it is unreliable. Never read a single
  channel's indirect estimate as a check on mediator quality.

One convergence note for the record: seed 23 at quality 0.00 reached max R-hat
1.115, above the 1.1 bar used here though below the 1.2 Meridian documents. It
is reported rather than dropped; excluding it moves the contaminated mean from
0.196 to 0.187 and changes no conclusion.
