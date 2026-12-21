# Choosing a brand mediator: a checklist with numbers

A two-stage (full-funnel) MMM measures upper-funnel media through a
**mediator** -- an observable stand-in for brand equity, usually branded Google
Query Volume (GQV). The model is only as good as that variable.

"The brand GQV is noisy" is true and too vague to act on. Noise enters in at
least five distinct ways, **they fail in different directions**, and the fix
differs for each. This document is the checklist, with the measured
consequence of each failure.

Everything here was measured on simulated data with a known answer. Where a
number appears, the study that produced it is named.

---

## Part 1 — The five criteria

| # | Criterion | What it demands | Failure mode | Direction of bias | Fix |
|---|---|---|---|---|---|
| 1 | **VARIATION** | The mediator's *causal contribution* varies within geo, after geo intercepts and the time spline | Unidentified | collapse | Flight the brand media |
| 2 | **RELEVANCE** | Brand media measurably moves the mediator | Stage 1 is noise | collapse | More brand spend |
| 3 | **EXOGENEITY** | The mediator is not a descendant of the KPI | Demand backdoor | **UP** | Clean the index |
| 4 | **EXCLUSION** | Non-brand channels don't drive it except through brand | Double counting | **UP** | Clean the index |
| 5 | **PRECISION** | Limited independent measurement error | Attenuation | **down, severely** | Clean the index / more data |

**Criteria 1 and 2 make the answer unknowable. Criteria 3 and 4 make it too
big. Criterion 5 makes it too small.** A project that "cleans the GQV" is
usually aimed at 3, 4 and 5 -- and that is the right target -- but it will not
rescue a design that fails 1.

---

## Part 2 — Criterion 1 is the one that catches people

This is the criterion that fails silently on well-funded, well-run brand
programmes, because the thing that breaks it is *consistency*.

Stage 2 always fits geo intercepts and a flexible time spline. Those absorb
anything smooth. If brand media is always-on and roughly proportional across
regions, the mediator's causal contribution is almost entirely cross-geo scale
(population x media intensity) -- exactly the dimension a geo intercept
removes.

Measured, on a 25-geo, 156-week design where the mediator carried 7.0% of
conversions: **geo intercepts alone absorbed 99.4%** of the mediator's true
contribution. Only 5.6% of its variation survived, giving a standard error of
about 0.46 on a true coefficient of 1.0 -- the data cannot distinguish the real
effect from zero.

### The fix is flighting, and the threshold is higher than it looks

`flighting_cv` controls how much brand spend varies week to week and region to
region. Persistent (AR(1)) flighting survives adstock; white noise does not.

Measured with geo-clustered errors, 5 seeds per row (25 geos, 156 weeks). The
truth is 1.0, so **the spread of the slope across seeds is the design's
accuracy**:

| `flighting_cv` | R² on geo intercepts | free variation | slope over 5 seeds | clustered t |
|---|---|---|---|---|
| 0.0 | 0.9565 | 13.4% | **−1.16 .. 6.69** | −0.7 .. 3.8 |
| 0.3 | 0.8362 | 30.8% | −0.19 .. 2.17 | −0.3 .. 3.6 |
| 0.6 | 0.6245 | 47.1% | 0.37 .. 1.70 | 1.3 .. 5.1 |
| 1.0 | 0.4258 | 60.6% | 0.62 .. 1.38 | 4.2 .. 7.0 |
| 1.5 | 0.3031 | 70.1% | **0.75 .. 1.22** | 8.0 .. 9.8 |

At `flighting_cv = 0` **the estimate flips sign between seeds**. It tightens to
about ±25% only at 1.5.

> **Recommended minimum: `flighting_cv = 1.0`**, not 0.6.

True total ROI is unchanged across the sweep (2.195 → 2.222), confirming that
flighting alters only *identifiability*, never the causal truth. End to end,
moving from always-on to flighted took mean total ROI error from ~50% to ~18%
and moved upper-funnel coverage from "mostly missed" to "covered".

### In the real world you do not control flighting

You cannot tell a client to randomise their media plan. What you can do:

1. **Look for naturally occurring variation** -- regional launches, staggered
   campaign rollouts, budget reallocations, flighted TV, retail-market tests.
2. **Use the variation you already paid for.** Historical periods where brand
   spend genuinely differed by region are the identifying data.
3. **If there is none, say so.** A design with no within-geo variation in the
   mediated path cannot support a two-stage model, and fitting one anyway
   produces a confident number with no evidence behind it.

---

## Part 3 — Criterion 5: attenuation is not benign

> **This section reverses an earlier claim of ours.** We first called
> measurement error "the benign one" because attenuation does not invent an
> effect. That is correct statistically and wrong commercially.

Fitting the full two-stage model at six contamination levels, the upper-funnel
channel's **indirect ROI fell from 1.277 to 0.152 against a true 1.21** -- an
87% understatement -- and its recovered mediated share collapsed from 54% to 8%
against a true 55%.

Understating upper funnel moves budget *out* of upper funnel. "Does not invent
an effect" is not the same as "harmless".

The stage-by-stage decomposition across the quality ladder:

| contamination rung | stage 1 | stage 2 | product |
|---|---|---|---|
| clean | 1.000 | 1.000 | 1.000 |
| | 0.977 | — | — |
| | 0.942 | 0.678 | 0.639 |
| | 0.884 | 0.327 | 0.289 |
| | 0.826 | — | — |
| most contaminated | 0.769 | 0.097 | 0.075 |

**Stage 1 degrades gently; stage 2 falls off a cliff.** A mediator can still
look well-explained by brand media while having lost almost all of its power to
explain sales.

> **What the stage-1 column measures.** It is the standard deviation of the
> fitted brand-explained component, not a slope or a derivative. (Corrected
> 18 December 2026; an earlier version described it as a slope. The ordering
> and conclusions are unchanged.)

---

## Part 4 — Criteria 3 and 4: what "cleaning" actually means

These are the ones a semantic GQV project fixes.

**Criterion 3, EXOGENEITY.** The mediator must not be a descendant of the KPI.
Queries like `brand login`, `brand customer service`, `brand tracking` and
`brand jobs` track the customer base you *already have*. They rise because
sales rose. That is a backdoor path from KPI to mediator, and it biases the
mediated effect **upward** -- the model credits brand media for demand it did
not create.

**Criterion 4, EXCLUSION.** Non-brand channels must not drive the mediator
except through brand equity. Brand-search ads are the obvious violation: they
manufacture branded queries directly without moving brand equity at all. So do
retargeting and some shopping formats. The result is double counting.

### A practical inclusion test for query classes

For each candidate query class, ask:

1. **Would this query exist if the person had never heard of the brand?**
   If no, it is a brand query. If it could, it is contaminated.
2. **Does this query indicate an existing relationship rather than new
   interest?** (`login`, `my account`, `returns`, `customer service`, `careers`,
   `stock price`) If yes, exclude it -- criterion 3.
3. **Can paid media manufacture this query directly?** If yes, exclude or
   model it separately -- criterion 4.
4. **Does volume track your KPI even in periods with no brand media?** If yes,
   you are looking at demand, not brand equity.

---

## Part 5 — The screen you run before fitting anything

Two stages take 15-30 minutes to fit. The screen takes **seconds** and tests
criterion 1 directly.

```python
from meridian_simulator import screen_mediator_identifiability

report = screen_mediator_identifiability(result)
print(report.verdict, report.free_variation_pct, report.slope, report.t_stat)
```

| Field | Read it as |
|---|---|
| `free_variation_pct` | share of the mediator's causal contribution surviving the absorbers |
| `slope` | truth is **1.0** by construction; distance from 1 is the design's accuracy |
| `t_stat` | **geo-clustered (CR1)**. `|t| >= 2` minimum, `>= 4` comfortable |
| `t_stat_naive` | the unclustered version. **Do not use it.** |
| `identified` / `verdict` | the combined call |

### Why the clustered t, specifically

Observations within a geo are serially correlated, so an ordinary OLS standard
error treats correlated rows as independent and is far too optimistic.

Placebo test -- feeding the screen the true contribution from an *unrelated*
simulation, which by construction cannot have caused this KPI:

| standard error | false positives at `|t| >= 2` |
|---|---|
| unclustered (naive) | **2-4 of every 10** |
| geo-clustered (CR1) | **0-1 of every 10** |

### Detectable is not accurate

An always-on design returned clustered `t = 3.76` with a slope of **2.38** on
one seed and **6.69** on another. Significance alone would have passed it. The
verdict therefore also requires the slope to sit near 1.0 (default tolerance
`[0.5, 2.0]`).

### What the screen does not do

It tests a **necessary** condition, not a sufficient one. It asks whether
criterion 1 holds. It cannot see criteria 3 and 4 -- those are properties of
how the index was built, and no amount of data will reveal them from inside the
model. Judge those from the query mix, using Part 4.

One more caution, measured: a design can be a **near-miss**. Adding variation to
the *observed* mediator while leaving its *contribution* untouched changes
nothing about identifiability. **Variation in the mediator you can see is not
the same as variation in the effect you are trying to measure.**

---

## The checklist, condensed

Before you build a two-stage model:

- [ ] **1.** Run `screen_mediator_identifiability`. Clustered `|t| >= 2`
      (prefer `>= 4`) **and** slope within `[0.5, 2.0]`. If it fails, stop.
- [ ] **2.** Confirm brand media actually moves the mediator -- a stage-1 fit
      that explains nothing makes stage 2 meaningless.
- [ ] **3.** Audit the query mix for existing-customer navigation
      (`login`, `account`, `careers`, `returns`). Exclude it.
- [ ] **4.** Audit for query classes paid media manufactures directly
      (brand search, retargeting). Exclude or model separately.
- [ ] **5.** Estimate how much independent measurement error remains. Expect
      attenuation, and expect it to be severe rather than cosmetic.
- [ ] **6.** Check there is real within-geo, over-time variation in brand
      activity. Without it, nothing else matters.
- [ ] **7.** Run a placebo: an unrelated series in the mediator's place should
      produce nothing.
- [ ] **8.** Score the **indirect** path, not just the total. A model can get
      the total right and split it wrongly.

## Related documents

| Document | Covers |
|---|---|
| `two-stage-identifiability.md` | The absorption mechanism, in full, with derivations |
| `full-funnel.md` | How to configure and fit a two-stage model |
| `time-varying-media-effects.md` | Changepoints, and why not to put one on a brand channel |
| `configuration-reference.md` | Every configuration field |
