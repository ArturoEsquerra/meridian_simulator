# Full-funnel modelling (brand-equity mediator)

Media does not only drive sales directly; it also builds brand equity, which
drives sales in turn. Meridian's full-funnel feature models that as two
sequential stages and splits each channel's effect:

```
total ROI = indirect ROI   (media -> brand equity -> KPI)
          + remaining ROI  (media -> KPI directly)
```

`MediatorConfig` simulates a dataset where that split is **known exactly**, so
an estimator can be checked against it.

> ### Read this before designing a full-funnel dataset
>
> The mediated path is **identifiable only by design**, and the failure is
> silent. On an always-on brand-media design, geo intercepts absorbed **99.4%**
> of the mediator's causal contribution, and the indirect effect came back at a
> few percent of truth while every diagnostic passed (R-hat 1.0, stage 1
> attribution good, lower-funnel ROIs covered).
>
> Screen your design in seconds before fitting anything:
>
> ```python
> from meridian_simulator import screen_mediator_identifiability
> print(screen_mediator_identifiability(result))
> ```
>
> The fix is `flighting_cv` on the brand channels. See
> **[Two-stage identifiability](two-stage-identifiability.md)** for the full
> study, the seven hypotheses we tested and rejected, and the honest account of
> what flighting does *not* fix.

## Why this is worth simulating

Two reasons, both unusual.

**The split cannot be validated against real data.** There is no experiment
that reveals how much of a channel's effect arrived via brand equity, because
you cannot run the counterfactual that holds brand equity fixed while varying
media. Geo holdouts, lift tests and incrementality studies all measure the
*total*. The decomposition is a modelling claim that observational data cannot
adjudicate.

**The analysis code is not part of the Meridian library.**
`AnalyzerFullFunnel` ships in a demo notebook, and Google's documentation
instructs users to copy the class into their own workflows. Every full-funnel
number anyone reports therefore comes from user-copied code that no test suite
covers.

A simulator that *constructs* the split is the only way to check either.

## Quick start

```python
from meridian_simulator import (
    MeridianSimulator, SimulationConfig, MediaChannelConfig,
    ContextVariableConfig, MediatorConfig,
)

cfg = SimulationConfig(
    n_times=156, n_geos=20, seed=7,
    media_channels=[
        MediaChannelConfig(name="PerformanceSearch", target_roi=3.0),
        MediaChannelConfig(name="PerformanceDisplay", target_roi=1.8),
        MediaChannelConfig(name="AwarenessVideo", target_roi=2.2),
    ],
    context_variables=[ContextVariableConfig(name="GenericGQV",
                                             series_mean=100.0)],
    mediator=MediatorConfig(
        name="BrandedGQV_control",
        indirect_share={"AwarenessVideo": 0.55, "PerformanceDisplay": 0.20},
        alpha=0.85,        # brand effects decay slowly
        max_lag=13,
        base=100.0,
        target_cv=0.15,    # realistic brand-index variation
    ),
)

r = MeridianSimulator(cfg).run()
gt = r.ground_truth
gt["roi_total"], gt["roi_indirect"], gt["roi_remaining"]
```

`target_roi` now means the channel's **total** ROI, and `indirect_share` splits
it. A channel absent from `indirect_share` has no brand pathway at all, which
is the control condition: a correct model must credit it with an indirect ROI
of **zero**.

## How the ground truth stays exact

The mediator is deliberately **linear** in each driver's adstocked media:

```
A_j      = adstock(transformed_media_j; alpha, max_lag)   # carryover, no saturation
signal   = Σ_j theta_j · A_j
mediator = base + index_scale · (signal − mean)           # then optional noise
```

Linearity is the whole trick. Because the mediator carries no saturation on
that path, each channel's contribution separates, so the indirect revenue for
channel *j* is known in closed form rather than estimated. It also matches what
Stage 2 of Meridian's recipe assumes, since that sets the mediator's saturation
to `"none"`.

`theta_j` is **solved**, not configured: chosen so channel *j* delivers exactly
`indirect_share[j]` of its own total ROI through the mediator. The channel's
direct coefficient is then back-solved against the remainder.

The identity holds to the bit:

```python
assert np.allclose(gt["roi_total"],
                   gt["roi_remaining"] + gt["roi_indirect"], rtol=0, atol=0)
```

### Reporting scale does not touch the decomposition

`base`, `index_scale` and `target_cv` control only how the emitted column is
*reported*. The mediator's KPI coefficient is `1 / index_scale`, so the product
— the causal contribution — is invariant. `tests/test_funnel.py` asserts that
no ROI moves when those knobs change.

Prefer `target_cv` to setting `index_scale` by hand: the media-driven signal is
small in KPI-per-capita units, so a raw `index_scale=1.0` yields an
implausibly flat index (measured: 100.1 to 100.9). Real branded-search indices
move on the order of 0.10–0.25.

### Adstock warm-up

The media → mediator path carries over, so a naive implementation ramps up over
its first `max_lag` periods. Measured on a 13-lag, alpha=0.85 mediator, that
ramp ran from ~19% to 100% of the steady level across weeks 0–12, and scaling
the series to a realistic variation drove the early weeks to **−121.9** — a
negative brand index.

The simulator avoids this the way Meridian itself does: it supplies **more
media periods than output periods**, prefixing `max_lag` periods of each
geo-channel's own early-period mean so the returned series is already warmed.
The adstock kernel is untouched — no renormalisation, no clipping, no offset.
`tests/test_funnel.py::test_adstock_has_no_warmup_ramp` pins this by asserting
constant media in gives constant adstock out from period zero.

## Ground-truth keys

Beyond the usual keys, a mediated run records:

| key | shape | meaning |
|---|---|---|
| `roi_total` | `(n_paid,)` | realised total ROI per channel |
| `roi_remaining` | `(n_paid,)` | direct (non-mediated) ROI |
| `roi_indirect` | `(n_paid,)` | ROI routed via the mediator |
| `indirect_revenue` | `(n_paid,)` | indirect incremental revenue |
| `indirect_share_realized` | `(n_paid,)` | `roi_indirect / roi_total` |
| `mediator` | dict | see below |

All arrays are ordered **media channels then R&F channels**, matching
Meridian's own channel ordering — not the order they appear in your config.
`gt["mediator"]["channel_names"]` carries the authoritative order; align by
name, never by position.

`gt["mediator"]` holds `name`, `alpha`, `max_lag`, `base`, `index_scale` (the
*solved* value), `index_scale_requested`, `target_cv`, `noise_pct`, `observed`,
`coefficient`, `coefficient_scaled`, `theta`, `channel_names`,
`indirect_share_requested`, `level_offset`, `warmup_periods`, `series_gt` and
`contribution_gt`.

`series_gt` is the emitted (noisy) series; `contribution_gt` is the noiseless
causal contribution. Ground truth is computed from the latter, so mediator
*measurement* error does not pollute the recorded decomposition — a model has
to contend with the noise without the truth being contaminated by it.

## Fitting it: the two-stage recipe

See **`Full_Funnel_Validation.ipynb`** in the repository root for a runnable
end-to-end version. The essentials:

**Stage 1 — brand media → mediator.** The mediator is the KPI.
`kpi_type="non_revenue"` and **no** `revenue_per_kpi`: Stage 1 explains an
index, not money. Include only channels with a brand pathway;
`AnalyzerFullFunnel` validates that Stage 1's channels are a subset of
Stage 2's.

**Stage 2 — all media + mediator → KPI.** Two hard requirements:

```python
.with_organic_media(df, organic_media_cols=[MEDIATOR_COL],
                    organic_media_channels=[MEDIATOR_COL])

spec.ModelSpec(saturation_spec={MEDIATOR_COL: "none"})
```

The mediator must be **`organic_media`**, not a control — as a control it
absorbs the mediated effect with no way to attribute it back — and its
saturation must be **`"none"`**.

Both stages must share geos, time points, chain count and draw count.

## Two traps measured while building this

**Do not set `population_scaled_controls` on an index-style control.**
Meridian recommends population-scaling query volume, and for real count data
that is right. The simulator's controls are *indices* — AR(1) around a fixed
mean, same scale in every geo — so dividing by population imposes a
geo-varying rescaling the generative process never had, and the control
coefficient stops being identified.

| Stage 2 config | max R-hat |
|---|---|
| with `population_scaled_controls` | 4.15 |
| without | **1.010** |
| no mediator at all, with it | 8.33 |
| no mediator at all, without | **1.013** |

Google's demo sets it. Do not copy that line.

**Use enough knots, and do not trust R-hat to tell you.** Fitting against a
true simulated baseline of 10 knots:

| model knots | max R-hat | mean abs ROI error |
|---|---|---|
| 5 | 1.011 | **91.0%** |
| 10 (= truth) | 1.010 | 32.8% |
| 20 | 1.088 | **20.7%** |
| 36 | 1.019 | 21.7% |

Err high, not low: baseline variation the spline cannot represent is absorbed
by the media coefficients. Over-parameterising costs almost nothing, and
matching the true knot count is *not* optimal. Crucially, the 5-knot model
converged beautifully at R-hat 1.011 while being 91% wrong — **convergence is
not a specification check.**

## Full funnel is not the fragile part

A common assumption is that two-stage modelling is harder to converge. Measured
on the same data and sampling budget:

| model | max R-hat |
|---|---|
| full funnel (mediator as `organic_media`, saturation `none`) | 1.010 |
| single-stage, mediator dropped | 1.013 |

Indistinguishable. When a full-funnel model will not converge, look first at
the two traps above.

Note that some Stage 2 parameters are **structurally unused** and have flat
posteriors by construction, so a naive `max(R-hat)` over all parameters will
condemn a converged model: `ec_om` and `slope_om` (unused precisely because
`saturation_spec` is `"none"`) and `slope_m` (fixed by a `Deterministic` prior).
They appear as all-NaN, which is also what raises Meridian's own "All-NaN axis
encountered" warning. Drop all-NaN parameters before taking the maximum.

## Grading

`meridian_grader`'s `GT4_funnel_decomposition` scores the split out of 4:

- **2.0** — indirect ROI coverage *and* accuracy within an absolute gate.
  Absolute rather than percentage because a channel with no brand pathway has a
  true indirect ROI of exactly zero, against which a percentage error is
  undefined.
- **1.0** — remaining ROI coverage. A model can land the total while splitting
  it wrongly; scoring both halves catches that.
- **1.0** — no false-positive brand effects.

```python
MeridianGrader(mmm=mmm2,                 # the STAGE 2 model
               ground_truth=gt, gt_channel_names=PAID,
               funnel_analyzer=aff, policy="standard")
```

Without `funnel_analyzer` the check skips, since most submissions are
single-stage.

## Mediator vs. endogenous decoy

`EndogenousVariableConfig` builds a structurally similar series — driven by a
lagged media channel — but with **zero** causal effect on the KPI. That one is
a trap: conditioning on it destroys ROI estimates. A mediator is the opposite:
a real pathway that a correct model should decompose.

Both can coexist in one dataset, which is a sharp test. The two series look
nearly identical in the data, and nothing in model fit distinguishes them —
only knowing the generative process does.
