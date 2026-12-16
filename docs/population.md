# Population and geo heterogeneity

Population is load-bearing in a geo-level MMM. It sets each geo's scale, drives
Meridian's per-capita transformers, and determines how much independent
information the geo dimension carries.

Two opt-in features make it more realistic. **Both default to the historical
behaviour**, so existing seeds and the golden masters reproduce bit-for-bit.

| feature | config | default | what it changes |
|---|---|---|---|
| skewed population | `BaselineConfig.heterogeneous_population` | `False` | the distribution's shape |
| explicit population | `BaselineConfig.population_values` | `None` | exact per-geo values |
| cross-geo media intensity | `<Channel>Config.geo_intensity_cv` | `0.0` | per-capita media variation |

## Why the defaults are what they are

Backward compatibility here is about **RNG consumption**, not just values. A
conditional feature that draws even one extra random number while disabled
shifts every downstream value in the simulation. So the default paths consume
*zero* extra randomness, and the test suite asserts on
`rng.bit_generator.state` rather than on outputs — including a test that a
zero-CV channel cannot shift another channel's draws.

That is why these are toggles rather than new defaults: you can adopt them per
study without invalidating anything already published.

## 1. Skewed population distribution

By default population is `rng.uniform(population_low, population_high, n_geos)`.
Real geo populations are heavily right-skewed; a uniform draw is not.

```python
BaselineConfig(heterogeneous_population=True, population_cv=1.1)
```

Measured, averaged over 12 seeds at 50 geos:

| distribution | max/min | CV | Gini |
|---|---|---|---|
| `Uniform(1e5, 1e6)` (default) | 9.6 | 0.47 | 0.27 |
| `heterogeneous_population=True` | **67.3** | 1.00 | 0.46 |
| real, 50 US states | 67.2 | 1.14 | 0.52 |

Population is drawn with the same **mean** as the uniform range,
`(low + high) / 2`, so totals stay comparable and only the spread changes. The
mean is exact to ~1e-9.

The max/min ratio matches real data closely; CV and Gini land slightly low,
because the shape is pinned in log space and that reaches the target arithmetic
CV only asymptotically. Raise `population_cv` to roughly **1.3** if you want CV
and Gini to match instead of the ratio.

> **Why log-space pinning?** The obvious implementation — moment-match a
> lognormal to `(mean, cv)` and sample — has a correct CV in expectation but a
> wild one in any single sample, because lognormals are heavy-tailed and the
> sample CV is a noisy, upward-biased estimator at realistic geo counts.
> Measured at 30 geos with `population_cv=1.1`, a direct draw realised CV
> **1.76** and max/min **188**. A knob that overshoots its target by 60% is
> worse than no knob, so the draw is standardised in log space and rescaled to
> an exact mean.

The gap matters most at larger geo counts: for the **20 largest** US states the
real CV is 0.68, so the default uniform is less wrong at small `n_geos` than the
50-state comparison suggests.

### Explicit populations

```python
BaselineConfig(population_values=[...])   # length must equal n_geos
```

Overrides both draws and **consumes no randomness** — use it to mirror a real
client footprint. One caveat worth stating: because the default path *does*
consume a draw, an explicit-population run is not RNG-comparable to a drawn one.

## 2. Cross-geo media intensity

This is the more consequential of the two.

Impressions are built as `ipc × population`, where `ipc` is drawn from one
distribution shared across geos. That makes media volume almost a deterministic
function of population. Measured on a default 20-geo run:

```
corr(population, search spend) = +0.996
corr(population, tv spend)     = +0.998
corr(population, conversions)  = +0.984

per-capita search spend: CV = 3.7%     (population CV = 43%)
per-capita conversions : CV = 7.5%
```

Every geo is **the same market scaled by population**, so 20 geos behave closer
to 20 replicates than to 20 distinct markets.

That matters because geo-level MMM identifies response curves largely from
*cross-geo contrast in media intensity*. Real DMAs differ substantially:
regional campaigns, test markets, uneven allocation, varying competitive
pressure. With the default, the geo dimension carries little independent
information about media response — which also means geo-experiment methods
cannot be meaningfully exercised against it.

```python
MediaChannelConfig(name="search", target_roi=2.5,
                   geo_intensity_cv=0.35,        # per-capita variation
                   geo_intensity_pop_corr=0.4)   # urban skew
```

Effect, measured at 30 geos:

| setting | corr(pop, spend) | per-capita spend CV |
|---|---|---|
| `geo_intensity_cv=0.0` (default) | +0.998 | 0.023 |
| `geo_intensity_cv=0.35` | **+0.840** | **0.294** |
| `0.35` with `pop_corr=0.5` | +0.889 | 0.331 |

Available on `MediaChannelConfig`, `RFChannelConfig`,
`OrganicMediaChannelConfig` and `OrganicRFChannelConfig`.

**Total volume is preserved.** The multiplier is lognormal, moment-matched to
the requested CV and normalised to mean 1, so the fixed-point spend/revenue
calibration is unaffected and realised ROI does not drift.

**`geo_intensity_pop_corr` creates genuine confounding.** Positive values mean
larger geos are targeted harder per capita (urban skew). That is a realistic
population–media confounder the simulator otherwise cannot produce — useful
when you want to test whether a model can separate scale from response.

Also worth knowing: baseline heterogeneity is thin by default.
`tau_mean=15.0, tau_std=1.2` is ~8% variation in per-capita sales across geos,
where real markets differ by 2–3×. Raise `tau_std` if you want geos to be
genuinely different markets rather than scaled copies.

## Population-scaled controls

<a name="population-scaled-controls"></a>

**Do not pass `population_scaled_controls` to Meridian when fitting simulated
data**, unless you have deliberately made the control count-like.

Meridian recommends population-scaling query-volume controls, and for real data
that is correct: GQV is a *count* that grows with population. The simulator's
context variables are **indices** — an AR(1) series around a fixed mean (e.g.
100), on the same scale in every geo. Population-scaling them imposes a
geo-varying rescaling the generative process never had, and `gamma_c` / `xi_c`
stop being identified.

Measured at 156 weeks × 20 geos, 4 chains × 1000 draws:

| config | with `population_scaled_controls` | without |
|---|---|---|
| full-funnel Stage 2 | 4.15 | **1.010** |
| single-stage (no mediator) | 8.33 | **1.013** |

The worst parameter is the control coefficient, which is what points at the
cause. Google's demo notebooks set this argument; do not copy that line.

## Not supported: time-varying population

Meridian's `InputData.population` has dimensions `(n_geos,)` — it is static by
design, so population growth cannot be fed to the model at all. The simulator
therefore does not generate it.

This is a modelling limitation worth knowing about rather than a gap to fill:
real populations drift, the model structurally cannot represent that drift, and
what it costs is an open question the simulator could be extended to measure.

## Related

- [Configuration reference](configuration-reference.md)
- [Ground-truth reference](ground-truth-reference.md)
- [Advanced features](advanced-features.md)
