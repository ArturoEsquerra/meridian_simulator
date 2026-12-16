"""Tests for the population model and cross-geo media intensity.

The governing requirement: both features are **opt-in and default to the
historical behaviour**, so existing seeds and the golden masters reproduce
bit-for-bit. That is not just about values matching -- it is about RNG
consumption. A conditional feature that draws even one extra number when
disabled shifts every downstream value in the simulation, so several of these
tests assert on the generator's state rather than on outputs.
"""

from __future__ import annotations

import numpy as np
import pytest

from meridian_simulator import (
    MeridianSimulator,
    SimulationConfig,
    MediaChannelConfig,
    ContextVariableConfig,
    BaselineConfig,
)
from meridian_simulator.baseline import draw_population


def gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    return float(np.abs(np.subtract.outer(x, x)).sum() / (2 * n * x.sum()))


def build(n_geos=20, baseline_kwargs=None, channel_kwargs=None, seed=3):
    return SimulationConfig(
        n_times=60, n_geos=n_geos, seed=seed,
        media_channels=[
            MediaChannelConfig(name="search", target_roi=2.5,
                               **(channel_kwargs or {})),
            MediaChannelConfig(name="tv", target_roi=0.8,
                               **(channel_kwargs or {})),
        ],
        context_variables=[
            ContextVariableConfig(name="gdp", ar1_coef=0.8, series_mean=100.0)
        ],
        baseline=BaselineConfig(**(baseline_kwargs or {})),
    )


# ---------------------------------------------------------------------------
# Backward compatibility -- the whole point of the toggles
# ---------------------------------------------------------------------------


def test_default_population_is_the_legacy_uniform_draw():
    """With the flag off, draw_population must BE the historical call."""
    cfg = BaselineConfig()
    assert cfg.heterogeneous_population is False
    got = draw_population(cfg, 25, np.random.default_rng(11))
    want = np.random.default_rng(11).uniform(
        cfg.population_low, cfg.population_high, size=25
    ).astype(np.float32)
    np.testing.assert_array_equal(got, want)


def test_default_population_consumes_exactly_one_uniform_draw():
    """RNG consumption must match the legacy path exactly.

    If the default path drew a different amount of randomness, every value
    generated afterwards in the simulation would shift, silently invalidating
    every existing seed.
    """
    a = np.random.default_rng(5)
    draw_population(BaselineConfig(), 25, a)
    b = np.random.default_rng(5)
    b.uniform(1e5, 1e6, size=25)
    assert a.bit_generator.state == b.bit_generator.state


def test_geo_intensity_default_consumes_no_randomness():
    """geo_intensity_cv=0.0 must be an exact no-op on the RNG stream."""
    from meridian_simulator.media import _geo_intensity_multipliers

    cfgs = [MediaChannelConfig(name="a"), MediaChannelConfig(name="b")]
    assert all(c.geo_intensity_cv == 0.0 for c in cfgs)

    rng = np.random.default_rng(7)
    before = rng.bit_generator.state
    out = _geo_intensity_multipliers(cfgs, np.full(10, 1e5), rng)
    assert out is None, "the default path must return None, not ones"
    assert rng.bit_generator.state == before


def test_explicit_population_consumes_no_randomness():
    rng = np.random.default_rng(1)
    before = rng.bit_generator.state
    cfg = BaselineConfig(population_values=[1e5, 2e5, 3e5])
    got = draw_population(cfg, 3, rng)
    np.testing.assert_allclose(got, [1e5, 2e5, 3e5], rtol=1e-6)
    assert rng.bit_generator.state == before


def test_a_channel_with_zero_cv_does_not_shift_another():
    """Per-channel guard: a zero-cv channel must not consume draws.

    Otherwise adding an unused channel would change the values of the ones
    that are used.
    """
    from meridian_simulator.media import _geo_intensity_multipliers

    pop = np.linspace(1e5, 1e6, 8)
    only_second = [MediaChannelConfig(name="a"),
                   MediaChannelConfig(name="b", geo_intensity_cv=0.4)]
    both_listed = [MediaChannelConfig(name="b", geo_intensity_cv=0.4)]

    m1 = _geo_intensity_multipliers(only_second, pop, np.random.default_rng(3))
    m2 = _geo_intensity_multipliers(both_listed, pop, np.random.default_rng(3))
    np.testing.assert_array_equal(m1[:, 0], np.ones(8))
    np.testing.assert_array_equal(m1[:, 1], m2[:, 0])


# ---------------------------------------------------------------------------
# The new behaviour actually does something
# ---------------------------------------------------------------------------


def test_heterogeneous_population_is_more_skewed():
    legacy = draw_population(BaselineConfig(), 50, np.random.default_rng(0))
    skewed = draw_population(
        BaselineConfig(heterogeneous_population=True), 50,
        np.random.default_rng(0),
    )
    assert gini(skewed) > gini(legacy) * 1.4
    assert skewed.max() / skewed.min() > legacy.max() / legacy.min() * 3


def test_population_mean_is_preserved_exactly():
    """Only the spread changes, so totals stay comparable to legacy runs."""
    cfg = BaselineConfig(heterogeneous_population=True)
    want = 0.5 * (cfg.population_low + cfg.population_high)
    for seed in range(5):
        p = draw_population(cfg, 40, np.random.default_rng(seed))
        assert float(np.mean(p)) == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("cv", [0.7, 1.1, 1.5])
def test_population_cv_is_roughly_honoured(cv):
    """The knob must land near its target, not overshoot wildly.

    Regression test: drawing a moment-matched lognormal directly realised cv
    1.76 for a target of 1.1 at 30 geos, because the sample cv of a
    heavy-tailed variable is noisy and upward-biased. The shape is now pinned
    in log space. The realised value still runs somewhat BELOW target, which
    is expected and documented, so this is a loose two-sided bound.
    """
    got = np.mean([
        float(np.std(p) / np.mean(p))
        for p in (draw_population(
            BaselineConfig(heterogeneous_population=True, population_cv=cv),
            50, np.random.default_rng(s)) for s in range(10))
    ])
    assert 0.6 * cv <= got <= 1.15 * cv, f"target {cv}, realised {got:.3f}"


def test_population_is_always_positive():
    for cv in (0.5, 1.1, 2.0):
        for seed in range(6):
            p = draw_population(
                BaselineConfig(heterogeneous_population=True,
                               population_cv=cv),
                30, np.random.default_rng(seed))
            assert p.min() > 0


def test_geo_intensity_decouples_spend_from_population():
    """The headline effect: media per capita must vary across geos.

    Without it, impressions are population x a shared per-capita draw, so
    spend is almost a deterministic function of population (measured corr
    0.998) and the geo dimension carries little independent information about
    media response.
    """
    def measure(channel_kwargs):
        r = MeridianSimulator(build(n_geos=30,
                                    channel_kwargs=channel_kwargs)).run()
        pop = np.asarray(r.population_g, dtype=float)
        spend = (r.geo_df.groupby("geo")["search_spend"].sum()
                 .reindex(r.geo_names).to_numpy())
        per_capita = spend / pop
        return (float(np.corrcoef(pop, spend)[0, 1]),
                float(per_capita.std() / per_capita.mean()))

    corr_off, cv_off = measure({})
    corr_on, cv_on = measure({"geo_intensity_cv": 0.35})

    assert corr_off > 0.99, f"baseline should be near-deterministic: {corr_off}"
    assert corr_on < 0.95, f"intensity should decouple spend: {corr_on}"
    assert cv_on > 5 * cv_off, (
        f"per-capita spend CV should rise materially: {cv_off:.3f} -> {cv_on:.3f}"
    )


def test_geo_intensity_preserves_total_volume():
    """Multipliers are mean-1, so spend calibration is unaffected.

    If total volume moved, the fixed-point spend/revenue calibration would
    land somewhere different and the channel's realised ROI would drift.
    """
    off = MeridianSimulator(build(n_geos=30)).run()
    on = MeridianSimulator(
        build(n_geos=30, channel_kwargs={"geo_intensity_cv": 0.35})).run()
    tot_off = float(off.geo_df["search_spend"].sum())
    tot_on = float(on.geo_df["search_spend"].sum())
    assert tot_on == pytest.approx(tot_off, rel=0.25), (
        f"total spend moved too far: {tot_off:.3g} -> {tot_on:.3g}"
    )


def test_pop_corr_creates_population_media_confounding():
    """pop_corr>0 should tie per-capita intensity to population size."""
    def corr_with_pop(rho):
        r = MeridianSimulator(build(
            n_geos=40,
            channel_kwargs={"geo_intensity_cv": 0.4,
                            "geo_intensity_pop_corr": rho})).run()
        pop = np.asarray(r.population_g, dtype=float)
        spend = (r.geo_df.groupby("geo")["search_spend"].sum()
                 .reindex(r.geo_names).to_numpy())
        return float(np.corrcoef(np.log(pop), spend / pop)[0, 1])

    assert corr_with_pop(0.8) > corr_with_pop(0.0) + 0.3


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs,match", [
    ({"population_cv": 0.0}, "population_cv"),
    ({"population_cv": -1.0}, "population_cv"),
    ({"population_values": []}, "empty"),
    ({"population_values": [1e5, -2e5]}, "positive"),
    ({"population_low": 0.0}, "positive"),
    ({"population_low": 1e6, "population_high": 1e5}, "below"),
])
def test_invalid_population_config_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BaselineConfig(**kwargs)


def test_population_values_length_must_match_n_geos():
    cfg = BaselineConfig(population_values=[1e5, 2e5])
    with pytest.raises(ValueError, match="n_geos"):
        draw_population(cfg, 5, np.random.default_rng(0))


def test_end_to_end_with_both_features_on():
    """A full run with both toggles must work and stay self-consistent."""
    r = MeridianSimulator(build(
        n_geos=25,
        baseline_kwargs={"heterogeneous_population": True},
        channel_kwargs={"geo_intensity_cv": 0.3,
                        "geo_intensity_pop_corr": 0.4},
    )).run()
    assert np.all(np.asarray(r.population_g) > 0)
    assert np.all(np.isfinite(np.asarray(r.kpi_gt)))
    assert np.asarray(r.ground_truth["roi_m"]).min() > 0
