"""Tests for backend-independent prior sampling.

The claim these defend: ``priors.sample`` draws from *exactly* the
distribution Meridian specifies, while taking all of its randomness from the
simulator's own numpy generator. Both halves matter -- the first means the
generative process cannot drift from the inference model's priors, the second
means a given seed produces the same dataset on any Meridian backend.
"""

from __future__ import annotations

import numpy as np
import pytest

from meridian_simulator import priors

# The priors the simulator actually draws from.
SAMPLED_PRIORS = ["alpha_m", "ec_m", "slope_m", "alpha_rf", "ec_rf", "slope_rf"]


@pytest.fixture(scope="module")
def prior():
    from meridian.model import prior_distribution

    return prior_distribution.PriorDistribution()


@pytest.fixture(scope="module")
def broadcast_prior():
    """A per-channel prior, as the simulator builds it."""
    import sys
    import pathlib

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from meridian_simulator import (
        SimulationConfig,
        MediaChannelConfig,
        RFChannelConfig,
        ContextVariableConfig,
        MeridianSimulator,
    )

    cfg = SimulationConfig(
        n_times=20,
        n_geos=3,
        seed=0,
        media_channels=[
            MediaChannelConfig(name="a", target_roi=2.0),
            MediaChannelConfig(name="b", target_roi=3.0),
        ],
        rf_channels=[RFChannelConfig(name="yt", target_roi=2.1)],
        context_variables=[ContextVariableConfig(name="gdp")],
    )
    return MeridianSimulator(cfg)._build_prior()


@pytest.mark.parametrize("name", SAMPLED_PRIORS)
def test_sampling_is_reproducible(broadcast_prior, name):
    """The same generator seed must give the same draw."""
    d = getattr(broadcast_prior, name)
    a = priors.sample(d, np.random.default_rng(123))
    b = priors.sample(d, np.random.default_rng(123))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", SAMPLED_PRIORS)
def test_shape_follows_batch_shape(broadcast_prior, name):
    """A per-channel prior must yield one value per channel."""
    d = getattr(broadcast_prior, name)
    got = priors.sample(d, np.random.default_rng(0))
    expected = 2 if name.endswith("_m") else 1
    assert got.shape == (expected,), f"{name}: got {got.shape}"


@pytest.mark.parametrize("name", SAMPLED_PRIORS)
def test_draws_match_meridians_own_quantile(broadcast_prior, name):
    """The draw must be Meridian's quantile of the uniforms we consumed.

    This is the core correctness claim: we are not approximating Meridian's
    prior, we are evaluating it. Reproducing the uniform stream and applying
    `dist.quantile` by hand must give bit-identical results.
    """
    d = getattr(broadcast_prior, name)
    if priors._is_deterministic(d):
        pytest.skip("Deterministic consumes no randomness; covered separately")

    shape = priors.sample(d, np.random.default_rng(0)).shape

    # Reproduce exactly what `sample` draws.
    rng = np.random.default_rng(777)
    u = rng.uniform(priors._U_EPS, 1.0 - priors._U_EPS, size=shape)
    expected = np.asarray(priors._as_numpy(d.quantile(u)), dtype=np.float32)

    got = priors.sample(d, np.random.default_rng(777))
    np.testing.assert_array_equal(got, expected)


def test_deterministic_prior_returns_its_point_mass(broadcast_prior):
    """`slope_m` is Deterministic(1.0) by default: the draw is that value."""
    d = broadcast_prior.slope_m
    assert priors._is_deterministic(d)
    got = priors.sample(d, np.random.default_rng(0))
    np.testing.assert_allclose(got, np.ones_like(got), rtol=0, atol=0)


def test_deterministic_consumes_no_randomness(broadcast_prior):
    """A Deterministic draw must not advance the shared generator.

    If it did, inserting or removing a deterministic prior would silently
    change every subsequent draw in the simulation.
    """
    rng = np.random.default_rng(5)
    before = rng.bit_generator.state
    priors.sample(broadcast_prior.slope_m, rng)
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("name", ["alpha_m", "ec_m", "ec_rf", "slope_rf"])
def test_empirical_distribution_matches_meridians_cdf(prior, name):
    """Many draws must follow Meridian's own CDF.

    A Kolmogorov-Smirnov-style check against `dist.cdf`: inverse-transform
    sampling is only correct if the realized draws are distributed according
    to the distribution we took the quantiles from.

    Uses the unbatched prior: a per-channel (batched) prior cannot broadcast
    against a flat vector of draws.
    """
    d = getattr(prior, name)
    n = 20000
    draws = priors.sample(d, np.random.default_rng(2024), shape=(n,),
                          dtype=np.float64)

    # `cdf` of correct draws is itself Uniform(0, 1).
    p = np.sort(np.asarray(priors._as_numpy(d.cdf(draws)), dtype=np.float64))
    uniform_grid = (np.arange(1, n + 1) - 0.5) / n
    ks = float(np.abs(p - uniform_grid).max())

    # 1.63/sqrt(n) is the ~99% KS critical value; with n=20000 that is 0.0115.
    assert ks < 1.63 / np.sqrt(n), f"{name}: KS statistic {ks:.5f} too large"


def test_unsupported_distribution_raises_clearly():
    """A prior with neither quantile nor loc must fail loudly, not silently."""

    class Opaque:
        batch_shape = ()
        parameters: dict = {}

        def quantile(self, u):
            raise NotImplementedError("nope")

    with pytest.raises(NotImplementedError, match="backend-independently"):
        priors.sample(Opaque(), np.random.default_rng(0))
