"""Tests for the design-time identifiability screen.

These run on a 4-geo golden scenario, which is far too small for a two-stage
design to be genuinely identified: measured slopes are 1.50 (always-on) and
2.98 (flighted) against a truth of 1.0, and four geos make four clusters, so
the clustered standard error is weak by construction. The tests therefore
assert the absorption STRUCTURE and the direction of the flighting effect,
plus the screen's own calibration guarantees -- never that this scenario
passes. The dose-response that establishes the thresholds is in the module
docstring and was measured on 25 geos with 5 seeds per point.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from meridian_simulator.simulator import MeridianSimulator
from meridian_simulator.identifiability import (
    IdentifiabilityReport,
    screen_mediator_identifiability,
)
from tests.golden_scenarios import SCENARIOS


def _run(flighting_cv, geo_intensity_cv=0.35):
    base = SCENARIOS["full_funnel"]()
    cfg = dataclasses.replace(
        base,
        media_channels=[
            dataclasses.replace(
                c, flighting_cv=flighting_cv, geo_intensity_cv=geo_intensity_cv
            )
            for c in base.media_channels
        ],
        rf_channels=[
            dataclasses.replace(
                c, flighting_cv=flighting_cv, geo_intensity_cv=geo_intensity_cv
            )
            for c in base.rf_channels
        ],
        mediator=dataclasses.replace(
            base.mediator, target_cv=None, media_share_of_index=0.35
        ),
    )
    return MeridianSimulator(cfg).run()


@pytest.fixture(scope="module")
def always_on():
    return screen_mediator_identifiability(_run(0.0))


@pytest.fixture(scope="module")
def flighted():
    return screen_mediator_identifiability(_run(0.8))


def test_returns_a_report(always_on):
    assert isinstance(always_on, IdentifiabilityReport)
    assert str(always_on)


def test_always_on_design_is_flagged_as_unidentified(always_on):
    assert not always_on.identified
    assert "NOT IDENTIFIED" in always_on.verdict


def test_flighting_frees_variation_and_raises_detectability(always_on, flighted):
    """Flighting must move both quantities the screen reports, in the right
    direction. It need not make THIS scenario identified -- 4 geos cannot be.
    """
    assert flighted.free_variation_pct > 2 * always_on.free_variation_pct
    assert abs(flighted.t_stat) > abs(always_on.t_stat)
    assert flighted.r2_geo_only < always_on.r2_geo_only


def test_a_detectable_but_inaccurate_design_is_not_called_identified(flighted):
    """The flighted fixture is the exact case the slope criterion exists for:
    the effect is detectable (clustered t 4.3) but the slope is ~3x truth.
    Before the slope criterion was added, the screen called this IDENTIFIED.
    """
    assert abs(flighted.t_stat) >= 2.0
    assert not 0.5 <= flighted.slope <= 2.0
    assert not flighted.identified
    assert "wrong MAGNITUDE" in flighted.verdict


def test_verdict_requires_both_detectability_and_accuracy(flighted):
    relaxed = screen_mediator_identifiability(
        _run(0.8), slope_tol=(0.0, 10.0)
    )
    assert relaxed.identified, "should pass once the accuracy bar is removed"
    strict = screen_mediator_identifiability(
        _run(0.8), t_threshold=99.0, slope_tol=(0.0, 10.0)
    )
    assert not strict.identified, "should fail on detectability alone"


def test_both_standard_errors_are_reported_and_differ(flighted):
    """Clustering changes the standard error, and the verdict uses the
    clustered one.

    Note what is NOT asserted: that the clustered se is always larger. It is
    not. With 4 geos there are 4 clusters and the estimate is itself noisy --
    on this fixture clustering slightly SHRINKS the se (t 4.31 clustered
    versus 4.06 naive). The justification for clustering is calibration on
    average, measured against a placebo regressor on 25 geos (naive |t| >= 2
    in 2-4 of 10 draws; clustered in 0-1 of 10), not a per-dataset
    inequality. Asserting the inequality here would encode a false claim.
    """
    assert flighted.se > 0 and flighted.se_naive > 0
    assert np.isfinite(flighted.t_stat) and np.isfinite(flighted.t_stat_naive)
    assert flighted.se != flighted.se_naive
    assert flighted.t_stat == pytest.approx(flighted.slope / flighted.se)


def test_absorption_is_monotone_in_the_regressor_set(always_on):
    """Adding regressors can only absorb more of the contribution."""
    assert (
        always_on.r2_geo_only
        <= always_on.r2_geo_and_time
        <= always_on.r2_full
    )


def test_geo_intercepts_do_most_of_the_absorbing(always_on):
    """The finding this screen encodes: geo intercepts, not the time spline,
    are what kill an always-on mediated design."""
    spline_adds = always_on.r2_geo_and_time - always_on.r2_geo_only
    assert always_on.r2_geo_only > spline_adds


def test_flighting_frees_variation(always_on, flighted):
    assert flighted.free_variation_pct > always_on.free_variation_pct
    assert flighted.r2_geo_only < always_on.r2_geo_only


def test_effect_size_is_held_constant(always_on, flighted):
    """Flighting must change identifiability, not how big the effect is --
    otherwise the screen would just be measuring a bigger mediator."""
    assert abs(
        flighted.contribution_share_of_kpi_pct
        - always_on.contribution_share_of_kpi_pct
    ) < 1.0


def test_free_variation_is_a_percentage(always_on, flighted):
    for r in (always_on, flighted):
        assert 0.0 <= r.free_variation_pct <= 100.0


def test_threshold_is_configurable():
    res = _run(0.8)
    strict = screen_mediator_identifiability(res, t_threshold=1e6)
    assert not strict.identified


def test_knots_do_not_rescue_an_unidentified_design():
    """Measured: t stayed below 1.4 for every knot count from 5 to 156."""
    res = _run(0.0)
    for k in (5, 10, 40, 100):
        assert not screen_mediator_identifiability(res, n_knots=k).identified


def test_requires_a_mediator():
    res = MeridianSimulator(SCENARIOS["minimal"]()).run()
    with pytest.raises(ValueError, match="no mediator"):
        screen_mediator_identifiability(res)
