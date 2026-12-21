"""Tests for the mediator quality criteria and the two batteries.

The central contract is that contamination changes only what a modeller SEES.
Every ROI in ground truth, and the mediator's causal contribution, must be
bit-identical across the whole quality range -- otherwise a study that varies
mediator quality is also varying the thing it is trying to measure.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from meridian_simulator.config import MediatorConfig
from meridian_simulator.simulator import MeridianSimulator
from meridian_simulator.mediator_quality import (
    MediatorQualityReport,
    assess_mediator,
    diagnose_mediator,
)
from tests.golden_scenarios import SCENARIOS


def _run(**mediator_kwargs):
    """A design big enough to be identified.

    The 4-geo golden scenario is deliberately NOT used here: it cannot pass
    the VARIATION criterion whatever its mediator looks like (4 geos, 60
    weeks), so it cannot distinguish a clean mediator from a dirty one. The
    quality criteria are about the index; identifiability is about the panel,
    and the two have to be separated to test either.
    """
    base = SCENARIOS["full_funnel"]()
    cfg = dataclasses.replace(
        base,
        n_geos=20,
        n_times=104,
        media_channels=[
            dataclasses.replace(c, flighting_cv=1.0, geo_intensity_cv=0.35)
            for c in base.media_channels
        ],
        rf_channels=[
            dataclasses.replace(c, flighting_cv=1.0, geo_intensity_cv=0.35)
            for c in base.rf_channels
        ],
        mediator=dataclasses.replace(
            base.mediator, target_cv=None, media_share_of_index=0.35,
            **mediator_kwargs
        ),
    )
    return MeridianSimulator(cfg).run()


# --------------------------------------------------------------------------
# the quality dial
# --------------------------------------------------------------------------
class TestQualityDial:
    def test_none_leaves_a_pristine_mediator(self):
        m = MediatorConfig()
        assert m.demand_contamination == 0.0
        assert m.performance_media_contamination == 0.0
        assert m.measurement_noise == 0.0

    @pytest.mark.parametrize("q,expected", [(1.0, 0.0), (0.5, 1.0), (0.0, 2.0)])
    def test_dial_scales_each_term(self, q, expected):
        assert MediatorConfig(quality=q).demand_contamination == expected

    def test_an_explicit_term_beats_the_dial(self):
        m = MediatorConfig(quality=0.0, demand_contamination=0.25)
        assert m.demand_contamination == 0.25
        # the terms it did not set are still filled in
        assert m.performance_media_contamination == 1.0

    @pytest.mark.parametrize("q", [-0.1, 1.1])
    def test_out_of_range_is_rejected(self, q):
        with pytest.raises(ValueError, match="quality"):
            MediatorConfig(quality=q)

    def test_negative_contamination_is_rejected(self):
        with pytest.raises(ValueError, match="demand_contamination"):
            MediatorConfig(demand_contamination=-1.0)


# --------------------------------------------------------------------------
# the invariant
# --------------------------------------------------------------------------
class TestContaminationLeavesTruthAlone:
    def test_roi_and_contribution_are_identical_across_quality(self):
        """The contract the whole quality-study design rests on."""
        ref = _run(quality=1.0).ground_truth
        for q in (0.75, 0.5, 0.25, 0.0):
            gt = _run(quality=q).ground_truth
            for key in ("roi_total", "roi_indirect", "roi_remaining"):
                np.testing.assert_array_equal(
                    ref[key], gt[key],
                    err_msg=f"{key} moved at quality={q}",
                )
            np.testing.assert_array_equal(
                ref["mediator"]["contribution_gt"],
                gt["mediator"]["contribution_gt"],
            )

    def test_contamination_does_change_the_emitted_series(self):
        clean = _run(quality=1.0).ground_truth["mediator"]["series_gt"]
        dirty = _run(quality=0.0).ground_truth["mediator"]["series_gt"]
        assert not np.allclose(clean, dirty)

    def test_default_draws_no_randomness(self):
        """Contamination off must not perturb any existing seed."""
        a = _run().ground_truth
        b = _run(quality=1.0).ground_truth
        np.testing.assert_array_equal(
            a["mediator"]["series_gt"], b["mediator"]["series_gt"]
        )


# --------------------------------------------------------------------------
# kpi_lag
# --------------------------------------------------------------------------
class TestKpiLag:
    def test_default_is_contemporaneous(self):
        assert MediatorConfig().kpi_lag == 0

    @pytest.mark.parametrize("lag", [0, 3])
    def test_index_leads_the_contribution_by_exactly_kpi_lag(self, lag):
        from meridian_simulator.mediator_quality import _xcorr_profile
        m = _run(kpi_lag=lag).ground_truth["mediator"]
        idx = np.asarray(m["series_gt"], dtype=float)
        con = np.asarray(m["contribution_gt"], dtype=float)
        d = lambda a: a - a.mean(axis=1, keepdims=True)  # noqa: E731
        lags, prof = _xcorr_profile(d(idx), d(con), 8)
        assert int(lags[int(np.argmax(prof))]) == lag

    def test_roi_decomposition_stays_exact_under_a_lag(self):
        gt = _run(kpi_lag=4).ground_truth
        np.testing.assert_allclose(
            gt["roi_indirect"] + gt["roi_remaining"], gt["roi_total"],
            rtol=1e-6,
        )

    def test_negative_lag_is_rejected(self):
        with pytest.raises(ValueError, match="kpi_lag"):
            MediatorConfig(kpi_lag=-1)


# --------------------------------------------------------------------------
# the ground-truth battery
# --------------------------------------------------------------------------
class TestAssessMediator:
    def test_pristine_mediator_passes_every_criterion(self):
        r = assess_mediator(_run(quality=1.0))
        assert r.usable, r
        assert not r.failures

    def test_demand_contamination_fails_exogeneity(self):
        r = assess_mediator(_run(demand_contamination=2.0))
        assert not r["exogeneity_demand"].passed
        assert r["exogeneity_demand"].severity == "fatal"
        assert not r.usable

    def test_performance_contamination_fails_exclusion(self):
        r = assess_mediator(_run(performance_media_contamination=2.0))
        assert not r["exclusion"].passed

    def test_measurement_noise_alone_stays_usable(self):
        """The benign failure: attenuation, not invention."""
        r = assess_mediator(_run(measurement_noise=1.0))
        assert r["exogeneity_demand"].passed
        assert r["exclusion"].passed
        assert r["precision"].severity == "advisory"

    def test_raises_without_a_mediator(self):
        base = SCENARIOS["minimal"]()
        with pytest.raises(ValueError, match="no mediator"):
            assess_mediator(MeridianSimulator(base).run())

    def test_report_is_indexable_and_printable(self):
        r = assess_mediator(_run(quality=1.0))
        assert isinstance(r, MediatorQualityReport)
        assert r["variation"].key == "variation"
        assert str(r)
        with pytest.raises(KeyError):
            r["not_a_criterion"]


# --------------------------------------------------------------------------
# the observable battery, and whether it agrees with ground truth
# --------------------------------------------------------------------------
class TestDiagnoseMediator:
    @staticmethod
    def _diagnose(result):
        gt = result.ground_truth["mediator"]
        shares = dict(zip(gt["channel_names"],
                           gt["indirect_share_requested"]))
        cols = [f"{n}_impression" for n in result.channel_names]
        cols = [c for c in cols if c in result.geo_df.columns]
        brand = [c for c in cols
                 if shares.get(c[: -len("_impression")], 0.0) > 0]
        perf = [c for c in cols if c not in brand]
        return diagnose_mediator(
            result.geo_df, mediator=gt["name"], kpi="conversions",
            brand_media=brand, performance_media=perf,
        )

    def test_clean_mediator_passes_the_observable_battery(self):
        assert self._diagnose(_run(quality=1.0)).usable

    def test_performance_leakage_is_detected_without_ground_truth(self):
        clean = self._diagnose(_run(quality=1.0))["exclusion"].statistic
        dirty = self._diagnose(
            _run(performance_media_contamination=3.0)
        )["exclusion"].statistic
        assert dirty > clean

    def test_lead_lag_criterion_is_only_advisory(self):
        """It is kept for diagnosis but does not decide the verdict: measured
        against a known 4-period lag it read 0, because the mediated path was
        too small a share of the KPI for the raw correlation to show it."""
        r = self._diagnose(_run(quality=1.0, kpi_lag=4))
        assert r["leadlag"].severity == "advisory"

    def test_variation_does_not_notice_contamination(self):
        """Documents the hazard the VARIATION criterion warns about: a
        contaminated index still moves, so this test alone cannot clear it."""
        clean = self._diagnose(_run(quality=1.0))["variation"].statistic
        dirty = self._diagnose(_run(quality=0.0))["variation"].statistic
        assert dirty > 0.5 * clean

    @pytest.mark.parametrize("quality,expect_usable", [(1.0, True), (0.5, False)])
    def test_observable_battery_agrees_with_ground_truth(
        self, quality, expect_usable
    ):
        """The claim that makes the observable battery worth anything.

        `diagnose_mediator` sees only the dataframe; `assess_mediator` reads
        the contamination shares out of ground truth. They must reach the same
        verdict, or the real-data tests are theatre.

        Measured over a six-point sweep (quality 1.0, 0.9, 0.75, 0.5, 0.25,
        0.0) on a 25-geo, 156-week design, the two agreed at every point.
        """
        result = _run(quality=quality)
        assert assess_mediator(result).usable is expect_usable
        assert self._diagnose(result).usable is expect_usable


def test_demand_contamination_warns_on_a_national_model():
    """One geo means no geo-specific demand, so the contaminant vanishes.

    Found by running the skill end to end: the run succeeded and reported a
    demand variance share of exactly 0.0 with no indication why.
    """
    import dataclasses as dc
    base = SCENARIOS["national"]()
    if base.mediator is None:
        base = dc.replace(base, mediator=MediatorConfig(
            indirect_share={base.media_channels[0].name: 0.3},
            media_share_of_index=0.35,
        ))
    cfg = dc.replace(base, mediator=dc.replace(
        base.mediator, demand_contamination=2.0))
    with pytest.warns(UserWarning, match="single-geo"):
        MeridianSimulator(cfg).run()


def test_kpi_lag_is_reported_in_ground_truth():
    gt = _run(kpi_lag=3).ground_truth["mediator"]
    assert gt["kpi_lag"] == 3
