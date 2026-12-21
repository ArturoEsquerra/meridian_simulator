"""Time-varying media effects (Meridian 2.3 changepoints).

The invariants that matter:

* a simulation with no changepoints is byte-for-byte what it was before;
* ``target_roi`` keeps meaning WHOLE-WINDOW ROI, as it does in Meridian, where
  the treatment prior applies to the whole training window;
* the recoverable truth -- the coefficient shift -- is exact.
"""

import numpy as np
import pytest

from meridian_simulator import (
    BaselineConfig,
    ContextVariableConfig,
    MediaChannelConfig,
    MediatorConfig,
    MeridianSimulator,
    RFChannelConfig,
    SimulationConfig,
    screen_changepoint_recovery,
    changepoint_safe_knots,
    knots_collide,
)
from meridian_simulator import changepoints as cp


def _cfg(changepoints=None, mults=None, seed=7, n_times=104, rf=False):
    kw = dict(changepoints=changepoints, interval_multipliers=mults)
    channels = [MediaChannelConfig(name="Search", target_roi=3.0)]
    rf_channels = []
    if rf:
        rf_channels = [RFChannelConfig(name="YouTube", target_roi=2.0, **kw)]
    else:
        channels.append(MediaChannelConfig(name="TV", target_roi=2.0, **kw))
    return SimulationConfig(
        n_times=n_times, n_geos=12, seed=seed,
        media_channels=channels, rf_channels=rf_channels,
        context_variables=[ContextVariableConfig(name="GDP")],
        baseline=BaselineConfig(n_knots=10),
    )


def _run(**kw):
    return MeridianSimulator(_cfg(**kw)).run()


# ---------------------------------------------------------------------------
# Backwards compatibility
# ---------------------------------------------------------------------------


class TestStaticPathUntouched:
    def test_no_changepoints_is_bit_identical_to_before(self):
        """The static path must not move. Golden masters depend on this, but so
        does every published result, so it is pinned here too."""
        a, b = _run(), _run()
        assert np.array_equal(np.asarray(a.kpi_gt), np.asarray(b.kpi_gt))
        assert not a.ground_truth["changepoints"]["has_changepoints"]

    def test_static_ground_truth_fields_are_inert(self):
        gt = _run().ground_truth["changepoints"]
        assert gt["beta_gtm"] is None
        assert gt["coefficient_shift"] == [None, None]
        assert gt["roi_by_interval"] == [None, None]
        assert gt["interval_starts"] == [[0], [0]]

    def test_adding_a_changepoint_changes_the_kpi(self):
        """Sanity: the feature must actually do something."""
        a = _run()
        b = _run(changepoints=[52], mults=[1.0, 1.8])
        assert not np.allclose(np.asarray(a.kpi_gt), np.asarray(b.kpi_gt))


# ---------------------------------------------------------------------------
# The ROI contract
# ---------------------------------------------------------------------------


class TestWholeWindowRoiContract:
    @pytest.mark.parametrize("shift", [0.5, 1.0, 1.6, 2.5])
    def test_target_roi_still_means_whole_window_roi(self, shift):
        """Meridian puts the treatment prior on the whole window and back-solves
        beta including the time effect. We solve the same equation, so the
        whole-window ROI must not drift materially with the multiplier."""
        base = np.asarray(_run().ground_truth["roi_m"])
        got = np.asarray(_run(changepoints=[52], mults=[1.0, shift]).ground_truth["roi_m"])
        # Loose because `target_roi` targets EXPECTED ROI: the realised value
        # differs by the beta_gm draw, and an interval multiplier reweights
        # which periods dominate. The sharp form is the next test.
        assert np.allclose(got, base, rtol=2e-3)

    @pytest.mark.parametrize("shift", [0.5, 1.6, 2.5])
    def test_with_no_geo_heterogeneity_the_roi_contract_is_exact(self, shift):
        """The sharp statement of the contract.

        `target_roi` is solved for E[ROI] under beta_gm ~ LogNormal(beta_m, eta).
        With eta = 0, expected and realised coincide, and the back-solve must
        then hold the whole-window ROI EXACTLY fixed however large the interval
        multiplier is. Measured: invariant to 4e-7.

        This is the test that would catch a wrong efficiency sum in
        `_solve_beta_m_for_roi`; the loose test above would not.
        """
        def go(cps, mults):
            return MeridianSimulator(SimulationConfig(
                n_times=104, n_geos=12, seed=7,
                context_variables=[ContextVariableConfig(name="GDP")],
                baseline=BaselineConfig(n_knots=10),
                media_channels=[
                    MediaChannelConfig(name="Search", target_roi=3.0,
                                       beta_m_std=0.0),
                    MediaChannelConfig(name="TV", target_roi=2.0,
                                       beta_m_std=0.0, changepoints=cps,
                                       interval_multipliers=mults),
                ])).run().ground_truth["roi_m"]
        base = np.asarray(go(None, None))
        got = np.asarray(go([52], [1.0, shift]))
        assert np.allclose(base, [3.0, 2.0], rtol=1e-5)
        assert np.allclose(got, base, rtol=1e-5)

    def test_a_unit_multiplier_is_a_no_op_for_roi(self):
        a = np.asarray(_run().ground_truth["roi_m"])
        b = np.asarray(_run(changepoints=[52], mults=[1.0, 1.0]).ground_truth["roi_m"])
        assert np.allclose(a, b, rtol=1e-4)

    def test_roi_by_interval_moves_in_the_right_direction(self):
        r = _run(changepoints=[52], mults=[1.0, 2.0])
        by = r.ground_truth["changepoints"]["roi_by_interval"][1]
        assert by[1] > by[0]

    def test_roi_by_interval_is_not_the_coefficient_shift(self):
        """Documented Meridian caveat: interval ROI also moves with flighting
        and media cost, so the ROI ratio is NOT the coefficient shift. If these
        ever coincide exactly, the simulator has stopped being realistic."""
        r = _run(changepoints=[52], mults=[1.0, 2.0])
        gtc = r.ground_truth["changepoints"]
        by = gtc["roi_by_interval"][1]
        assert not np.isclose(by[1] / by[0], gtc["coefficient_shift"][1][1], rtol=1e-3)


# ---------------------------------------------------------------------------
# The recoverable truth
# ---------------------------------------------------------------------------


class TestCoefficientShiftTruth:
    def test_shift_is_exact(self):
        gtc = _run(changepoints=[52], mults=[1.0, 1.6]).ground_truth["changepoints"]
        assert gtc["coefficient_shift"][1] == [1.0, 1.6]

    def test_shift_is_relative_to_interval_zero(self):
        gtc = _run(changepoints=[40, 80], mults=[2.0, 1.0, 4.0]).ground_truth["changepoints"]
        assert gtc["coefficient_shift"][1] == [1.0, 0.5, 2.0]

    def test_multiplier_is_float64_not_float32(self):
        """float32 rounds 1.6 to 1.600000023841858 and leaks that into the
        back-solved ROI."""
        gtc = _run(changepoints=[52], mults=[1.0, 1.6]).ground_truth["changepoints"]
        uniq = np.unique(gtc["interval_multiplier_tm"][:, 1])
        assert uniq.tolist() == [1.0, 1.6]

    def test_multiplier_is_piecewise_constant(self):
        """Meridian does not model smooth coefficients; neither do we."""
        gtc = _run(changepoints=[52], mults=[1.0, 1.6]).ground_truth["changepoints"]
        col = gtc["interval_multiplier_tm"][:, 1]
        assert np.all(col[:52] == 1.0) and np.all(col[52:] == 1.6)

    def test_beta_gtm_equals_beta_gm_times_multiplier(self):
        r = _run(changepoints=[52], mults=[1.0, 1.6])
        gt = r.ground_truth
        bg = np.asarray(gt["beta_gm"])[:, 1]
        bgt = np.asarray(gt["changepoints"]["beta_gtm"])[:, :, 1]
        assert np.allclose(bgt[:, 0], bg, rtol=1e-5)
        assert np.allclose(bgt[:, 60] / bgt[:, 0], 1.6, rtol=1e-5)


class TestReachFrequencyChannels:
    def test_rf_channels_support_changepoints(self):
        """Meridian allows changepoints on RF channels, so we must too."""
        r = _run(changepoints=[52], mults=[1.0, 1.5], rf=True)
        gtc = r.ground_truth["changepoints"]
        assert gtc["has_changepoints"]
        assert gtc["coefficient_shift"][-1] == [1.0, 1.5]

    def test_rf_whole_window_roi_contract_holds(self):
        base = np.asarray(_run(rf=True).ground_truth["roi_rf"])
        got = np.asarray(
            _run(changepoints=[52], mults=[1.0, 1.5], rf=True).ground_truth["roi_rf"]
        )
        # 3.5e-4 here, from geo heterogeneity in beta_grf. See
        # test_with_no_geo_heterogeneity_the_roi_contract_is_exact.
        assert np.allclose(got, base, rtol=2e-3)


# ---------------------------------------------------------------------------
# Validation -- Meridian errors on all of these too
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize("cps,mults,needle", [
        ([0], [1.0, 1.5], "period 0"),
        ([52], [1.0], "interval_multipliers has 1"),
        ([52], None, "no interval_multipliers"),
        ([9999], [1.0, 1.5], "out of range"),
        ([52, 52], [1.0, 1.5, 2.0], "duplicate"),
        ([52], [1.0, 0.0], "must all be positive"),
        ([52], [1.0, -1.5], "must all be positive"),
    ])
    def test_bad_specs_raise(self, cps, mults, needle):
        with pytest.raises(ValueError, match=needle):
            _run(changepoints=cps, mults=mults)

    def test_date_changepoints_resolve_against_time_coordinates(self):
        r0 = _run()
        date = str(r0.time_names[52])
        r = _run(changepoints=[date], mults=[1.0, 1.6])
        assert r.ground_truth["changepoints"]["interval_starts"][1] == [0, 52]

    def test_unknown_date_raises_with_a_useful_message(self):
        with pytest.raises(ValueError, match="not one of the simulation's time"):
            _run(changepoints=["1999-01-04"], mults=[1.0, 1.6])


class TestHelpers:
    def test_any_changepoints(self):
        assert not cp.any_changepoints([MediaChannelConfig(name="a")])
        assert cp.any_changepoints([
            MediaChannelConfig(name="a"),
            MediaChannelConfig(name="b", changepoints=[3],
                               interval_multipliers=[1.0, 2.0]),
        ])

    def test_interval_weights_match_meridians_layout(self):
        """Each column sums to 1: every period is in exactly one interval."""
        mult, starts = cp.build_interval_multipliers(
            [MediaChannelConfig(name="b", changepoints=[3],
                                interval_multipliers=[1.0, 2.0])],
            n_times=10,
        )
        assert starts == [[0, 3]]
        assert mult[:, 0].tolist() == [1.0] * 3 + [2.0] * 7

    def test_scoring_rejects_a_simulation_without_changepoints(self):
        with pytest.raises(ValueError, match="no changepoints"):
            cp.score_changepoint_recovery(_run(), mmm=None)


# ---------------------------------------------------------------------------
# Changepoints x the mediated (full-funnel) path
# ---------------------------------------------------------------------------
# A changepoint on a brand channel must shift that channel's coefficient in
# EVERY equation it appears in, including brand -> mediator. Before this was
# wired through, the mediated path was silently time-invariant: the emitted
# index and roi_indirect came out bit-identical to the static run, so a
# stage-1 changepoint fit was estimating a shift that did not exist in truth.


def _ff_cfg(changepoints=None, mults=None, seed=7, n_times=104):
    """Two brand channels feeding a mediator; TV optionally has a changepoint."""
    return SimulationConfig(
        n_times=n_times, n_geos=12, seed=seed,
        media_channels=[
            MediaChannelConfig(name="Search", target_roi=3.0),
            MediaChannelConfig(
                name="TV", target_roi=2.0, flighting_cv=1.0,
                changepoints=changepoints, interval_multipliers=mults,
            ),
        ],
        context_variables=[ContextVariableConfig(name="GDP")],
        mediator=MediatorConfig(
            name="BrandedGQV_control", indirect_share={"TV": 0.5},
            alpha=0.85, max_lag=13, base=100.0, media_share_of_index=0.35,
        ),
        baseline=BaselineConfig(n_knots=10),
    )


class TestMediatedPathHonoursChangepoints:
    def test_static_mediated_path_is_bit_identical(self):
        """No changepoint anywhere -> the mediator must not move at all."""
        a = MeridianSimulator(_ff_cfg()).run()
        b = MeridianSimulator(_ff_cfg()).run()
        np.testing.assert_array_equal(
            a.geo_df["BrandedGQV_control"].to_numpy(),
            b.geo_df["BrandedGQV_control"].to_numpy(),
        )
        assert a.ground_truth["mediator"]["multiplier_tj"] is None

    def test_a_brand_changepoint_moves_the_mediator_series(self):
        """The regression this guards: the index used to be unchanged."""
        static = MeridianSimulator(_ff_cfg()).run()
        shifted = MeridianSimulator(
            _ff_cfg(changepoints=[52], mults=[1.0, 1.6])
        ).run()
        s = static.geo_df["BrandedGQV_control"].to_numpy(float)
        v = shifted.geo_df["BrandedGQV_control"].to_numpy(float)
        assert np.abs(s - v).max() > 1.0, (
            "a brand changepoint left the mediator series untouched; the "
            "stage-1 coefficient is not time-varying"
        )
        # and the channel's own media is untouched -- only the coefficient moved
        np.testing.assert_array_equal(
            static.geo_df["TV_impression"].to_numpy(),
            shifted.geo_df["TV_impression"].to_numpy(),
        )

    def test_whole_window_indirect_roi_is_preserved(self):
        """theta is re-solved against the shifted path, so the whole-window
        indirect ROI target still binds exactly."""
        static = MeridianSimulator(_ff_cfg()).run()
        shifted = MeridianSimulator(
            _ff_cfg(changepoints=[52], mults=[1.0, 1.6])
        ).run()
        np.testing.assert_allclose(
            np.asarray(shifted.ground_truth["roi_indirect"], dtype=float),
            np.asarray(static.ground_truth["roi_indirect"], dtype=float),
            rtol=1e-6,
        )

    def test_the_decomposition_stays_exact(self):
        gt = MeridianSimulator(
            _ff_cfg(changepoints=[52], mults=[1.0, 1.6])
        ).run().ground_truth
        tot = np.asarray(gt["roi_total"], dtype=float)
        rem = np.asarray(gt["roi_remaining"], dtype=float)
        ind = np.asarray(gt["roi_indirect"], dtype=float)
        np.testing.assert_allclose(tot, rem + ind, rtol=0, atol=1e-12)

    def test_theta_is_resolved_not_reused(self):
        static = MeridianSimulator(_ff_cfg()).run()
        shifted = MeridianSimulator(
            _ff_cfg(changepoints=[52], mults=[1.0, 1.6])
        ).run()
        ts = np.asarray(static.ground_truth["mediator"]["theta"], dtype=float)
        tv = np.asarray(shifted.ground_truth["mediator"]["theta"], dtype=float)
        assert np.abs(ts - tv).max() > 0.0, "theta was not re-solved"

    def test_a_non_brand_changepoint_leaves_the_mediator_alone(self):
        """Search has no indirect_share, so a changepoint on it must not
        touch the mediated path at all."""
        static = MeridianSimulator(_ff_cfg()).run()
        cfg = _ff_cfg()
        cfg.media_channels[0].changepoints = [52]
        cfg.media_channels[0].interval_multipliers = [1.0, 1.6]
        shifted = MeridianSimulator(cfg).run()
        np.testing.assert_allclose(
            shifted.geo_df["BrandedGQV_control"].to_numpy(float),
            static.geo_df["BrandedGQV_control"].to_numpy(float),
            rtol=1e-9,
        )

    def test_multiplier_tj_shape_is_validated(self):
        from meridian_simulator import funnel
        with pytest.raises(ValueError, match="multiplier_tj has shape"):
            funnel.solve_mediator(
                MediatorConfig(name="M", indirect_share={"TV": 0.5}),
                ["Search", "TV"],
                np.ones((3, 10, 2)), np.ones(3), np.ones((3, 10)),
                np.ones((3, 10, 2)), [3.0, 2.0], 10,
                np.random.default_rng(0),
                multiplier_tj=np.ones((10, 5)),
            )


class TestChangepointIdentifiabilityScreen:
    """The surrogate screen: can this design's shift be recovered at all?

    Anchored on the two designs whose MCMC results disagree -- same shift, same
    date, same seed, same geo count, 1.622 recovered against 1.112.
    """

    @staticmethod
    def _date_study(shift=1.6):
        return SimulationConfig(
            n_times=156, n_geos=20, seed=7,
            media_channels=[
                MediaChannelConfig(name="PerformanceSearch", target_roi=3.0,
                                   flighting_cv=0.6),
                MediaChannelConfig(name="TV", target_roi=2.0, max_lag=8,
                                   flighting_cv=0.6, cpm_low=0.05, cpm_high=0.06,
                                   changepoints=[78],
                                   interval_multipliers=[1.0, shift])],
            context_variables=[ContextVariableConfig(
                name="GenericGQV", ar1_coef=0.85, series_mean=100.0)],
            baseline=BaselineConfig(n_knots=10))

    @staticmethod
    def _saturated():
        return SimulationConfig(
            n_times=156, n_geos=20, seed=7,
            media_channels=[
                MediaChannelConfig(name="PerformanceSearch", target_roi=3.0,
                                   flighting_cv=1.0, changepoints=[78],
                                   interval_multipliers=[1.0, 1.6]),
                MediaChannelConfig(name="PerformanceDisplay", target_roi=1.8,
                                   flighting_cv=1.0),
                MediaChannelConfig(name="AwarenessVideo", target_roi=2.2,
                                   flighting_cv=1.0)],
            context_variables=[ContextVariableConfig(
                name="GenericGQV", ar1_coef=0.85, series_mean=100.0)],
            baseline=BaselineConfig(n_knots=10))

    def test_the_reconstruction_self_check_passes(self):
        """If this drifts, every number the screen reports is meaningless."""
        r = MeridianSimulator(self._date_study()).run()
        d = screen_changepoint_recovery(r, "TV")
        assert d["reconstruction_rel_err"] < 1e-6

    def test_a_recoverable_design_is_called_identified(self):
        r = MeridianSimulator(self._date_study()).run()
        d = screen_changepoint_recovery(r, "TV")
        assert d["verdict"] == "LIKELY IDENTIFIED"
        assert d["reliability"] == "known-behaviour"
        assert abs(d["surrogate_shift"] - 1.6) < 0.2

    def test_a_saturated_design_is_called_not_identified(self):
        """MCMC returned 1.112 here with max R-hat 1.015 and no warning."""
        r = MeridianSimulator(self._saturated()).run()
        d = screen_changepoint_recovery(r, "PerformanceSearch")
        # Three channels -> outside the range the screen is known to behave in,
        # so it must NOT assert a failure. See test_the_known_false_positive.
        assert d["verdict"] == "INCONCLUSIVE"
        assert d["reliability"] == "UNVALIDATED"
        assert d["surrogate_shift"] < 1.1

    def test_the_failure_is_localised_to_the_main_effect(self):
        """The shift is not separately broken: the channel's own coefficient is.

        This is the finding that free_variation_share failed to capture.
        """
        good = screen_changepoint_recovery(
            MeridianSimulator(self._date_study()).run(), "TV")
        bad = screen_changepoint_recovery(
            MeridianSimulator(self._saturated()).run(), "PerformanceSearch")
        assert abs(good["beta_main_error_pct"]) < 50.0
        assert bad["beta_main_error_pct"] > 100.0
        # and the mechanism: pressed against the Hill ceiling, barely moving
        assert bad["x_mean"] > good["x_mean"]
        assert bad["x_relative_variation"] < good["x_relative_variation"]

    def test_a_null_shift_is_recovered_as_no_change(self):
        r = MeridianSimulator(self._date_study(shift=1.0)).run()
        d = screen_changepoint_recovery(r, "TV")
        assert d["true_shift"] == 1.0
        assert abs(d["surrogate_shift"] - 1.0) < 0.25

    def test_fitted_knots_do_not_rescue_a_broken_design(self):
        """Measured: the saturated design fails at every fitted knot count."""
        r = MeridianSimulator(self._saturated()).run()
        for k in (4, 36, None):
            d = screen_changepoint_recovery(r, "PerformanceSearch", fit_knots=k)
            assert d["verdict"] != "LIKELY IDENTIFIED", f"fit_knots={k}"

    def test_it_refuses_a_simulation_without_changepoints(self):
        cfg = SimulationConfig(
            n_times=52, n_geos=5, seed=1,
            media_channels=[MediaChannelConfig(name="A", target_roi=2.0)])
        r = MeridianSimulator(cfg).run()
        with pytest.raises(ValueError, match="no changepoints"):
            screen_changepoint_recovery(r, "A")

    def test_it_refuses_an_unknown_channel_and_a_bad_interval(self):
        r = MeridianSimulator(self._date_study()).run()
        with pytest.raises(ValueError, match="not a paid channel"):
            screen_changepoint_recovery(r, "NoSuchChannel")
        with pytest.raises(ValueError, match="interval must be"):
            screen_changepoint_recovery(r, "TV", interval=5)
        with pytest.raises(ValueError, match="carries no changepoint"):
            screen_changepoint_recovery(r, "PerformanceSearch")


class TestKnotChangepointCollision:
    """Meridian puts integer knots at linspace(0, n_times-1, n_knots).

    Validated against Meridian 2.3.0: knot counts 28/30/32/34 collide with a
    changepoint at index 40 of an 80-period window and all four raised
    ModelFittingError in a national model; 21 and 27 sampled cleanly.
    """

    def test_the_validated_collision_cases(self):
        for k in (28, 30, 32, 34):
            assert knots_collide(80, k, [40]) is True, k
        for k in (21, 27):
            assert knots_collide(80, k, [40]) is False, k

    def test_it_matches_meridians_placement_rule(self):
        for k in range(2, 80):
            expected = 40 in set(np.linspace(0, 79, k, dtype=int))
            assert knots_collide(80, k, [40]) == expected, k

    def test_a_safe_preferred_count_is_returned_unchanged(self):
        d = changepoint_safe_knots(80, [40], preferred=27)
        assert d["preferred_ok"] is True
        assert d["recommended"] == 27

    def test_an_unsafe_preferred_count_falls_back_to_the_nearest_safe_one(self):
        d = changepoint_safe_knots(80, [40], preferred=30)
        assert d["preferred_ok"] is False
        assert d["recommended"] == 29
        assert not knots_collide(80, d["recommended"], [40])

    def test_every_returned_count_is_actually_safe(self):
        d = changepoint_safe_knots(120, [30, 75])
        assert d["safe"]
        for k in d["safe"]:
            assert not knots_collide(120, k, [30, 75])

    def test_multiple_changepoints_are_all_avoided(self):
        d = changepoint_safe_knots(80, [20, 40, 60], preferred=5)
        # knots=5 puts knots at 0,19,39,59,79 -- clear of 20/40/60
        assert d["preferred_ok"] is True
        assert not knots_collide(80, 3, [20, 40, 60])

    def test_degenerate_knot_counts_never_collide(self):
        assert knots_collide(80, 1, [40]) is False
        assert knots_collide(80, None, [40]) is False


class TestScreenReliabilityIsPinned:
    """The screen is EXPERIMENTAL. These tests pin the known failure so nobody
    re-promotes it without re-doing the work.

    Measured 21 December 2026: on the shipped `time_varying_changepoint.json`
    the screen said "not identified" (surrogate 2.063) while MCMC recovered
    1.547 [1.433, 1.675] against a true 1.600, max R-hat 1.023.
    """

    @staticmethod
    def _cfg(n_channels):
        ch = [MediaChannelConfig(name="PerfSearch", target_roi=3.0,
                                 flighting_cv=0.6),
              MediaChannelConfig(name="TV", target_roi=2.0, max_lag=8,
                                 flighting_cv=0.6, cpm_low=0.05, cpm_high=0.06,
                                 changepoints=[78],
                                 interval_multipliers=[1.0, 1.6])]
        if n_channels >= 3:
            ch.insert(1, MediaChannelConfig(name="Social", target_roi=1.8,
                                            flighting_cv=0.6))
        return SimulationConfig(
            n_times=156, n_geos=20, seed=7, media_channels=ch,
            context_variables=[ContextVariableConfig(
                name="GenericGQV", ar1_coef=0.85, series_mean=100.0)],
            baseline=BaselineConfig(n_knots=10))

    def test_a_third_channel_breaks_the_surrogate(self):
        """The ablation that located the problem. Same data plus one channel."""
        two = screen_changepoint_recovery(
            MeridianSimulator(self._cfg(2)).run(), "TV")
        three = screen_changepoint_recovery(
            MeridianSimulator(self._cfg(3)).run(), "TV")
        assert abs(two["surrogate_shift"] - 1.6) < 0.2
        assert three["surrogate_shift"] < 1.1     # badly wrong, same truth

    def test_it_refuses_to_assert_failure_outside_two_channels(self):
        """The whole point of the demotion: no confident 'no' where it misfires."""
        d = screen_changepoint_recovery(
            MeridianSimulator(self._cfg(3)).run(), "TV")
        assert d["verdict"] == "INCONCLUSIVE"
        assert d["reliability"] == "UNVALIDATED"
        assert "experimental" in d["caveat"].lower()

    def test_every_result_carries_the_caveat(self):
        for n in (2, 3):
            d = screen_changepoint_recovery(
                MeridianSimulator(self._cfg(n)).run(), "TV")
            assert d["caveat"] and "never gate" in d["caveat"].lower()
