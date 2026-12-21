"""Tests for full-funnel (brand-equity mediator) simulation.

The claims these defend:

  1. ``total = remaining + indirect`` holds EXACTLY, not approximately. This is
     the whole point of constructing the mediator linearly in adstocked media:
     the decomposition is known, not estimated.
  2. Each channel's indirect ROI equals ``indirect_share * target_roi``
     exactly, so a research design can dial the mediated fraction.
  3. ``target_roi`` keeps meaning TOTAL ROI when a mediator is present.
  4. Reporting scale (``index_scale`` / ``target_cv`` / ``base``) changes the
     emitted series only, never the causal decomposition.
  5. Adding a mediator does not disturb any existing behaviour.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from meridian_simulator import (
    MeridianSimulator,
    SimulationConfig,
    MediaChannelConfig,
    RFChannelConfig,
    ContextVariableConfig,
)
from meridian_simulator.config import MediatorConfig, EndogenousVariableConfig
from tests.golden_scenarios import SCENARIOS


def build(**mediator_kwargs):
    """A 3-channel config (2 media + 1 R&F) with a configurable mediator."""
    med = None
    if mediator_kwargs.pop("with_mediator", True):
        med = MediatorConfig(name="branded_gqv", **mediator_kwargs)
    return SimulationConfig(
        n_times=60,
        n_geos=4,
        seed=42,
        media_channels=[
            MediaChannelConfig(name="search", target_roi=3.0),
            MediaChannelConfig(name="social", target_roi=2.0),
        ],
        rf_channels=[RFChannelConfig(name="youtube", target_roi=2.1)],
        context_variables=[
            ContextVariableConfig(name="gdp", ar1_coef=0.8, series_mean=100.0)
        ],
        mediator=med,
    )


@pytest.fixture(scope="module")
def result():
    cfg = build(indirect_share={"youtube": 0.40, "social": 0.25}, alpha=0.85)
    return MeridianSimulator(cfg).run()


# ---------------------------------------------------------------------------
# The decomposition
# ---------------------------------------------------------------------------


def test_decomposition_is_exact(result):
    """total == remaining + indirect, to the bit.

    Approximate equality would not be good enough: a grader scores an
    estimator's decomposition against these numbers, so any slack here becomes
    unattributable error there.
    """
    gt = result.ground_truth
    np.testing.assert_array_equal(
        gt["roi_total"], gt["roi_remaining"] + gt["roi_indirect"]
    )


def test_indirect_roi_matches_requested_share(result):
    """indirect ROI == indirect_share * target_roi, per channel."""
    gt = result.ground_truth
    names = gt["mediator"]["channel_names"]
    targets = {"search": 3.0, "social": 2.0, "youtube": 2.1}
    shares = {"search": 0.0, "social": 0.25, "youtube": 0.40}
    for i, name in enumerate(names):
        expected = shares[name] * targets[name]
        assert gt["roi_indirect"][i] == pytest.approx(expected, rel=1e-6), (
            f"{name}: indirect ROI {gt['roi_indirect'][i]} != "
            f"{shares[name]} x {targets[name]}"
        )


def test_unmediated_channel_has_no_indirect_effect(result):
    """A channel absent from indirect_share gets exactly zero indirect ROI."""
    gt = result.ground_truth
    i = gt["mediator"]["channel_names"].index("search")
    assert gt["roi_indirect"][i] == 0.0
    assert gt["mediator"]["theta"][i] == 0.0


def test_total_roi_is_near_the_configured_target(result):
    """`target_roi` means TOTAL ROI once a mediator is present.

    The tolerance is loose because the direct back-solve targets E[ROI] while
    the recorded value is the realized draw -- a documented property of the
    simulator that predates full funnel. What this pins is that the *total*,
    not the direct part, is what tracks the configured number.
    """
    gt = result.ground_truth
    names = gt["mediator"]["channel_names"]
    targets = {"search": 3.0, "social": 2.0, "youtube": 2.1}
    for i, name in enumerate(names):
        assert gt["roi_total"][i] == pytest.approx(targets[name], rel=0.20)


def test_remaining_is_below_total_for_mediated_channels(result):
    """A mediated channel's direct effect must be strictly smaller."""
    gt = result.ground_truth
    for i, name in enumerate(gt["mediator"]["channel_names"]):
        if name == "search":
            continue
        assert gt["roi_remaining"][i] < gt["roi_total"][i]


# ---------------------------------------------------------------------------
# The emitted series
# ---------------------------------------------------------------------------


def test_mediator_column_is_emitted(result):
    assert "branded_gqv" in result.geo_df.columns


def test_mediator_can_be_withheld():
    """include_in_output=False hides the column but keeps the ground truth.

    This is the control condition: the mediated effect still exists in the
    data-generating process but is unobservable to the modeller.
    """
    cfg = build(indirect_share={"youtube": 0.40}, include_in_output=False)
    r = MeridianSimulator(cfg).run()
    assert "branded_gqv" not in r.geo_df.columns
    assert r.ground_truth["roi_indirect"].sum() > 0


def test_series_is_strictly_positive(result):
    """A brand index must never be negative.

    Regression test: scaling the series to a realistic variation used to drive
    the adstock warm-up periods far below zero. Adstock is now warmed with
    pre-period media history instead.
    """
    col = result.geo_df["branded_gqv"].to_numpy()
    assert col.min() > 0, f"minimum {col.min()} is not positive"


def test_adstock_has_no_warmup_ramp():
    """Constant media in must give constant adstock out, from period zero.

    This is the exact definition of "the adstock is warmed", and it is
    deterministic -- unlike comparing windows of a simulated series, whose own
    variation (CV ~0.15 by design) swamps the effect being tested.

    Without pre-period history the first periods are attenuated by the missing
    carryover: measured, a 13-lag alpha=0.85 kernel started at ~19% of its
    steady value and took the full window to converge.
    """
    from meridian_simulator.funnel import adstock_for_mediator

    n_geos, n_times, max_lag, alpha = 2, 40, 13, 0.85
    flat = np.ones((n_geos, n_times, 1), dtype=np.float32)

    out = np.asarray(
        adstock_for_mediator(flat, alpha, max_lag, n_times), dtype=np.float64
    )

    first, last = float(out[0, 0, 0]), float(out[0, -1, 0])
    assert first == pytest.approx(last, rel=1e-5), (
        f"constant input gave a non-constant adstock: period 0 = {first:.6f}, "
        f"period {n_times - 1} = {last:.6f}. The warm-up ramp is back."
    )
    # And flat across the whole series, not just at the two endpoints.
    assert float(out.std()) == pytest.approx(0.0, abs=1e-5)


def test_mediator_series_is_not_depressed_at_the_start(result):
    """Sanity check on the simulated series: no gross opening deficit.

    Deliberately loose. The series varies by design, so this only catches a
    regression of the original failure mode, where the opening window sat at
    roughly 70% of the steady level.
    """
    gt = result.ground_truth
    warm = gt["mediator"]["warmup_periods"]
    n_geos = len(result.geo_names)
    col = result.geo_df["branded_gqv"].to_numpy().reshape(n_geos, -1)
    ratio = float(col[:, :warm].mean()) / float(col[:, warm:].mean())
    assert ratio > 0.85, (
        f"opening window is only {ratio:.2f} of the steady level, which looks "
        f"like an adstock warm-up deficit"
    )


def test_target_cv_is_honoured(result):
    """The emitted series has roughly the requested relative variation."""
    col = result.geo_df["branded_gqv"].to_numpy()
    cv = float(col.std() / col.mean())
    assert cv == pytest.approx(0.15, rel=0.25), f"cv={cv:.4f}"


# ---------------------------------------------------------------------------
# Scale invariance -- the property that makes solving index_scale safe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base,target_cv", [(100.0, 0.15), (1000.0, 0.30)])
def test_reporting_scale_does_not_change_the_decomposition(base, target_cv):
    """Changing the mediator's units must not move any ROI.

    The KPI coefficient is 1/index_scale, so the product -- the causal
    contribution -- is invariant. If this fails, the reporting knobs are
    leaking into the causal structure.
    """
    ref = MeridianSimulator(
        build(indirect_share={"youtube": 0.40, "social": 0.25})
    ).run().ground_truth

    alt = MeridianSimulator(
        build(indirect_share={"youtube": 0.40, "social": 0.25},
              base=base, target_cv=target_cv)
    ).run().ground_truth

    for key in ("roi_total", "roi_remaining", "roi_indirect"):
        np.testing.assert_allclose(ref[key], alt[key], rtol=1e-6,
                                   err_msg=f"{key} moved with reporting scale")


# ---------------------------------------------------------------------------
# Interaction with existing features
# ---------------------------------------------------------------------------


def test_no_mediator_leaves_everything_unchanged():
    """Omitting a mediator must reproduce the pre-full-funnel behaviour.

    Guards the `direct_roi_targets` no-op path: with no mediator, every
    channel's own `target_roi` must be used unchanged.
    """
    r = MeridianSimulator(build(with_mediator=False)).run()
    gt = r.ground_truth
    assert "mediator" not in gt
    assert "roi_total" not in gt
    # Direct ROIs should land near their configured targets, as before.
    for name, target in zip(r.channel_names, [3.0, 2.0]):
        i = r.channel_names.index(name)
        assert gt["roi_m"][i] == pytest.approx(target, rel=0.20)


def test_mediator_and_endogenous_trap_coexist():
    """A real mediator and a zero-effect endogenous decoy in one dataset.

    This is the discriminating test for a modeller: the two series look alike,
    but one is a causal pathway to be decomposed and the other is a trap that
    destroys ROI estimates when conditioned on.
    """
    cfg = build(indirect_share={"youtube": 0.40})
    cfg.endogenous_variables = [
        EndogenousVariableConfig(name="decoy_gqv", driver="search", lag=1)
    ]
    r = MeridianSimulator(cfg).run()
    assert "branded_gqv" in r.geo_df.columns
    assert "decoy_gqv" in r.geo_df.columns
    # The mediator carries a real effect; the decoy carries none.
    assert r.ground_truth["roi_indirect"].sum() > 0
    assert len(r.ground_truth["endogenous_variables"]) == 1


def test_mediator_noise_does_not_pollute_ground_truth():
    """Observation noise hits the emitted series, not the recorded truth."""
    clean = MeridianSimulator(
        build(indirect_share={"youtube": 0.40}, noise_pct=0.0)
    ).run().ground_truth
    noisy = MeridianSimulator(
        build(indirect_share={"youtube": 0.40}, noise_pct=0.25)
    ).run().ground_truth

    # The decomposition is computed from the noiseless signal, so it is
    # unaffected by how noisily the mediator is *measured*.
    np.testing.assert_allclose(
        clean["roi_indirect"], noisy["roi_indirect"], rtol=1e-6
    )


def test_reproducible_with_mediator():
    cfg_kwargs = dict(indirect_share={"youtube": 0.40, "social": 0.25})
    a = MeridianSimulator(build(**cfg_kwargs)).run()
    b = MeridianSimulator(build(**cfg_kwargs)).run()
    np.testing.assert_array_equal(a.kpi_gt, b.kpi_gt)
    np.testing.assert_array_equal(
        a.ground_truth["roi_total"], b.ground_truth["roi_total"]
    )


class TestMediaShareOfIndex:
    """The emitted index's media-driven share must be coherent.

    `index_scale` solved from `target_cv` leaves the media share as a derived
    quantity obeying `share = target_cv / CV(signal)`, which does not involve
    `base`. A smooth signal plus a realistic-looking `target_cv` drives the
    share above 1, i.e. a negative non-media baseline -- the emitted series
    still looks plausible, but stage 1 is asked to attribute more than the
    whole index to media and the two-stage indirect effect collapses.
    """

    def _cfg(self, **med_kw):
        import dataclasses
        from tests.golden_scenarios import SCENARIOS
        cfg = SCENARIOS["full_funnel"]()
        return dataclasses.replace(
            cfg, mediator=dataclasses.replace(cfg.mediator, **med_kw)
        )

    def test_media_share_is_recorded_in_ground_truth(self):
        from meridian_simulator import MeridianSimulator
        res = MeridianSimulator(self._cfg()).run()
        assert "media_share_of_index" in res.ground_truth["mediator"]

    def test_target_cv_can_imply_an_impossible_share_and_warns(self):
        import warnings
        from meridian_simulator import MeridianSimulator
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = MeridianSimulator(self._cfg(target_cv=0.15)).run()
        share = res.ground_truth["mediator"]["media_share_of_index"]
        assert share > 1.0, share
        assert any("media drives" in str(x.message) for x in w)

    def test_media_share_of_index_is_realised_exactly(self):
        from meridian_simulator import MeridianSimulator
        for want in (0.2, 0.4, 0.6):
            res = MeridianSimulator(
                self._cfg(media_share_of_index=want, target_cv=None)
            ).run()
            got = res.ground_truth["mediator"]["media_share_of_index"]
            assert abs(got - want) < 1e-9, (want, got)

    def test_coherent_share_does_not_warn(self):
        import warnings
        from meridian_simulator import MeridianSimulator
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            MeridianSimulator(
                self._cfg(media_share_of_index=0.4, target_cv=None)
            ).run()
        assert not [x for x in w if "media drives" in str(x.message)]

    def test_share_identity_holds(self):
        """share == target_cv / CV(signal), independent of base."""
        import numpy as np
        from meridian_simulator import MeridianSimulator
        res = MeridianSimulator(self._cfg(target_cv=0.15)).run()
        g = res.ground_truth["mediator"]
        sig = np.asarray(g["contribution_gt"])
        wp = int(g["warmup_periods"])
        steady = sig[:, wp:] if wp > 0 else sig
        cv_signal = float(steady.std() / steady.mean())
        assert abs(g["media_share_of_index"] - 0.15 / cv_signal) < 1e-6

    def test_share_does_not_depend_on_base(self):
        from meridian_simulator import MeridianSimulator
        a = MeridianSimulator(self._cfg(target_cv=0.15, base=100.0)).run()
        b = MeridianSimulator(self._cfg(target_cv=0.15, base=500.0)).run()
        assert abs(a.ground_truth["mediator"]["media_share_of_index"]
                   - b.ground_truth["mediator"]["media_share_of_index"]) < 1e-9


class TestBaselineDynamics:
    """Non-media dynamics in the mediator's emitted series.

    The contract that matters: these dynamics change the OBSERVABLE series
    only. They must leave the causal decomposition -- and therefore every ROI
    ground truth -- bit-identical, because they add variation a model can use,
    not effect it must attribute.
    """

    @staticmethod
    def _run(**med_kw):
        base = SCENARIOS["full_funnel"]()
        cfg = dataclasses.replace(
            base,
            mediator=dataclasses.replace(
                base.mediator,
                target_cv=None,
                media_share_of_index=0.35,
                **med_kw,
            ),
        )
        return MeridianSimulator(cfg).run()

    def test_default_is_off(self):
        gt = self._run().ground_truth["mediator"]
        assert gt["baseline_dynamics_cv"] == 0.0
        assert gt["baseline_dynamics_variance_share"] == 0.0

    def test_roi_ground_truth_is_unchanged(self):
        """The decisive invariant: dynamics are observable-only."""
        off = self._run().ground_truth
        on = self._run(baseline_dynamics_cv=0.08).ground_truth
        np.testing.assert_allclose(on["roi_total"], off["roi_total"], rtol=0)
        np.testing.assert_allclose(
            on["roi_indirect"], off["roi_indirect"], rtol=0
        )
        np.testing.assert_allclose(
            on["mediator"]["theta"], off["mediator"]["theta"], rtol=0
        )
        assert (
            on["mediator"]["media_share_of_index"]
            == off["mediator"]["media_share_of_index"]
        )

    def test_dynamics_add_within_geo_variation(self):
        """What identifies a stage-2 coefficient is within-geo movement."""
        def _within_sd(res):
            df = res.geo_df
            col = res.config.mediator.name
            return float(
                (df[col] - df.groupby("geo")[col].transform("mean")).std()
            )

        sd_off = _within_sd(self._run())
        sd_on = _within_sd(self._run(baseline_dynamics_cv=0.08))
        assert sd_on > 2.0 * sd_off

    def test_variance_share_rises_monotonically(self):
        shares = [
            self._run(baseline_dynamics_cv=c).ground_truth["mediator"][
                "baseline_dynamics_variance_share"
            ]
            for c in (0.0, 0.03, 0.08)
        ]
        assert shares[0] < shares[1] < shares[2]
        assert 0.0 <= shares[-1] <= 1.0

    def test_realised_cv_tracks_the_request(self):
        """Dynamics are the knob that lets a realistic index CV coexist with a
        sub-100% media share, which target_cv alone could not deliver."""
        res = self._run(baseline_dynamics_cv=0.10)
        col = res.config.mediator.name
        v = res.geo_df[col]
        assert 0.06 < v.std() / v.mean() < 0.16
        assert res.ground_truth["mediator"]["media_share_of_index"] < 1.0

    def test_mediator_stays_positive(self):
        res = self._run(baseline_dynamics_cv=0.10)
        assert res.geo_df[res.config.mediator.name].min() > 0

    @pytest.mark.parametrize(
        "kw",
        [
            {"baseline_dynamics_cv": -0.01},
            {"baseline_seasonal_share": 1.5},
            {"baseline_seasonal_share": -0.1},
            {"baseline_ar_rho": 1.0},
            {"baseline_ar_rho": -1.0},
        ],
    )
    def test_invalid_settings_are_rejected(self, kw):
        with pytest.raises(ValueError):
            MediatorConfig(name="m", indirect_share={"youtube": 0.4}, **kw)

    def test_seasonal_share_shifts_the_mix_not_the_size(self):
        """seasonal_share re-allocates the dynamics' variance between a shared
        annual cycle and geo-specific shocks; it must not change their size."""
        a = self._run(baseline_dynamics_cv=0.08, baseline_seasonal_share=0.0)
        b = self._run(baseline_dynamics_cv=0.08, baseline_seasonal_share=1.0)
        col = a.config.mediator.name
        sd_a = float(a.geo_df[col].std())
        sd_b = float(b.geo_df[col].std())
        assert abs(sd_a - sd_b) / sd_a < 0.5
        # All-seasonal is shared across geos, so it adds no geo-specific
        # movement beyond the common cycle; all-AR does.
        def _dispersion(res):
            df = res.geo_df.pivot_table(
                index="geo", columns="time", values=col
            )
            return float(df.std(axis=0).mean())
        assert _dispersion(a) > _dispersion(b)


class TestBrandMediaFlighting:
    """Persistent geo x time flighting of a mediator's brand channels.

    Why it exists: with always-on media a mediator's causal contribution is
    nearly flat within geo, so Meridian's geo intercepts absorb it (measured:
    99.4% absorbed by geo intercepts alone) and no two-stage model can identify
    the mediated path. Flighting puts within-geo variation into the
    CONTRIBUTION, which white `impression_std` noise cannot do because adstock
    averages white noise away.
    """

    # Cross-geo intensity variation is what makes a contribution geo-absorbed
    # in the first place, so the tests that claim flighting frees it must build
    # that condition rather than assume the small golden scenario has it.
    GEO_CV = 0.35

    @staticmethod
    def _run(cv, rho=0.85, geo_cv=GEO_CV):
        base = SCENARIOS["full_funnel"]()
        cfg = dataclasses.replace(
            base,
            media_channels=[
                dataclasses.replace(
                    c, flighting_cv=cv, flighting_rho=rho,
                    geo_intensity_cv=geo_cv,
                )
                for c in base.media_channels
            ],
            rf_channels=[
                dataclasses.replace(
                    c, flighting_cv=cv, flighting_rho=rho,
                    geo_intensity_cv=geo_cv,
                )
                for c in base.rf_channels
            ],
            mediator=dataclasses.replace(
                base.mediator, target_cv=None, media_share_of_index=0.35
            ),
        )
        return MeridianSimulator(cfg).run()

    @staticmethod
    def _geo_absorbed_share(res):
        """R^2 of the mediator's true contribution on geo intercepts alone.

        This is the quantity that governs stage-2 identifiability.
        """
        gt = res.ground_truth["mediator"]
        contrib = np.asarray(gt["contribution_gt"], dtype=float)
        within = contrib - contrib.mean(axis=1, keepdims=True)
        return 1.0 - float(np.var(within) / np.var(contrib))

    def test_default_is_off_and_preserves_the_rng_stream(self):
        """A zero default must draw NOTHING, or every existing seed shifts."""
        a = self._run(0.0, geo_cv=0.0).geo_df
        base = SCENARIOS["full_funnel"]()
        b = MeridianSimulator(
            dataclasses.replace(
                base,
                mediator=dataclasses.replace(
                    base.mediator, target_cv=None, media_share_of_index=0.35
                ),
            )
        ).run().geo_df
        pd_cols = [c for c in a.columns if c.endswith("_impression")]
        for c in pd_cols:
            np.testing.assert_allclose(a[c].values, b[c].values, rtol=0)

    def test_flighting_frees_the_contribution_from_geo_intercepts(self):
        """The headline effect: less of the contribution is absorbed by geo."""
        off = self._geo_absorbed_share(self._run(0.0))
        on = self._geo_absorbed_share(self._run(0.8))
        assert on < off, f"flighting did not free the contribution: {off} -> {on}"
        assert off - on > 0.02, f"effect too small to be meaningful: {off} -> {on}"

    def test_total_volume_is_preserved(self):
        """Multipliers are mean-1, so spend calibration must not move."""
        off, on = self._run(0.0), self._run(0.8)
        for c in [x.name for x in off.config.media_channels]:
            s_off = float(off.geo_df[f"{c}_spend"].sum())
            s_on = float(on.geo_df[f"{c}_spend"].sum())
            assert abs(s_on - s_off) / s_off < 0.12, c

    def test_flighting_adds_persistent_not_white_variation(self):
        """Persistence is the point: white noise does not survive adstock."""
        def _lag1(res):
            c = res.config.media_channels[0].name
            df = res.geo_df
            p = df.pivot_table(
                index="geo", columns="time", values=f"{c}_impression"
            ).values.astype(float)
            w = p - p.mean(axis=1, keepdims=True)
            return float(
                np.mean(
                    [
                        np.corrcoef(r[:-1], r[1:])[0, 1]
                        for r in w
                        if np.std(r[:-1]) > 0 and np.std(r[1:]) > 0
                    ]
                )
            )

        assert _lag1(self._run(0.8, rho=0.9)) > _lag1(self._run(0.0)) + 0.1

    def test_roi_ground_truth_stays_coherent(self):
        """Flighting reshapes WHEN media runs, so ROI shifts slightly, but the
        decomposition must stay internally consistent."""
        res = self._run(0.8)
        gt = res.ground_truth
        np.testing.assert_allclose(
            gt["roi_total"],
            np.asarray(gt["roi_indirect"]) + np.asarray(gt["roi_remaining"]),
            rtol=1e-6,
        )

    @pytest.mark.parametrize(
        "kw", [{"flighting_cv": -0.1}, {"flighting_rho": 1.0},
               {"flighting_rho": -0.1}]
    )
    def test_invalid_settings_are_rejected(self, kw):
        base = SCENARIOS["full_funnel"]()
        with pytest.raises(ValueError):
            dataclasses.replace(
                base,
                media_channels=[
                    dataclasses.replace(c, **kw) for c in base.media_channels
                ],
            )
