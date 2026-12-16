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
