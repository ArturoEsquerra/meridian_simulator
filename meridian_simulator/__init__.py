"""meridian_simulator – Simulate Meridian-compatible MMM datasets.

Public API::

    from meridian_simulator import MeridianSimulator
    from meridian_simulator.config import (
        SimulationConfig,
        MediaChannelConfig,
        RFChannelConfig,
        OrganicMediaChannelConfig,
        OrganicRFChannelConfig,
        NonMediaChannelConfig,
        ContextVariableConfig,
        BaselineConfig,
        SeasonalityComponent,
    )

Note: ``MeridianSimulator`` and ``SimulationResult`` are imported lazily to
avoid loading TensorFlow at import time of the config submodule.
"""

from meridian_simulator.config import (
    BaselineConfig,
    CollinearVariableConfig,
    ContextVariableConfig,
    EndogenousVariableConfig,
    MediatorConfig,
    ExperimentConfig,
    MediaChannelConfig,
    NonMediaChannelConfig,
    OrganicMediaChannelConfig,
    OrganicRFChannelConfig,
    PromoEventConfig,
    RFChannelConfig,
    SeasonalityComponent,
    SimulationConfig,
)


__version__ = "3.0.0"


def __getattr__(name):
    if name in ("MeridianSimulator", "SimulationResult"):
        from meridian_simulator.simulator import MeridianSimulator, SimulationResult  # noqa: F401

        globals()["MeridianSimulator"] = MeridianSimulator
        globals()["SimulationResult"] = SimulationResult
        return globals()[name]
    if name in ("screen_mediator_identifiability", "IdentifiabilityReport"):
        from meridian_simulator.identifiability import (  # noqa: F401
            IdentifiabilityReport,
            screen_mediator_identifiability,
        )

        globals()["IdentifiabilityReport"] = IdentifiabilityReport
        globals()["screen_mediator_identifiability"] = (
            screen_mediator_identifiability
        )
        return globals()[name]
    if name in ("assess_mediator", "diagnose_mediator",
                "MediatorQualityReport", "MediatorCriterion"):
        from meridian_simulator.mediator_quality import (  # noqa: F401
            MediatorCriterion,
            MediatorQualityReport,
            assess_mediator,
            diagnose_mediator,
        )

        for _n, _o in (("assess_mediator", assess_mediator),
                       ("diagnose_mediator", diagnose_mediator),
                       ("MediatorQualityReport", MediatorQualityReport),
                       ("MediatorCriterion", MediatorCriterion)):
            globals()[_n] = _o
        return globals()[name]
    if name in ("score_changepoint_recovery", "posterior_coefficient_shift",
                "screen_changepoint_recovery",
    "changepoint_safe_knots",
    "knots_collide", "changepoint_safe_knots",
                "knots_collide"):
        from meridian_simulator.changepoints import (  # noqa: F401
            posterior_coefficient_shift,
            score_changepoint_recovery,
            screen_changepoint_recovery,
            changepoint_safe_knots,
            knots_collide,
        )

        globals()["posterior_coefficient_shift"] = posterior_coefficient_shift
        globals()["score_changepoint_recovery"] = score_changepoint_recovery
        globals()["screen_changepoint_recovery"] = screen_changepoint_recovery
        globals()["changepoint_safe_knots"] = changepoint_safe_knots
        globals()["knots_collide"] = knots_collide
        return globals()[name]
    raise AttributeError(f"module 'meridian_simulator' has no attribute {name!r}")


__all__ = [
    "MeridianSimulator",
    "SimulationResult",
    "SimulationConfig",
    "MediaChannelConfig",
    "RFChannelConfig",
    "OrganicMediaChannelConfig",
    "OrganicRFChannelConfig",
    "NonMediaChannelConfig",
    "ContextVariableConfig",
    "CollinearVariableConfig",
    "EndogenousVariableConfig",
    "MediatorConfig",
    "ExperimentConfig",
    "PromoEventConfig",
    "BaselineConfig",
    "SeasonalityComponent",
    "screen_mediator_identifiability",
    "IdentifiabilityReport",
    "assess_mediator",
    "diagnose_mediator",
    "MediatorQualityReport",
    "MediatorCriterion",
    "score_changepoint_recovery",
    "posterior_coefficient_shift",
    "screen_changepoint_recovery",
    "changepoint_safe_knots",
    "knots_collide",
]
