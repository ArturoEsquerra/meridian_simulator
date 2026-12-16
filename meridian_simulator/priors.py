"""Backend-independent sampling from Meridian's prior distributions.

Why this module exists
----------------------
The simulator draws adstock/Hill parameters from Meridian's *own*
``PriorDistribution``, so that the generative process uses exactly the priors
the inference model assumes. Calling ``dist.sample()`` directly, however, is
not portable across Meridian's backends:

    JAX backend:  dist.sample()       -> ValueError: Must provide JAX PRNGKey
                  dist.sample(seed=0) -> ValueError: TFP-on-JAX requires a
                                         jax.random.PRNGKey `seed` arg
    TF backend:   dist.sample()       -> OK

Threading ``jax.random.PRNGKey`` objects through the simulator would re-couple
us to a specific backend and would make the dataset depend on which backend
Meridian happens to default to -- the same ``seed`` would produce different
data on different machines.

The approach here instead uses **inverse-transform sampling**: draw uniforms
from the simulator's own ``np.random.Generator`` and push them through
Meridian's own ``quantile`` method. That gives:

  * exact prior semantics -- no distribution is reimplemented, so the
    generative process cannot drift from the priors Meridian actually uses;
  * backend independence -- ``quantile`` is deterministic and needs no PRNGKey,
    so it behaves identically on the TF and JAX backends;
  * a single RNG -- output depends only on the simulator's ``seed``, never on
    Meridian's backend, its float width, or its RNG substrate.

``tests/test_priors.py`` asserts the equivalence directly, by checking that
draws produced here match ``dist.quantile`` of the same uniforms and that the
empirical distribution agrees with Meridian's own ``cdf``.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# Uniforms are clipped away from the open interval's endpoints: several
# quantile functions (LogNormal, TruncatedNormal) diverge to +/-inf at exactly
# 0 or 1, and `Generator.uniform` can return the low endpoint.
_U_EPS = 1e-12


def _as_numpy(x) -> np.ndarray:
    """Coerce a TF tensor, JAX array, or array-like to a numpy array."""
    if hasattr(x, "numpy"):
        try:
            return np.asarray(x.numpy())
        except Exception:  # noqa: BLE001 - JAX arrays expose .numpy differently
            pass
    return np.asarray(x)


def _batch_size(dist) -> Optional[int]:
    """The distribution's batch length, or None when it is scalar."""
    try:
        shape = tuple(int(s) for s in np.asarray(dist.batch_shape).ravel())
    except Exception:  # noqa: BLE001 - reporting only
        return None
    if not shape:
        return None
    n = 1
    for s in shape:
        n *= s
    return n


def sample(dist, rng: np.random.Generator, shape: Optional[Sequence[int]] = None,
           dtype=np.float32) -> np.ndarray:
    """Draw from a Meridian prior distribution using ``rng``.

    Args:
        dist: A distribution from Meridian's ``PriorDistribution`` (possibly
            batched via ``PriorDistribution.broadcast``).
        rng: The simulator's ``np.random.Generator``. All randomness comes from
            here, which is what makes the result backend-independent.
        shape: Output shape. Defaults to the distribution's batch shape, or a
            scalar when it has none.
        dtype: Output dtype.

    Returns:
        A numpy array of the requested shape and dtype.
    """
    if shape is None:
        n = _batch_size(dist)
        shape = () if n is None else (n,)
    shape = tuple(int(s) for s in shape)

    # Deterministic has no quantile function -- all of its mass sits at `loc`,
    # so the draw is that value and consumes no randomness. Handling it by
    # formula rather than by sampling is exact, not an approximation.
    if type(dist).__name__ == "Deterministic" or _is_deterministic(dist):
        loc = _deterministic_loc(dist)
        return np.broadcast_to(np.asarray(loc, dtype=dtype), shape).astype(dtype, copy=True)

    u = rng.uniform(_U_EPS, 1.0 - _U_EPS, size=shape)
    try:
        q = _as_numpy(dist.quantile(u))
    except NotImplementedError as exc:  # pragma: no cover - guarded above
        raise NotImplementedError(
            f"{type(dist).__name__} implements neither `quantile` nor a "
            f"deterministic `loc`; it cannot be sampled backend-independently. "
            f"Add an explicit case to meridian_simulator.priors."
        ) from exc
    return np.asarray(q, dtype=dtype)


def _is_deterministic(dist) -> bool:
    """True for a Deterministic distribution, including when batch-broadcast."""
    if type(dist).__name__ == "Deterministic":
        return True
    inner = getattr(dist, "distribution", None)
    if inner is not None:
        return _is_deterministic(inner)
    return False


def _deterministic_loc(dist):
    """The point mass of a (possibly wrapped) Deterministic distribution."""
    node = dist
    while node is not None:
        params = getattr(node, "parameters", None) or {}
        if "loc" in params:
            return _as_numpy(params["loc"])
        if hasattr(node, "loc"):
            return _as_numpy(node.loc)
        node = getattr(node, "distribution", None)
    raise AttributeError("could not read `loc` from a Deterministic prior")


def sample_many(prior, names: Sequence[str], rng: np.random.Generator,
                dtype=np.float32) -> dict:
    """Draw from several named priors in a fixed order.

    Order matters: it fixes how much randomness each draw consumes from the
    shared generator, so changing the order changes every subsequent draw.
    Callers should keep the order stable.
    """
    return {name: sample(getattr(prior, name), rng, dtype=dtype) for name in names}
