# Meridian versions and backends

`meridian_simulator` is **backend-agnostic**. It runs on Meridian 1.x and 2.x,
on either of Meridian's compute backends, and a given seed produces the **same
dataset on all of them**.

## Verified compatibility matrix

| Meridian | Backend | Status |
|---|---|---|
| 1.7.0 | TensorFlow (only backend) | Works — 106 tests pass |
| 2.2.2 | TensorFlow (`MERIDIAN_BACKEND=tensorflow`) | Works — 106 tests pass |
| 2.2.2 | JAX (the 2.x default) | Works — 106 tests pass |

Every row is tested against a real install on every change, not inferred. The
dependency pin is `google-meridian>=1.6,<3`; the upper bound exists because
Meridian majors move its API (2.0 relocated `AdstockTransformer` and
`HillTransformer` out of `model.transformers`), **not** because of the backend.

## How this works

Meridian 2.0 changed the default compute backend from TensorFlow to JAX. That
broke the simulator's earlier TensorFlow-based implementation, because JAX ops
cannot consume TF tensors:

```
TypeError: Error interpreting argument to <function true_divide> as an abstract
array. The problematic value is of type
<class 'tensorflow.python.framework.ops.EagerTensor'>

TypeError: Cannot interpret 'tf.float32' as a data type
```

Rather than port TensorFlow → JAX, which would only have flipped which pairing
breaks, the simulator was ported to **NumPy**. Two properties make that the
durable choice:

1. **NumPy is the universal donor at the Meridian boundary.** A TF tensor is
   rejected by Meridian's JAX ops; a JAX array is rejected by its TF ops; a
   numpy array is accepted by both. Verified directly against every transformer
   the simulator calls.
2. **The simulator never needed a tensor framework.** It is a forward
   generative process — draw random numbers, apply adstock/Hill, sum. There
   are no gradients, no `tf.function`, no Keras. The TensorFlow dependency was
   inherited from Meridian's demo notebooks, not required by the maths.

As a result the package declares **no `tensorflow` or
`tensorflow-probability` dependency at all**. Meridian pulls in whichever
framework its own backend needs.

### Prior sampling

One wrinkle needed solving. The simulator draws adstock/Hill parameters from
Meridian's *own* `PriorDistribution`, so that the generative process uses
exactly the priors the inference model assumes. But `dist.sample()` is not
portable:

```
JAX backend:  dist.sample()       -> ValueError: Must provide JAX PRNGKey
              dist.sample(seed=0) -> ValueError: TFP-on-JAX requires a
                                     jax.random.PRNGKey `seed` arg
TF backend:   dist.sample()       -> OK
```

Threading `jax.random.PRNGKey` objects through the simulator would have
re-coupled it to one backend *and* made the dataset depend on which backend
Meridian happened to select — the same seed yielding different data on
different machines.

Instead, `meridian_simulator.priors` uses **inverse-transform sampling**: draw
uniforms from the simulator's own `np.random.Generator`, then push them through
Meridian's own `quantile` method, which is deterministic and needs no PRNGKey.
That gives exact prior semantics with no distribution reimplemented, plus a
single RNG so output depends only on `seed`.

See `tests/test_priors.py`, which reproduces the uniform stream and asserts the
draws are bit-identical to `dist.quantile`, and separately checks the empirical
distribution against `dist.cdf`.

## Reproducibility across versions and backends

Two different guarantees, and it matters which one you are relying on.

**Within one environment: bit-identical.** The golden-master fixtures in
`tests/golden/reference.json` are enforced exactly. See
[Golden masters](#golden-masters) below.

**Across versions or backends: numerically equivalent, not bit-identical.**

| quantity | agreement across backends |
|---|---|
| population, unit value, trend, seasonality, knots, spend | **bit-identical** |
| ground-truth ROI | 6e-8 relative |
| KPI | up to 8e-6 relative |

The KPI figure traces to Meridian computing in its own backend's float width —
float32 on TensorFlow, float64 on JAX (which enables `x64` by default since
2.0). Its `CenteringAndScalingTransformer` standardises a series by subtracting
its mean, so a control with a large mean and small variation (a GDP index
around 100, say) produces standardised values near zero whose relative
precision is poor. Measured drift there is up to 7.9e-4 on the standardised
values, which propagates to ~8e-6 on the KPI.

This is Meridian's internal precision, not looseness in the simulator — every
array the simulator itself produces compares exactly.

Note also that **bit-identical output was never achievable across Meridian
versions**, independent of this port: moving 1.7.0 → 2.2.2 on the *same*
TensorFlow backend already shifts one KPI cell in 72 by a relative 9e-8, from
an op-order change inside Meridian.

### Forcing a backend

Not necessary, but supported. Set the environment variable **before** importing
Meridian — Meridian initialises its backend at import time:

```python
import os
os.environ["MERIDIAN_BACKEND"] = "tensorflow"
import meridian          # must come after the line above
```

`MERIDIAN_ENABLE_JAX_X64` (default `"true"`) controls JAX's float width.

## Golden masters

The simulator's output values are pinned for a set of `(config, seed)`
scenarios, so a refactor, dependency bump or backend change cannot silently
alter the generative process.

```bash
python tests/bless_golden.py --check            # compare against fixtures
python tests/bless_golden.py --write            # re-record (deliberate changes only)
python tests/bless_golden.py --check --rtol 1e-4  # looser, for cross-backend work
```

Comparison is tight (`rtol=1e-6`) in the environment the fixtures were recorded
in, and looser (`rtol=1e-4`) when the running environment differs, which covers
Meridian's internal float width as described above. Structure — channel names
and their ordering — is always compared **exactly**, because a reordering
misattributes ROI downstream even when every value is intact.

`tests/golden/legacy-tf-engine.json` preserves the output of the pre-NumPy
TensorFlow engine, so figures published from it remain reproducible and
auditable.

> **If a golden master fails, do not re-bless it to make the suite green.**
> Establish why the numbers moved first. Re-blessing is for deliberate,
> understood changes.

## Migration notes

If you are coming from a pre-NumPy version of this package:

- **Existing seeds produce different datasets.** Unavoidable: TensorFlow uses
  Philox, NumPy uses PCG64, JAX uses Threefry — three different streams, so no
  RNG substitution can preserve values. Old numbers live on in
  `tests/golden/legacy-tf-engine.json`.
- **The API is unchanged.** Same config classes, same `run()`, same
  `SimulationResult`. Arrays are now `np.ndarray` rather than `tf.Tensor`,
  which matters only if you were calling `.numpy()` on them yourself.
- **`MERIDIAN_BACKEND=tensorflow` is no longer required**, and the old
  `RuntimeError` that refused the JAX backend is gone.
- **Do not copy `population_scaled_controls` from Google's demo notebooks** when
  fitting simulated data. See
  [Population and geo heterogeneity](population.md#population-scaled-controls).
