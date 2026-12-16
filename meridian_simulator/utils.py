"""Utility helpers: naming, date generation, and tensor conversions."""

from __future__ import annotations

import datetime
from typing import Optional

import numpy as np


def make_channel_names(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def make_geo_names(n: int, prefix: str = "Geo") -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def make_time_labels(n_times: int, start_date: str = "2021-01-25") -> list[str]:
    start = datetime.date.fromisoformat(start_date)
    return [
        (start + datetime.timedelta(weeks=w)).strftime("%Y-%m-%d")
        for w in range(n_times)
    ]


def add_suffix(name: str, suffix: str) -> str:
    return f"{name}_{suffix}"


def remove_suffix(name: str, suffix: str) -> str:
    return name.replace(f"_{suffix}", "")


def to_numpy(x) -> np.ndarray:
    """Convert a TF tensor, JAX array, or array-like to numpy.

    TF EagerTensors expose ``.numpy()``; JAX arrays do not, but do support
    ``np.asarray``. Trying the former and falling back keeps this working on
    either Meridian backend.
    """
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):
        try:
            return np.asarray(x.numpy())
        except Exception:  # noqa: BLE001 - fall through to np.asarray
            pass
    return np.asarray(x)


# ---------------------------------------------------------------------------
# Dtype safety at the Meridian boundary
# ---------------------------------------------------------------------------
#
# The simulator builds all of its own tensors in float32. Meridian, however,
# does not guarantee the dtype of what it hands back:
#
#   * Meridian >= 2.0 defaults to a JAX backend whose float width is
#     ``np.float64 if jax.config.jax_enable_x64 else np.float32``.
#   * Arrays produced under that backend (e.g. ``knots.get_knot_info().weights``,
#     which is built with ``dtype=backend.np_float_dtype``) can therefore be
#     float64, or a JAX array rather than a TF tensor.
#
# Mixing those into a float32 graph raises errors such as::
#
#     InvalidArgumentError: cannot compute Einsum as input #1(zero-based) was
#     expected to be a float tensor but is a double tensor [Op:Einsum]
#
# ``as_float`` normalises anything Meridian returns to the simulator's working
# dtype, so the simulator is insulated from Meridian's backend and precision
# settings. Always route Meridian-produced arrays through it before combining
# them with simulator tensors.

FLOAT_DTYPE = "float32"

# Meridian major versions this package is tested against end to end (unit
# tests plus golden-master fixtures). Both of Meridian's backends are covered
# for 2.x; see `check_meridian_compat`.
_TESTED_MERIDIAN_MAJORS = frozenset({1, 2})


def as_float(x, dtype=None):
    """Coerce any array-like to a numpy array of the working dtype.

    Handles numpy arrays (any precision), TF tensors, JAX arrays, and Python
    scalars/sequences. This is the single conversion point for values that
    originate inside Meridian.

    numpy is the simulator's working array type because it is the only one both
    of Meridian's backends accept: a TF tensor is rejected by Meridian's JAX
    ops, a JAX array is rejected by its TF ops, and a numpy array is accepted
    by both. Normalising here keeps the simulator independent of whichever
    backend Meridian selects.

    Args:
        x: Array-like value (numpy, TF, JAX, list, scalar).
        dtype: Target dtype; defaults to the simulator's ``FLOAT_DTYPE``
            (float32).

    Returns:
        A ``np.ndarray`` of the requested dtype.
    """
    target = np.dtype(dtype or FLOAT_DTYPE)
    # `.numpy()` covers TF EagerTensors; np.asarray covers JAX arrays and
    # anything else exposing __array__.
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):
        try:
            x = x.numpy()
        except Exception:  # noqa: BLE001 - fall through to np.asarray
            pass
    arr = np.asarray(x)
    return arr if arr.dtype == target else arr.astype(target)


def check_meridian_compat(warn: bool = True) -> dict:
    """Inspect the installed Meridian and report compatibility.

    The simulator is backend-agnostic: it builds every array with numpy, which
    is the only array type both of Meridian's backends accept, and it takes all
    of its randomness from its own ``np.random.Generator`` rather than from
    TensorFlow Probability or JAX. Verified working combinations:

      * Meridian 1.x on its TensorFlow backend
      * Meridian 2.x on its TensorFlow backend
      * Meridian 2.x on its JAX backend (the 2.x default)

    This function therefore only reports what is installed; it no longer
    refuses any combination. It still warns on a Meridian major version newer
    than the ones the package has been tested against, since API drift -- not
    the backend -- is now the live risk.

    Args:
        warn: Emit a ``UserWarning`` when a not-yet-validated combination is
            detected.

    Returns:
        Dict with ``version``, ``major``, ``backend``, and ``validated``.
    """
    import warnings as _warnings

    info = {"version": None, "major": None, "backend": None, "validated": False}
    try:
        import importlib.metadata as _md

        info["version"] = _md.version("google-meridian")
        info["major"] = int(str(info["version"]).split(".")[0])
    except Exception:  # noqa: BLE001 - best effort only
        return info

    # Which backend is actually live? `get_backend()` is the authority: it
    # reflects the backend Meridian initialised at import time (which is why
    # MERIDIAN_BACKEND must be set *before* importing meridian). Fall back to
    # the environment variable, then the declared default, then "unknown" --
    # never report a backend we did not actually observe.
    import os as _os

    backend_val = None
    try:
        from meridian.backend import config as _bcfg  # type: ignore

        getter = getattr(_bcfg, "get_backend", None)
        if callable(getter):
            backend_val = getattr(getter(), "value", None) or str(getter())
        if backend_val is None:
            default = getattr(_bcfg, "_DEFAULT_BACKEND", None)
            if default is not None:
                backend_val = getattr(default, "value", None) or str(default)
    except Exception:  # noqa: BLE001 - reporting only
        pass
    if backend_val is None:
        backend_val = _os.environ.get("MERIDIAN_BACKEND")
    if backend_val is None and info["major"] == 1:
        backend_val = "tensorflow"  # 1.x predates the JAX default
    info["backend"] = (backend_val or "unknown").lower()

    # The backend no longer determines compatibility: the simulator hands
    # numpy to Meridian and keeps its own RNG, so TF and JAX both work. What
    # can still break is Meridian's own API surface -- e.g. 2.0 moved
    # AdstockTransformer/HillTransformer from `model.transformers` to
    # `model.adstock_hill`. Hence the gate is on major version, not backend.
    info["validated"] = info["major"] in _TESTED_MERIDIAN_MAJORS

    if warn and not info["validated"]:
        _warnings.warn(
            f"meridian_simulator is tested against google-meridian major "
            f"versions {sorted(_TESTED_MERIDIAN_MAJORS)}; found "
            f"{info['version']} (backend={info['backend']}). The backend is "
            f"not the risk -- the simulator is backend-agnostic -- but a new "
            f"Meridian major may have moved or renamed the APIs it calls. If "
            f"you hit AttributeError or ImportError from `meridian.*`, pin a "
            f"tested major, e.g. `pip install \"google-meridian<3\"`.",
            UserWarning,
            stacklevel=2,
        )
    return info
