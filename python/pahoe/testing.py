"""One-line testing & verification helpers for pahoehoe users and coding agents."""

from __future__ import annotations

from typing import Any

import numpy as np

from .runtime import Kernel


def assert_allclose(actual: Any, expected: Any, *, rtol: float = 1e-4, atol: float = 1e-5, msg: str = "") -> None:
    """Compare a ``pahoe.Array`` / ``pahoe.Buffer`` / NumPy array against a reference with clear diffs."""
    a = actual.to_numpy() if hasattr(actual, "to_numpy") else np.asarray(actual)
    b = expected.to_numpy() if hasattr(expected, "to_numpy") else np.asarray(expected)
    if a.shape != b.shape:
        raise AssertionError(f"Shape mismatch: actual {a.shape} != expected {b.shape}" + (f" ({msg})" if msg else ""))
    if a.dtype == np.bool_ or b.dtype == np.bool_:
        np.testing.assert_array_equal(a.astype(np.bool_), b.astype(np.bool_), err_msg=msg)
        return
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=msg)


def dispatch_and_download(kernel: Kernel, *, out_name: str | None = None, **kwargs) -> np.ndarray:
    """Dispatch a reflected ``Kernel`` and immediately download its writable output buffer as NumPy."""
    kernel(**kwargs)
    if out_name is not None:
        return kwargs[out_name].to_numpy()
    if kernel.reflection is not None:
        for bb in kernel.reflection.buffers:
            if bb.writable:
                return kwargs[bb.name].to_numpy()
    raise ValueError("Could not infer writable output buffer; pass out_name='...' explicitly.")


__all__ = ["assert_allclose", "dispatch_and_download"]
