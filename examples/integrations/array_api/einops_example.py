"""einops rearrange / reduce / repeat on pahoe.Array with a small backend adapter.

Stepping in for: einsum-like reshaping/reduction boilerplate (``reshape``, ``transpose``,
``mean``, ``tile``) over NumPy/PyTorch tensors. einops owns pattern parsing and
transformation recipes; pahoehoe runs the resulting array operations on Vulkan while
preserving ``pahoe.Array`` residency (no host roundtrip).

einops 0.8.x registers dedicated backends for NumPy/PyTorch/JAX/etc. rather than
generic Array API discovery, so this example defines the ~30-line ``PahoeBackend``
subclass (and einops discovers it automatically once ``pahoe`` is imported). For
newer einops releases with native Array API support, the adapter may become
unnecessary.

Requires optional einops:
    pip install einops

Run:
    python examples/integrations/array_api/einops_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def _register_pahoe_backend():
    """Register and return a minimal einops AbstractBackend for pahoe.Array."""
    try:
        from einops._backends import AbstractBackend
    except ImportError as exc:
        raise SystemExit("einops_example.py requires einops: pip install einops") from exc

    class PahoeBackend(AbstractBackend):
        framework_name = "pahoe"

        def is_appropriate_type(self, tensor):
            return isinstance(tensor, pahoe.Array)

        def from_numpy(self, x):
            return pahoe.asarray(x)

        def to_numpy(self, x):
            return x.to_numpy()

        def shape(self, x):
            return x.shape

        def reshape(self, x, shape):
            return pahoe.array.reshape(x, tuple(shape))

        def transpose(self, x, axes):
            return pahoe.array.permute_dims(x, tuple(axes))

        def reduce(self, x, operation, axes):
            fn = {
                "min": pahoe.array.min,
                "max": pahoe.array.max,
                "sum": pahoe.array.sum,
                "mean": pahoe.array.mean,
                "prod": pahoe.array.prod,
                "any": pahoe.array.any,
                "all": pahoe.array.all,
            }.get(operation)
            if fn is None:
                raise NotImplementedError(f"einops reduction {operation!r} is not supported")
            return fn(x, axis=tuple(axes))

        def add_axis(self, x, new_position):
            return pahoe.array.expand_dims(x, new_position)

        def tile(self, x, repeats):
            return pahoe.array.tile(x, tuple(repeats))

        def concat(self, tensors, axis):
            return pahoe.array.concat(tensors, axis=axis)

        def stack_on_zeroth_dimension(self, tensors):
            return pahoe.array.stack(tensors)

        def is_float_type(self, x):
            return bool(np.issubdtype(x.dtype, np.floating))

    # Keep a strong reference alive: Python's __subclasses__() uses weak refs.
    globals()["_PAHOE_EINOPS_BACKEND"] = PahoeBackend
    return PahoeBackend


def main() -> None:
    _register_pahoe_backend()
    from einops import rearrange, reduce, repeat

    rng = np.random.default_rng(3)
    x_np = rng.normal(size=(2, 3, 4)).astype(np.float32)
    with pahoe.Device(0) as device:
        x = pahoe.asarray(x_np, device=device)

        cases = [
            (
                "rearrange",
                lambda: rearrange(x, "b h w -> b w h"),
                lambda: np.transpose(x_np, (0, 2, 1)),
            ),
            (
                "flatten",
                lambda: rearrange(x, "b h w -> (b h) w"),
                lambda: x_np.reshape(6, 4),
            ),
            (
                "reduce",
                lambda: reduce(x, "b h w -> b h", "mean"),
                lambda: x_np.mean(axis=2),
            ),
            (
                "repeat",
                lambda: repeat(x, "b h w -> b h (w 2)"),
                lambda: np.repeat(x_np, 2, axis=2),
            ),
        ]
        for name, fn, np_ref in cases:
            device.reset_stats()
            out = fn()
            stats = device.stats()
            assert isinstance(out, pahoe.Array), (name, type(out))
            assert out.device is device
            assert stats.uploads == 0 and stats.downloads == 0, (name, stats)
            np.testing.assert_allclose(out.to_numpy(), np_ref(), rtol=1e-5, atol=1e-5)
            print(f"  {name}: shape={out.shape} dtype={out.dtype} dispatches={stats.dispatches}")

    print("einops_example.py OK")


if __name__ == "__main__":
    main()
