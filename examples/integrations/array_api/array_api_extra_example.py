"""array-api-extra utilities over pahoe.array_api (one_hot/pad/cov/atleast_nd/isclose).

Stepping in for: bespoke helper code for one-hot encoding, array padding, covariance
matrices, dimension promotion, and tolerant comparisons. ``array-api-extra`` owns the
utility implementations; pahoehoe supplies the Vulkan-backed ``pahoe.Array`` and
``pahoe.array_api`` namespace through the Array API standard.

Requires optional array-api-extra:
    pip install array-api-extra

Run:
    python examples/integrations/array_api/array_api_extra_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    try:
        import array_api_extra as xpx
    except ImportError as exc:
        raise SystemExit(
            "array_api_extra_example.py requires array-api-extra: pip install array-api-extra"
        ) from exc

    rng = np.random.default_rng(5)
    x_np = rng.normal(size=(4, 5)).astype(np.float32)
    idx_np = np.array([0, 2, 1, 2], dtype=np.int32)

    with pahoe.Device(0) as device:
        x = pahoe.asarray(x_np, device=device)
        idx = pahoe.asarray(idx_np, device=device)

        device.reset_stats()
        encoded = xpx.one_hot(idx, num_classes=3)
        padded = xpx.pad(x, ((0, 0), (1, 2)))
        promoted = xpx.atleast_nd(x, ndim=3)
        stats = device.stats()
        assert isinstance(encoded, pahoe.Array)
        assert isinstance(padded, pahoe.Array)
        assert isinstance(promoted, pahoe.Array)
        assert stats.uploads == 0 and stats.downloads == 0, stats

        expected_one_hot = np.eye(3, dtype=np.float32)[idx_np]
        np.testing.assert_array_equal(encoded.to_numpy(), expected_one_hot)
        np.testing.assert_allclose(
            padded.to_numpy(), np.pad(x_np, ((0, 0), (1, 2))), rtol=1e-6, atol=1e-6
        )
        assert promoted.shape == (1, 4, 5)

        cov = xpx.cov(x)
        assert isinstance(cov, pahoe.Array) and cov.shape == (4, 4)
        np.testing.assert_allclose(cov.to_numpy(), np.cov(x_np, dtype=np.float64), rtol=1e-6, atol=1e-6)

        close = xpx.isclose(x, x, rtol=1e-5, atol=1e-6)
        assert isinstance(close, pahoe.Array) and close.dtype == pahoe.bool_
        assert bool(np.asarray(close).all())

    print(
        "array_api_extra_example.py OK "
        f"(one_hot={encoded.shape}, padded={padded.shape}, cov={cov.shape})"
    )


if __name__ == "__main__":
    main()
