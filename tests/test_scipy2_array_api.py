"""SciPy 2.0 Array API default-dispatch parity tests for `pahoe.Array`."""

from __future__ import annotations

import re

import numpy as np
import pahoe
import pytest

scipy = pytest.importorskip("scipy")
_match = re.match(r"(\d+)\.(\d+)", scipy.__version__)
if _match is None or (int(_match.group(1)), int(_match.group(2))) < (2, 0):
    pytest.skip("requires SciPy >= 2.0 (Array API enabled by default)", allow_module_level=True)

import scipy.fft as sfft  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import scipy.ndimage as snd  # noqa: E402
import scipy.signal as ssig  # noqa: E402
import scipy.special as sp  # noqa: E402
import scipy.stats as sst  # noqa: E402


@pytest.mark.vulkan
def test_scipy2_special_direct_array_api(device):
    x_np = np.linspace(0.5, 2.0, 32, dtype=np.float32)
    x = pahoe.asarray(x_np, device=device)

    cases = [
        ("erf", sp.erf),
        ("erfc", sp.erfc),
        ("gamma", sp.gamma),
        ("gammaln", sp.gammaln),
        ("expit", sp.expit),
        ("logit", sp.logit),
        ("ndtr", sp.ndtr),
        ("ndtri", sp.ndtri),
        ("erfinv", sp.erfinv),
        ("i0", sp.i0),
        ("j0", sp.j0),
        ("entr", sp.entr),
    ]
    for name, fn in cases:
        out = fn(x)
        assert isinstance(out, pahoe.Array), f"scipy.special.{name} returned {type(out).__name__}"
        np.testing.assert_allclose(out.to_numpy(), fn(x_np), rtol=1e-5, atol=1e-6)

    # Scalar-promotion paths exercise result_type(array, 1.0) in SciPy's xp_promote.
    np.testing.assert_allclose(sp.logsumexp(x).to_numpy(), sp.logsumexp(x_np), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sp.softmax(x).to_numpy(), sp.softmax(x_np), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sp.log_softmax(x).to_numpy(), sp.log_softmax(x_np), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sp.xlogy(x, x).to_numpy(), sp.xlogy(x_np, x_np), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        sp.rel_entr(x, x + np.float32(1.0)).to_numpy(),
        sp.rel_entr(x_np, x_np + np.float32(1.0)),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.vulkan
def test_scipy2_fft_linalg_ndimage_direct_array_api(device):
    x_np = np.linspace(0.5, 2.0, 32, dtype=np.float32)
    x = pahoe.asarray(x_np, device=device)

    for name, fn in [("fft", sfft.fft), ("rfft", sfft.rfft), ("dct", sfft.dct)]:
        out = fn(x)
        assert isinstance(out, pahoe.Array), f"scipy.fft.{name} returned {type(out).__name__}"
        np.testing.assert_allclose(out.to_numpy(), fn(x_np), rtol=1e-5, atol=1e-6)

    a_np = (np.eye(8, dtype=np.float32) * 2 + np.ones((8, 8), dtype=np.float32) * 0.1)
    a = pahoe.asarray(a_np, device=device)
    for name, fn in [
        ("cholesky", sla.cholesky),
        ("inv", sla.inv),
        ("det", sla.det),
        ("expm", sla.expm),
    ]:
        out = fn(a)
        assert isinstance(out, pahoe.Array), f"scipy.linalg.{name} returned {type(out).__name__}"
        np.testing.assert_allclose(out.to_numpy(), fn(a_np), rtol=1e-4, atol=1e-5)

    solve_out = sla.solve(a, x[:8])
    assert isinstance(solve_out, pahoe.Array)
    np.testing.assert_allclose(solve_out.to_numpy(), sla.solve(a_np, x_np[:8]), rtol=1e-5, atol=1e-6)

    img_np = np.arange(64, dtype=np.float32).reshape(8, 8)
    img = pahoe.asarray(img_np, device=device)
    for name, fn, args in [
        ("gaussian_filter", snd.gaussian_filter, (1.0,)),
        ("sobel", snd.sobel, ()),
        ("median_filter", snd.median_filter, (3,)),
        ("laplace", snd.laplace, ()),
    ]:
        out = fn(img, *args)
        assert isinstance(out, pahoe.Array), f"scipy.ndimage.{name} returned {type(out).__name__}"
        np.testing.assert_allclose(out.to_numpy(), fn(img_np, *args), rtol=1e-5, atol=1e-6)

    freq, power = ssig.welch(x)
    assert isinstance(freq, pahoe.Array) and isinstance(power, pahoe.Array)
    assert np.all(np.isfinite(power.to_numpy()))


@pytest.mark.vulkan
def test_scipy2_stats_direct_array_api(device):
    x_np = np.linspace(0.5, 2.0, 32, dtype=np.float32)
    x = pahoe.asarray(x_np, device=device)

    for name, fn in [
        ("zscore", sst.zscore),
        ("gmean", sst.gmean),
        ("sem", sst.sem),
        ("entropy", sst.entropy),
    ]:
        out = fn(x)
        assert isinstance(out, pahoe.Array), f"scipy.stats.{name} returned {type(out).__name__}"
        np.testing.assert_allclose(out.to_numpy(), fn(x_np), rtol=1e-5, atol=1e-6)

    t_out, p_out = sst.ttest_1samp(x, 1.0)
    t_ref, p_ref = sst.ttest_1samp(x_np, 1.0)
    assert isinstance(t_out, pahoe.Array) and isinstance(p_out, pahoe.Array)
    np.testing.assert_allclose(t_out.to_numpy(), t_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(p_out.to_numpy(), p_ref, rtol=1e-5, atol=1e-6)

    r_out, p_out = sst.pearsonr(x, x)
    r_ref, p_ref = sst.pearsonr(x_np, x_np)
    assert isinstance(r_out, pahoe.Array) and isinstance(p_out, pahoe.Array)
    np.testing.assert_allclose(r_out.to_numpy(), r_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(p_out.to_numpy(), p_ref, rtol=1e-5, atol=1e-6)
