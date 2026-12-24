"""Tests for Philox4x32-10 GPU RNG and resampling helpers (pahoe.random)."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe import random as prandom

pytestmark = pytest.mark.vulkan


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def test_reproducibility_counter_spawn_and_shapes(dev):
    r1 = prandom.default_rng(12345, device=dev)
    r2 = prandom.default_rng(12345, device=dev)
    r3 = prandom.default_rng(99999, device=dev)

    a1 = r1.uniform(size=(17, 13))
    a2 = r2.uniform(size=(17, 13))
    a3 = r3.uniform(size=(17, 13))
    np.testing.assert_array_equal(a1.to_numpy(), a2.to_numpy())
    assert not np.array_equal(a1.to_numpy(), a3.to_numpy())

    # Advancing counter yields independent draws.
    b1 = r1.uniform(size=(17, 13))
    assert not np.array_equal(a1.to_numpy(), b1.to_numpy())

    # spawn produces independent reproducible streams.
    c1, c2 = r1.spawn(2)
    assert not np.array_equal(c1.normal(size=100).to_numpy(), c2.normal(size=100).to_numpy())

    # Scalar () and empty (0,) shapes.
    sc = r1.uniform()
    assert sc.shape == () and sc.dtype == pahoe.float32
    em = r1.normal(size=(3, 0, 2))
    assert em.shape == (3, 0, 2) and em.dtype == pahoe.float32
    assert pahoe.default_rng is prandom.default_rng


def test_distribution_moments_and_ranges(dev):
    n = 100_000
    rng = prandom.default_rng(2026, device=dev)

    # uniform (f32 and f64)
    u = rng.uniform(-2.0, 5.0, size=n).to_numpy()
    assert u.min() >= -2.0 and u.max() < 5.0
    assert abs(u.mean() - 1.5) < 0.04
    assert abs(u.var() - (49.0 / 12.0)) < 0.1

    if dev.info().has_float64:
        u64 = rng.uniform(0.0, 1.0, size=n, dtype=pahoe.float64)
        assert u64.dtype == pahoe.float64
        u64_n = u64.to_numpy()
        assert u64_n.min() >= 0.0 and u64_n.max() < 1.0
        assert abs(u64_n.mean() - 0.5) < 0.01

        z64 = rng.normal(3.0, 2.0, size=n, dtype=pahoe.float64)
        assert z64.dtype == pahoe.float64
        z64_n = z64.to_numpy()
        assert abs(z64_n.mean() - 3.0) < 0.05
        assert abs(z64_n.std() - 2.0) < 0.05

        e64 = rng.exponential(scale=2.5, size=n, dtype=pahoe.float64)
        assert e64.dtype == pahoe.float64
        e64_n = e64.to_numpy()
        assert e64_n.min() >= 0.0
        assert abs(e64_n.mean() - 2.5) < 0.05

    # normal (f32)
    z = rng.normal(-1.5, 2.5, size=n).to_numpy()
    assert abs(z.mean() + 1.5) < 0.05
    assert abs(z.std() - 2.5) < 0.05

    # integers (endpoint False/True, negative bounds)
    ii = rng.integers(-5, 7, size=n).to_numpy()
    assert ii.min() == -5 and ii.max() == 6
    assert abs(ii.mean() - 0.5) < 0.05
    ie = rng.integers(10, 15, size=n, endpoint=True).to_numpy()
    assert ie.min() == 10 and ie.max() == 15

    # bernoulli
    bb = rng.bernoulli(0.3, size=n).to_numpy()
    assert bb.dtype == np.bool_
    assert abs(bb.mean() - 0.3) < 0.01

    # exponential (f32)
    ex = rng.exponential(scale=1.8, size=n).to_numpy()
    assert ex.min() >= 0.0
    assert abs(ex.mean() - 1.8) < 0.05

    # gamma (boosted alpha < 1 and Marsaglia-Tsang alpha >= 1)
    for alpha, scale in ((0.5, 2.0), (3.5, 1.5)):
        g = rng.gamma(alpha, scale, size=n).to_numpy()
        assert np.all(g >= 0.0)
        assert abs(g.mean() - alpha * scale) < 0.08 * alpha * scale
        assert abs(g.var() - alpha * scale * scale) < 0.12 * alpha * scale * scale

    # beta, chisquare, standard_t
    bt = rng.beta(2.0, 5.0, size=n).to_numpy()
    assert np.all((bt >= 0.0) & (bt <= 1.0))
    assert abs(bt.mean() - (2.0 / 7.0)) < 0.01
    ch = rng.chisquare(6.0, size=n).to_numpy()
    assert abs(ch.mean() - 6.0) < 0.1
    assert abs(ch.var() - 12.0) < 0.4
    st = rng.standard_t(10.0, size=n).to_numpy()
    assert abs(st.mean()) < 0.05
    assert abs(st.var() - (10.0 / 8.0)) < 0.1

    # poisson (0, Knuth < 30, PTRS >= 30)
    p0 = rng.poisson(0.0, size=100).to_numpy()
    assert np.all(p0 == 0)
    for lam in (4.5, 80.0):
        ps = rng.poisson(lam, size=n).to_numpy()
        assert ps.min() >= 0
        assert abs(ps.mean() - lam) < 0.03 * lam
        assert abs(ps.var() - lam) < 0.08 * lam

    # binomial (edges, small np inversion, large np BTRS, p > 0.5 flip)
    assert np.all(rng.binomial(10, 0.0, size=64).to_numpy() == 0)
    assert np.all(rng.binomial(10, 1.0, size=64).to_numpy() == 10)
    for nt, prob in ((20, 0.2), (100, 0.35), (50, 0.8)):
        bn = rng.binomial(nt, prob, size=n).to_numpy()
        assert bn.min() >= 0 and bn.max() <= nt
        mean_ref = nt * prob
        var_ref = nt * prob * (1.0 - prob)
        assert abs(bn.mean() - mean_ref) < 0.08
        assert abs(bn.var() - var_ref) < 0.08 * var_ref


def test_permutation_choice_dropout_and_resampling(dev):
    rng = prandom.default_rng(777, device=dev)

    perm = rng.permutation(50).to_numpy()
    np.testing.assert_array_equal(np.sort(perm), np.arange(50, dtype=np.int32))
    src = pahoe.arange(0.0, 20.0, 1.0, device=dev)
    p_src = rng.permutation(src).to_numpy()
    np.testing.assert_array_equal(np.sort(p_src), np.arange(20, dtype=np.float32))

    # choice replace=False produces unique elements; weighted choice matches probs.
    c_uniq = rng.choice(30, size=15, replace=False).to_numpy()
    assert len(set(c_uniq.tolist())) == 15
    probs = pahoe.asarray(np.array([0.1, 0.6, 0.3], dtype=np.float32), device=dev)
    cw = rng.choice(3, size=20_000, replace=True, p=probs).to_numpy()
    freqs = np.bincount(cw, minlength=3) / 20_000.0
    np.testing.assert_allclose(freqs, [0.1, 0.6, 0.3], atol=0.02)

    # dropout (eval bypass, p=0, p=1, training scaling)
    x = pahoe.full((50_000,), 2.0, dtype=pahoe.float32, device=dev)
    np.testing.assert_array_equal(rng.dropout(x, 0.4, training=False).to_numpy(), x.to_numpy())
    np.testing.assert_array_equal(rng.dropout(x, 0.0, training=True).to_numpy(), x.to_numpy())
    np.testing.assert_array_equal(rng.dropout(x, 1.0, training=True).to_numpy(), np.zeros(50_000, np.float32))
    d = rng.dropout(x, 0.3, training=True).to_numpy()
    assert abs(d.mean() - 2.0) < 0.05
    frac_zero = np.mean(d == 0.0)
    assert abs(frac_zero - 0.3) < 0.02

    # bootstrap CI contains true mean.
    np_rng = np.random.default_rng(11)
    sample = pahoe.asarray(np_rng.normal(5.0, 1.0, size=200).astype(np.float32), device=dev)
    bs = prandom.bootstrap(sample, n_resamples=500, confidence_level=0.95, seed=42, device=dev)
    assert bs.confidence_interval[0] < 5.0 < bs.confidence_interval[1]
    assert bs.bootstrap_distribution.shape == (500,)
    assert 0.0 < bs.standard_error < 0.2

    # permutation_test distinguishes shifted groups and stays non-significant on identical groups.
    g1 = pahoe.asarray(np_rng.normal(0.0, 1.0, size=60).astype(np.float32), device=dev)
    g2_shift = pahoe.asarray(np_rng.normal(2.0, 1.0, size=60).astype(np.float32), device=dev)
    g2_same = pahoe.asarray(np_rng.normal(0.0, 1.0, size=60).astype(np.float32), device=dev)
    pt_sig = prandom.permutation_test(g1, g2_shift, n_resamples=300, seed=7, device=dev)
    pt_null = prandom.permutation_test(g1, g2_same, n_resamples=300, seed=7, device=dev)
    assert pt_sig.pvalue < 0.02
    assert pt_null.pvalue > 0.05


def test_random_zero_transfer_residency(dev):
    rng = prandom.default_rng(31415, device=dev)
    src = pahoe.arange(0.0, 64.0, 1.0, device=dev)
    probs = pahoe.full((64,), 1.0 / 64.0, dtype=pahoe.float32, device=dev)

    dev.reset_stats()
    _ = rng.uniform(size=(128,))
    _ = rng.normal(size=(128,))
    _ = rng.integers(0, 100, size=(128,))
    _ = rng.bernoulli(0.5, size=(128,))
    _ = rng.exponential(size=(128,))
    _ = rng.gamma(2.0, size=(128,))
    _ = rng.beta(2.0, 3.0, size=(128,))
    _ = rng.poisson(5.0, size=(128,))
    _ = rng.binomial(20, 0.4, size=(128,))
    _ = rng.permutation(src)
    _ = rng.choice(src, size=(32,), replace=True, p=probs)
    _ = rng.dropout(src, p=0.25)
    st = dev.stats()
    assert st.uploads == 0 and st.upload_bytes == 0
    assert st.downloads == 0 and st.download_bytes == 0
    assert st.dispatches > 0
