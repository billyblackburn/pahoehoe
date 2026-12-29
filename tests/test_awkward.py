"""Awkward Array 2.x GPU bridge + segmented ragged Vulkan kernel tests."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.vulkan

ak = pytest.importorskip("awkward")

from pahoe import arrow as pa_gpu  # noqa: E402
from pahoe import awkward as pak  # noqa: E402


def _make_ragged(dtype: str, *, include_nulls: bool = True):
    if dtype in ("int32", "int64"):
        raw = [[1, -2, 3], [], [10, 10], [-5], [7, 2, 7, 1]]
        if include_nulls:
            raw = [[1, None, 3], [], [None, None], None, [7, 2, None, 1]]
    else:
        raw = [[1.5, -2.5, 3.0], [], [10.0, 10.0], [-5.25], [7.0, 2.0, 7.0, 1.0]]
        if include_nulls:
            raw = [[1.5, None, 3.0], [], [None, None], None, [7.0, 2.0, None, 1.0]]
    return ak.Array(raw).astype(dtype) if False else ak.values_astype(ak.Array(raw), dtype)


def _assert_opt_allclose(got_list, ref_list, *, rtol: float = 1e-5, atol: float = 1e-5) -> None:
    assert len(got_list) == len(ref_list)
    for g, r in zip(got_list, ref_list):
        if r is None:
            assert g is None
        else:
            assert g is not None
            assert float(g) == pytest.approx(float(r), rel=rtol, abs=atol)


def _assert_nested_allclose(got_list, ref_list, *, rtol: float = 1e-5, atol: float = 1e-5) -> None:
    assert len(got_list) == len(ref_list)
    for g, r in zip(got_list, ref_list):
        if r is None:
            assert g is None
        elif isinstance(r, list):
            assert isinstance(g, list)
            _assert_nested_allclose(g, r, rtol=rtol, atol=atol)
        else:
            assert g is not None
            assert float(g) == pytest.approx(float(r), rel=rtol, abs=atol)


def test_bidirectional_lazy_imports() -> None:
    c1 = (
        "import sys, pahoe, pahoe.awkward\n"
        "assert 'awkward' not in sys.modules, 'importing pahoe.awkward eagerly imported awkward'\n"
        "assert 'pyarrow' not in sys.modules, 'importing pahoe.awkward eagerly imported pyarrow'\n"
        "print('pahoe-ak-lazy-ok')\n"
    )
    r1 = subprocess.run([sys.executable, "-c", c1], capture_output=True, text=True, check=False)
    assert r1.returncode == 0, r1.stderr or r1.stdout
    assert "pahoe-ak-lazy-ok" in r1.stdout

    c2 = (
        "import sys, awkward\n"
        "assert 'pahoe' not in sys.modules, 'importing awkward eagerly imported pahoe'\n"
        "print('ak-lazy-ok')\n"
    )
    r2 = subprocess.run([sys.executable, "-c", c2], capture_output=True, text=True, check=False)
    assert r2.returncode == 0, r2.stderr or r2.stdout
    assert "ak-lazy-ok" in r2.stdout


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
def test_from_to_awkward_roundtrip(device, dtype: str) -> None:
    arr = _make_ragged(dtype, include_nulls=True)
    col = pak.from_awkward(arr, device=device)
    assert isinstance(col, pa_gpu.Column)
    back = pak.to_awkward(col)
    assert back.to_list() == arr.to_list()

    # Nested var * var and records with nulls.
    nested = ak.Array([[{"x": 1.0, "y": [1.0, 2.0]}, {"x": 2.0, "y": []}], [], None])
    ncol = pak.from_awkward(nested, device=device)
    assert pak.to_awkward(ncol).to_list() == nested.to_list()

    # Regular (fixed_size_list) array.
    reg = ak.to_regular(ak.Array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    reg = ak.values_astype(reg, dtype)
    rcol = pak.from_awkward(reg, device=device)
    assert pak.to_awkward(rcol).to_list() == reg.to_list()


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
def test_ragged_reductions_parity_vs_awkward(device, dtype: str) -> None:
    info = device.info()
    if dtype == "float64" and not info.has_float64:
        pytest.skip("device lacks shaderFloat64")
    if dtype == "int64" and not info.has_int64:
        pytest.skip("device lacks shaderInt64")

    arr = _make_ragged(dtype, include_nulls=True)
    tol = 1e-5 if dtype == "float32" else 1e-12

    assert pak.list_counts(arr, device=device).to_list() == ak.count(arr, axis=-1).to_list()
    _assert_opt_allclose(pak.list_sum(arr, device=device).to_list(), ak.sum(arr, axis=-1).to_list(), rtol=tol, atol=tol)
    _assert_opt_allclose(pak.list_min(arr, device=device).to_list(), ak.min(arr, axis=-1).to_list(), rtol=tol, atol=tol)
    _assert_opt_allclose(pak.list_max(arr, device=device).to_list(), ak.max(arr, axis=-1).to_list(), rtol=tol, atol=tol)
    assert pak.list_argmin(arr, device=device).to_list() == ak.argmin(arr, axis=-1).to_list()
    assert pak.list_argmax(arr, device=device).to_list() == ak.argmax(arr, axis=-1).to_list()

    # Mean/var/std emit null for empty / all-null / count <= ddof sublists.
    ref_mean = [None if (r is None or np.isnan(r)) else r for r in ak.mean(arr, axis=-1).to_list()]
    _assert_opt_allclose(pak.list_mean(arr, device=device).to_list(), ref_mean, rtol=tol, atol=tol)
    ref_var0 = [None if (r is None or np.isnan(r)) else r for r in ak.var(arr, axis=-1, ddof=0).to_list()]
    ref_var1 = [None if (r is None or np.isnan(r)) else r for r in ak.var(arr, axis=-1, ddof=1).to_list()]
    ref_std0 = [None if (r is None or np.isnan(r)) else r for r in ak.std(arr, axis=-1, ddof=0).to_list()]
    _assert_opt_allclose(pak.list_var(arr, ddof=0, device=device).to_list(), ref_var0, rtol=tol, atol=tol)
    _assert_opt_allclose(pak.list_var(arr, ddof=1, device=device).to_list(), ref_var1, rtol=tol, atol=tol)
    _assert_opt_allclose(pak.list_std(arr, ddof=0, device=device).to_list(), ref_std0, rtol=tol, atol=tol)


def test_large_ragged_and_regular_list_parity(device) -> None:
    rng = np.random.default_rng(123)
    counts = rng.integers(0, 200, size=300)
    flat = rng.normal(1e5, 2.5, size=int(counts.sum())).astype(np.float32)
    arr = ak.unflatten(flat, counts)
    assert pak.list_counts(arr, device=device).to_list() == ak.count(arr, axis=-1).to_list()
    _assert_opt_allclose(pak.list_sum(arr, device=device).to_list(), ak.sum(arr, axis=-1).to_list(), rtol=1e-4, atol=1e-1)
    # Shifted Welford variance stays accurate even at large mean offset (1e5).
    _assert_opt_allclose(
        pak.list_var(arr, ddof=0, device=device).to_list(),
        [None if np.isnan(v) else v for v in ak.var(arr, axis=-1, ddof=0).to_list()],
        rtol=1e-4,
        atol=1e-4,
    )

    # Regular (fixed_size_list) via pyarrow fixed_size_list -> Column.
    pa = pytest.importorskip("pyarrow")
    fsl = pa.FixedSizeListArray.from_arrays(pa.array(np.arange(12, dtype=np.float32)), 3)
    col = pa_gpu.Column.from_arrow(fsl, device=device)
    assert pak.to_awkward(pak.list_sum(col)).to_list() == [3.0, 12.0, 21.0, 30.0]
    assert pak.to_awkward(pak.list_argmax(col)).to_list() == [2, 2, 2, 2]
    assert pak.to_awkward(pak.list_counts(col)).to_list() == [3, 3, 3, 3]


def test_gpu_resident_centering_broadcast_softmax_cumsum_zero_transfers(device) -> None:
    arr = ak.values_astype(ak.Array([[1.0, 3.0, None, 5.0], [], None, [1000.0, 1001.0], [None]]), "float32")
    col = pak.from_awkward(arr, device=device)

    # Center each sublist entirely on GPU: uploads==0, downloads==0.
    device.reset_stats()
    means = pak.list_mean(col)
    bcast = pak.list_broadcast(means, col)
    centered_child = pa_gpu.sub(col.children[0], bcast.children[0])
    centered_col = pa_gpu.Column(
        col.field,
        col.length,
        device=device,
        null_count=col._null_count,
        validity=col.validity,
        offsets=col.offsets,
        children=(centered_child,),
    )
    sm_col = pak.list_softmax(col)
    cs_col = pak.list_cumsum(col)
    stats = device.stats()
    assert stats.uploads == 0 and stats.downloads == 0
    assert stats.dispatches >= 5

    centered_ref = [[-2.0, 0.0, None, 2.0], [], None, [-0.5, 0.5], [None]]
    _assert_nested_allclose(pak.to_awkward(centered_col).to_list(), centered_ref)

    sm = pak.to_awkward(sm_col).to_list()
    assert sm[1] == [] and sm[2] is None and sm[4] == [None]
    assert sm[0][2] is None
    assert sum(v for v in sm[0] if v is not None) == pytest.approx(1.0, abs=1e-5)
    # Numerically stable softmax on [1000.0, 1001.0].
    e0, e1 = np.exp(0.0), np.exp(1.0)
    _assert_nested_allclose(sm[3], [e0 / (e0 + e1), e1 / (e0 + e1)])

    cs = pak.to_awkward(cs_col).to_list()
    _assert_nested_allclose(cs, [[1.0, 4.0, None, 9.0], [], None, [1000.0, 2001.0], [None]])


def test_softmax_and_cumsum_float64_and_int(device) -> None:
    if device.info().has_float64:
        arr64 = ak.values_astype(ak.Array([[1000.0, 1001.0, None], [], None, [0.0]]), "float64")
        sm64 = pak.list_softmax(arr64, device=device).to_list()
        e0, e1 = np.exp(0.0), np.exp(1.0)
        assert sm64[0][2] is None and sm64[1] == [] and sm64[2] is None
        _assert_nested_allclose(sm64[0][:2], [e0 / (e0 + e1), e1 / (e0 + e1)], rtol=1e-12, atol=1e-12)
        assert sm64[3] == pytest.approx([1.0], abs=1e-12)

    if device.info().has_int64:
        arri64 = ak.values_astype(ak.Array([[1, 2, None, 4], [], None, [-3, 10]]), "int64")
        assert pak.list_cumsum(arri64, device=device).to_list() == [[1, 3, None, 7], [], None, [-3, 7]]

    arri32 = ak.values_astype(ak.Array([[1, 2, None, 4], [], None, [-3, 10]]), "int32")
    assert pak.list_cumsum(arri32, device=device).to_list() == [[1, 3, None, 7], [], None, [-3, 7]]


def test_map_leaves_and_custom_behavior(device) -> None:
    nested = ak.Array(
        [
            {"pt": [1.0, 2.0, 3.0], "label": ["a", "b", "c"]},
            {"pt": [], "label": []},
            None,
            {"pt": [4.0], "label": ["d"]},
        ]
    )
    device.reset_stats()
    scaled = pak.map_leaves(nested, lambda x: x * 2.0 + 1.0, device=device)
    assert device.stats().dispatches > 0
    assert scaled.to_list() == [
        {"pt": [3.0, 5.0, 7.0], "label": ["a", "b", "c"]},
        {"pt": [], "label": []},
        None,
        {"pt": [9.0], "label": ["d"]},
    ]

    before_len = len(ak.behavior)
    beh = pak.make_behavior("TestPahoeRagged")
    assert len(ak.behavior) == before_len  # global behavior untouched
    tagged = ak.with_parameter(ak.Array([[1.0, 2.0, 3.0], [4.0, 5.0]]), "__list__", "TestPahoeRagged", behavior=beh)
    _assert_opt_allclose(tagged.gpu_sum(device=device).to_list(), [6.0, 9.0])
    _assert_opt_allclose(tagged.gpu_mean(device=device).to_list(), [2.0, 4.5])
    _assert_opt_allclose(tagged.gpu_max(device=device).to_list(), [3.0, 5.0])
    _assert_opt_allclose(tagged.gpu_min(device=device).to_list(), [1.0, 4.0])
    assert tagged.gpu_argmax(device=device).to_list() == [2, 1]
    assert tagged.gpu_argmin(device=device).to_list() == [0, 0]
    _assert_opt_allclose(tagged.gpu_std(device=device).to_list(), ak.std(tagged, axis=-1).to_list())
    _assert_nested_allclose(tagged.gpu_cumsum(device=device).to_list(), [[1.0, 3.0, 6.0], [4.0, 9.0]])
    sm = tagged.gpu_softmax(device=device).to_list()
    assert sum(sm[0]) == pytest.approx(1.0, abs=1e-5)
    assert tagged.gpu_map(lambda a: a + 10.0, device=device).to_list() == [[11.0, 12.0, 13.0], [14.0, 15.0]]


def test_loud_validation_errors(device) -> None:
    flat_col = pa_gpu.Column.from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32), device=device)
    with pytest.raises(TypeError, match="list"):
        pak.list_sum(flat_col)

    str_ak = ak.Array([["a", "b"], ["c"]])
    with pytest.raises(TypeError, match="leaf dtype"):
        pak.list_sum(str_ak, device=device)

    int_ak = ak.values_astype(ak.Array([[1, 2], [3]]), "int32")
    with pytest.raises(TypeError, match="leaf dtype"):
        pak.list_softmax(int_ak, device=device)

    with pytest.raises(ValueError, match="ddof"):
        pak.list_var(int_ak, ddof=-1, device=device)

    tpl = pak.from_awkward(ak.Array([[1.0, 2.0], [3.0]]), device=device)
    wrong_len = pa_gpu.Column.from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32), device=device)
    with pytest.raises(ValueError, match="length mismatch"):
        pak.list_broadcast(wrong_len, tpl)

    with pytest.raises(TypeError, match="pahoe.arrow.Column"):
        pak.to_awkward([1, 2, 3])
