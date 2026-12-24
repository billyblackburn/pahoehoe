"""Tests for GPU-accelerated Arrow Table (pahoe.arrow.Table)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pahoe import arrow as pa_gpu


def _has_f64(device) -> bool:
    return bool(device.info().has_float64)


@pytest.mark.vulkan
def test_table_basic_ops_and_null_filter(device):
    tbl = pa_gpu.Table.from_dict(
        {
            "id": [1, 2, 3, 4, 5],
            "grp": ["a", "b", "a", None, "b"],
            "val": np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32),
        },
        device=device,
    )
    assert len(tbl) == 5
    assert tbl.num_rows == 5
    assert tbl.num_columns == 3
    assert tbl.column_names == ["id", "grp", "val"]

    # select / with_column / drop
    sub = tbl.select(["id", "val"]).with_column("dbl", [2, 4, 6, 8, 10]).drop("id")
    assert sub.column_names == ["val", "dbl"]

    # filter with nullable Arrow bool Column (NULL -> dropped per Kleene False)
    mask_col = pa_gpu.Column.from_numpy(
        np.array([True, False, True, True, False], dtype=np.bool_),
        validity=np.array([True, True, False, True, True], dtype=np.bool_),
        name="m",
        device=device,
    )
    filt = tbl.filter(mask_col)
    assert filt.to_dict()["id"] == [1, 4]
    assert filt.to_dict()["grp"] == ["a", None]

    # take with -1 sentinel produces NULL rows
    taken = tbl.take([4, -1, 0])
    assert taken.to_dict()["id"] == [5, None, 1]
    assert taken.to_dict()["grp"] == ["b", None, "a"]
    assert taken.to_dict()["val"] == [50.0, None, 10.0]

    # sort_values (GPU fast path + multi-column nullable sort)
    s_asc = tbl.sort_values("val", ascending=False)
    assert s_asc.to_dict()["id"] == [5, 4, 3, 2, 1]
    s_grp = tbl.sort_values(["grp", "id"], ascending=True)
    assert s_grp.to_dict()["grp"] == ["a", "a", "b", "b", None]
    assert s_grp.to_dict()["id"] == [1, 3, 2, 5, 4]


@pytest.mark.vulkan
def test_table_dedup_value_counts_isin(device):
    tbl = pa_gpu.Table.from_dict(
        {
            "k": ["x", "y", "x", None, "y", "x", None],
            "v": np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.int32),
        },
        device=device,
    )
    assert tbl.nunique("k") == 3
    dd_first = tbl.drop_duplicates("k", keep="first")
    assert dd_first.to_dict()["k"] == ["x", "y", None]
    assert dd_first.to_dict()["v"] == [1, 2, 4]

    dd_last = tbl.drop_duplicates("k", keep="last")
    assert dd_last.to_dict()["k"] == [None, "x", "y"] or set(dd_last.to_dict()["v"]) == {5, 6, 7}
    assert dd_last.to_dict()["v"] == [5, 6, 7]

    vc = tbl.value_counts("k")
    vc_d = vc.to_dict()
    assert vc_d["count"] == [3, 2, 2]
    assert dict(zip(vc_d["k"], vc_d["count"])) == {"x": 3, "y": 2, None: 2}

    in_col = tbl.isin("k", ["y", None])
    assert in_col.to_list() == [False, True, False, True, True, False, True]


@pytest.mark.vulkan
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_table_groupby_all_aggs(device, dtype):
    if dtype == np.float64 and not _has_f64(device):
        pytest.skip("shaderFloat64 not supported")
    tol = 1e-11 if dtype == np.float64 else 1e-4

    val_col = pa_gpu.Column.from_numpy(
        np.array([10.0, 20.0, 30.0, 99.0, 40.0, 50.0, 77.0, 88.0], dtype=dtype),
        validity=np.array([True, True, True, False, True, False, False, True], dtype=np.bool_),
        name="val",
        device=device,
    )
    tbl = pa_gpu.Table.from_dict(
        {
            "grp": ["a", "b", "a", "a", "b", "c", "c", None],
            "val": val_col,
        },
        device=device,
    )

    res = tbl.groupby("grp").agg(
        {
            "val": ["sum", "mean", "min", "max", "count", "var", "std", "first", "last", "nunique"],
            "n_rows": ("grp", "size"),
        }
    )
    d = res.to_dict()
    assert d["grp"] == ["a", "b", "c", None]
    assert d["n_rows"] == [3, 2, 2, 1]
    assert d["val_count"] == [2, 2, 0, 1]
    assert d["val_nunique"] == [2, 2, 0, 1]

    # sum / mean / min / max (all-NULL group 'c' yields None)
    assert d["val_sum"][2] is None
    assert d["val_mean"][2] is None
    assert d["val_min"][2] is None
    assert d["val_max"][2] is None
    np.testing.assert_allclose([d["val_sum"][0], d["val_sum"][1], d["val_sum"][3]], [40.0, 60.0, 88.0], rtol=tol)
    np.testing.assert_allclose([d["val_mean"][0], d["val_mean"][1], d["val_mean"][3]], [20.0, 30.0, 88.0], rtol=tol)
    np.testing.assert_allclose([d["val_min"][0], d["val_min"][1], d["val_min"][3]], [10.0, 20.0, 88.0], rtol=tol)
    np.testing.assert_allclose([d["val_max"][0], d["val_max"][1], d["val_max"][3]], [30.0, 40.0, 88.0], rtol=tol)

    # var / std (ddof=1): group 'a' has [10, 30] and 'b' has [20, 40] -> var=200, std=sqrt(200); count<=1 -> None
    assert d["val_var"][2] is None
    assert d["val_std"][3] is None
    np.testing.assert_allclose(d["val_var"][0], 200.0, rtol=tol)
    np.testing.assert_allclose(d["val_var"][1], 200.0, rtol=tol)
    np.testing.assert_allclose(d["val_std"][0], math.sqrt(200.0), rtol=tol)
    assert d["val_first"] == [10.0, 20.0, None, 88.0]
    assert d["val_last"] == [None, 40.0, None, 88.0]


@pytest.mark.vulkan
def test_table_groupby_multikey_and_int32(device):
    tbl = pa_gpu.Table.from_dict(
        {
            "k1": np.array([1, 1, 2, 1, 2], dtype=np.int32),
            "k2": ["x", "x", "y", "y", "y"],
            "v": np.array([5, 7, 2, 9, 8], dtype=np.int32),
        },
        device=device,
    )
    res = tbl.groupby(["k1", "k2"]).agg({"v": ["sum", "min", "max"]})
    d = res.to_dict()
    assert list(zip(d["k1"], d["k2"])) == [(1, "x"), (2, "y"), (1, "y")]
    assert d["v_sum"] == [12, 10, 9]
    assert d["v_min"] == [5, 2, 9]
    assert d["v_max"] == [7, 8, 9]


@pytest.mark.vulkan
def test_table_joins(device):
    left = pa_gpu.Table.from_dict(
        {
            "id": [1, 2, 3, None, 2],
            "lval": ["a", "b", "c", "d", "e"],
        },
        device=device,
    )
    right = pa_gpu.Table.from_dict(
        {
            "id": [2, 2, 4, None],
            "rval": np.array([20.0, 21.0, 40.0, 99.0], dtype=np.float32),
        },
        device=device,
    )

    # inner (nulls_equal=False by default)
    j_in = left.join(right, on="id", how="inner")
    assert j_in.to_dict()["lval"] == ["b", "b", "e", "e"]
    assert j_in.to_dict()["rval"] == [20.0, 21.0, 20.0, 21.0]

    # left (unmatched get NULL)
    j_left = left.join(right, on="id", how="left")
    assert j_left.to_dict()["lval"] == ["a", "b", "b", "c", "d", "e", "e"]
    assert j_left.to_dict()["rval"] == [None, 20.0, 21.0, None, None, 20.0, 21.0]

    # left with nulls_equal=True
    j_left_eq = left.join(right, on="id", how="left", nulls_equal=True)
    assert j_left_eq.to_dict()["rval"][4] == 99.0

    # semi & anti
    j_semi = left.join(right, on="id", how="semi")
    assert j_semi.to_dict()["lval"] == ["b", "e"]
    j_anti = left.join(right, on="id", how="anti")
    assert j_anti.to_dict()["lval"] == ["a", "c", "d"]

    # Empty right edge case
    empty_r = right.take(np.empty((0,), dtype=np.int32))
    assert len(left.join(empty_r, on="id", how="inner")) == 0
    assert len(left.join(empty_r, on="id", how="semi")) == 0
    assert len(left.join(empty_r, on="id", how="anti")) == len(left)
    assert all(v is None for v in left.join(empty_r, on="id", how="left").to_dict()["rval"])


@pytest.mark.vulkan
def test_table_window_ops(device):
    x_col = pa_gpu.Column.from_numpy(
        np.array([10.0, 20.0, 99.0, 40.0, 50.0], dtype=np.float32),
        validity=np.array([True, True, False, True, True], dtype=np.bool_),
        name="x",
        device=device,
    )
    tbl = pa_gpu.Table.from_dict({"x": x_col}, device=device)

    assert tbl.shift("x", 1).to_list() == [None, 10.0, 20.0, None, 40.0]
    assert tbl.diff("x", 1).to_list() == [None, 10.0, None, None, 10.0]
    assert tbl.cumsum("x").to_list() == [10.0, 30.0, None, 70.0, 120.0]
    assert tbl.rolling_sum("x", 2, min_periods=1).to_list() == [10.0, 30.0, 20.0, 40.0, 90.0]
    assert tbl.rolling_mean("x", 2, min_periods=2).to_list() == [None, 15.0, None, None, 45.0]
    pct = tbl.pct_change("x", 1).to_list()
    assert pct[0] is None and pct[2] is None and pct[3] is None
    np.testing.assert_allclose(pct[1], 1.0, rtol=1e-5)
    np.testing.assert_allclose(pct[4], 0.25, rtol=1e-5)


@pytest.mark.vulkan
def test_table_errors_and_empty(device):
    with pytest.raises(ValueError, match="at least one column"):
        pa_gpu.Table({}, device=device)
    with pytest.raises(ValueError, match="does not match Table length"):
        pa_gpu.Table.from_dict({"a": [1, 2], "b": [1, 2, 3]}, device=device)

    empty = pa_gpu.Table.from_dict(
        {"k": np.empty((0,), dtype=np.int32), "v": np.empty((0,), dtype=np.float32)},
        device=device,
    )
    assert len(empty) == 0
    assert empty.nunique("k") == 0
    assert len(empty.value_counts("k")) == 0
    assert len(empty.groupby("k").agg({"v": "sum"})) == 0
    assert empty.isin("k", [1, 2]).length == 0
