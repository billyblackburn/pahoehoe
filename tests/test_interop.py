"""Inline DuckDB Arrow UDF and Polars LazyFrame adapter tests for pahoe.arrow."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe import arrow as pa_gpu

duckdb = pytest.importorskip("duckdb")
pl = pytest.importorskip("polars")
pytest.importorskip("pyarrow")


_CAPACITY_FACTOR_SLANG = """
struct Params { uint n; uint has_gen_val; uint has_cap_val; uint _pad; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0, 0)]] StructuredBuffer<double> gen_gwh;
[[vk::binding(1, 0)]] StructuredBuffer<double> cap_mw;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gen_val;
[[vk::binding(3, 0)]] StructuredBuffer<uint> cap_val;
[[vk::binding(4, 0)]] RWStructuredBuffer<double> out_cf;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> out_val;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint word = tid.x;
    uint base = word * 32u;
    if (base >= p.n) return;
    uint mask = 0u;
    for (uint b = 0u; b < 32u; b++) {
        uint i = base + b;
        if (i >= p.n) break;
        bool gv = (p.has_gen_val == 0u) || (((gen_val[word] >> b) & 1u) != 0u);
        bool cv = (p.has_cap_val == 0u) || (((cap_val[word] >> b) & 1u) != 0u);
        double cap = cap_mw[i];
        if (gv && cv && cap > 0.0L) {
            out_cf[i] = gen_gwh[i] / (cap * 8.76L);
            mask |= (1u << b);
        } else {
            out_cf[i] = 0.0L;
        }
    }
    out_val[word] = mask;
}
"""


def _make_slang_cf_fn(device):
    """Build a reusable GPU Slang capacity-factor function: Column, Column -> Column."""
    kern = pahoe.compile_kernel(_CAPACITY_FACTOR_SLANG, entry="main", device=device)

    def gpu_cf(gen: pa_gpu.Column, cap: pa_gpu.Column) -> pa_gpu.Column:
        n = gen.length
        n_words = max(1, (n + 31) // 32)
        out_vals = device.buffer((max(1, n),), np.float64)
        out_val = device.buffer((n_words,), np.uint32)
        dummy = gen._dummy_u32()
        kern(
            gen_gwh=gen.values,
            cap_mw=cap.values,
            gen_val=gen.validity if gen.validity is not None else dummy,
            cap_val=cap.validity if cap.validity is not None else dummy,
            out_cf=out_vals,
            out_val=out_val,
            n=n,
            has_gen_val=1 if gen.validity is not None else 0,
            has_cap_val=1 if cap.validity is not None else 0,
            _pad=0,
            grid=((n_words + 63) // 64, 1, 1),
        )
        return pa_gpu.Column(
            pa_gpu.ArrowField("cf", pa_gpu.float64, nullable=True),
            n,
            device=device,
            null_count=-1,
            validity=out_val,
            values=out_vals,
            values_nbytes=n * 8,
        )

    return gpu_cf


def test_duckdb_inline_arrow_udf_and_null_semantics(device):
    """Call both built-in pahoe.arrow ops and a custom Slang kernel inline inside DuckDB SQL."""
    con = duckdb.connect()
    pa_gpu.register_duckdb_udf(
        con,
        "gpu_ratio",
        lambda a, b: pa_gpu.div(a, b),
        ["DOUBLE", "DOUBLE"],
        "DOUBLE",
        device=device,
    )
    pa_gpu.register_duckdb_udf(
        con,
        "gpu_cf",
        _make_slang_cf_fn(device),
        ["DOUBLE", "DOUBLE"],
        "DOUBLE",
        device=device,
    )

    con.execute(
        """
        CREATE TABLE plants AS
        SELECT * FROM (VALUES
            ('solar_a',  87.6, 100.0),
            ('nuclear', 17520.0, 2000.0),
            ('missing', NULL, 50.0),
            ('zero_cap', 10.0, 0.0)
        ) t(name, gen_gwh, cap_mw)
        """
    )

    rows = con.execute(
        """
        SELECT name, gpu_ratio(gen_gwh, cap_mw) AS r, gpu_cf(gen_gwh, cap_mw) AS cf
        FROM plants
        ORDER BY name
        """
    ).fetchall()
    by_name = {name: (r, cf) for name, r, cf in rows}

    assert by_name["missing"] == (None, None)
    assert by_name["zero_cap"][1] is None  # cap == 0 -> GPU validity bit cleared
    assert abs(by_name["solar_a"][0] - 0.876) < 1e-12
    assert abs(by_name["solar_a"][1] - 0.1) < 1e-12
    assert abs(by_name["nuclear"][1] - 1.0) < 1e-12


def test_polars_lazyframe_inline_gpu_expr_parity(device):
    """Run single- and multi-column GPU Slang kernels inline inside a Polars LazyFrame."""
    gpu_cf = _make_slang_cf_fn(device)

    df = pl.DataFrame(
        {
            "name": ["solar_a", "nuclear", "missing", "zero_cap"],
            "gen_gwh": [87.6, 17520.0, None, 10.0],
            "cap_mw": [100.0, 2000.0, 50.0, 0.0],
        }
    )

    out = (
        df.lazy()
        .with_columns(
            pa_gpu.polars_expr(
                lambda c: pa_gpu.fill_null(c, 0.0),
                "gen_gwh",
                return_dtype=pl.Float64,
                device=device,
            ).alias("gen_filled"),
            pa_gpu.polars_expr(
                gpu_cf,
                "gen_gwh",
                "cap_mw",
                return_dtype=pl.Float64,
                device=device,
            ).alias("cf"),
        )
        .filter(pl.col("name") != "zero_cap")
        .collect()
    )

    assert out["name"].to_list() == ["solar_a", "nuclear", "missing"]
    assert out["gen_filled"].to_list() == [87.6, 17520.0, 0.0]
    cfs = out["cf"].to_list()
    assert abs(cfs[0] - 0.1) < 1e-12
    assert abs(cfs[1] - 1.0) < 1e-12
    assert cfs[2] is None


def test_interop_rejects_non_column_return(device):
    """Returning a non-Column object fails loudly with TypeError."""
    con = duckdb.connect()
    pa_gpu.register_duckdb_udf(con, "bad_udf", lambda a: 123, ["DOUBLE"], "DOUBLE", device=device)
    with pytest.raises(Exception, match="pahoe.arrow.Column"):
        con.execute("SELECT bad_udf(1.0)").fetchall()

    df = pl.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(Exception, match="pahoe.arrow.Column"):
        df.select(pa_gpu.polars_expr(lambda a: 123, "x", return_dtype=pl.Float64, device=device))


def test_dlpack_roundtrip_and_array_api_compat(device):
    """Verify DLPack protocol (np.from_dlpack <-> pahoe.from_dlpack) and Array API 2023.12 helpers."""
    for src in (
        np.array([[1.5, -2.25], [3.0, 4.75]], dtype=np.float32),
        np.array([10, -20, 30, 40], dtype=np.int32),
        np.array([True, False, True], dtype=np.bool_),
    ):
        gpu_arr = pahoe.from_dlpack(src, device=device)
        assert isinstance(gpu_arr, pahoe.Array)
        assert gpu_arr.shape == src.shape
        assert gpu_arr.dtype == src.dtype
        assert gpu_arr.__dlpack_device__() == (1, 0)

        back = np.from_dlpack(gpu_arr)
        np.testing.assert_array_equal(back, src)

    # Unsupported DLPack target device raises BufferError per DLPack / Array API spec
    gpu_f = pahoe.asarray([1.0, 2.0], device=device)
    with pytest.raises(BufferError):
        gpu_f.__dlpack__(dl_device=(2, 0))

    # Array API 2023.12 namespace helpers used by scikit-learn / scipy array_api_dispatch
    xp = gpu_f.__array_namespace__("2023.12")
    assert xp.isdtype(xp.float32, "real floating")
    assert xp.isdtype(xp.int32, "integral")
    assert xp.isdtype(xp.bool, "bool")
    assert not xp.isdtype(xp.int32, "real floating")
    assert xp.result_type(xp.int32, xp.float32) == xp.float32
    assert xp.finfo(xp.float32).bits == 32
    assert xp.iinfo(xp.int32).bits == 32
    assert xp.astype(gpu_f, xp.int32).dtype == xp.int32
    assert np.allclose(xp.ones_like(gpu_f).to_numpy(), [1.0, 1.0])
    assert np.allclose(xp.zeros_like(gpu_f).to_numpy(), [0.0, 0.0])
    assert np.allclose(xp.full_like(gpu_f, 7.0).to_numpy(), [7.0, 7.0])
    assert np.allclose(xp.from_dlpack(gpu_f).to_numpy(), [1.0, 2.0])


def test_feature_pipeline_sklearn_estimator_protocol(device):
    """FeaturePipeline duck-types as a scikit-learn Transformer (fit(X, y), output_type='numpy', get/set_params)."""
    from pahoe.features import FeaturePipeline, NumericImputer, StandardScaler

    train = pl.DataFrame({"a": [1.0, 2.0, None, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    test = pl.DataFrame({"a": [None, 3.0], "b": [15.0, 25.0]})
    y_train = np.array([0, 1, 0, 1])

    pipe = FeaturePipeline(
        [NumericImputer(["a"], strategy="mean"), StandardScaler(["a", "b"])],
        output_type="numpy",
    )
    params = pipe.get_params()
    assert params["output_type"] == "numpy"
    assert len(params["steps"]) == 2

    X_train = pipe.fit_transform(train, y_train, device=device)
    X_test = pipe.transform(test, device=device)
    assert isinstance(X_train, np.ndarray) and X_train.shape == (4, 2)
    assert isinstance(X_test, np.ndarray) and X_test.shape == (2, 2)
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()

    pipe.set_params(output_type="polars")
    out_pl = pipe.transform(test, device=device)
    assert isinstance(out_pl, pl.DataFrame)
