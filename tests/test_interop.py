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
    # SciPy 2.0 Array API promotion passes Python scalars alongside arrays/dtypes.
    assert xp.result_type(xp.float32, 1.0) == xp.float32
    assert xp.result_type(gpu_f, 0.5) == np.float32
    assert xp.result_type(xp.float64, 1.0) == np.float64
    assert xp.result_type(xp.int32, 1.0) == np.float32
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


_TORCH_SLANG_SILU = """
struct Params { uint n; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> dy_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;

[Differentiable]
float silu(float v) { return v / (1.0f + exp(-v)); }

[shader("compute")]
[numthreads(64, 1, 1)]
void fwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < p.n) out_buf[i] = silu(x_buf[i]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p.n) return;
    DifferentialPair<float> dp = diffPair(x_buf[i]);
    bwd_diff(silu)(dp, dy_buf[i]);
    out_buf[i] = dp.d;
}
"""


def test_torch_slang_op_autograd_bridge_with_bwd_diff(device, monkeypatch):
    """Verify pahoe.torch_slang_op wraps a [Differentiable] Slang shader via DLPack + autograd.Function."""
    import sys
    import types

    k_fwd = pahoe.compile_kernel(_TORCH_SLANG_SILU, entry="fwd", device=device)
    k_bwd = pahoe.compile_kernel(_TORCH_SLANG_SILU, entry="bwd", device=device)

    def fwd_fn(x: pahoe.Array) -> pahoe.Array:
        out = pahoe.zeros(x.shape, dtype=np.float32, device=device)
        k_fwd(x_buf=x.buffer, dy_buf=x.buffer, out_buf=out.buffer, n=x.size)
        return out

    def bwd_fn(grad_out: pahoe.Array, x: pahoe.Array) -> pahoe.Array:
        dx = pahoe.zeros(x.shape, dtype=np.float32, device=device)
        k_bwd(x_buf=x.buffer, dy_buf=grad_out.buffer, out_buf=dx.buffer, n=x.size)
        return dx

    # Missing torch -> actionable ImportError
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="pip install torch"):
        pahoe.torch_slang_op(fwd_fn, bwd_fn, device=device)

    # Lightweight torch + autograd.Function stub exercising real DLPack + Slang bwd_diff()
    class _FakeTensor:
        def __init__(self, arr: np.ndarray, *, grad_fn=None):
            self._arr = np.ascontiguousarray(arr, dtype=np.float32)
            self.device = "cpu"
            self.dtype = np.float32
            self.grad = None
            self._grad_fn = grad_fn

        def detach(self):
            return self

        def cpu(self):
            return self

        def contiguous(self):
            return self

        def to(self, *, device=None, dtype=None):
            return _FakeTensor(self._arr.astype(dtype or self.dtype))

        def __dlpack__(self, **kwargs):
            return self._arr.__dlpack__(**kwargs)

        def __dlpack_device__(self):
            return self._arr.__dlpack_device__()

    class _FakeCtx:
        pass

    class _FakeAutogradFunction:
        @classmethod
        def apply(cls, *args):
            ctx = _FakeCtx()
            out = cls.forward(ctx, *args)
            out._grad_fn = (cls, ctx, args)
            return out

    fake_torch = types.ModuleType("torch")
    fake_torch.autograd = types.SimpleNamespace(Function=_FakeAutogradFunction)
    fake_torch.from_dlpack = lambda obj: _FakeTensor(np.from_dlpack(obj))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    slang_silu = pahoe.torch_slang_op(fwd_fn, bwd_fn, device=device, name="SlangSiLU")
    x_np = np.array([-2.0, -0.5, 0.0, 0.75, 2.5], dtype=np.float32)
    dy_np = np.array([1.0, -0.5, 2.0, 0.25, -1.0], dtype=np.float32)
    x_t = _FakeTensor(x_np)
    y_t = slang_silu(x_t)

    # Verify forward parity
    sig = 1.0 / (1.0 + np.exp(-x_np))
    ref_y = x_np * sig
    np.testing.assert_allclose(y_t._arr, ref_y, rtol=1e-5, atol=1e-5)

    # Verify backward parity via Slang bwd_diff()
    fn_cls, ctx, _ = y_t._grad_fn
    (dx_t,) = fn_cls.backward(ctx, _FakeTensor(dy_np))
    ref_dx = dy_np * (sig * (1.0 + x_np * (1.0 - sig)))
    np.testing.assert_allclose(dx_t._arr, ref_dx, rtol=1e-5, atol=1e-5)


def test_geoarrow_geoparquet_and_lonboard_contract(device, tmp_path, monkeypatch):
    """Verify GeoArrow point construction, GeoParquet 1.1.0 round-trip, and Lonboard handoff."""
    import json
    import sys
    import types

    import pyarrow as pa
    import pyarrow.parquet as pq

    lon = pl.Series("longitude", [-155.09, -122.33, None, 139.69])
    lat = pl.Series("latitude", [19.72, 47.61, 35.0, 35.68])
    geom = pa_gpu.points_from_lon_lat(lon, lat, crs="EPSG:4326", device=device)

    assert geom.field.extension_name == "geoarrow.point"
    assert "4326" in (geom.field.extension_metadata or "")
    assert geom.null_count == 1

    # Export GeoParquet 1.1.0 with geo schema metadata
    tbl = pa.table({"city": ["Hilo", "Seattle", "NullIsland", "Tokyo"], "geometry": geom})
    pq_path = pa_gpu.to_geoparquet(
        tbl,
        tmp_path / "cities.parquet",
        geometry_col="geometry",
        bbox=[-155.09, 19.72, 139.69, 47.61],
    )
    meta = pq.read_schema(pq_path).metadata
    assert b"geo" in meta
    geo_json = json.loads(meta[b"geo"].decode("utf-8"))
    assert geo_json["version"] == "1.1.0"
    assert geo_json["primary_column"] == "geometry"
    assert geo_json["columns"]["geometry"]["bbox"] == [-155.09, 19.72, 139.69, 47.61]

    # Lonboard optional-dep contract
    captured: dict = {}
    fake_lb = types.ModuleType("lonboard")

    class _FakeLayer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_lb.ScatterplotLayer = _FakeLayer
    monkeypatch.setitem(sys.modules, "lonboard", fake_lb)
    pa_gpu.to_lonboard_layer(tbl, radius_min_pixels=2.5)
    assert captured["table"].num_rows == 4
    assert captured["radius_min_pixels"] == 2.5

    monkeypatch.setitem(sys.modules, "lonboard", None)
    with pytest.raises(ImportError, match="pip install lonboard"):
        pa_gpu.to_lonboard_layer(tbl)


def test_column_to_pandas_and_to_geopandas_contract(device, monkeypatch):
    """Verify Column.to_pandas() and pahoe.arrow.geo.to_geopandas() optional-dep bridges."""
    import sys
    import types

    import pyarrow as pa

    col = pa_gpu.Column.from_arrow(pa.array([1.0, None, 3.0], type=pa.float64()), device=device)

    # Missing pandas -> actionable ImportError
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="pip install pandas"):
        col.to_pandas("score")

    # pandas stub exercises fallback preserving nulls and column name
    fake_pd = types.ModuleType("pandas")
    fake_pd.Series = lambda data, name=None: {"data": data, "name": name}
    monkeypatch.setitem(sys.modules, "pandas", fake_pd)
    out_s = col.to_pandas("score")
    assert out_s == {"data": [1.0, None, 3.0], "name": "score"}

    # to_geopandas() missing geopandas -> actionable ImportError
    lon = pl.Series("lon", [-155.09, -122.33])
    lat = pl.Series("lat", [19.72, 47.61])
    geom = pa_gpu.points_from_lon_lat(lon, lat, crs="EPSG:4326", device=device)
    tbl = pa.table({"city": ["Hilo", "Seattle"], "geometry": geom})

    monkeypatch.setitem(sys.modules, "geopandas", None)
    with pytest.raises(ImportError, match="pip install geopandas"):
        pa_gpu.to_geopandas(tbl)

    # geopandas 1.0+ stub verifying GeoDataFrame.from_arrow() handoff and missing-col KeyError
    captured: dict = {}

    class _FakeGDF:
        @staticmethod
        def from_arrow(arrow_tbl):
            captured["tbl"] = arrow_tbl
            return {"rows": arrow_tbl.num_rows, "cols": arrow_tbl.column_names}

    fake_gpd = types.ModuleType("geopandas")
    fake_gpd.GeoDataFrame = _FakeGDF
    monkeypatch.setitem(sys.modules, "geopandas", fake_gpd)

    gdf = pa_gpu.to_geopandas(tbl)
    assert gdf == {"rows": 2, "cols": ["city", "geometry"]}
    assert captured["tbl"].column_names == ["city", "geometry"]

    with pytest.raises(KeyError, match="missing_geom"):
        pa_gpu.to_geopandas(tbl, geometry_col="missing_geom")


def test_column_from_pandas_and_pandas_apply(device, monkeypatch):
    """Verify Column.from_pandas() and pahoe.arrow.pandas_apply() preserve nulls and fail loudly."""
    import sys
    import types

    class _FakeSeries:
        def __init__(self, data, name=None):
            self._data = data
            self.name = name

        def to_numpy(self):
            return np.array(self._data, dtype=object) if any(v is None for v in self._data) else np.asarray(self._data)

    fake_pd = types.ModuleType("pandas")
    fake_pd.Series = _FakeSeries
    monkeypatch.setitem(sys.modules, "pandas", fake_pd)

    s_a = _FakeSeries([10.0, None, 30.0, 40.0], name="a")
    s_b = _FakeSeries([2.0, 5.0, None, 8.0], name="b")

    col_a = pa_gpu.from_pandas(s_a, device=device)
    assert col_a.name == "a"
    assert col_a.to_list() == [10.0, None, 30.0, 40.0]

    # GPU division via pandas_apply preserves nulls on both sides
    out = pa_gpu.pandas_apply(pa_gpu.div, s_a, s_b, name="ratio", device=device)
    assert isinstance(out, _FakeSeries)
    assert out.name == "ratio"
    assert out._data == [5.0, None, None, 5.0]

    with pytest.raises(ValueError, match="at least one"):
        pa_gpu.pandas_apply(pa_gpu.div, device=device)
    with pytest.raises(TypeError, match="pahoe.arrow.Column"):
        pa_gpu.pandas_apply(lambda a: 123, s_a, device=device)


def test_safetensors_roundtrip_gpu_arrays_and_metadata(device, tmp_path):
    """Zero-dependency safetensors save/load round-trips float32, int32, bool GPU Arrays + metadata."""
    weights = {
        "w_q": pahoe.asarray(np.array([[1.25, -0.5], [0.75, 2.0]], dtype=np.float32), device=device),
        "token_ids": pahoe.asarray(np.array([10, 20, 30, 42], dtype=np.int32), device=device),
        "mask": pahoe.asarray(np.array([True, False, True], dtype=np.bool_), device=device),
    }
    st_path = pahoe.save_safetensors(
        weights,
        tmp_path / "model.safetensors",
        metadata={"format": "pt", "source": "pahoehoe"},
    )

    meta = pahoe.read_safetensors_metadata(st_path)
    assert meta["__metadata__"] == {"format": "pt", "source": "pahoehoe"}
    assert meta["w_q"]["dtype"] == "F32"
    assert meta["w_q"]["shape"] == [2, 2]
    assert meta["token_ids"]["dtype"] == "I32"
    assert meta["mask"]["dtype"] == "BOOL"

    loaded = pahoe.load_safetensors(st_path, device=device)
    assert set(loaded.keys()) == {"w_q", "token_ids", "mask"}
    for k, orig in weights.items():
        assert isinstance(loaded[k], pahoe.Array)
        assert loaded[k].dtype == orig.dtype
        assert loaded[k].shape == orig.shape
        np.testing.assert_array_equal(loaded[k].to_numpy(), orig.to_numpy())


def test_torch_bridge_nn_functional_and_modules(device, monkeypatch):
    """Verify lazy PyTorch functional and nn.Module drop-in wrappers for pahoe.nn."""
    import sys
    import types

    from pahoe import torch_bridge as tb

    # Missing torch -> actionable ImportError
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="pip install torch"):
        tb.torch_rmsnorm(None, None, device=device)
    with pytest.raises(ImportError, match="pip install torch"):
        tb.torch_rmsnorm_module(16, device=device)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = np.ascontiguousarray(arr, dtype=np.float32)
            self.shape = self._arr.shape
            self.device = "cpu"
            self.dtype = np.float32

        def detach(self):
            return self

        def cpu(self):
            return self

        def contiguous(self):
            return self

        def to(self, *, device=None, dtype=None):
            return _FakeTensor(self._arr.astype(dtype or self.dtype))

        def __dlpack__(self, **kwargs):
            return self._arr.__dlpack__(**kwargs)

        def __dlpack_device__(self):
            return self._arr.__dlpack_device__()

    class _FakeModule:
        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.ones = lambda shape, dtype=np.float32: _FakeTensor(np.ones(shape, dtype=dtype))
    fake_torch.zeros = lambda shape, dtype=np.float32: _FakeTensor(np.zeros(shape, dtype=dtype))
    fake_torch.from_dlpack = lambda obj: _FakeTensor(np.from_dlpack(obj))
    fake_torch.nn = types.SimpleNamespace(Module=_FakeModule, Parameter=lambda t: t)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    rng = np.random.default_rng(123)
    x_np = rng.standard_normal((4, 16)).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)
    b_np = rng.uniform(-0.5, 0.5, size=(16,)).astype(np.float32)
    x_t, w_t, b_t = _FakeTensor(x_np), _FakeTensor(w_np), _FakeTensor(b_np)

    # Reference numpy math
    x_shift = x_np - x_np.max(axis=-1, keepdims=True)
    exp_x = np.exp(x_shift)
    ref_sm = exp_x / exp_x.sum(axis=-1, keepdims=True)
    ref_lsm = x_shift - np.log(exp_x.sum(axis=-1, keepdims=True))
    ref_rms = x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6) * w_np
    mean = x_np.mean(axis=-1, keepdims=True)
    var = np.mean((x_np - mean) ** 2, axis=-1, keepdims=True)
    ref_ln = (x_np - mean) / np.sqrt(var + 1e-5) * w_np + b_np

    # Functional wrappers
    np.testing.assert_allclose(tb.torch_softmax(x_t, dim=-1, device=device)._arr, ref_sm, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(tb.torch_log_softmax(x_t, dim=-1, device=device)._arr, ref_lsm, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(tb.torch_rmsnorm(x_t, w_t, eps=1e-6, device=device)._arr, ref_rms, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        tb.torch_layernorm(x_t, w_t, b_t, eps=1e-5, device=device)._arr, ref_ln, rtol=1e-4, atol=1e-4
    )

    # Causal fused attention reference on (H=2, N=8, D=16)
    H, N, D = 2, 8, 16
    q_np = rng.standard_normal((H, N, D)).astype(np.float32)
    k_np = rng.standard_normal((H, N, D)).astype(np.float32)
    v_np = rng.standard_normal((H, N, D)).astype(np.float32)
    scores = np.matmul(q_np, np.swapaxes(k_np, -1, -2)) / np.sqrt(float(D))
    causal_mask = np.triu(np.ones((N, N), dtype=bool), k=1)
    scores = np.where(causal_mask[None, :, :], -1e9, scores)
    s_shift = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(s_shift) / np.exp(s_shift).sum(axis=-1, keepdims=True)
    ref_attn = np.matmul(probs, v_np)

    q_t, k_t, v_t = _FakeTensor(q_np), _FakeTensor(k_np), _FakeTensor(v_np)
    out_attn = tb.torch_fused_attention(q_t, k_t, v_t, causal=True, device=device)
    np.testing.assert_allclose(out_attn._arr, ref_attn, rtol=1e-4, atol=1e-4)

    # nn.Module factories
    rms_mod = tb.torch_rmsnorm_module(16, eps=1e-6, device=device)
    assert isinstance(rms_mod, fake_torch.nn.Module)
    assert rms_mod.weight.shape == (16,)
    rms_mod.weight = w_t
    np.testing.assert_allclose(rms_mod(x_t)._arr, ref_rms, rtol=1e-4, atol=1e-4)

    ln_mod = tb.torch_layernorm_module(16, eps=1e-5, device=device)
    assert isinstance(ln_mod, fake_torch.nn.Module)
    assert ln_mod.weight.shape == (16,) and ln_mod.bias.shape == (16,)
    ln_mod.weight = w_t
    ln_mod.bias = b_t
    np.testing.assert_allclose(ln_mod(x_t)._arr, ref_ln, rtol=1e-4, atol=1e-4)

    attn_mod = tb.torch_fused_attention_module(causal=True, device=device)
    assert isinstance(attn_mod, fake_torch.nn.Module)
    np.testing.assert_allclose(attn_mod(q_t, k_t, v_t)._arr, ref_attn, rtol=1e-4, atol=1e-4)
