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
    """Verify DLPack protocol (np.from_dlpack <-> pahoe.from_dlpack) and Array API 2025.12 helpers."""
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

    # Array API 2025.12 namespace helpers used by scikit-learn / scipy array_api_dispatch
    xp = gpu_f.__array_namespace__("2025.12")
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
    from pahoe_workloads import features as feat

    train = pl.DataFrame({"a": [1.0, 2.0, None, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    test = pl.DataFrame({"a": [None, 3.0], "b": [15.0, 25.0]})
    y_train = np.array([0, 1, 0, 1])

    pipe = feat.FeaturePipeline(
        [feat.NumericImputer(["a"], strategy="mean"), feat.StandardScaler(["a", "b"])],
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
    pahoe_safetensors = pytest.importorskip("pahoe_workloads.safetensors")
    weights = {
        "w_q": pahoe.asarray(np.array([[1.25, -0.5], [0.75, 2.0]], dtype=np.float32), device=device),
        "token_ids": pahoe.asarray(np.array([10, 20, 30, 42], dtype=np.int32), device=device),
        "mask": pahoe.asarray(np.array([True, False, True], dtype=np.bool_), device=device),
    }
    st_path = pahoe_safetensors.save_safetensors(
        weights,
        tmp_path / "model.safetensors",
        metadata={"format": "pt", "source": "pahoehoe"},
    )

    meta = pahoe_safetensors.read_safetensors_metadata(st_path)
    assert meta["__metadata__"] == {"format": "pt", "source": "pahoehoe"}
    assert meta["w_q"]["dtype"] == "F32"
    assert meta["w_q"]["shape"] == [2, 2]
    assert meta["token_ids"]["dtype"] == "I32"
    assert meta["mask"]["dtype"] == "BOOL"

    loaded = pahoe_safetensors.load_safetensors(st_path, device=device)
    assert set(loaded.keys()) == {"w_q", "token_ids", "mask"}
    for k, orig in weights.items():
        assert isinstance(loaded[k], pahoe.Array)
        assert loaded[k].dtype == orig.dtype
        assert loaded[k].shape == orig.shape
        np.testing.assert_array_equal(loaded[k].to_numpy(), orig.to_numpy())
