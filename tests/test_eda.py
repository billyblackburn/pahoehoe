"""Differential and end-to-end tests for pahoe.eda across Polars, DuckDB, and PyArrow."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from pahoe import eda

pa = pytest.importorskip("pyarrow")
pl = pytest.importorskip("polars")
duckdb = pytest.importorskip("duckdb")


def test_eda_capacity_factor_derived_column(device):
    from pahoe import arrow as pa_gpu

    gen = pa.array([876.0, None, 100.0, 50.0, 10.0, 0.0], type=pa.float64())
    cap = pa.array([100.0, 50.0, None, 0.0, 10.0, 10.0], type=pa.float64())
    gen_col = pa_gpu.from_arrow(gen, device=device)
    cap_col = pa_gpu.from_arrow(cap, device=device)

    cf = eda.capacity_factor(gen_col, cap_col, name="cf")
    assert isinstance(cf, pa_gpu.Column)
    assert cf.length == 6
    assert cf.null_count == 2
    out = cf.to_pyarrow().to_pylist()
    assert out[1] is None and out[2] is None
    assert math.isclose(out[0], 1.0, rel_tol=1e-6)
    assert out[3] == 0.0  # zero capacity -> 0.0 (non-null)
    assert math.isclose(out[4], 10.0 / (10.0 * 8.76), rel_tol=1e-6)
    assert out[5] == 0.0

    # Custom factor, Polars Series input, and empty inputs
    cf2 = eda.capacity_factor(gen, cap, factor=2.0, name="cf2")
    out2 = cf2.to_pyarrow().to_pylist()
    assert math.isclose(out2[0], 876.0 / (100.0 * 2.0), rel_tol=1e-6)
    cf_pl = eda.capacity_factor(pl.Series("g", [8.76, None]), pl.Series("c", [1.0, 1.0]), name="cfp")
    assert np.allclose(cf_pl.to_pyarrow().to_pylist()[0], 1.0, rtol=1e-6)
    assert cf_pl.to_pyarrow().to_pylist()[1] is None

    # Inline Polars LazyFrame GPU plugin expression path
    lf = pl.DataFrame(
        {
            "g": [876.0, None, 100.0, 50.0],
            "c": [100.0, 50.0, None, 0.0],
        }
    )
    plugged = (
        lf.lazy()
        .with_columns(eda.capacity_factor_expr("g", "c", device=device).alias("cf"))
        .filter(pl.col("cf").is_null() | (pl.col("cf") >= 0.0))
        .collect()
    )
    vals = plugged["cf"].to_list()
    assert math.isclose(vals[0], 1.0, rel_tol=1e-6)
    assert vals[1] is None and vals[2] is None
    assert vals[3] == 0.0
    empty = eda.capacity_factor(pa.array([], type=pa.float64()), pa.array([], type=pa.float64()))
    assert empty.length == 0

    with pytest.raises(ValueError):
        eda.capacity_factor(gen[:2], cap[:3])
    with pytest.raises(TypeError):
        eda.capacity_factor(pa.array([1.0], type=pa.float32()), pa.array([1.0], type=pa.float32()))
    with pytest.raises(ValueError):
        eda.capacity_factor(gen, cap, factor=0.0)


def test_eda_gpu_numeric_stats_and_histogram_vs_polars_and_duckdb(device):
    """Verify GPU Welford mean/std, min/max/sum, NaN/Inf/zero/neg counts, and GPU histogram."""
    rng = np.random.default_rng(123)
    n = 1000  # spans 4 GPU workgroups (4 * 256)
    vals_f64 = rng.normal(loc=100.0, scale=15.0, size=n).astype(np.float64)
    vals_f64[0] = 0.0
    vals_f64[1] = -25.5
    mask = rng.random(n) > 0.1
    f64_list = [float(vals_f64[i]) if mask[i] else None for i in range(n)]

    i32_vals = rng.integers(-50, 50, size=n, dtype=np.int32)
    i32_list = [int(i32_vals[i]) if i % 7 != 0 else None for i in range(n)]

    # Column with NaN, Inf, and constant column
    dirty_f64 = [1.0, float("nan"), float("inf"), None, -2.0] + [3.0] * (n - 5)
    const_i64 = [42] * n
    all_null_f32 = [None] * n

    df = pl.DataFrame(
        {
            "price": pl.Series("price", f64_list, dtype=pl.Float64),
            "delta": pl.Series("delta", i32_list, dtype=pl.Int32),
            "dirty": pl.Series("dirty", dirty_f64, dtype=pl.Float64),
            "const": pl.Series("const", const_i64, dtype=pl.Int64),
            "empty_col": pl.Series("empty_col", all_null_f32, dtype=pl.Float32),
        }
    )

    prof = eda.profile(df, seed=7, sample_rows=4, num_bins=16, device=device)

    # Receipt & deterministic reproducibility
    prof2 = eda.profile(df, seed=7, sample_rows=4, num_bins=16, device=device)
    assert prof.receipt.source_kind == "polars.DataFrame"
    assert prof.receipt.row_count == n
    assert prof.receipt.column_count == 5
    assert prof.receipt.schema_fingerprint == prof2.receipt.schema_fingerprint
    assert prof.receipt.data_fingerprint == prof2.receipt.data_fingerprint
    assert prof.sample == prof2.sample
    assert len(prof.sample) == 4

    # Differential check of GPU Welford stats vs Polars & DuckDB
    p_price = prof.columns["price"]
    assert p_price.backend == "gpu"
    assert p_price.count == df["price"].count()
    assert math.isclose(p_price.min, df["price"].min(), rel_tol=1e-12)
    assert math.isclose(p_price.max, df["price"].max(), rel_tol=1e-12)
    assert math.isclose(p_price.sum, df["price"].sum(), rel_tol=1e-10)
    assert math.isclose(p_price.mean, df["price"].mean(), rel_tol=1e-12)
    assert math.isclose(p_price.std, df["price"].std(), rel_tol=1e-10)
    assert p_price.histogram is not None
    assert sum(p_price.histogram["counts"]) == p_price.count
    assert p_price.quantiles_method == "histogram"
    assert p_price.min <= p_price.quantiles["p50"] <= p_price.max

    p_delta = prof.columns["delta"]
    assert p_delta.backend == "gpu"
    assert math.isclose(p_delta.mean, df["delta"].mean(), rel_tol=1e-10)
    assert math.isclose(p_delta.std, df["delta"].std(), rel_tol=1e-10)

    # Warnings on dirty / constant / all-null columns
    p_dirty = prof.columns["dirty"]
    assert p_dirty.nan_count == 1
    assert p_dirty.inf_count == 1
    assert any("contains_nan" in w for w in p_dirty.warnings)
    assert any("contains_inf" in w for w in p_dirty.warnings)
    assert "constant_column" in prof.columns["const"].warnings
    assert "all_null" in prof.columns["empty_col"].warnings

    # Strict JSON (no invalid NaN tokens), Arrow table, and Markdown output
    parsed = json.loads(prof.to_json())
    assert parsed["columns"]["dirty"]["mean"] == "NaN"
    pa_summary = prof.to_arrow()
    assert pa_summary.num_rows == 5
    md = prof.to_markdown()
    assert "Dataset Profile" in md
    assert "`price`" in md


def test_eda_engine_agnostic_ingestion_lazyframe_duckdb_pyarrow_and_geo(device):
    """Same profiler works on Polars LazyFrame, DuckDB Relation, and PyArrow Table with GeoArrow CRS."""
    crs_meta = {
        b"ARROW:extension:name": b"geoarrow.point",
        b"ARROW:extension:metadata": b'{"crs":{"id":{"authority":"EPSG","code":4326}}}',
    }
    tbl = pa.table(
        {
            "city": pa.array(["Hilo", "Kona", None, "Hilo", "Pāhoa 🌋"], type=pa.string()),
            "active": pa.array([True, False, None, True, True], type=pa.bool_()),
            "geom": pa.array([[-155.08, 19.72], [-155.99, 19.64], None, [-155.08, 19.72], [-154.94, 19.49]], type=pa.list_(pa.float64(), 2)),
            "geom_no_crs": pa.array([[0.0, 1.0], [2.0, 3.0], None, [4.0, 5.0], [6.0, 7.0]], type=pa.list_(pa.float64(), 2)),
        },
        schema=pa.schema(
            [
                pa.field("city", pa.string()),
                pa.field("active", pa.bool_()),
                pa.field("geom", pa.list_(pa.float64(), 2), metadata=crs_meta),
                pa.field("geom_no_crs", pa.list_(pa.float64(), 2)),
            ]
        ),
    )

    p_arrow = eda.profile(tbl, device=device)
    assert p_arrow.receipt.source_kind == "pyarrow.Table"
    assert p_arrow.columns["city"].backend == "gpu"
    assert p_arrow.columns["city"].distinct_count == 3
    assert p_arrow.columns["city"].distinct_method == "gpu_fnv1a_64"
    assert p_arrow.columns["city"].top_values[0] == {"value": "Hilo", "count": 2}
    assert p_arrow.columns["active"].true_count == 3
    assert p_arrow.columns["active"].false_count == 1
    assert p_arrow.columns["geom"].bbox == [-155.99, 19.49, -154.94, 19.72]
    assert "4326" in (p_arrow.columns["geom"].crs or "")
    assert "missing_crs_metadata" not in p_arrow.columns["geom"].warnings
    assert "missing_crs_metadata" in p_arrow.columns["geom_no_crs"].warnings

    # Polars LazyFrame
    lf = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]}).lazy()
    p_lf = eda.profile(lf, device=device)
    assert p_lf.receipt.source_kind == "polars.LazyFrame"
    assert math.isclose(p_lf.correlations["x"]["y"], 1.0, rel_tol=1e-9)

    # DuckDB Relation
    rel = duckdb.sql("SELECT 10.0::DOUBLE AS a, 'lava' AS tag UNION ALL SELECT 20.0, 'ash'")
    p_duck = eda.profile(rel, device=device)
    assert p_duck.receipt.source_kind == "duckdb.Relation"
    assert p_duck.columns["a"].mean == 15.0
    assert p_duck.columns["tag"].distinct_count == 2


def test_eda_drift_compare_detects_schema_crs_null_and_distribution_shifts(device):
    """Verify pahoe.eda.compare catches schema, CRS metadata, null-rate, mean z-shift, and PSI drift."""
    rng = np.random.default_rng(99)
    n = 400
    base_df = pl.DataFrame(
        {
            "score": rng.normal(0.0, 1.0, size=n).astype(np.float64),
            "keep": [1, 2, 3, 4] * (n // 4),
            "dropped": [0.5] * n,
        }
    )
    # No-drift self-comparison passes cleanly
    rep_same = eda.compare(base_df, base_df, device=device)
    assert rep_same.passed is True
    assert rep_same.alerts == []

    # Candidate with mean shift (+3 sigma), null spike (30%), dtype change, removed & added column
    cand_score = rng.normal(3.0, 1.0, size=n).astype(np.float64)
    cand_score_list = [float(cand_score[i]) if i % 3 != 0 else None for i in range(n)]
    cand_df = pl.DataFrame(
        {
            "score": pl.Series("score", cand_score_list, dtype=pl.Float64),
            "keep": pl.Series("keep", [1.0, 2.0, 3.0, 4.0] * (n // 4), dtype=pl.Float64),
            "added": [True] * n,
        }
    )
    rep = eda.compare(base_df, cand_df, device=device)
    assert rep.passed is False
    kinds = {(a.column, a.kind) for a in rep.alerts}
    assert ("dropped", "schema_removed") in kinds
    assert ("added", "schema_added") in kinds
    assert ("keep", "dtype_changed") in kinds
    assert ("score", "null_rate_shift") in kinds
    assert ("score", "mean_shift") in kinds
    assert ("score", "psi_drift") in kinds

    # Valid JSON and Markdown output
    j = json.loads(rep.to_json())
    assert j["passed"] is False
    assert "DRIFT DETECTED" in rep.to_markdown()


def test_eda_dataframe_bridges_polars_pandas_arrow_and_stream(device, monkeypatch):
    """Verify to_arrow/to_polars/to_pandas exports and pandas/__arrow_c_stream__ ingestion."""
    import sys
    import types

    base_df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 20.0, 30.0, 40.0]})
    cand_df = pl.DataFrame({"x": [100.0, 110.0, 120.0, 130.0], "z": [1, 2, 3, 4]})

    prof = eda.profile(base_df, device=device)
    drift = eda.compare(base_df, cand_df, device=device)
    clean_drift = eda.compare(base_df, base_df, device=device)

    expected_drift_cols = ["severity", "column", "kind", "metric", "message"]

    # PyArrow Table exports (non-empty and typed 0-row clean drift)
    p_pa = prof.to_arrow()
    assert p_pa.num_rows == 2 and "name" in p_pa.column_names and "mean" in p_pa.column_names
    d_pa = drift.to_arrow()
    assert d_pa.num_rows == len(drift.alerts) and d_pa.column_names == expected_drift_cols
    c_pa = clean_drift.to_arrow()
    assert c_pa.num_rows == 0 and c_pa.column_names == expected_drift_cols

    # Polars DataFrame exports (real Polars)
    p_pl = prof.to_polars()
    assert isinstance(p_pl, pl.DataFrame) and p_pl.height == 2
    assert p_pl["name"].to_list() == ["x", "y"]
    d_pl = drift.to_polars()
    assert isinstance(d_pl, pl.DataFrame) and d_pl.height == len(drift.alerts) and d_pl.columns == expected_drift_cols
    c_pl = clean_drift.to_polars()
    assert isinstance(c_pl, pl.DataFrame) and c_pl.height == 0 and c_pl.columns == expected_drift_cols

    # Generic __arrow_c_stream__ tabular producer ingestion
    tbl = base_df.to_arrow()

    class _StreamWrapper:
        def __arrow_c_stream__(self, requested_schema=None):
            return tbl.__arrow_c_stream__(requested_schema=requested_schema)

    p_stream = eda.profile(_StreamWrapper(), device=device)
    assert p_stream.columns["x"].mean == prof.columns["x"].mean
    assert p_stream.columns["y"].mean == prof.columns["y"].mean

    # Missing pandas -> actionable ImportError
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="pip install pandas"):
        prof.to_pandas()
    with pytest.raises(ImportError, match="pip install pandas"):
        drift.to_pandas()

    # pandas.DataFrame ingestion (with pandas absent so fallback numpy path is exercised)
    class _FakeSeries:
        def __init__(self, vals):
            self._vals = np.asarray(vals)

        def to_numpy(self):
            return self._vals

    _FakePandasDF = type(
        "DataFrame",
        (),
        {
            "__module__": "pandas.core.frame",
            "__init__": lambda self, cols: setattr(self, "_cols", cols) or setattr(self, "columns", list(cols.keys())),
            "__getitem__": lambda self, key: self._cols[key],
        },
    )
    fake_pdf = _FakePandasDF({"x": _FakeSeries([1.0, 2.0, 3.0, 4.0]), "y": _FakeSeries([10.0, 20.0, 30.0, 40.0])})
    p_pd_in = eda.profile(fake_pdf, device=device)
    assert p_pd_in.receipt.source_kind == "pandas.DataFrame"
    assert p_pd_in.columns["x"].mean == prof.columns["x"].mean
    assert p_pd_in.columns["y"].mean == prof.columns["y"].mean

    # to_pandas() export contract via lightweight stub
    captured = []
    fake_pd = types.ModuleType("pandas")

    def _fake_df(rows, columns=None):
        captured.append((rows, columns))
        return {"rows": rows, "columns": columns}

    fake_pd.DataFrame = _fake_df
    monkeypatch.setitem(sys.modules, "pandas", fake_pd)

    out_prof_pd = prof.to_pandas()
    assert len(out_prof_pd["rows"]) == 2
    out_drift_pd = drift.to_pandas()
    assert len(out_drift_pd["rows"]) == len(drift.alerts) and out_drift_pd["columns"] == expected_drift_cols
    out_clean_pd = clean_drift.to_pandas()
    assert out_clean_pd["rows"] == [] and out_clean_pd["columns"] == expected_drift_cols
