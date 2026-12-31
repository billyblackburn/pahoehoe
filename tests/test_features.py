"""Leakage-safety, cross-engine parity, and JSON serialization tests for pahoe_workloads.features."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

feat = pytest.importorskip("pahoe_workloads.features")

pa = pytest.importorskip("pyarrow")
pl = pytest.importorskip("polars")
duckdb = pytest.importorskip("duckdb")


def test_leakage_strict_fit_transform_and_immutable_state(device):
    """Fitting on train and transforming wildly shifted test must NEVER use test statistics or vocabulary."""
    train = pl.DataFrame(
        {
            "x": pl.Series("x", [10.0, 20.0, 30.0, None, 40.0], dtype=pl.Float64),
            "y": pl.Series("y", [0.0, 5.0, 10.0, 15.0, 20.0], dtype=pl.Float64),
            "fuel": pl.Series("fuel", ["Solar", "Solar", "Wind", "Wind", "Hydro"], dtype=pl.String),
        }
    )
    # Wildly shifted test distribution + unseen category "Fusion" + new null
    test = pl.DataFrame(
        {
            "x": pl.Series("x", [1000.0, None, -500.0], dtype=pl.Float64),
            "y": pl.Series("y", [50.0, -10.0, 10.0], dtype=pl.Float64),
            "fuel": pl.Series("fuel", ["Solar", "Fusion", None], dtype=pl.String),
        }
    )

    pipe = feat.FeaturePipeline(
        [
            feat.NumericImputer(["x"], strategy="mean", add_indicator=True),
            feat.StandardScaler(["x"]),
            feat.MinMaxScaler(["y"], clip=True),
            feat.TopKOneHot(["fuel"], k=2, include_other=True, drop_original=True),
        ]
    )

    pipe.fit(train, device=device)
    state_before = pipe.to_json()

    # Train stats must reflect ONLY train: mean([10, 20, 30, 40]) = 25.0
    imputer = pipe.steps[0]
    scaler = pipe.steps[1]
    minmax = pipe.steps[2]
    ohe = pipe.steps[3]
    assert math.isclose(imputer.statistics_["x"], 25.0, rel_tol=1e-12)
    # After imputing train's null with 25.0, train x = [10, 20, 30, 25, 40], mean=25, std(ddof=1)=sqrt(500/4)=sqrt(125)
    expected_std = math.sqrt(500.0 / 4.0)
    assert math.isclose(scaler.mean_["x"], 25.0, rel_tol=1e-12)
    assert math.isclose(scaler.std_["x"], expected_std, rel_tol=1e-10)
    assert minmax.min_["y"] == 0.0 and minmax.max_["y"] == 20.0
    assert ohe.vocab_["fuel"] == ["Solar", "Wind"]  # top-2 on train, deterministic tie-break

    out_test = pipe.transform(test, as_type="polars", device=device)
    state_after = pipe.to_json()

    # Learned state MUST be byte-for-byte unchanged after transform(test)
    assert state_before == state_after

    # Verify test values were transformed using ONLY train's frozen stats:
    # test x = [1000, None->25, -500] -> (x - 25) / expected_std
    np.testing.assert_allclose(
        out_test["x"].to_numpy(),
        [(1000.0 - 25.0) / expected_std, 0.0, (-500.0 - 25.0) / expected_std],
        rtol=1e-10,
    )
    assert out_test["x__is_null"].to_list() == [0.0, 1.0, 0.0]

    # test y = [50, -10, 10] with MinMaxScaler(0..20, clip=True) -> [1.0, 0.0, 0.5]
    np.testing.assert_allclose(out_test["y"].to_numpy(), [1.0, 0.0, 0.5], rtol=1e-12)

    # Unseen category "Fusion" must route to fuel__other (never create a new column!)
    assert "fuel__cat_Fusion" not in out_test.columns
    assert out_test["fuel__cat_Solar"].to_list() == [1.0, 0.0, 0.0]
    assert out_test["fuel__cat_Wind"].to_list() == [0.0, 0.0, 0.0]
    assert out_test["fuel__other"].to_list() == [0.0, 1.0, 0.0]  # None is not counted as "other"


def test_cross_engine_parity_clipper_log1p_hash_and_json_roundtrip(device):
    """Fit on Polars, serialize to JSON, reload, and transform PyArrow Table + DuckDB Relation."""
    train_pl = pl.DataFrame(
        {
            "mw": pl.Series("mw", [0.0, 10.0, 100.0, 5000.0, None], dtype=pl.Float64),
            "site": pl.Series("site", ["Hilo", "Kona", "Maui", None, "Oahu"], dtype=pl.String),
        }
    )

    pipe = feat.FeaturePipeline(
        [
            feat.MissingIndicator(["mw"]),
            feat.Clipper(["mw"], lower=0.0, upper=1000.0),
            feat.Log1p(["mw"]),
            feat.NumericImputer(["mw"], strategy="constant", fill_value=0.0),
            feat.HashEncoder(["site"], num_buckets=32, drop_original=True),
        ]
    )
    pipe.fit(train_pl, device=device)

    # Receipt checks
    assert pipe.receipt is not None
    assert pipe.receipt.train_row_count == 5
    assert pipe.receipt.step_names == ("missing_indicator", "clipper", "log1p", "numeric_imputer", "hash_encoder")

    # JSON round-trip
    raw_json = pipe.to_json()
    parsed = json.loads(raw_json)
    assert parsed["receipt"]["train_row_count"] == 5
    reloaded = feat.FeaturePipeline.from_json(raw_json)

    # Transform identical data via PyArrow Table AND DuckDB Relation
    pa_tbl = train_pl.to_arrow()
    duck_rel = duckdb.sql("SELECT * FROM pa_tbl")

    res_pl = pipe.transform(train_pl, as_type="pyarrow", device=device)
    res_pa = reloaded.transform(pa_tbl, as_type="pyarrow", device=device)
    res_dk = reloaded.transform(duck_rel, as_type="pyarrow", device=device)

    assert res_pl.equals(res_pa)
    assert res_pl.equals(res_dk)

    # Numerical parity of GPU double-precision log1p(clip(mw, 0, 1000))
    expected_mw = [math.log1p(0.0), math.log1p(10.0), math.log1p(100.0), math.log1p(1000.0), 0.0]
    np.testing.assert_allclose(res_pa["mw"].to_numpy(), expected_mw, rtol=1e-12, atol=1e-12)
    assert res_pa["mw__is_null"].to_pylist() == [0.0, 0.0, 0.0, 0.0, 1.0]

    # HashEncoder preserves null at index 3 and produces deterministic buckets in [0, 32)
    buckets = res_pa["site__hash"].to_pylist()
    assert buckets[3] is None
    for b in buckets[:3] + [buckets[4]]:
        assert isinstance(b, int) and 0 <= b < 32

    # Export as 2D NumPy feature matrix (after dropping nullable hash column)
    mat_pipe = feat.FeaturePipeline([feat.NumericImputer(["mw"], strategy="mean"), feat.StandardScaler(["mw"])])
    mat = mat_pipe.fit_transform(train_pl.select(["mw"]), as_type="numpy", device=device)
    assert mat.shape == (5, 1)
    assert np.all(np.isfinite(mat))


def test_features_loud_errors_unfitted_missing_column_dtype_negative_log1p(device):
    """Ensure unfitted calls, missing columns, wrong dtypes, and negative Log1p fail loudly."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "s": ["a", "b", "c"]})

    # 1. Unfitted transform raises NotFittedError
    pipe = feat.FeaturePipeline([feat.StandardScaler(["x"])])
    with pytest.raises(feat.NotFittedError):
        pipe.transform(df, device=device)

    # 2. Missing column raises KeyError naming the column
    pipe.fit(df, device=device)
    with pytest.raises(KeyError, match="missing required column.*'x'"):
        pipe.transform(pl.DataFrame({"other": [1.0, 2.0]}), device=device)

    # 3. Non-numeric column passed to StandardScaler raises TypeError
    bad_pipe = feat.FeaturePipeline([feat.StandardScaler(["s"])])
    with pytest.raises(TypeError, match="non-numeric Arrow dtype"):
        bad_pipe.fit(df, device=device)

    # 4. Negative value passed to Log1p(clip_zero=False) raises ValueError
    neg_df = pl.DataFrame({"x": [1.0, -5.0, 3.0]})
    log_pipe = feat.FeaturePipeline([feat.Log1p(["x"], clip_zero=False)])
    with pytest.raises(ValueError, match="negative value"):
        log_pipe.fit(neg_df, device=device)

    # With clip_zero=True, negative values clamp cleanly to 0 -> log1p(0) = 0
    safe_log = feat.FeaturePipeline([feat.Log1p(["x"], clip_zero=True)])
    out = safe_log.fit_transform(neg_df, as_type="polars", device=device)
    np.testing.assert_allclose(out["x"].to_numpy(), [math.log1p(1.0), 0.0, math.log1p(3.0)], rtol=1e-12)


def test_sklearn_individual_transforms_and_pandas_output(device, monkeypatch):
    """Standalone transformers expose sklearn fit/transform/get_params/set_params and pandas output."""
    import sys
    import types

    train = pl.DataFrame({"x": pl.Series("x", [10.0, 20.0, None, 30.0], dtype=pl.Float64)})
    test = pl.DataFrame({"x": pl.Series("x", [None, 40.0], dtype=pl.Float64)})

    imp = feat.NumericImputer(["x"], strategy="mean")
    assert imp.get_params()["strategy"] == "mean"
    assert imp.get_params()["columns"] == ("x",)
    imp.fit(train, device=device)
    out_imp = imp.transform(test, as_type="polars", device=device)
    assert out_imp["x"].to_list() == [20.0, 40.0]

    # set_params resets fit state loudly
    imp.set_params(strategy="constant", fill_value=-1.0)
    assert not imp.is_fitted
    with pytest.raises(feat.NotFittedError):
        imp.transform(test, device=device)
    assert imp.fit_transform(test, as_type="polars", device=device)["x"].to_list() == [-1.0, 40.0]

    # Missing pandas -> actionable ImportError on both FeaturePipeline and standalone Transformer
    scaler = feat.StandardScaler(["x"])
    scaler.fit(out_imp, device=device)
    pipe = feat.FeaturePipeline([feat.StandardScaler(["x"])], output_type="pandas")
    pipe.fit(out_imp, device=device)

    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="pip install pandas"):
        pipe.transform(out_imp, device=device)
    with pytest.raises(ImportError, match="pip install pandas"):
        scaler.transform(out_imp, as_type="pandas", device=device)

    # pandas stub verifying output_type="pandas" fallback DataFrame construction
    fake_pd = types.ModuleType("pandas")
    fake_pd.DataFrame = lambda d: {"pandas_cols": d}
    monkeypatch.setitem(sys.modules, "pandas", fake_pd)

    res_pipe = pipe.transform(out_imp, device=device)
    assert set(res_pipe["pandas_cols"].keys()) == {"x"}
    np.testing.assert_allclose(res_pipe["pandas_cols"]["x"], [-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], rtol=1e-10)
    res_sc = scaler.transform(out_imp, as_type="pandas", device=device)
    assert set(res_sc["pandas_cols"].keys()) == {"x"}
