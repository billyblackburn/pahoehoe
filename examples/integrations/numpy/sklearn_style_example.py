"""scikit-learn-style preprocessing: FeaturePipeline with fit/transform protocol.

Stepping in for: common scikit-learn preprocessing steps — mean imputation with a missing
indicator (``SimpleImputer(strategy="mean", add_indicator=True)``), standardization
(``StandardScaler``), and top-k category encoding (an ``OneHotEncoder``-style transform) —
composed in a ``Pipeline``-like object. scikit-learn itself is never imported: ``pahoe_workloads.features``
implements fit/transform/get_params/set_params over Arrow columns and returns Polars, PyArrow,
pandas, or NumPy via ``as_type``. The fitted pipeline can be serialized with ``to_json()``.

Requires optional Polars + PyArrow for the demo tables/output:
    pip install polars pyarrow

Run:
    python examples/integrations/numpy/sklearn_style_example.py
"""

from __future__ import annotations

import pahoe
import polars as pl
from pahoe_workloads import features as feat


def main() -> None:
    dev = pahoe.default_device()

    # Training table is the only source of fitted statistics and categories: mean imputation
    # value for mw, scaler mean/std for mw, and the top-2 fuel vocabulary (Solar, Wind).
    train = pl.DataFrame(
        {
            "mw": pl.Series("mw", [10.0, 20.0, None, 40.0], dtype=pl.Float64),
            "fuel": pl.Series("fuel", ["Solar", "Wind", "Solar", None], dtype=pl.String),
        }
    )
    # Test table exercises a missing numeric (None), an extreme seen-range numeric (1000.0),
    # a seen category ("Wind"), and an unseen category ("Fusion") without refitting.
    test = pl.DataFrame(
        {
            "mw": pl.Series("mw", [1000.0, None], dtype=pl.Float64),
            "fuel": pl.Series("fuel", ["Wind", "Fusion"], dtype=pl.String),
        }
    )

    # Ordered preprocessing recipe. Each step is an Arrow-native Transformer implementing
    # fit/transform; TopKOneHot drops the original string column after encoding.
    pipe = feat.FeaturePipeline(
        [
            feat.NumericImputer(["mw"], strategy="mean", add_indicator=True),
            feat.StandardScaler(["mw"]),
            feat.TopKOneHot(["fuel"], k=2, include_other=True, drop_original=True),
        ]
    )

    # fit() learns parameters strictly from train (records a FitReceipt; y is accepted and
    # ignored for sklearn-style signature compatibility).
    pipe.fit(train, device=dev)

    # transform() applies frozen parameters to test and returns a Polars DataFrame via Arrow.
    # Outputs include imputed+scaled mw, the mw__is_null indicator, fuel__cat_Solar,
    # fuel__cat_Wind, and fuel__other (1.0 for unseen non-null "Fusion").
    out = pipe.transform(test, as_type="polars", device=dev)
    assert len(out) == 2
    assert "mw" in out.columns and "mw__is_null" in out.columns

    # Serialize the fitted pipeline state to JSON, reconstruct an independent pipeline,
    # and re-transform the same test table. Equal outputs verify a complete, deterministic state.
    restored = feat.FeaturePipeline.from_json(pipe.to_json())
    out2 = restored.transform(test, as_type="polars", device=dev)
    assert out.equals(out2)
    print("sklearn_style_example.py OK")


if __name__ == "__main__":
    main()
