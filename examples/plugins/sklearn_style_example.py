"""scikit-learn-style preprocessing: FeaturePipeline with fit/transform protocol.

Does not require scikit-learn to be installed; returns Polars/PyArrow/pandas/NumPy.
Requires Polars + PyArrow here for the demo data:
    pip install polars pyarrow

Run:
    python examples/plugins/sklearn_style_example.py
"""

from __future__ import annotations

import pahoe
import polars as pl
from pahoe import features as feat


def main() -> None:
    dev = pahoe.default_device()
    train = pl.DataFrame(
        {
            "mw": pl.Series("mw", [10.0, 20.0, None, 40.0], dtype=pl.Float64),
            "fuel": pl.Series("fuel", ["Solar", "Wind", "Solar", None], dtype=pl.String),
        }
    )
    test = pl.DataFrame(
        {
            "mw": pl.Series("mw", [1000.0, None], dtype=pl.Float64),
            "fuel": pl.Series("fuel", ["Wind", "Fusion"], dtype=pl.String),
        }
    )

    pipe = feat.FeaturePipeline(
        [
            feat.NumericImputer(["mw"], strategy="mean", add_indicator=True),
            feat.StandardScaler(["mw"]),
            feat.TopKOneHot(["fuel"], k=2, include_other=True, drop_original=True),
        ]
    )
    pipe.fit(train, device=dev)
    out = pipe.transform(test, as_type="polars", device=dev)
    assert len(out) == 2
    assert "mw" in out.columns and "mw__is_null" in out.columns

    restored = feat.FeaturePipeline.from_json(pipe.to_json())
    out2 = restored.transform(test, as_type="polars", device=dev)
    assert out.equals(out2)
    print("sklearn_style_example.py OK")


if __name__ == "__main__":
    main()
