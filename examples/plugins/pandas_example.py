"""pandas plugin: apply GPU column kernels to pandas Series and return pandas Series.

Requires optional pandas + PyArrow:
    pip install pandas pyarrow

Run:
    python examples/plugins/pandas_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
import pandas as pd
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()
    df = pd.DataFrame({"x": [10.0, None, 30.0], "y": [2.0, 4.0, None]})

    df["ratio"] = pa_gpu.pandas_apply(
        pa_gpu.div, df["x"], df["y"], name="ratio", device=dev
    )
    values = df["ratio"].tolist()
    assert values[0] == 5.0
    assert pd.isna(values[1]) and pd.isna(values[2])

    col = pa_gpu.Column.from_pandas(df["x"], device=dev)
    roundtrip = col.to_pandas("x")
    assert roundtrip.name == "x" and np.isnan(roundtrip.iloc[1])
    print("pandas_example.py OK")


if __name__ == "__main__":
    main()
