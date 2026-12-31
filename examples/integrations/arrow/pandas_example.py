"""pandas plugin: apply GPU column kernels to pandas Series and return pandas Series.

Stepping in for: elementwise pandas Series arithmetic such as
``df["ratio"] = df["x"] / df["y"]`` (run on Vulkan through ``pandas_apply``), plus
pandas-to-Arrow/GPU conversion boilerplate via ``Column.from_pandas`` / ``Column.to_pandas``.
pandas stays the DataFrame/Series API; missing values remain NaN.

Requires optional pandas + PyArrow:
    pip install pandas pyarrow

Run:
    python examples/integrations/arrow/pandas_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
import pandas as pd
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()

    # pandas float columns store missing values as NaN; rows 1 and 2 each miss one input.
    df = pd.DataFrame({"x": [10.0, None, 30.0], "y": [2.0, 4.0, None]})

    # pandas_apply uploads each Series as a GPU Arrow Column, runs pa_gpu.div on Vulkan
    # (preserving nulls), and downloads the result as a pandas Series named "ratio".
    df["ratio"] = pa_gpu.pandas_apply(
        pa_gpu.div, df["x"], df["y"], name="ratio", device=dev
    )
    values = df["ratio"].tolist()
    # Row 0 is 10/2=5.0; missing x or y yields NaN rather than a fabricated number.
    assert values[0] == 5.0
    assert pd.isna(values[1]) and pd.isna(values[2])

    # Direct Column handoff: Column.from_pandas imports the Series (via Arrow when available)
    # and to_pandas restores the original Series name and puts NaN back in the missing slot.
    col = pa_gpu.Column.from_pandas(df["x"], device=dev)
    roundtrip = col.to_pandas("x")
    assert roundtrip.name == "x" and np.isnan(roundtrip.iloc[1])
    print("pandas_example.py OK")


if __name__ == "__main__":
    main()
