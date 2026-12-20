"""PyArrow plugin: exchange Arrow data with GPU columns and run GPU compute.

Requires optional PyArrow:
    pip install pyarrow

Run:
    python examples/plugins/pyarrow_example.py
"""

from __future__ import annotations

import pahoe
import pyarrow as pa
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()
    arr = pa.array([10.0, None, 30.0], type=pa.float64())
    col = pa_gpu.Column.from_arrow(arr, device=dev)

    assert col.to_pyarrow().to_pylist() == [10.0, None, 30.0]
    filled = pa_gpu.fill_null(col, 0.0)
    assert filled.to_pyarrow().to_pylist() == [10.0, 0.0, 30.0]
    print("pyarrow_example.py OK")


if __name__ == "__main__":
    main()
