"""PyArrow plugin: exchange Arrow data with GPU columns and run GPU compute.

Stepping in for: PyArrow's CPU array compute for elementwise arithmetic (for example
``pyarrow.compute.divide``) and null filling (``pyarrow.compute.fill_null``), with Arrow
C Data Interface buffers (values + validity bitmap) carried in both directions.

Requires optional PyArrow:
    pip install pyarrow

Run:
    python examples/integrations/arrow/pyarrow_example.py
"""

from __future__ import annotations

import pahoe
import pyarrow as pa
from pahoe import arrow as pa_gpu


def main() -> None:
    dev = pahoe.default_device()

    # Host Arrow float64 array with a NULL at index 1; an explicit type keeps the
    # intended dtype and nullability clear.
    arr = pa.array([10.0, None, 30.0], type=pa.float64())

    # Column.from_arrow imports values and the validity bitmap through the Arrow C Data
    # Interface into GPU buffers. Exporting back to PyArrow must preserve the null exactly.
    col = pa_gpu.Column.from_arrow(arr, device=dev)
    assert col.to_pyarrow().to_pylist() == [10.0, None, 30.0]

    # GPU fill_null replaces only the null slot (index 1) and returns a non-null Column,
    # matching PyArrow's CPU fill_null compute with scalar 0.0.
    filled = pa_gpu.fill_null(col, 0.0)
    assert filled.to_pyarrow().to_pylist() == [10.0, 0.0, 30.0]
    print("pyarrow_example.py OK")


if __name__ == "__main__":
    main()
