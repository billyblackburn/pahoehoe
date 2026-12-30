"""Import any Arrow C Data / Arrow C Stream producer into pahoe.arrow.

Stepping in for: custom PyArrow/Polars/DuckDB conversion glue. The Arrow C Data
Interface (``__arrow_c_array__``) and Arrow C Stream Interface
(``__arrow_c_stream__``) are the portable boundary: any Python object implementing
either protocol can be imported by ``pahoe.arrow.Column.from_arrow``. Multi-chunk
streams (common from columnar engines and record-batch readers) are merged into one
GPU ``Column`` for primitive/bool/string/binary/list/struct/dictionary types.

Requires optional PyArrow for the protocol producers/consumer in this demo:
    pip install pyarrow

Run:
    python examples/integrations/arrow/arrow_stream_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe
from pahoe import arrow as pa_gpu


class ArrayProducer:
    """Minimal object implementing only ``__arrow_c_array__``."""

    def __init__(self, arr) -> None:
        self._arr = arr

    def __arrow_c_array__(self, requested_schema=None):
        return self._arr.__arrow_c_array__(requested_schema)


class StreamProducer:
    """Minimal object implementing only ``__arrow_c_stream__``."""

    def __init__(self, chunked) -> None:
        self._chunked = chunked

    def __arrow_c_stream__(self, requested_schema=None):
        return self._chunked.__arrow_c_stream__(requested_schema)


def main() -> None:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise SystemExit("arrow_stream_example.py requires pyarrow: pip install pyarrow") from exc

    with pahoe.Device(0) as dev:
        # 1. Single-chunk __arrow_c_array__ producer.
        src = pa.array([1.25, None, -3.5], type=pa.float32())
        col = pa_gpu.Column.from_arrow(ArrayProducer(src), device=dev)
        assert col.length == 3 and col.null_count == 1
        assert pa.array(col).equals(src)

        # 2. Multi-chunk __arrow_c_stream__ producer (e.g. engine/record-batch stream).
        chunked = pa.chunked_array([[1.0, None, 3.5], [-2.0, 4.0]], type=pa.float32())
        stream_col = pa_gpu.Column.from_arrow(StreamProducer(chunked), device=dev)
        assert stream_col.length == 5 and stream_col.null_count == 1

        # GPU math preserves Kleene null semantics; export back through Arrow C Data.
        doubled = pa_gpu.add(stream_col, stream_col)
        result = pa.array(doubled)
        assert result.to_pylist() == [2.0, None, 7.0, -4.0, 8.0]
        np.testing.assert_allclose(
            np.asarray(result.to_numpy(zero_copy_only=False), dtype=np.float32),
            np.array([2.0, np.nan, 7.0, -4.0, 8.0], dtype=np.float32),
            equal_nan=True,
        )

    print("arrow_stream_example.py OK (chunked stream merged → GPU add → Arrow export)")


if __name__ == "__main__":
    main()
