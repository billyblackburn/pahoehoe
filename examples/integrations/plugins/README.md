# Optional lazy domain plugins

[Back to integrations](../README.md) · [Standards & architecture](../../../docs/standards/README.md)

These three plugins register official upstream entry points or lazy bridges with **zero** core dependencies — importing `pahoe` never imports them.

## 1. NetworkX (`backend="pahoe"`) — [`networkx_backend_example.py`](networkx_backend_example.py)

```python
import networkx as nx
from pahoe import networkx_backend  # noqa: F401 (entry point installed with pahoehoe)

pr = nx.pagerank(G, backend="pahoe")
comps = list(nx.connected_components(G, backend="pahoe"))
```

## 2. Zarr v3 GPU codecs (`zarr.codecs`) — [`zarr_example.py`](zarr_example.py)

```python
import zarr
from zarr import codecs as zarr_codecs
from pahoe import zarr_codecs as pahoe_codecs

arr = zarr.create_array(
    "temperature.zarr",
    shape=(8, 96, 128),
    chunks=(2, 48, 64),
    dtype="float32",
    filters=[
        pahoe_codecs.BitroundCodec(keepbits=14),
        pahoe_codecs.FixedScaleOffsetCodec(offset=273.15, scale=100.0, dtype="float32", astype="int16"),
        pahoe_codecs.DeltaCodec(dtype="int16", axis=-1),
    ],
    serializer=zarr_codecs.BytesCodec(endian="little"),
    compressors=[pahoe_codecs.ByteShuffleCodec(elementsize=2), zarr_codecs.ZstdCodec(level=3)],
)
```

## 3. Awkward Array 2.x ragged GPU bridge — [`awkward_example.py`](awkward_example.py)

```python
import awkward as ak
from pahoe import awkward as pak

pt_col = pak.from_awkward(events_pt)
weights = pak.list_softmax(pt_col)
```
