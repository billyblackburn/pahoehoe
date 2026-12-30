"""Awkward Array 2.x plugin: ragged jet-event reductions, centering, softmax & leaf maps on Vulkan.

Stepping in for: CPU Awkward Array segmented reductions (``ak.sum``, ``ak.mean``,
``ak.max``, ``ak.argmax``), per-event broadcasting, segmented softmax, segmented
cumsum, and leaf array transforms. Awkward keeps ownership of ragged layouts,
forms, records, and behaviors; ``pahoe.awkward`` executes the kernels on Vulkan
through the Arrow C Data Interface (and ``ak.transform`` for ``map_leaves``).

Requires optional Awkward Array:
    pip install 'awkward>=2.6'

Run:
    python examples/integrations/plugins/awkward_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    try:
        import awkward as ak
    except ImportError as exc:
        raise SystemExit("awkward_example.py requires Awkward Array: pip install 'awkward>=2.6'") from exc

    from pahoe import arrow as pa_gpu
    from pahoe import awkward as pak

    dev = pahoe.default_device()
    rng = np.random.default_rng(7)

    # Synthetic variable-length particle jet transverse momenta (pT, GeV) per event.
    n_events = 256
    counts = rng.integers(0, 12, size=n_events)
    counts[0] = 0  # empty event
    pt_flat = rng.gamma(shape=3.0, scale=15.0, size=int(counts.sum())).astype(np.float32)
    events_pt = ak.unflatten(pt_flat, counts)

    # 1. GPU-resident pipeline: upload once, chain reductions/broadcast/softmax/cumsum with ZERO transfers.
    pt_col = pak.from_awkward(events_pt, device=dev)
    dev.reset_stats()
    total_pt = pak.list_sum(pt_col)
    mean_pt = pak.list_mean(pt_col)
    max_pt = pak.list_max(pt_col)
    lead_idx = pak.list_argmax(pt_col)
    bcast_mean = pak.list_broadcast(mean_pt, pt_col)
    centered_child = pa_gpu.sub(pt_col.children[0], bcast_mean.children[0])
    centered_col = pa_gpu.Column(
        pt_col.field,
        pt_col.length,
        device=dev,
        null_count=pt_col._null_count,
        validity=pt_col.validity,
        offsets=pt_col.offsets,
        children=(centered_child,),
    )
    weights_col = pak.list_softmax(pt_col)
    cum_pt_col = pak.list_cumsum(pt_col)
    stats = dev.stats()
    assert stats.uploads == 0 and stats.downloads == 0, f"unexpected host transfer: {stats}"
    assert stats.dispatches >= 7

    # 2. Verify parity against Awkward CPU.
    np.testing.assert_allclose(
        pak.to_awkward(total_pt).to_numpy(),
        ak.sum(events_pt, axis=-1).to_numpy(),
        rtol=1e-4,
        atol=1e-4,
    )
    assert pak.to_awkward(max_pt).to_list()[0] is None
    assert pak.to_awkward(lead_idx).to_list()[0] is None

    weights = pak.to_awkward(weights_col).to_list()
    assert weights[0] == []
    for row in weights[1:]:
        if row:
            assert abs(sum(row) - 1.0) < 1e-4

    centered = pak.to_awkward(centered_col).to_list()
    assert centered[0] == []
    cum_pt = pak.to_awkward(cum_pt_col).to_list()
    assert cum_pt[0] == []

    # 3. Arbitrary-depth leaf transform preserving record + ragged structure.
    nested = ak.Array([{"pt": [10.0, 20.0], "eta": [0.1, -0.2]}, {"pt": [], "eta": []}])
    doubled = pak.map_leaves(nested, lambda a: a * 2.0, device=dev)
    np.testing.assert_allclose(doubled[0]["pt"].to_numpy(), [20.0, 40.0], rtol=1e-6)
    np.testing.assert_allclose(doubled[0]["eta"].to_numpy(), [0.2, -0.4], rtol=1e-6)
    assert doubled[1].to_list() == {"pt": [], "eta": []}

    print("awkward_example.py OK")


if __name__ == "__main__":
    main()
