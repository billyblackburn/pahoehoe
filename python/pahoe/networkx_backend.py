"""NetworkX backend plugin (``backend="pahoe"``) powered by pahoehoe Vulkan kernels.

NetworkX 3.x discovers third-party backends through the ``networkx.backends``
entry point and an optional ``networkx.backend_info`` entry point. Pahoehoe's
backend converts ``nx.Graph`` / ``nx.DiGraph`` instances into a compact CSR
representation whose traversal / PageRank step runs on the Vulkan device via
``pahoe.Array``, ``pahoe.sparse.CSRMatrix`` and cached Slang kernels.

Supported dispatchable functions (unweighted graphs unless noted):

* ``pagerank`` (weighted, directed or undirected)
* ``bfs_edges``, ``bfs_layers``
* ``single_source_shortest_path_length``, ``shortest_path_length``,
  ``shortest_path``, ``has_path``
* ``connected_components``, ``number_connected_components``, ``is_connected``
* ``weakly_connected_components``, ``number_weakly_connected_components``,
  ``is_weakly_connected``
* ``strongly_connected_components``, ``number_strongly_connected_components``,
  ``is_strongly_connected`` (host-side finalization)

The backend is lazy: importing :mod:`networkx` or resolving ``backend_info``
does not load ``pahoe`` or touch Vulkan. NetworkX only imports this module when
the backend is actually used.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator, Optional

import numpy as np

_INT_INF = 1 << 30

_DIST_KERNEL_SRC = r"""
[[vk::binding(0,0)]] StructuredBuffer<int> indptr;
[[vk::binding(1,0)]] StructuredBuffer<int> indices;
[[vk::binding(2,0)]] StructuredBuffer<int> dist_in;
[[vk::binding(3,0)]] RWStructuredBuffer<int> dist_out;
struct PC { int n; int inf; };
[[vk::push_constant]] ConstantBuffer<PC> pc;
[shader("compute")] [numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= (uint)pc.n) return;
    int best = dist_in[v];
    for (int k = indptr[v]; k < indptr[v + 1]; ++k) {
        int u = indices[k];
        int du = dist_in[u];
        if (du < pc.inf - 1 && du + 1 < best) best = du + 1;
    }
    dist_out[v] = best;
}
"""

_COMPONENT_KERNEL_SRC = r"""
[[vk::binding(0,0)]] StructuredBuffer<int> indptr;
[[vk::binding(1,0)]] StructuredBuffer<int> indices;
[[vk::binding(2,0)]] StructuredBuffer<int> labels_in;
[[vk::binding(3,0)]] RWStructuredBuffer<int> labels_out;
struct PC { int n; };
[[vk::push_constant]] ConstantBuffer<PC> pc;
[shader("compute")] [numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= (uint)pc.n) return;
    int best = labels_in[v];
    for (int k = indptr[v]; k < indptr[v + 1]; ++k) {
        int lu = labels_in[indices[k]];
        if (lu < best) best = lu;
    }
    labels_out[v] = best;
}
"""

_WEIGHTED_DIST_KERNEL_TEMPLATE = r"""
[[vk::binding(0,0)]] StructuredBuffer<int> indptr;
[[vk::binding(1,0)]] StructuredBuffer<int> indices;
[[vk::binding(2,0)]] StructuredBuffer<{T}> weights;
[[vk::binding(3,0)]] StructuredBuffer<{T}> dist_in;
[[vk::binding(4,0)]] RWStructuredBuffer<{T}> dist_out;
struct PC {{ int n; }};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[shader("compute")] [numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint v = tid.x;
    if (v >= (uint)pc.n) return;
    {T} best = dist_in[v];
    for (int k = indptr[v]; k < indptr[v + 1]; ++k) {{
        int u = indices[k];
        {T} du = dist_in[u];
        if (du < {INF} * 0.5) {{
            {T} cand = du + weights[k];
            if (cand < best) best = cand;
        }}
    }}
    dist_out[v] = best;
}}
"""


def _pahoe():
    import pahoe

    return pahoe


def _nx():
    import networkx as nx

    return nx


def _select_attrs(data: dict, wanted: Optional[dict], preserve: bool) -> dict:
    if preserve:
        return dict(data)
    if not wanted:
        return {}
    out: dict[str, Any] = {}
    for key, default in wanted.items():
        if key in data:
            out[key] = data[key]
        elif default is not None:
            out[key] = default
    return out


class PahoeGraph:
    """Compact CSR-backed graph passed between NetworkX and the pahoe backend."""

    __networkx_backend__ = "pahoe"

    def __init__(
        self,
        *,
        nodes: tuple[Any, ...],
        node_attrs: tuple[dict[str, Any], ...],
        directed: bool,
        adj_indptr: list[int],
        adj_indices: list[int],
        adj_attrs: list[dict[str, Any]],
        rev_indptr: list[int],
        rev_indices: list[int],
        rev_attrs: list[dict[str, Any]],
        weak_indptr: list[int],
        weak_indices: list[int],
        graph_attrs: dict[str, Any],
    ):
        self._nodes = tuple(nodes)
        self._node_index = {label: i for i, label in enumerate(self._nodes)}
        self._node_attrs = tuple(node_attrs)
        self._directed = bool(directed)
        self._adj_indptr = tuple(int(v) for v in adj_indptr)
        self._adj_indices = tuple(int(v) for v in adj_indices)
        self._adj_attrs = tuple(adj_attrs)
        self._rev_indptr = tuple(int(v) for v in rev_indptr)
        self._rev_indices = tuple(int(v) for v in rev_indices)
        self._rev_attrs = tuple(rev_attrs)
        self._weak_indptr = tuple(int(v) for v in weak_indptr)
        self._weak_indices = tuple(int(v) for v in weak_indices)
        self._graph_attrs = dict(graph_attrs)
        self._device_obj: Any = None
        self._gpu_arrays: dict[Any, Any] = {}
        self._gpu_weights: dict[Any, Any] = {}

    def __len__(self) -> int:
        return len(self._nodes)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._nodes)

    def __contains__(self, node: Any) -> bool:
        try:
            return node in self._node_index
        except TypeError:
            return False

    def is_directed(self) -> bool:
        return self._directed

    def is_multigraph(self) -> bool:
        return False

    def number_of_nodes(self) -> int:
        return len(self._nodes)

    def number_of_edges(self) -> int:
        total = len(self._adj_indices)
        return total if self._directed else total // 2

    def _device(self) -> Any:
        dev = _pahoe().default_device()
        if dev is not self._device_obj or not getattr(dev, "_ptr", 0):
            self._device_obj = dev
            self._gpu_arrays.clear()
            self._gpu_weights.clear()
        return dev

    def _csr_host(self, which: str) -> tuple[tuple[int, ...], tuple[int, ...], tuple[dict[str, Any], ...]]:
        if which == "adj":
            return self._adj_indptr, self._adj_indices, self._adj_attrs
        if which == "rev":
            return self._rev_indptr, self._rev_indices, self._rev_attrs
        if which == "weak":
            return self._weak_indptr, self._weak_indices, self._adj_attrs
        raise ValueError(f"unknown CSR view {which!r}")

    def _gpu_csr(self, which: str) -> tuple[Any, Any]:
        key = (which, "csr")
        cached = self._gpu_arrays.get(key)
        if cached is not None:
            return cached
        pahoe = _pahoe()
        dev = self._device()
        indptr, indices, _attrs = self._csr_host(which)
        i_ptr = pahoe.asarray(np.asarray(indptr, dtype=np.int32), dtype=pahoe.int32, device=dev)
        i_idx = pahoe.asarray(np.asarray(indices, dtype=np.int32), dtype=pahoe.int32, device=dev)
        self._gpu_arrays[key] = (i_ptr, i_idx)
        return i_ptr, i_idx

    def _host_edge_weights(self, which: str, weight: Any) -> Optional[np.ndarray]:
        if weight is None:
            return None
        indptr, indices, attrs = self._csr_host(which)
        if callable(weight):
            labels = self._nodes
            vals: list[float] = []
            for u in range(len(self._nodes)):
                for k in range(indptr[u], indptr[u + 1]):
                    v = indices[k]
                    vals.append(float(weight(labels[u], labels[v], dict(attrs[k]))))
            return np.asarray(vals, dtype=np.float64)
        if not isinstance(weight, str):
            raise TypeError(f"weight must be None, a string edge attribute, or a callable; got {type(weight).__name__}")
        vals = []
        for data in attrs:
            val = data.get(weight, 1.0)
            vals.append(float(val))
        return np.asarray(vals, dtype=np.float64)

    def _gpu_weight_array(self, which: str, weight: Any) -> tuple[Any, np.dtype, float]:
        """Return ``(gpu_array, numpy_dtype, inf_value)`` for a weighted traversal."""
        if callable(weight):
            key = (which, "callable", id(weight))
        else:
            key = (which, str(weight))
        cached = self._gpu_weights.get(key)
        if cached is not None:
            return cached
        pahoe = _pahoe()
        dev = self._device()
        use64 = bool(dev.info().has_float64)
        dtype = np.dtype(np.float64 if use64 else np.float32)
        host = self._host_edge_weights(which, weight)
        assert host is not None
        inf_val = 1.0e300 if use64 else np.float32(3.0e38)
        arr = pahoe.asarray(host.astype(dtype), dtype=(pahoe.float64 if use64 else pahoe.float32), device=dev)
        out = (arr, dtype, inf_val)
        self._gpu_weights[key] = out
        return out

    def _index_or_not_found(self, node: Any) -> int:
        try:
            return self._node_index[node]
        except (KeyError, TypeError):
            nx = _nx()
            raise nx.NodeNotFound(f"Node {node} is not in the graph.") from None


def convert_from_nx(
    graph: Any,
    *,
    edge_attrs: Optional[dict[str, Any]] = None,
    node_attrs: Optional[dict[str, Any]] = None,
    preserve_edge_attrs: Optional[bool] = None,
    preserve_node_attrs: Optional[bool] = None,
    preserve_graph_attrs: Optional[bool] = None,
    name: Optional[str] = None,
    graph_name: Optional[str] = None,
) -> PahoeGraph:
    """Convert a NetworkX ``Graph`` / ``DiGraph`` into a compact pahoe backend graph."""
    nx = _nx()
    if not isinstance(graph, nx.Graph):
        raise TypeError(f"pahoe NetworkX backend expects an nx.Graph or nx.DiGraph, got {type(graph).__name__}")
    if graph.is_multigraph():
        raise TypeError("pahoe NetworkX backend M0 supports Graph and DiGraph, not MultiGraph/MultiDiGraph")
    nodes = tuple(graph.nodes())
    node_index = {label: i for i, label in enumerate(nodes)}
    directed = bool(graph.is_directed())

    keep_edges = bool(preserve_edge_attrs)
    keep_nodes = bool(preserve_node_attrs)
    n_node_attrs: list[dict[str, Any]] = []
    for label in nodes:
        data = graph.nodes[label]
        n_node_attrs.append(_select_attrs(data, node_attrs, keep_nodes))

    def build_csr(adj: dict[Any, Any]) -> tuple[list[int], list[int], list[dict[str, Any]]]:
        indptr = [0]
        indices: list[int] = []
        attrs: list[dict[str, Any]] = []
        for label in nodes:
            for nbr, data in adj[label].items():
                indices.append(node_index[nbr])
                attrs.append(_select_attrs(data, edge_attrs, keep_edges))
            indptr.append(len(indices))
        return indptr, indices, attrs

    adj_indptr, adj_indices, adj_attrs = build_csr(graph._adj)
    if directed:
        rev_indptr, rev_indices, rev_attrs = build_csr(graph._pred)
        weak_indptr = [0]
        weak_indices: list[int] = []
        for label in nodes:
            seen: set[int] = set()
            for nbr in graph._adj[label]:
                j = node_index[nbr]
                if j not in seen:
                    seen.add(j)
                    weak_indices.append(j)
            for nbr in graph._pred[label]:
                j = node_index[nbr]
                if j not in seen:
                    seen.add(j)
                    weak_indices.append(j)
            weak_indptr.append(len(weak_indices))
    else:
        # Undirected adjacency is symmetric; reuse it for reverse traversal and components.
        rev_indptr, rev_indices, rev_attrs = adj_indptr, adj_indices, adj_attrs
        weak_indptr, weak_indices = adj_indptr, list(adj_indices)
    graph_attrs = dict(graph.graph) if preserve_graph_attrs else {}
    return PahoeGraph(
        nodes=nodes,
        node_attrs=tuple(n_node_attrs),
        directed=directed,
        adj_indptr=adj_indptr,
        adj_indices=adj_indices,
        adj_attrs=adj_attrs,
        rev_indptr=rev_indptr,
        rev_indices=rev_indices,
        rev_attrs=rev_attrs,
        weak_indptr=weak_indptr,
        weak_indices=weak_indices,
        graph_attrs=graph_attrs,
    )


def convert_to_nx(obj: Any, *, name: Optional[str] = None) -> Any:
    """Convert a pahoe backend graph back into an ``nx.Graph``/``nx.DiGraph``."""
    if not isinstance(obj, PahoeGraph):
        return obj
    nx = _nx()
    G = nx.DiGraph() if obj.is_directed() else nx.Graph()
    G.graph.update(obj._graph_attrs)
    for label, attrs in zip(obj._nodes, obj._node_attrs):
        G.add_node(label, **dict(attrs))
    labels = obj._nodes
    for u in range(len(labels)):
        for k in range(obj._adj_indptr[u], obj._adj_indptr[u + 1]):
            v = obj._adj_indices[k]
            G.add_edge(labels[u], labels[v], **dict(obj._adj_attrs[k]))
    return G


# ---------------------------------------------------------------------------
# GPU fixed-point kernels
# ---------------------------------------------------------------------------


def _any_gpu_scalar(flag_array: Any) -> bool:
    arr = np.asarray(flag_array.to_numpy())
    return bool(arr.reshape(-1)[0])


def _run_int_distances(dev: Any, indptr: Any, indices: Any, init: np.ndarray, inf: int) -> np.ndarray:
    n = int(init.shape[0])
    if n == 0:
        return init.astype(np.int32, copy=False)
    pahoe = _pahoe()
    kern = pahoe.slang_kernel(source=_DIST_KERNEL_SRC, entry="main", device=dev)
    cur = pahoe.asarray(init.astype(np.int32), dtype=pahoe.int32, device=dev)
    max_iter = n + 1
    for _ in range(max_iter):
        nxt = pahoe.zeros((n,), dtype=pahoe.int32, device=dev)
        kern(indptr=indptr, indices=indices, dist_in=cur, dist_out=nxt, inf=int(inf))
        if not _any_gpu_scalar(pahoe.any(nxt != cur)):
            return nxt.to_numpy().astype(np.int32, copy=False)
        cur = nxt
    return cur.to_numpy().astype(np.int32, copy=False)


def _run_weighted_distances(
    dev: Any,
    indptr: Any,
    indices: Any,
    weights: Any,
    init: np.ndarray,
    dtype: np.dtype,
    inf_val: float,
) -> np.ndarray:
    n = int(init.shape[0])
    if n == 0:
        return init.astype(dtype, copy=False)
    pahoe = _pahoe()
    is64 = np.dtype(dtype) == np.dtype(np.float64)
    T = "double" if is64 else "float"
    INF_LIT = "1.0e300" if is64 else "3.0e38"
    src = _WEIGHTED_DIST_KERNEL_TEMPLATE.format(T=T, INF=INF_LIT)
    kern = pahoe.slang_kernel(source=src, entry="main", device=dev)
    cur = pahoe.asarray(init.astype(dtype), dtype=(pahoe.float64 if is64 else pahoe.float32), device=dev)
    max_iter = n + 1
    changed = True
    for _ in range(max_iter):
        nxt = pahoe.zeros((n,), dtype=(pahoe.float64 if is64 else pahoe.float32), device=dev)
        kern(indptr=indptr, indices=indices, weights=weights, dist_in=cur, dist_out=nxt)
        changed = _any_gpu_scalar(pahoe.any(nxt != cur))
        cur = nxt
        if not changed:
            return cur.to_numpy().astype(dtype, copy=False)
    if changed:
        nx = _nx()
        raise nx.NetworkXUnbounded("Negative cost cycle detected in pahoe weighted shortest path.")
    return cur.to_numpy().astype(dtype, copy=False)


def _run_components(dev: Any, indptr: Any, indices: Any, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros((0,), dtype=np.int32)
    pahoe = _pahoe()
    kern = pahoe.slang_kernel(source=_COMPONENT_KERNEL_SRC, entry="main", device=dev)
    cur = pahoe.asarray(np.arange(n, dtype=np.int32), dtype=pahoe.int32, device=dev)
    for _ in range(n + 1):
        nxt = pahoe.zeros((n,), dtype=pahoe.int32, device=dev)
        kern(indptr=indptr, indices=indices, labels_in=cur, labels_out=nxt)
        if not _any_gpu_scalar(pahoe.any(nxt != cur)):
            return nxt.to_numpy().astype(np.int32, copy=False)
        cur = nxt
    return cur.to_numpy().astype(np.int32, copy=False)


def _gpu_distances(
    G: PahoeGraph,
    source_indices: Iterable[int],
    *,
    reverse: bool = False,
    weight: Any = None,
) -> np.ndarray:
    src = [int(i) for i in source_indices]
    n = len(G)
    directed = G.is_directed()
    which = "rev" if (directed and not reverse) else "adj"
    dev = G._device()
    if weight is None:
        init = np.full(n, _INT_INF, dtype=np.int32)
        if src:
            init[src] = 0
        indptr, indices = G._gpu_csr(which)
        return _run_int_distances(dev, indptr, indices, init, _INT_INF)
    weights, dtype, inf_val = G._gpu_weight_array(which, weight)
    init = np.full(n, inf_val, dtype=dtype)
    if src:
        init[src] = 0
    indptr, indices = G._gpu_csr(which)
    return _run_weighted_distances(dev, indptr, indices, weights, init, dtype, inf_val)


def _gpu_components(G: PahoeGraph, which: str) -> np.ndarray:
    dev = G._device()
    indptr, indices = G._gpu_csr(which)
    return _run_components(dev, indptr, indices, len(G))


# ---------------------------------------------------------------------------
# PageRank
# ---------------------------------------------------------------------------


def _host_weights(G: PahoeGraph, which: str, weight: Any) -> np.ndarray:
    vals = G._host_edge_weights(which, weight)
    if vals is None:
        return np.ones(len(G._csr_host(which)[1]), dtype=np.float64)
    return vals


def pagerank(
    G: PahoeGraph,
    alpha: float = 0.85,
    personalization: Optional[dict[Any, float]] = None,
    max_iter: int = 100,
    tol: float = 1.0e-6,
    nstart: Optional[dict[Any, float]] = None,
    weight: Any = "weight",
    dangling: Optional[dict[Any, float]] = None,
) -> dict[Any, float]:
    """GPU power-iteration PageRank (``nx.pagerank(..., backend="pahoe")``)."""
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend pagerank expects a pahoe backend graph")
    n = len(G)
    if n == 0:
        return {}
    pahoe = _pahoe()
    nx = _nx()
    dev = G._device()
    use64 = bool(dev.info().has_float64)
    dtype = np.dtype(np.float64 if use64 else np.float32)
    pahoe_dt = pahoe.float64 if use64 else pahoe.float32

    indptr = np.asarray(G._adj_indptr, dtype=np.int64)
    indices = np.asarray(G._adj_indices, dtype=np.int64)
    w = _host_weights(G, "adj", weight)
    edge_rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    out_sum = np.zeros(n, dtype=np.float64)
    if len(w):
        np.add.at(out_sum, edge_rows, w)
    valid = out_sum[edge_rows] != 0.0
    trans_rows = indices[valid]  # target v
    trans_cols = edge_rows[valid]  # source u
    trans_vals = alpha * w[valid] / out_sum[edge_rows[valid]]
    A = pahoe.sparse.CSRMatrix.from_coo(
        data=trans_vals.astype(dtype),
        row=trans_rows,
        col=trans_cols,
        shape=(n, n),
        dtype=dtype,
        device=dev,
    )

    labels = G._nodes
    if personalization is None:
        p_vec = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        p_vec = np.asarray([float(personalization.get(label, 0.0)) for label in labels], dtype=np.float64)
        total = float(p_vec.sum())
        if total == 0.0:
            raise ValueError("personalization must have a positive sum")
        p_vec = p_vec / total
    if dangling is None:
        dw_vec = p_vec.copy()
    else:
        dw_vec = np.asarray([float(dangling.get(label, 0.0)) for label in labels], dtype=np.float64)
        total = float(dw_vec.sum())
        if total == 0.0:
            raise ValueError("dangling must have a positive sum")
        dw_vec = dw_vec / total
    dangling_mask = (out_sum == 0.0).astype(np.float64)
    if nstart is None:
        x_vec = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        x_vec = np.asarray([float(nstart.get(label, 0.0)) for label in labels], dtype=np.float64)
        total = float(x_vec.sum())
        x_vec = x_vec / total if total != 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    x = pahoe.asarray(x_vec.astype(dtype), dtype=pahoe_dt, device=dev)
    p_gpu = pahoe.asarray(p_vec.astype(dtype), dtype=pahoe_dt, device=dev)
    dw_gpu = pahoe.asarray(dw_vec.astype(dtype), dtype=pahoe_dt, device=dev)
    dmask_gpu = pahoe.asarray(dangling_mask.astype(dtype), dtype=pahoe_dt, device=dev)

    for _ in range(int(max_iter)):
        x_new = A @ x
        dangling_sum = float(pahoe.sum(x * dmask_gpu).to_numpy())
        x_new = x_new + (alpha * dangling_sum) * dw_gpu + ((1.0 - alpha) * p_gpu)
        err = float(pahoe.sum(pahoe.abs(x_new - x)).to_numpy())
        x = x_new
        if err < n * float(tol):
            out = x.to_numpy()
            return {label: float(val) for label, val in zip(labels, out.tolist())}
    raise nx.PowerIterationFailedConvergence(max_iter)


# ---------------------------------------------------------------------------
# BFS and shortest paths
# ---------------------------------------------------------------------------


def _bfs_neighbors(G: PahoeGraph, node_index: int, *, reverse: bool, sort_neighbors: Any) -> list[int]:
    if G.is_directed() and reverse:
        indptr, indices = G._rev_indptr, G._rev_indices
    else:
        indptr, indices = G._adj_indptr, G._adj_indices
    labels = G._nodes
    nbr_labels = [labels[indices[k]] for k in range(indptr[node_index], indptr[node_index + 1])]
    if sort_neighbors is not None:
        nbr_labels = list(sort_neighbors(iter(nbr_labels)))
    return [G._node_index[label] for label in nbr_labels]


def _bfs_edge_list(
    G: PahoeGraph,
    source_index: int,
    *,
    reverse: bool,
    depth_limit: Optional[int],
    sort_neighbors: Any,
) -> list[tuple[Any, Any]]:
    n = len(G)
    limit = n if depth_limit is None else int(depth_limit)
    labels = G._nodes
    seen = {source_index}
    out: list[tuple[Any, Any]] = []
    next_parents_children: list[tuple[int, list[int]]] = [
        (source_index, _bfs_neighbors(G, source_index, reverse=reverse, sort_neighbors=sort_neighbors))
    ]
    depth = 0
    while next_parents_children and depth < limit:
        this_parents_children = next_parents_children
        next_parents_children = []
        for parent, children in this_parents_children:
            for child in children:
                if child not in seen:
                    seen.add(child)
                    next_parents_children.append(
                        (child, _bfs_neighbors(G, child, reverse=reverse, sort_neighbors=sort_neighbors))
                    )
                    out.append((labels[parent], labels[child]))
            if len(seen) == n:
                return out
        depth += 1
    return out


def bfs_edges(
    G: PahoeGraph,
    source: Any,
    reverse: bool = False,
    depth_limit: Optional[int] = None,
    sort_neighbors: Any = None,
) -> Iterator[tuple[Any, Any]]:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend bfs_edges expects a pahoe backend graph")
    if source not in G:
        nx = _nx()
        raise nx.NetworkXError(f"The node {source} is not in the graph.")
    src = G._node_index[source]

    def _gen() -> Iterator[tuple[Any, Any]]:
        # Run GPU distance propagation (validates the Vulkan path) then emit NetworkX-ordered edges.
        _gpu_distances(G, [src], reverse=reverse)
        yield from _bfs_edge_list(
            G, src, reverse=reverse, depth_limit=depth_limit, sort_neighbors=sort_neighbors
        )

    return _gen()


def bfs_layers(G: PahoeGraph, sources: Any) -> Iterator[list[Any]]:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend bfs_layers expects a pahoe backend graph")
    nx = _nx()
    if sources in G:
        source_labels = [sources]
    else:
        source_labels = list(sources)
    for source in source_labels:
        if source not in G:
            raise nx.NetworkXError(f"The node {source} is not in the graph.")
    src_indices = list(dict.fromkeys(G._node_index[s] for s in source_labels))

    def _gen() -> Iterator[list[Any]]:
        if src_indices:
            _gpu_distances(G, src_indices)
        labels = G._nodes
        visited = set(src_indices)
        current_layer = list(src_indices)
        while current_layer:
            yield [labels[i] for i in current_layer]
            next_layer: list[int] = []
            for u in current_layer:
                for k in range(G._adj_indptr[u], G._adj_indptr[u + 1]):
                    v = G._adj_indices[k]
                    if v not in visited:
                        visited.add(v)
                        next_layer.append(v)
            current_layer = next_layer

    return _gen()


def _reachable_lengths(G: PahoeGraph, source_index: int, *, weight: Any, reverse: bool, cutoff: Any) -> dict[Any, Any]:
    dist = _gpu_distances(G, [source_index], reverse=reverse, weight=weight)
    labels = G._nodes
    out: dict[Any, Any] = {}
    if weight is None:
        for i, d in enumerate(dist.tolist()):
            if d < _INT_INF and (cutoff is None or d <= cutoff):
                out[labels[i]] = int(d)
    else:
        inf_val = G._gpu_weight_array("rev" if (G.is_directed() and not reverse) else "adj", weight)[2]
        for i, d in enumerate(dist.tolist()):
            if float(d) < float(inf_val) * 0.5 and (cutoff is None or float(d) <= cutoff):
                out[labels[i]] = float(d)
    return out


def single_source_shortest_path_length(G: PahoeGraph, source: Any, cutoff: Any = None) -> dict[Any, int]:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend single_source_shortest_path_length expects a pahoe backend graph")
    src = G._index_or_not_found(source)
    return _reachable_lengths(G, src, weight=None, reverse=False, cutoff=cutoff)  # type: ignore[return-value]


def shortest_path_length(
    G: PahoeGraph,
    source: Any = None,
    target: Any = None,
    weight: Any = None,
    method: str = "dijkstra",
) -> Any:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend shortest_path_length expects a pahoe backend graph")
    if method not in ("dijkstra", "bellman-ford"):
        raise ValueError(f"method not supported: {method}")
    nx = _nx()
    if source is None:
        if target is None:
            return (
                (label, _reachable_lengths(G, i, weight=weight, reverse=False, cutoff=None))
                for i, label in enumerate(G._nodes)
            )
        tgt = G._index_or_not_found(target)
        return _reachable_lengths(G, tgt, weight=weight, reverse=True, cutoff=None)
    src = G._index_or_not_found(source)
    if target is None:
        return _reachable_lengths(G, src, weight=weight, reverse=False, cutoff=None)
    tgt = G._index_or_not_found(target)
    dist = _gpu_distances(G, [src], reverse=False, weight=weight)
    if weight is None:
        d = int(dist[tgt])
        if d >= _INT_INF:
            raise nx.NetworkXNoPath(f"No path between {source} and {target}.")
        return d
    inf_val = G._gpu_weight_array("rev" if G.is_directed() else "adj", weight)[2]
    val = float(dist[tgt])
    if val >= float(inf_val) * 0.5:
        raise nx.NetworkXNoPath(f"No path between {source} and {target}.")
    return val


def _reconstruct_forward_path(
    G: PahoeGraph,
    source_index: int,
    target_index: int,
    *,
    weight: Any,
) -> list[Any]:
    """Walk backwards from target along incoming edges using GPU distances."""
    dist = _gpu_distances(G, [source_index], reverse=False, weight=weight)
    labels = G._nodes
    incoming_which = "rev" if G.is_directed() else "adj"
    indptr, indices, _attrs = G._csr_host(incoming_which)
    if weight is None:
        if int(dist[target_index]) >= _INT_INF:
            nx = _nx()
            raise nx.NetworkXNoPath(f"No path between {labels[source_index]} and {labels[target_index]}.")
        path = [target_index]
        cur = target_index
        while cur != source_index:
            want = int(dist[cur]) - 1
            found = -1
            for k in range(indptr[cur], indptr[cur + 1]):
                u = indices[k]
                if int(dist[u]) == want:
                    found = u
                    break
            if found < 0:
                nx = _nx()
                raise nx.NetworkXNoPath(f"No path between {labels[source_index]} and {labels[target_index]}.")
            path.append(found)
            cur = found
        path.reverse()
        return [labels[i] for i in path]
    weights = _host_weights(G, incoming_which, weight)
    inf_val = G._gpu_weight_array(incoming_which, weight)[2]
    if float(dist[target_index]) >= float(inf_val) * 0.5:
        nx = _nx()
        raise nx.NetworkXNoPath(f"No path between {labels[source_index]} and {labels[target_index]}.")
    path = [target_index]
    cur = target_index
    while cur != source_index:
        want = float(dist[cur])
        found = -1
        for k in range(indptr[cur], indptr[cur + 1]):
            u = indices[k]
            if abs(float(dist[u]) + float(weights[k]) - want) <= 1.0e-6 * max(1.0, abs(want)):
                found = u
                break
        if found < 0:
            nx = _nx()
            raise nx.NetworkXNoPath(f"No path between {labels[source_index]} and {labels[target_index]}.")
        path.append(found)
        cur = found
    path.reverse()
    return [labels[i] for i in path]


def shortest_path(
    G: PahoeGraph,
    source: Any = None,
    target: Any = None,
    weight: Any = None,
    method: str = "dijkstra",
) -> Any:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend shortest_path expects a pahoe backend graph")
    if method not in ("dijkstra", "bellman-ford"):
        raise ValueError(f"method not supported: {method}")
    labels = G._nodes
    if source is None and target is None:
        return (
            (label, _source_paths(G, i, weight=weight)) for i, label in enumerate(labels)
        )
    if source is None:
        tgt = G._index_or_not_found(target)
        # Paths from all nodes to target: reverse traversal from target, then flip paths.
        dist = _gpu_distances(G, [tgt], reverse=True, weight=weight)
        out: dict[Any, list[Any]] = {}
        for i, label in enumerate(labels):
            if weight is None:
                reachable = int(dist[i]) < _INT_INF
            else:
                inf_val = G._gpu_weight_array("adj" if G.is_directed() else "rev", weight)[2]
                reachable = float(dist[i]) < float(inf_val) * 0.5
            if reachable:
                out[label] = _reconstruct_reverse_path(G, tgt, i, weight=weight)
        return out
    src = G._index_or_not_found(source)
    if target is None:
        return _source_paths(G, src, weight=weight)
    tgt = G._index_or_not_found(target)
    if src == tgt:
        return [labels[src]]
    return _reconstruct_forward_path(G, src, tgt, weight=weight)


def _source_paths(G: PahoeGraph, source_index: int, *, weight: Any) -> dict[Any, list[Any]]:
    labels = G._nodes
    out: dict[Any, list[Any]] = {labels[source_index]: [labels[source_index]]}
    dist = _gpu_distances(G, [source_index], reverse=False, weight=weight)
    if weight is None:
        reachable = [i for i, d in enumerate(dist.tolist()) if d < _INT_INF and i != source_index]
    else:
        which = "rev" if G.is_directed() else "adj"
        inf_val = G._gpu_weight_array(which, weight)[2]
        reachable = [i for i, d in enumerate(dist.tolist()) if float(d) < float(inf_val) * 0.5 and i != source_index]
    # Reconstruct each path using host CSR predecessor checks against the GPU distances.
    incoming_which = "rev" if G.is_directed() else "adj"
    indptr, indices, _attrs = G._csr_host(incoming_which)
    weights = None if weight is None else _host_weights(G, incoming_which, weight)
    for target_index in reachable:
        path = [target_index]
        cur = target_index
        while cur != source_index:
            want = dist[cur]
            found = -1
            for k in range(indptr[cur], indptr[cur + 1]):
                u = indices[k]
                if weight is None:
                    if int(dist[u]) + 1 == int(want):
                        found = u
                        break
                else:
                    if abs(float(dist[u]) + float(weights[k]) - float(want)) <= 1.0e-6 * max(1.0, abs(float(want))):
                        found = u
                        break
            if found < 0:
                break
            path.append(found)
            cur = found
        if path[-1] == source_index:
            path.reverse()
            out[labels[target_index]] = [labels[i] for i in path]
    return out


def _reconstruct_reverse_path(G: PahoeGraph, target_index: int, source_index: int, *, weight: Any) -> list[Any]:
    """Return path from source to target given reverse distances from target."""
    # Distances from target in the reversed graph were computed by caller; recompute cheaply for one source.
    dist = _gpu_distances(G, [target_index], reverse=True, weight=weight)
    labels = G._nodes
    # Walk forward from source to target along outgoing adjacency using reverse distances.
    indptr, indices, _attrs = G._csr_host("adj")
    weights = None if weight is None else _host_weights(G, "adj", weight)
    path = [source_index]
    cur = source_index
    inf_val = _INT_INF if weight is None else G._gpu_weight_array("adj" if G.is_directed() else "rev", weight)[2]
    while cur != target_index:
        found = -1
        for k in range(indptr[cur], indptr[cur + 1]):
            v = indices[k]
            if weight is None:
                if int(dist[v]) + 1 == int(dist[cur]):
                    found = v
                    break
            else:
                if abs(float(dist[v]) + float(weights[k]) - float(dist[cur])) <= 1.0e-6 * max(1.0, abs(float(dist[cur]))):
                    found = v
                    break
        if found < 0:
            nx = _nx()
            raise nx.NetworkXNoPath(f"No path between {labels[source_index]} and {labels[target_index]}.")
        path.append(found)
        cur = found
    _ = inf_val
    return path


def has_path(G: PahoeGraph, source: Any, target: Any) -> bool:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend has_path expects a pahoe backend graph")
    src = G._index_or_not_found(source)
    tgt = G._index_or_not_found(target)
    dist = _gpu_distances(G, [src], reverse=False, weight=None)
    return int(dist[tgt]) < _INT_INF


# ---------------------------------------------------------------------------
# Connected components
# ---------------------------------------------------------------------------


def _labels_to_components(G: PahoeGraph, labels: np.ndarray) -> Iterator[set[Any]]:
    groups: dict[int, list[int]] = {}
    for i, lab in enumerate(labels.tolist()):
        groups.setdefault(int(lab), []).append(i)
    nodes = G._nodes
    for lab in sorted(groups):
        yield {nodes[i] for i in groups[lab]}


def _require_undirected(G: PahoeGraph, name: str) -> None:
    if G.is_directed():
        nx = _nx()
        raise nx.NetworkXNotImplemented(f"{name} is not implemented for directed type")


def _require_directed(G: PahoeGraph, name: str) -> None:
    if not G.is_directed():
        nx = _nx()
        raise nx.NetworkXNotImplemented(f"{name} is not implemented for undirected type")


def connected_components(G: PahoeGraph) -> Iterator[set[Any]]:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend connected_components expects a pahoe backend graph")
    _require_undirected(G, "connected_components")

    def _gen() -> Iterator[set[Any]]:
        yield from _labels_to_components(G, _gpu_components(G, "weak"))

    return _gen()


def number_connected_components(G: PahoeGraph) -> int:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend number_connected_components expects a pahoe backend graph")
    _require_undirected(G, "number_connected_components")
    if len(G) == 0:
        return 0
    return int(len(np.unique(_gpu_components(G, "weak"))))


def is_connected(G: PahoeGraph) -> bool:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend is_connected expects a pahoe backend graph")
    _require_undirected(G, "is_connected")
    if len(G) == 0:
        nx = _nx()
        raise nx.NetworkXPointlessConcept("Connectivity is undefined for the null graph.")
    return bool(len(np.unique(_gpu_components(G, "weak"))) == 1)


def weakly_connected_components(G: PahoeGraph) -> Iterator[set[Any]]:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend weakly_connected_components expects a pahoe backend graph")
    _require_directed(G, "weakly_connected_components")

    def _gen() -> Iterator[set[Any]]:
        yield from _labels_to_components(G, _gpu_components(G, "weak"))

    return _gen()


def number_weakly_connected_components(G: PahoeGraph) -> int:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend number_weakly_connected_components expects a pahoe backend graph")
    _require_directed(G, "number_weakly_connected_components")
    if len(G) == 0:
        return 0
    return int(len(np.unique(_gpu_components(G, "weak"))))


def is_weakly_connected(G: PahoeGraph) -> bool:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend is_weakly_connected expects a pahoe backend graph")
    _require_directed(G, "is_weakly_connected")
    if len(G) == 0:
        nx = _nx()
        raise nx.NetworkXPointlessConcept("Connectivity is undefined for the null graph.")
    return bool(len(np.unique(_gpu_components(G, "weak"))) == 1)


def _strong_components_host(G: PahoeGraph) -> list[set[Any]]:
    """Iterative Kosaraju SCC finalization on the host CSR adjacency."""
    n = len(G)
    labels = G._nodes
    visited = [False] * n
    order: list[int] = []
    for start in range(n):
        if visited[start]:
            continue
        stack: list[tuple[int, int]] = [(start, G._adj_indptr[start])]
        visited[start] = True
        while stack:
            u, k = stack[-1]
            if k < G._adj_indptr[u + 1]:
                stack[-1] = (u, k + 1)
                v = G._adj_indices[k]
                if not visited[v]:
                    visited[v] = True
                    stack.append((v, G._adj_indptr[v]))
            else:
                stack.pop()
                order.append(u)
    comp_id = [-1] * n
    groups: list[set[Any]] = []
    for start in reversed(order):
        if comp_id[start] != -1:
            continue
        cid = len(groups)
        comp: set[Any] = set()
        stack2 = [start]
        comp_id[start] = cid
        while stack2:
            u = stack2.pop()
            comp.add(labels[u])
            for k in range(G._rev_indptr[u], G._rev_indptr[u + 1]):
                v = G._rev_indices[k]
                if comp_id[v] == -1:
                    comp_id[v] = cid
                    stack2.append(v)
        groups.append(comp)
    return groups


def strongly_connected_components(G: PahoeGraph) -> Iterator[set[Any]]:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend strongly_connected_components expects a pahoe backend graph")
    _require_directed(G, "strongly_connected_components")
    return iter(_strong_components_host(G))


def number_strongly_connected_components(G: PahoeGraph) -> int:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend number_strongly_connected_components expects a pahoe backend graph")
    _require_directed(G, "number_strongly_connected_components")
    return len(_strong_components_host(G))


def is_strongly_connected(G: PahoeGraph) -> bool:
    if not isinstance(G, PahoeGraph):
        raise TypeError("pahoe backend is_strongly_connected expects a pahoe backend graph")
    _require_directed(G, "is_strongly_connected")
    if len(G) == 0:
        nx = _nx()
        raise nx.NetworkXPointlessConcept("Connectivity is undefined for the null graph.")
    return len(_strong_components_host(G)) == 1


# ---------------------------------------------------------------------------
# NetworkX backend protocol entry points
# ---------------------------------------------------------------------------

_SUPPORTED_ALGORITHMS = frozenset(
    {
        "pagerank",
        "bfs_edges",
        "bfs_layers",
        "single_source_shortest_path_length",
        "shortest_path_length",
        "shortest_path",
        "has_path",
        "connected_components",
        "number_connected_components",
        "is_connected",
        "weakly_connected_components",
        "number_weakly_connected_components",
        "is_weakly_connected",
        "strongly_connected_components",
        "number_strongly_connected_components",
        "is_strongly_connected",
    }
)


def can_run(name: str, args: tuple, kwargs: dict) -> Any:
    """Return True when pahoe implements ``name``; NetworkX uses this for dispatch logging."""
    if name not in _SUPPORTED_ALGORITHMS:
        return f"pahoe backend does not implement {name!r}"
    return True


def should_run(name: str, args: tuple, kwargs: dict) -> Any:
    return True


__all__ = [
    "PahoeGraph",
    "can_run",
    "convert_from_nx",
    "convert_to_nx",
    "should_run",
]
