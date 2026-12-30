"""NetworkX backend plugin: Vulkan PageRank, BFS, shortest paths, and components.

Stepping in for: NetworkX's pure-Python / SciPy graph algorithms. The NetworkX
dispatcher (``backend="pahoe"`` or ``nx.config.backend_priority.algos = ["pahoe"]``)
converts ``nx.Graph`` / ``nx.DiGraph`` into a compact CSR backend graph; traversal
and PageRank kernels then run on the Vulkan device via pahoehoe + Slang. Graph
construction, NetworkX dispatch, and return-type shaping stay in NetworkX.

Requires the optional ``networkx`` package (``pip install networkx``); pahoehoe
itself keeps only ``numpy`` as a required dependency.
"""

from __future__ import annotations

import warnings

import networkx as nx
import pahoe
from networkx.algorithms.link_analysis.pagerank_alg import _pagerank_python
from pahoe import networkx_backend  # noqa: F401  (entry point is installed with pahoehoe)


def main() -> None:
    warnings.filterwarnings("ignore", message="Note: conversions to backend graphs")
    nx.config.warnings_to_ignore.add("cache")

    G = nx.karate_club_graph()
    D = nx.gnp_random_graph(80, 0.06, seed=7, directed=True)
    for u, v in D.edges():
        D[u][v]["weight"] = float(1 + (u + v) % 3)

    with pahoe.use_device(0) as dev:
        dev.reset_stats()

        pr = nx.pagerank(G, backend="pahoe")
        pr_ref = _pagerank_python(G)
        max_diff = max(abs(pr[n] - pr_ref[n]) for n in G)
        assert max_diff < 1e-10
        assert abs(sum(pr.values()) - 1.0) < 1e-9

        assert list(nx.bfs_edges(G, 0, backend="pahoe")) == list(nx.bfs_edges(G, 0))
        layers = list(nx.bfs_layers(G, [0, 33], backend="pahoe"))
        assert layers == list(nx.bfs_layers(G, [0, 33]))

        target = 33
        length = nx.shortest_path_length(G, source=0, target=target, backend="pahoe")
        path = nx.shortest_path(G, source=0, target=target, backend="pahoe")
        assert length == nx.shortest_path_length(G, source=0, target=target)
        assert len(path) == length + 1

        comps = list(nx.connected_components(G, backend="pahoe"))
        assert comps == list(nx.connected_components(G))

        weighted = nx.shortest_path_length(D, source=0, weight="weight", backend="pahoe")
        weighted_ref = nx.shortest_path_length(D, source=0, weight="weight")
        assert weighted.keys() == weighted_ref.keys()
        for node, value in weighted_ref.items():
            assert abs(weighted[node] - value) < 1e-5

        weak = sorted(map(sorted, nx.weakly_connected_components(D, backend="pahoe")))
        assert weak == sorted(map(sorted, nx.weakly_connected_components(D)))
        strong = sorted(map(sorted, nx.strongly_connected_components(D, backend="pahoe")))
        assert strong == sorted(map(sorted, nx.strongly_connected_components(D)))

        dispatches = dev.stats().dispatches
        assert dispatches > 0

    print(
        f"networkx pahoe backend OK: pagerank max_diff={max_diff:.2e}, "
        f"components={len(comps)}, path_len={length}, weak={len(weak)}, strong={len(strong)}, "
        f"gpu_dispatches={dispatches}"
    )


if __name__ == "__main__":
    main()
