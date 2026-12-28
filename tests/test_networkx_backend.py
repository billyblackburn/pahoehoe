"""NetworkX backend plugin protocol tests (``backend="pahoe"``)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan

nx = pytest.importorskip("networkx")

from networkx.algorithms.link_analysis.pagerank_alg import _pagerank_python  # noqa: E402
from pahoe import networkx_backend as pnx  # noqa: E402


def _backend_available() -> bool:
    try:
        return "pahoe" in nx.utils.backends.backends
    except Exception:
        return False


@pytest.fixture(autouse=True)
def _require_backend_registered():
    if not _backend_available():
        pytest.skip("pahoe networkx backend entry point is not installed (run `pixi run install-editable`)")
    nx.config.warnings_to_ignore.add("cache")


def _ref_pagerank(G, **kwargs):
    return _pagerank_python(G, **kwargs)


def test_backend_discovery_and_lazy_import():
    assert _backend_available()
    assert "pahoe" in nx.utils.backends.backend_info
    code = (
        "import sys, networkx as nx\n"
        "assert 'pahoe' not in sys.modules, 'importing networkx eagerly imported pahoe'\n"
        "assert 'pahoe' in nx.utils.backends.backends\n"
        "pr = nx.pagerank(nx.path_graph(4), backend='pahoe')\n"
        "assert len(pr) == 4\n"
        "assert 'pahoe.networkx_backend' in sys.modules\n"
        "print('lazy-backend-ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "lazy-backend-ok" in proc.stdout


def test_pagerank_parity_and_dispatch():
    G = nx.path_graph(6)
    H = nx.DiGraph()
    H.add_weighted_edges_from(
        [(0, 1, 1.0), (1, 2, 2.0), (2, 0, 1.0), (2, 3, 1.0), (3, 4, 3.0), (4, 5, 0.5), (5, 3, 2.0)]
    )
    with pahoe.use_device(0) as dev:
        dev.reset_stats()
        got = nx.pagerank(H, alpha=0.9, backend="pahoe")
        assert dev.stats().dispatches > 0
        ref = _ref_pagerank(H, alpha=0.9)
        assert set(got) == set(ref)
        for k in ref:
            assert got[k] == pytest.approx(ref[k], rel=1e-10, abs=1e-10)

        # Undirected, unweighted, personalization/dangling/nstart variants.
        ref = _ref_pagerank(G, weight=None)
        got = nx.pagerank(G, weight=None, backend="pahoe")
        for k in ref:
            assert got[k] == pytest.approx(ref[k], rel=1e-10, abs=1e-10)
        ref = _ref_pagerank(
            H,
            alpha=0.8,
            personalization={0: 1.0, 1: 2.0},
            dangling={2: 1.0, 4: 3.0},
            nstart={i: float(i + 1) for i in H},
        )
        got = nx.pagerank(
            H,
            alpha=0.8,
            personalization={0: 1.0, 1: 2.0},
            dangling={2: 1.0, 4: 3.0},
            nstart={i: float(i + 1) for i in H},
            backend="pahoe",
        )
        for k in ref:
            assert got[k] == pytest.approx(ref[k], rel=1e-10, abs=1e-10)

        # Positive displacement graph + isolated nodes.
        D = nx.DiGraph()
        D.add_nodes_from(range(4))
        D.add_edge(0, 1)
        got = nx.pagerank(D, backend="pahoe")
        ref = _ref_pagerank(D)
        for k in ref:
            assert got[k] == pytest.approx(ref[k], rel=1e-10, abs=1e-10)

        # Empty graph / no-edge graph and convergence failure.
        assert nx.pagerank(nx.Graph(), backend="pahoe") == {}
        empty_edges = nx.empty_graph(3)
        got = nx.pagerank(empty_edges, backend="pahoe")
        for k in range(3):
            assert got[k] == pytest.approx(1.0 / 3.0)
        with pytest.raises(nx.PowerIterationFailedConvergence):
            nx.pagerank(G, max_iter=1, tol=1e-15, backend="pahoe")

        # Automatic dispatch through nx.config.backend_priority (no backend= kwarg).
        G2 = nx.path_graph(4)
        with nx.config.backend_priority(algos=["pahoe"]):
            got = nx.pagerank(G2)
        ref = _ref_pagerank(G2)
        for k in ref:
            assert got[k] == pytest.approx(ref[k], rel=1e-10, abs=1e-10)


def test_bfs_edges_layers_and_variants():
    G = nx.Graph([(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)])
    D = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (0, 4)])
    with pahoe.use_device(0) as dev:
        dev.reset_stats()
        assert list(nx.bfs_edges(G, 1, backend="pahoe")) == list(nx.bfs_edges(G, 1))
        assert dev.stats().dispatches > 0
        assert list(nx.bfs_edges(G, 1, depth_limit=1, backend="pahoe")) == list(
            nx.bfs_edges(G, 1, depth_limit=1)
        )
        assert list(nx.bfs_edges(D, 4, reverse=True, backend="pahoe")) == list(
            nx.bfs_edges(D, 4, reverse=True)
        )
        assert list(nx.bfs_edges(D, 0, backend="pahoe")) == list(nx.bfs_edges(D, 0))
        def sorter(it):
            return sorted(it, reverse=True)

        S = nx.Graph([(0, 1), (0, 2), (0, 3), (1, 4)])
        assert list(nx.bfs_edges(S, 0, sort_neighbors=sorter, backend="pahoe")) == list(
            nx.bfs_edges(S, 0, sort_neighbors=sorter)
        )
        assert list(nx.bfs_layers(G, [1, 6], backend="pahoe")) == list(nx.bfs_layers(G, [1, 6]))
        assert list(nx.bfs_layers(G, 1, backend="pahoe")) == list(nx.bfs_layers(G, 1))
        assert list(nx.bfs_layers(D, 0, backend="pahoe")) == list(nx.bfs_layers(D, 0))
        assert list(nx.bfs_layers(nx.Graph(), [], backend="pahoe")) == []
        single = nx.Graph()
        single.add_node("a")
        assert list(nx.bfs_layers(single, "a", backend="pahoe")) == [["a"]]
        with pytest.raises(nx.NetworkXError):
            list(nx.bfs_edges(G, 99, backend="pahoe"))
        with pytest.raises(nx.NetworkXError):
            list(nx.bfs_layers(G, [99], backend="pahoe"))


def test_shortest_paths_unweighted_and_weighted():
    H = nx.Graph([(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)])
    D = nx.DiGraph()
    D.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 2.0), (2, 0, 1.0), (2, 3, 1.0), (3, 4, 3.0)])
    with pahoe.use_device(0) as dev:
        dev.reset_stats()
        got = nx.single_source_shortest_path_length(H, 1, backend="pahoe")
        assert got == nx.single_source_shortest_path_length(H, 1)
        assert dev.stats().dispatches > 0
        assert nx.single_source_shortest_path_length(H, 1, cutoff=1, backend="pahoe") == {
            0: 1,
            1: 0,
            3: 1,
            4: 1,
        }
        assert nx.shortest_path_length(H, source=1, target=6, backend="pahoe") == nx.shortest_path_length(
            H, source=1, target=6
        )
        assert nx.shortest_path_length(H, source=1, backend="pahoe") == nx.shortest_path_length(H, source=1)
        assert nx.shortest_path_length(H, target=6, backend="pahoe") == nx.shortest_path_length(H, target=6)
        all_pairs = dict(nx.shortest_path_length(H, backend="pahoe"))
        assert all_pairs == dict(nx.shortest_path_length(H))

        assert nx.shortest_path(H, 1, 6, backend="pahoe") == nx.shortest_path(H, 1, 6)
        assert nx.shortest_path(H, source=1, backend="pahoe") == nx.shortest_path(H, source=1)
        assert nx.shortest_path(H, target=6, backend="pahoe") == nx.shortest_path(H, target=6)
        assert dict(nx.shortest_path(H, backend="pahoe")) == dict(nx.shortest_path(H))
        assert nx.has_path(H, 1, 6, backend="pahoe") is True
        Gdisc = nx.Graph([(0, 1), (2, 3)])
        assert nx.has_path(Gdisc, 0, 3, backend="pahoe") is False
        with pytest.raises(nx.NodeNotFound):
            nx.shortest_path(H, 99, 6, backend="pahoe")
        with pytest.raises(nx.NetworkXNoPath):
            nx.shortest_path(Gdisc, 0, 3, backend="pahoe")
        with pytest.raises(nx.NetworkXNoPath):
            nx.shortest_path_length(Gdisc, 0, 3, backend="pahoe")

        # Directed weighted paths, including target-only and reversed paths.
        assert nx.shortest_path_length(D, source=0, weight="weight", backend="pahoe") == nx.shortest_path_length(
            D, source=0, weight="weight"
        )
        assert nx.shortest_path_length(D, target=4, weight="weight", backend="pahoe") == nx.shortest_path_length(
            D, target=4, weight="weight"
        )
        assert nx.shortest_path(D, 0, 4, weight="weight", backend="pahoe") == nx.shortest_path(
            D, 0, 4, weight="weight"
        )
        assert nx.shortest_path(D, target=4, weight="weight", backend="pahoe") == nx.shortest_path(
            D, target=4, weight="weight"
        )
        assert dict(nx.shortest_path(D, source=0, weight="weight", backend="pahoe")) == dict(
            nx.shortest_path(D, source=0, weight="weight")
        )
        # Missing weight attributes default to 1.0 (NetworkX semantics).
        missing = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
        missing.add_edge(0, 1, cost=5.0)
        missing.add_edge(1, 2, cost=1.0)
        missing.add_edge(0, 2, cost=10.0)
        got = nx.shortest_path_length(missing, source=0, weight="cost", backend="pahoe")
        ref = nx.shortest_path_length(missing, source=0, weight="cost")
        assert got == pytest.approx(ref)
        callable_got = nx.shortest_path_length(
            missing, source=0, weight=lambda u, v, d: float(d.get("cost", 1.0)), backend="pahoe"
        )
        ref2 = nx.shortest_path_length(
            missing, source=0, weight=lambda u, v, d: float(d.get("cost", 1.0))
        )
        assert callable_got == pytest.approx(ref2)
        with pytest.raises(ValueError, match="method not supported"):
            nx.shortest_path_length(D, source=0, method="bogus", backend="pahoe")


def test_connected_weak_and_strong_components():
    G = nx.Graph([(0, 1), (2, 3), (4, 4), (10, 11)])
    G.add_node(99)
    D = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (5, 4), (6, 5)])
    with pahoe.use_device(0) as dev:
        dev.reset_stats()
        assert list(nx.connected_components(G, backend="pahoe")) == list(nx.connected_components(G))
        assert dev.stats().dispatches > 0
        assert nx.number_connected_components(G, backend="pahoe") == nx.number_connected_components(G)
        assert nx.is_connected(G, backend="pahoe") is False
        assert nx.is_connected(nx.path_graph(5), backend="pahoe") is True
        assert list(nx.connected_components(nx.Graph(), backend="pahoe")) == []
        assert nx.number_connected_components(nx.Graph(), backend="pahoe") == 0
        with pytest.raises(nx.NetworkXPointlessConcept):
            nx.is_connected(nx.Graph(), backend="pahoe")
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.connected_components(D, backend="pahoe")

        assert sorted(map(sorted, nx.weakly_connected_components(D, backend="pahoe"))) == sorted(
            map(sorted, nx.weakly_connected_components(D))
        )
        assert nx.number_weakly_connected_components(D, backend="pahoe") == nx.number_weakly_connected_components(D)
        assert nx.is_weakly_connected(D, backend="pahoe") == nx.is_weakly_connected(D) is True
        assert nx.is_weakly_connected(nx.DiGraph([(0, 1), (1, 2)]), backend="pahoe") is True
        assert nx.is_weakly_connected(nx.DiGraph([(0, 1), (2, 3)]), backend="pahoe") is False
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.weakly_connected_components(G, backend="pahoe")

        assert sorted(map(sorted, nx.strongly_connected_components(D, backend="pahoe"))) == sorted(
            map(sorted, nx.strongly_connected_components(D))
        )
        assert nx.number_strongly_connected_components(D, backend="pahoe") == nx.number_strongly_connected_components(
            D
        )
        assert nx.is_strongly_connected(D, backend="pahoe") == nx.is_strongly_connected(D)
        assert nx.is_strongly_connected(nx.DiGraph([(0, 1), (1, 0)]), backend="pahoe") is True
        with pytest.raises(nx.NetworkXNotImplemented):
            nx.strongly_connected_components(G, backend="pahoe")


def test_backend_graph_conversion_and_attributes():
    G = nx.Graph()
    G.graph["title"] = "demo"
    G.add_node("a", color="red", weight=2)
    G.add_node("b", color="blue")
    G.add_edge("a", "b", weight=3.5, label="ab")
    backend = pnx.convert_from_nx(
        G,
        edge_attrs={"weight": 1},
        node_attrs={"color": None},
        preserve_edge_attrs=False,
        preserve_node_attrs=False,
        preserve_graph_attrs=False,
        name="test",
        graph_name="G",
    )
    assert isinstance(backend, pnx.PahoeGraph)
    assert backend.__networkx_backend__ == "pahoe"
    assert len(backend) == 2 and "a" in backend and list(backend) == ["a", "b"]
    roundtrip = pnx.convert_to_nx(backend, name="test")
    assert set(roundtrip.nodes) == {"a", "b"}
    assert roundtrip.nodes["a"]["color"] == "red"
    assert "weight" not in roundtrip.nodes["a"]
    assert roundtrip.edges["a", "b"]["weight"] == 3.5
    assert "label" not in roundtrip.edges["a", "b"]
    assert roundtrip.graph == {}

    full = pnx.convert_from_nx(
        G,
        edge_attrs=None,
        node_attrs=None,
        preserve_edge_attrs=True,
        preserve_node_attrs=True,
        preserve_graph_attrs=True,
        name="test",
        graph_name="G",
    )
    roundtrip2 = pnx.convert_to_nx(full)
    assert roundtrip2.nodes["a"] == G.nodes["a"]
    assert roundtrip2.edges["a", "b"] == G.edges["a", "b"]
    assert roundtrip2.graph == G.graph

    D = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    Dbackend = pnx.convert_from_nx(D)
    assert Dbackend.is_directed()
    assert set(pnx.convert_to_nx(Dbackend).edges) == set(D.edges)
    assert pnx.convert_to_nx("not-a-backend-graph") == "not-a-backend-graph"

    with pytest.raises(TypeError, match="MultiGraph"):
        nx.pagerank(nx.MultiGraph([(0, 1)]), backend="pahoe")


def test_undirected_and_empty_graph_kernels_use_gpu():
    # Ensure repeated calls work across scoped devices and empty/singleton graphs don't dispatch.
    G = nx.path_graph(4)
    with pahoe.use_device(0) as dev:
        pr = nx.pagerank(G, backend="pahoe")
        assert np.allclose(list(pr.values()), list(nx.pagerank(nx.path_graph(4), backend="pahoe").values()))
        assert dev.stats().dispatches > 0
    with pahoe.use_device(0) as dev2:
        assert list(nx.bfs_edges(G, 0, backend="pahoe")) == [(0, 1), (1, 2), (2, 3)]
        assert dev2.stats().dispatches > 0
    with pahoe.use_device(0) as dev3:
        assert list(nx.connected_components(nx.Graph(), backend="pahoe")) == []
        assert nx.number_connected_components(nx.Graph(), backend="pahoe") == 0
        assert dev3.stats().dispatches == 0
