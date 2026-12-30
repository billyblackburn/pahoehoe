"""trimesh plugin: GPU vertex math on a mesh with trimesh topology and I/O.

Stepping in for: CPU NumPy vertex-coordinate transforms before rebuilding a ``Trimesh``.
trimesh owns mesh topology, face indexing, watertightness checks, centroids, and PLY/STL
export/import; ``pahoe.Array`` computes radial normalization of every vertex on Vulkan.

Requires optional trimesh:
    pip install trimesh

Run:
    python examples/integrations/numpy/trimesh_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating any Vulkan resources.
    try:
        import trimesh
    except ImportError as exc:
        raise SystemExit("trimesh_example.py requires trimesh: pip install trimesh") from exc

    dev = pahoe.default_device()

    # Icosphere with radius 2.5; GPU will project all vertices back onto the unit sphere.
    radius = 2.5
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    center = np.asarray(mesh.centroid, dtype=np.float32)
    cx, cy, cz = np.float32(center[0]), np.float32(center[1]), np.float32(center[2])

    vx = pahoe.asarray(vertices[:, 0], device=dev)
    vy = pahoe.asarray(vertices[:, 1], device=dev)
    vz = pahoe.asarray(vertices[:, 2], device=dev)
    dx = vx - cx
    dy = vy - cy
    dz = vz - cz
    radii = pahoe.sqrt(dx * dx + dy * dy + dz * dz)
    unit = np.stack(
        [(dx / radii).to_numpy(), (dy / radii).to_numpy(), (dz / radii).to_numpy()], axis=1
    ).astype(np.float32)

    centered = vertices - center
    ref = centered / np.linalg.norm(centered, axis=1, keepdims=True)
    np.testing.assert_allclose(unit, ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1.0, rtol=1e-5, atol=1e-5)

    # Rebuild a trimesh mesh with GPU vertices and preserve topology/watertightness.
    normalized = trimesh.Trimesh(vertices=unit, faces=np.asarray(mesh.faces), process=False)
    assert normalized.is_watertight == mesh.is_watertight
    expected_area = float(mesh.area) / (radius * radius)
    np.testing.assert_allclose(normalized.area, expected_area, rtol=1e-5)

    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "unit_sphere.ply"
        normalized.export(out_path)
        assert out_path.exists() and out_path.stat().st_size > 0
        loaded = trimesh.load(out_path, process=False, force="mesh")
        assert len(loaded.vertices) == len(normalized.vertices)
        assert len(loaded.faces) == len(normalized.faces)
        np.testing.assert_allclose(loaded.area, normalized.area, rtol=1e-5)

    print(f"trimesh_example.py OK (vertices={len(unit)}, area={normalized.area:.4f})")


if __name__ == "__main__":
    main()
