"""laspy plugin: LAS point-cloud I/O with GPU coordinate math on pahoe.Array.

Stepping in for: CPU NumPy point-attribute loops after ``laspy.read()``. laspy owns LAS/LAZ
headers, point formats, scaling/offsets, and file I/O; ``pahoe.Array`` computes the radial
distance from the cloud centroid on Vulkan and writes the normalized result back into the
point intensity field of a derived LAS file.

Requires optional laspy:
    pip install laspy

Run:
    python examples/integrations/numpy/laspy_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating any Vulkan resources.
    try:
        import laspy
    except ImportError as exc:
        raise SystemExit("laspy_example.py requires laspy: pip install laspy") from exc

    dev = pahoe.default_device()
    rng = np.random.default_rng(0)
    n = 2048

    # Synthetic LiDAR-like scan: scattered XY positions with a gentle undulating terrain height.
    x = rng.uniform(-40.0, 40.0, size=n).astype(np.float32)
    y = rng.uniform(-25.0, 25.0, size=n).astype(np.float32)
    z = (
        8.0 * np.sin(x / 12.0) + 4.0 * np.cos(y / 9.0) + rng.normal(0.0, 0.2, size=n)
    ).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "scan.las"
        dst_path = Path(td) / "scan_radial.las"

        las = laspy.create(point_format=3, file_version="1.2")
        las.header.scales = np.array([0.001, 0.001, 0.001])
        las.header.offsets = np.array([0.0, 0.0, 0.0])
        las.x = x
        las.y = y
        las.z = z
        las.intensity = np.linspace(100, 60000, n, dtype=np.uint16)
        las.classification = np.where(x >= 0.0, 2, 1).astype(np.uint8)
        las.write(src_path)

        src = laspy.read(src_path)
        assert src.header.point_count == n
        assert src.header.point_format.id == 3
        x_np = np.asarray(src.x, dtype=np.float32)
        y_np = np.asarray(src.y, dtype=np.float32)

        # GPU radial distance from the cloud centroid.
        cx, cy = np.float32(x_np.mean()), np.float32(y_np.mean())
        x_gpu = pahoe.asarray(x_np, device=dev)
        y_gpu = pahoe.asarray(y_np, device=dev)
        dx = x_gpu - cx
        dy = y_gpu - cy
        radial_gpu = pahoe.sqrt(dx * dx + dy * dy)
        radial = radial_gpu.to_numpy()

        ref = np.hypot(x_np - cx, y_np - cy).astype(np.float32)
        np.testing.assert_allclose(radial, ref, rtol=1e-5, atol=1e-5)
        assert radial.dtype == np.float32 and radial.shape == (n,)

        # Copy the point record/header metadata and replace intensity with normalized radial score.
        out = laspy.create(point_format=src.header.point_format, file_version=src.header.version)
        out.header.scales = src.header.scales
        out.header.offsets = src.header.offsets
        out.points = src.points.copy()
        score = np.rint(radial / np.float32(radial.max()) * np.float32(65535.0))
        out.intensity = score.astype(np.uint16)
        out.write(dst_path)

        back = laspy.read(dst_path)
        assert back.header.point_count == n
        np.testing.assert_array_equal(np.asarray(back.intensity), score.astype(np.uint16))
        np.testing.assert_allclose(np.asarray(back.x), np.asarray(src.x), rtol=0, atol=2e-3)
        np.testing.assert_array_equal(np.asarray(back.classification), np.asarray(src.classification))

    print("laspy_example.py OK")


if __name__ == "__main__":
    main()
