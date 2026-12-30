"""PyVista plugin: GPU height-field math + headless offscreen rendering.

Stepping in for: CPU NumPy surface-height computation before constructing a PyVista mesh.
PyVista/VTK owns StructuredGrid construction, point-data attachment, colormapping, camera,
headless offscreen rendering, and PNG screenshot output; ``pahoe.Array`` computes the
radial-basis/Gaussian height field on Vulkan.

Requires optional PyVista (`pip install pyvista`).

Run:
    python examples/integrations/numpy/pyvista_example.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pahoe


def main() -> None:
    # Select headless/offscreen rendering before PyVista/VTK initializes its render window.
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")

    # Check the optional dependency before allocating any Vulkan resources.
    try:
        import pyvista as pv
    except ImportError as exc:
        raise SystemExit("pyvista_example.py requires PyVista: pip install pyvista") from exc

    dev = pahoe.default_device()
    n = 80
    coords = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)

    # GPU height field: Gaussian radial basis modulated by a cosine wave.
    x_gpu = pahoe.asarray(xx, device=dev)
    y_gpu = pahoe.asarray(yy, device=dev)
    z_gpu = pahoe.exp(-3.0 * (x_gpu * x_gpu + y_gpu * y_gpu)) * pahoe.cos(
        np.float32(2.0 * np.pi) * x_gpu
    )
    z = z_gpu.to_numpy()

    expected = np.exp(-3.0 * (xx * xx + yy * yy)) * np.cos(2.0 * np.pi * xx)
    np.testing.assert_allclose(z, expected, rtol=1e-5, atol=1e-5)
    assert z.dtype == np.float32 and z.shape == (n, n)

    # PyVista owns the StructuredGrid and point-data ordering.
    grid = pv.StructuredGrid(xx, yy, z)
    assert grid.n_points == n * n and grid.n_cells == (n - 1) * (n - 1)
    grid.point_data["height"] = z.ravel(order="F")
    np.testing.assert_allclose(grid["height"], z.ravel(order="F"))

    # Verify headless offscreen render and PNG export (no display/X server required).
    pv.OFF_SCREEN = True
    with tempfile.TemporaryDirectory() as td:
        png_path = Path(td) / "surface.png"
        plotter = pv.Plotter(off_screen=True, window_size=(320, 240))
        plotter.add_mesh(grid, scalars="height", cmap="viridis", show_scalar_bar=False)
        plotter.camera_position = "iso"
        plotter.background_color = "white"
        image = plotter.screenshot(str(png_path))
        plotter.close()

        assert image.shape == (240, 320, 3) and image.dtype == np.uint8
        assert int(image.max()) > int(image.min()), "offscreen render produced a blank image"
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert png_path.stat().st_size > 1000

    print(f"pyvista_example.py OK (offscreen, points={grid.n_points})")


if __name__ == "__main__":
    main()
