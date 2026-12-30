"""py-pde plugin: periodic diffusion parity check between py-pde and pahoe.Array.

Stepping in for: a fixed-grid explicit finite-difference diffusion inner loop. py-pde owns
the PDE model (``CartesianGrid``, ``ScalarField``, ``DiffusionPDE``), boundary conditions,
and reference time stepping; ``pahoe.Array`` runs the identical periodic 5-point Laplacian
and forward-Euler update on Vulkan, and the final fields are checked for parity.

Requires optional py-pde:
    pip install py-pde

Run:
    python examples/integrations/array_api/pypde_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating any Vulkan resources.
    try:
        import pde
    except ImportError as exc:
        raise SystemExit("pypde_example.py requires py-pde: pip install py-pde") from exc

    dev = pahoe.default_device()

    # Periodic 2-D grid and Gaussian initial concentration field.
    n = 64
    diffusivity = 0.1
    dt = 0.0005
    t_end = 0.02
    grid = pde.CartesianGrid([[0.0, 1.0], [0.0, 1.0]], [n, n], periodic=True)
    x, y = np.meshgrid(grid.axes_coords[0], grid.axes_coords[1], indexing="xy")
    initial = np.exp(-80.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)).astype(np.float64)
    field = pde.ScalarField(grid, data=initial, dtype=np.float64)

    # py-pde owns the PDE definition and reference solve.
    equation = pde.DiffusionPDE(diffusivity=diffusivity)
    reference = equation.solve(
        field,
        t_range=t_end,
        dt=dt,
        solver="euler",
        backend="numpy",
        tracker=None,
    )
    ref = np.asarray(reference.data, dtype=np.float64)

    # Same explicit Euler update on Vulkan: periodic 5-point Laplacian + step.
    dx = float(grid.axes_coords[0][1] - grid.axes_coords[0][0])
    n_steps = int(round(t_end / dt))
    factor = np.float32(diffusivity * dt / (dx * dx))
    u = pahoe.asarray(initial.astype(np.float32), device=dev)
    for _ in range(n_steps):
        laplace = (
            pahoe.roll(u, 1, axis=0)
            + pahoe.roll(u, -1, axis=0)
            + pahoe.roll(u, 1, axis=1)
            + pahoe.roll(u, -1, axis=1)
            - 4.0 * u
        )
        u = u + factor * laplace
    gpu = u.to_numpy()

    assert gpu.shape == ref.shape and gpu.dtype == np.float32
    max_abs = float(np.max(np.abs(gpu - ref.astype(np.float32))))
    assert max_abs < 1e-5, f"GPU diffusion differs from py-pde by {max_abs:.3e}"
    np.testing.assert_allclose(gpu, ref, rtol=1e-4, atol=1e-5)
    print(f"pypde_example.py OK (steps={n_steps}, max_abs={max_abs:.2e})")


if __name__ == "__main__":
    main()
