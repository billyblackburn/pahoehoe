"""Reference 2D TMz Maxwell FDTD forward + adjoint kernel workload (Slang ``bwd_diff``).

This is an internal reference/benchmark for Slang ``bwd_diff`` kernels and SciPy bridge
tests; it is not intended to compete with dedicated photonics solvers (FDTDX, Tidy3D,
Meep, Ceviche). Exposes :func:`photonic_fdtd` so bridge tests can exercise adjoint
topology optimization without hand-packing buffers.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Optional, Tuple

import numpy as np
from pahoe.array import Array, asarray, default_device
from pahoe.array import copy as _array_copy
from pahoe.runtime import Buffer, Device

__all__ = ["PhotonicFDTD", "photonic_fdtd"]


def _slice_tuple(design_slice: Any) -> Tuple[Any, ...]:
    if isinstance(design_slice, tuple):
        return design_slice
    return (design_slice,)


class PhotonicFDTD:
    """2D TMz Yee-grid FDTD forward/adjoint problem on Vulkan/Slang.

    The forward pass solves the same stencils in ``shaders/domains/maxwell_fdtd_*.slang``;
    ``power_and_grad`` returns the time-averaged port intensity ``sum(mask * Ez^2) / win_len``
    and the derivative of ``-port_power`` w.r.t. the full permittivity grid (so it can be
    passed straight to :func:`pahoe.scipy_objective` / ``scipy.optimize.minimize``).
    """

    def __init__(
        self,
        shape: Tuple[int, int],
        *,
        pad: int = 6,
        steps: int = 48,
        win_start: int = 34,
        dt: float = 0.5,
        omega: float = 0.52,
        sigma2: float = 4.0,
        source: Tuple[int, int] = (9, 20),
        device: Optional[Device] = None,
    ) -> None:
        if not isinstance(shape, (tuple, list)) or len(shape) != 2:
            raise ValueError(f"shape must be (height, width), got {shape!r}")
        height, width = int(shape[0]), int(shape[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"shape dimensions must be positive, got {(height, width)}")
        pad = int(pad)
        if pad <= 0:
            raise ValueError(f"pad must be positive, got {pad}")
        steps = int(steps)
        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}")
        win_start = int(win_start)
        if win_start < 0 or win_start > steps:
            raise ValueError(f"win_start must be in [0, steps], got {win_start} for steps={steps}")
        src_x, src_y = int(source[0]), int(source[1])
        if not (0 <= src_x < width and 0 <= src_y < height):
            raise ValueError(f"source {(src_x, src_y)} is outside grid {(width, height)}")
        if sigma2 <= 0.0:
            raise ValueError(f"sigma2 must be positive, got {sigma2}")

        self.height = height
        self.width = width
        self.shape = (height, width)
        self.pad = pad
        self.steps = steps
        self.win_start = win_start
        self.win_len = steps - win_start + 1
        self.dt = float(dt)
        self.omega = float(omega)
        self.sigma2 = float(sigma2)
        self.source = (src_x, src_y)
        self.device = device or default_device()

        dev = self.device
        self.n = height * width
        self._grid2d = ((width + 15) // 16, (height + 15) // 16, 1)
        self._grid1d = ((self.n + 255) // 256, 1, 1)

        self._k_h = dev.cached_kernel(
            "domains/maxwell_fdtd_fwd.slang", entry="fdtd_h_fwd", num_buffers=6, push_bytes=32
        )
        self._k_e = dev.cached_kernel(
            "domains/maxwell_fdtd_fwd.slang", entry="fdtd_e_fwd", num_buffers=6, push_bytes=32
        )
        self._k_eb = dev.cached_kernel(
            "domains/maxwell_fdtd_bwd.slang", entry="fdtd_e_bwd", num_buffers=8, push_bytes=32
        )
        self._k_hb = dev.cached_kernel(
            "domains/maxwell_fdtd_bwd.slang", entry="fdtd_h_bwd", num_buffers=8, push_bytes=32
        )
        self._k_iadd = dev.cached_kernel(
            "domains/maxwell_fdtd_loss.slang",
            entry="fdtd_intensity_grad_add",
            num_buffers=4,
            push_bytes=16,
        )
        self._k_zero = dev.cached_kernel(
            "domains/maxwell_fdtd_loss.slang", entry="fdtd_zero_two", num_buffers=4, push_bytes=16
        )

        # Persistent FDTD state (buffers are overwritten every forward call).
        self._ez = [dev.buffer((height, width), np.float32) for _ in range(steps + 1)]
        self._hx = [dev.buffer((height, width), np.float32) for _ in range(steps + 1)]
        self._hy = [dev.buffer((height, width), np.float32) for _ in range(steps + 1)]
        self._g_ez = dev.buffer((height, width), np.float32)
        self._g_hx = dev.buffer((height, width), np.float32)
        self._g_hy = dev.buffer((height, width), np.float32)
        self._g_ez2 = dev.buffer((height, width), np.float32)
        self._g_hx2 = dev.buffer((height, width), np.float32)
        self._g_hy2 = dev.buffer((height, width), np.float32)
        self._g_eps = dev.buffer((height, width), np.float32)
        self._eps_buf = dev.buffer((height, width), np.float32)

        # Pre-pack push constants: source ramp for each step.
        self._pc_fwd = []
        for t in range(steps):
            ramp = min(1.0, (t + 1) / 8.0)
            amp = ramp * math.sin(self.omega * (t + 1))
            self._pc_fwd.append(
                struct.pack(
                    "<IIIIIfff",
                    width,
                    height,
                    pad,
                    src_x,
                    src_y,
                    self.dt,
                    amp,
                    self.sigma2,
                )
            )
        self._pc_bwd = struct.pack("<IIIIIfff", width, height, pad, 0, 0, self.dt, 0.0, 1.0)
        self._pc_zero = struct.pack("<Ifff", self.n, 0.0, 0.0, 0.0)
        self._default_loss_weight = -2.0 / float(self.win_len)
        self._cur_eps: Optional[Buffer] = None
        self._cur_pmask: Optional[Array] = None

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------

    def _prepare_eps(self, eps: Any) -> Buffer:
        if isinstance(eps, Buffer):
            return eps
        if isinstance(eps, Array):
            if eps.shape != self.shape:
                raise ValueError(f"eps shape {eps.shape} does not match grid shape {self.shape}")
            if eps.device is not self.device:
                raise ValueError("eps Array belongs to a different Device")
            if eps.dtype != np.dtype(np.float32):
                eps = asarray(eps, dtype=np.float32, device=self.device)
            return eps.contiguous().buffer
        arr = np.ascontiguousarray(np.asarray(eps, dtype=np.float32))
        if arr.shape != self.shape:
            raise ValueError(f"eps shape {arr.shape} does not match grid shape {self.shape}")
        self._eps_buf.upload(arr)
        return self._eps_buf

    def _prepare_mask(self, port_mask: Any) -> Array:
        if isinstance(port_mask, Array):
            if port_mask.shape != self.shape:
                raise ValueError(f"port_mask shape {port_mask.shape} does not match grid shape {self.shape}")
            if port_mask.device is not self.device:
                raise ValueError("port_mask Array belongs to a different Device")
            if port_mask.dtype != np.dtype(np.float32):
                port_mask = asarray(port_mask, dtype=np.float32, device=self.device)
            return port_mask
        if isinstance(port_mask, Buffer):
            return Array(port_mask, self.shape, dtype=np.float32)
        arr = np.ascontiguousarray(np.asarray(port_mask, dtype=np.float32))
        if arr.shape != self.shape:
            raise ValueError(f"port_mask shape {arr.shape} does not match grid shape {self.shape}")
        return asarray(arr, dtype=np.float32, device=self.device)

    # ------------------------------------------------------------------
    # Forward + port power + adjoint
    # ------------------------------------------------------------------

    def forward(self, eps: Any) -> "PhotonicFDTD":
        """Run the forward FDTD rollout for permittivity grid ``eps`` (ndarray/Array/Buffer)."""
        eps_buf = self._prepare_eps(eps)
        self._cur_eps = eps_buf
        zero_pc = self._pc_zero
        grid1d = self._grid1d
        # Reset initial fields to zero (Ez, Hx, Hy at t=0).
        self._k_zero.dispatch([eps_buf, eps_buf, self._ez[0], self._hx[0]], grid1d, push=zero_pc)
        self._k_zero.dispatch([eps_buf, eps_buf, self._hy[0], self._hy[0]], grid1d, push=zero_pc)
        for t in range(self.steps):
            pc = self._pc_fwd[t]
            self._k_h.dispatch(
                [self._ez[t], self._hx[t], self._hy[t], eps_buf, self._hx[t + 1], self._hy[t + 1]],
                self._grid2d,
                push=pc,
            )
            self._k_e.dispatch(
                [self._ez[t], self._hx[t + 1], self._hy[t + 1], eps_buf, self._ez[t + 1], self._ez[t + 1]],
                self._grid2d,
                push=pc,
            )
        return self

    def port_power(self, port_mask: Any) -> float:
        """Time-averaged port intensity of the most recent :meth:`forward` rollout."""
        pm = self._prepare_mask(port_mask)
        self._cur_pmask = pm
        total: Optional[Array] = None
        for t in range(self.win_start, self.steps + 1):
            ez = Array(self._ez[t], self.shape, dtype=np.float32)
            term = (pm * ez * ez).sum()
            total = term if total is None else total + term
        assert total is not None
        return float(total.to_numpy()) / float(self.win_len)

    def backward_grad(self, port_mask: Any, *, loss_weight: Optional[float] = None) -> Array:
        """Adjoint gradient of the last forward pass (copy of ``d(loss)/d eps``).

        The default loss is ``-port_power``; pass ``loss_weight`` to compute the adjoint of
        ``loss_weight * sum_{t in window}(port_mask * Ez[t]^2)`` instead.
        """
        if self._cur_eps is None:
            raise RuntimeError("Call forward(eps) before backward_grad()")
        pm = self._prepare_mask(port_mask)
        eps_buf = self._cur_eps
        weight = self._default_loss_weight if loss_weight is None else float(loss_weight)
        pc_loss = struct.pack("<Ifff", self.n, weight, 0.0, 0.0)
        zero_pc = self._pc_zero
        grid1d = self._grid1d
        grid2d = self._grid2d
        self._k_zero.dispatch([eps_buf, eps_buf, self._g_ez, self._g_hx], grid1d, push=zero_pc)
        self._k_zero.dispatch([eps_buf, eps_buf, self._g_hy, self._g_eps], grid1d, push=zero_pc)
        cez, chx, chy = self._g_ez, self._g_hx, self._g_hy
        nez, nhx, nhy = self._g_ez2, self._g_hx2, self._g_hy2
        pmask_buf = pm.contiguous().buffer
        for t in range(self.steps - 1, -1, -1):
            if t + 1 >= self.win_start:
                self._k_iadd.dispatch([self._ez[t + 1], pmask_buf, cez, cez], grid1d, push=pc_loss)
            self._k_zero.dispatch([eps_buf, eps_buf, nez, nhx], grid1d, push=zero_pc)
            self._k_zero.dispatch([eps_buf, eps_buf, nhy, nhy], grid1d, push=zero_pc)
            self._k_eb.dispatch(
                [self._hx[t + 1], self._hy[t + 1], eps_buf, cez, nez, chx, chy, self._g_eps],
                grid2d,
                push=self._pc_bwd,
            )
            self._k_hb.dispatch(
                [chx, chy, eps_buf, cez, nez, nhx, nhy, self._g_eps],
                grid2d,
                push=self._pc_bwd,
            )
            cez, chx, chy, nez, nhx, nhy = nez, nhx, nhy, cez, chx, chy
        grad_view = Array(self._g_eps, self.shape, dtype=np.float32)
        return _array_copy(grad_view)

    def power(self, eps: Any, port_mask: Any) -> float:
        """Run forward pass and return time-averaged port power."""
        self.forward(eps)
        return self.port_power(port_mask)

    def power_and_grad(
        self, eps: Any, port_mask: Any, *, loss_weight: Optional[float] = None
    ) -> Tuple[float, Array]:
        """Run forward + adjoint; return ``(port_power, d(loss)/d eps)``.

        By default ``loss = -port_power`` (maximize port power by minimizing this gradient).
        """
        self.forward(eps)
        power = self.port_power(port_mask)
        grad = self.backward_grad(port_mask, loss_weight=loss_weight)
        return power, grad

    # ------------------------------------------------------------------
    # Design-region convenience wrappers
    # ------------------------------------------------------------------

    def _eps_with_design(self, design: Any, eps_base: Any, design_slice: Any) -> np.ndarray:
        base = np.ascontiguousarray(np.asarray(eps_base, dtype=np.float32))
        if base.shape != self.shape:
            raise ValueError(f"eps_base shape {base.shape} does not match grid shape {self.shape}")
        sl = _slice_tuple(design_slice)
        block_shape = base[sl].shape
        d_arr = design.to_numpy() if isinstance(design, Array) else np.asarray(design)
        if d_arr.size != int(np.prod(block_shape)):
            raise ValueError(
                f"design has {d_arr.size} elements, expected {int(np.prod(block_shape))} for slice shape {block_shape}"
            )
        eps = base.copy()
        eps[sl] = d_arr.astype(np.float32, copy=False).reshape(block_shape)
        return eps

    def power_design(self, design: Any, eps_base: Any, design_slice: Any, port_mask: Any) -> float:
        """Port power for design-region values scattered into ``eps_base[design_slice]``."""
        eps = self._eps_with_design(design, eps_base, design_slice)
        return self.power(eps, port_mask)

    def power_and_grad_design(
        self, design: Any, eps_base: Any, design_slice: Any, port_mask: Any
    ) -> Tuple[float, Array]:
        """Return ``(port_power, d(-port_power)/d design)`` for a sliced design block."""
        eps = self._eps_with_design(design, eps_base, design_slice)
        power, grad_eps = self.power_and_grad(eps, port_mask)
        grad_design = grad_eps[_slice_tuple(design_slice)]
        return power, grad_design


def photonic_fdtd(
    shape: Tuple[int, int],
    *,
    pad: int = 6,
    steps: int = 48,
    win_start: int = 34,
    dt: float = 0.5,
    omega: float = 0.52,
    sigma2: float = 4.0,
    source: Tuple[int, int] = (9, 20),
    device: Optional[Device] = None,
) -> PhotonicFDTD:
    """Create a reusable :class:`PhotonicFDTD` handle for 2D Maxwell inverse design.

    Example
    -------
    ```python
    sim = pahoe_workloads.photonics.photonic_fdtd((40, 40), device=dev)
    power, grad_design = sim.power_and_grad_design(x, eps_base, (slice(10, 30), slice(14, 26)), pmask)
    ```
    """
    return PhotonicFDTD(
        shape,
        pad=pad,
        steps=steps,
        win_start=win_start,
        dt=dt,
        omega=omega,
        sigma2=sigma2,
        source=source,
        device=device,
    )
