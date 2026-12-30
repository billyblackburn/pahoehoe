"""Pint integration: unit-aware physics calculations on Vulkan with zero host transfers.

Stepping in for: CPU NumPy arrays backing ``pint.Quantity`` objects during unit-checked
arithmetic, conversions, NumPy ufuncs (NEP-13), and reductions (NEP-18). Pint keeps
ownership of the unit registry, dimensionality checks, and unit conversions; ``pahoe.Array``
executes the underlying array math on Vulkan and keeps magnitudes GPU-resident.

Requires optional Pint:
    pip install 'pint>=0.24'

Run:
    python examples/integrations/numpy/pint_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    try:
        import pint
    except ImportError as exc:
        raise SystemExit("pint_example.py requires Pint: pip install 'pint>=0.24'") from exc

    ureg = pint.UnitRegistry()
    dev = pahoe.default_device()
    rng = np.random.default_rng(42)

    # Synthetic kinematics batch: upload once to Vulkan as float32 arrays.
    n = 4096
    dist_m_np = rng.uniform(50.0, 500.0, size=n).astype(np.float32)
    dist_km_np = rng.uniform(0.1, 1.5, size=n).astype(np.float32)
    time_s_np = rng.uniform(5.0, 30.0, size=n).astype(np.float32)
    mass_kg_np = rng.uniform(1.0, 20.0, size=n).astype(np.float32)
    angle_rad_np = rng.uniform(0.2, 1.2, size=n).astype(np.float32)

    d_m_gpu = ureg.Quantity(pahoe.asarray(dist_m_np, device=dev), "m")
    d_km_gpu = ureg.Quantity(pahoe.asarray(dist_km_np, device=dev), "km")
    t_gpu = pahoe.asarray(time_s_np, device=dev) * ureg.second
    m_gpu = ureg.Quantity(pahoe.asarray(mass_kg_np, device=dev), "kg")
    ang_gpu = ureg.Quantity(pahoe.asarray(angle_rad_np, device=dev), "rad")

    # CPU reference with the same float32 magnitudes and unit registry.
    d_m_cpu = ureg.Quantity(dist_m_np, "m")
    d_km_cpu = ureg.Quantity(dist_km_np, "km")
    t_cpu = time_s_np * ureg.second
    m_cpu = ureg.Quantity(mass_kg_np, "kg")
    ang_cpu = ureg.Quantity(angle_rad_np, "rad")

    # GPU-resident unit-checked pipeline: zero host uploads or downloads.
    dev.reset_stats()
    total_dist_gpu = d_m_gpu + d_km_gpu
    speed_gpu = total_dist_gpu / t_gpu
    speed_kmh_gpu = speed_gpu.to("km / h")
    ke_kj_gpu = (0.5 * m_gpu * (speed_gpu**2)).to("kJ")
    ke_clipped_gpu = np.clip(ke_kj_gpu, ureg.Quantity(1.0, "kJ"), ureg.Quantity(250.0, "kJ"))
    rms_speed_gpu = np.sqrt(np.mean(speed_gpu**2))
    total_ke_gpu = np.sum(ke_kj_gpu)
    # Projectile horizontal range factor sin(2 * theta) on dimensionless angle.
    g_gpu = ureg.Quantity(9.80665, "m / s**2")
    proj_range_gpu = (speed_gpu**2) * np.sin(2.0 * ang_gpu) / g_gpu
    stats = dev.stats()

    assert stats.uploads == 0 and stats.downloads == 0, f"unexpected host transfer: {stats}"
    assert stats.dispatches > 0, f"expected GPU dispatches, got {stats}"

    # Verify magnitudes stay pahoe.Array with float32 dtype.
    for q in (total_dist_gpu, speed_kmh_gpu, ke_kj_gpu, ke_clipped_gpu, rms_speed_gpu, total_ke_gpu, proj_range_gpu):
        assert isinstance(q.magnitude, pahoe.Array), f"expected pahoe.Array, got {type(q.magnitude)}"
        assert q.magnitude.dtype == np.float32, f"expected float32, got {q.magnitude.dtype}"

    # Dimensionality mismatch is still caught loudly by Pint.
    try:
        _ = d_m_gpu + t_gpu
        raise AssertionError("Expected pint.DimensionalityError for meter + second")
    except pint.DimensionalityError:
        pass

    # Verify parity against CPU Pint + NumPy.
    total_dist_cpu = d_m_cpu + d_km_cpu
    speed_cpu = total_dist_cpu / t_cpu
    speed_kmh_cpu = speed_cpu.to("km / h")
    ke_kj_cpu = (0.5 * m_cpu * (speed_cpu**2)).to("kJ")
    ke_clipped_cpu = np.clip(ke_kj_cpu, ureg.Quantity(1.0, "kJ"), ureg.Quantity(250.0, "kJ"))
    rms_speed_cpu = np.sqrt(np.mean(speed_cpu**2))
    total_ke_cpu = np.sum(ke_kj_cpu)
    g_cpu = ureg.Quantity(9.80665, "m / s**2")
    proj_range_cpu = (speed_cpu**2) * np.sin(2.0 * ang_cpu) / g_cpu

    assert total_dist_gpu.units == total_dist_cpu.units
    assert speed_kmh_gpu.units == speed_kmh_cpu.units
    assert ke_kj_gpu.units == ke_kj_cpu.units
    assert proj_range_gpu.units == proj_range_cpu.units

    np.testing.assert_allclose(total_dist_gpu.magnitude.to_numpy(), total_dist_cpu.magnitude, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(speed_kmh_gpu.magnitude.to_numpy(), speed_kmh_cpu.magnitude, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(ke_kj_gpu.magnitude.to_numpy(), ke_kj_cpu.magnitude, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ke_clipped_gpu.magnitude.to_numpy(), ke_clipped_cpu.magnitude, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(rms_speed_gpu.magnitude.to_numpy(), rms_speed_cpu.magnitude, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(total_ke_gpu.magnitude.to_numpy(), total_ke_cpu.magnitude, rtol=1e-4, atol=1e-1)
    np.testing.assert_allclose(proj_range_gpu.magnitude.to_numpy(), proj_range_cpu.magnitude, rtol=1e-4, atol=1e-2)

    print("pint_example.py OK")


if __name__ == "__main__":
    main()
