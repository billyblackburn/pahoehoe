"""Tests for Pint unit-aware GPU arrays over pahoe.Array's NEP-13/18 protocol."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest

pint = pytest.importorskip("pint")


def test_pint_construction_conversion_and_residency(device) -> None:
    ureg = pint.UnitRegistry()

    v_np = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    d_np = np.array([100.0, 200.0, 300.0], dtype=np.float32)

    v = ureg.Quantity(pahoe.asarray(v_np, device=device), "m / s")
    d = pahoe.asarray(d_np, device=device) * ureg.meter

    assert isinstance(v.magnitude, pahoe.Array)
    assert isinstance(d.magnitude, pahoe.Array)
    assert v.magnitude.dtype == np.float32
    assert d.magnitude.dtype == np.float32

    device.reset_stats()
    v_kmh = v.to("km / h")
    v_base = v_kmh.to_base_units()
    st = device.stats()
    assert st.uploads == 0 and st.downloads == 0 and st.dispatches > 0
    assert isinstance(v_kmh.magnitude, pahoe.Array)
    assert isinstance(v_base.magnitude, pahoe.Array)
    np.testing.assert_allclose(v_kmh.magnitude.to_numpy(), v_np * 3.6, rtol=1e-5)
    np.testing.assert_allclose(v_base.magnitude.to_numpy(), v_np, rtol=1e-5)


def test_pint_unit_arithmetic_and_dimensionality_error(device) -> None:
    ureg = pint.UnitRegistry()

    d_m_np = np.array([100.0, 250.0, 500.0], dtype=np.float32)
    d_km_np = np.array([0.2, 0.5, 1.0], dtype=np.float32)
    t_s_np = np.array([10.0, 25.0, 40.0], dtype=np.float32)
    m_kg_np = np.array([2.0, 4.0, 5.0], dtype=np.float32)

    d_m = ureg.Quantity(pahoe.asarray(d_m_np, device=device), "m")
    d_km = ureg.Quantity(pahoe.asarray(d_km_np, device=device), "km")
    t_s = ureg.Quantity(pahoe.asarray(t_s_np, device=device), "s")
    m_kg = ureg.Quantity(pahoe.asarray(m_kg_np, device=device), "kg")

    device.reset_stats()
    d_total = d_m + d_km
    speed = d_total / t_s
    ke_kj = (0.5 * m_kg * (speed**2)).to("kJ")
    st = device.stats()

    assert st.uploads == 0 and st.downloads == 0 and st.dispatches > 0
    assert d_total.units == ureg.meter
    assert speed.units == ureg.meter / ureg.second
    assert ke_kj.units == ureg.kilojoule
    assert isinstance(ke_kj.magnitude, pahoe.Array)
    assert ke_kj.magnitude.dtype == np.float32

    expected_d = d_m_np + d_km_np * 1000.0
    expected_v = expected_d / t_s_np
    expected_ke = 0.5 * m_kg_np * (expected_v**2) / 1000.0
    np.testing.assert_allclose(d_total.magnitude.to_numpy(), expected_d, rtol=1e-5)
    np.testing.assert_allclose(speed.magnitude.to_numpy(), expected_v, rtol=1e-5)
    np.testing.assert_allclose(ke_kj.magnitude.to_numpy(), expected_ke, rtol=1e-5)

    with pytest.raises(pint.DimensionalityError):
        _ = d_m + t_s


def test_pint_numpy_ufuncs_and_reductions_zero_transfers(device) -> None:
    ureg = pint.UnitRegistry()

    area_np = np.array([4.0, 9.0, 16.0, 25.0], dtype=np.float32)
    ang_np = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float32)
    dimless_np = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float32)

    area = ureg.Quantity(pahoe.asarray(area_np, device=device), "m**2")
    ang = ureg.Quantity(pahoe.asarray(ang_np, device=device), "rad")
    dimless = ureg.Quantity(pahoe.asarray(dimless_np, device=device), "")

    device.reset_stats()
    side = np.sqrt(area)
    s_ang = np.sin(ang)
    e_val = np.exp(dimless)
    a_sum = np.sum(area)
    a_mean = np.mean(area)
    a_max = np.max(area)
    a_clip = np.clip(area, ureg.Quantity(6.0, "m**2"), ureg.Quantity(20.0, "m**2"))
    st = device.stats()

    assert st.uploads == 0 and st.downloads == 0 and st.dispatches >= 7

    for q in (side, s_ang, e_val, a_sum, a_mean, a_max, a_clip):
        assert isinstance(q.magnitude, pahoe.Array)
        assert q.magnitude.dtype == np.float32

    assert side.units == ureg.meter
    assert s_ang.units == ureg.dimensionless
    assert e_val.units == ureg.dimensionless
    assert a_sum.units == ureg.meter**2
    assert a_mean.units == ureg.meter**2
    assert a_max.units == ureg.meter**2
    assert a_clip.units == ureg.meter**2

    np.testing.assert_allclose(side.magnitude.to_numpy(), np.sqrt(area_np), rtol=1e-5)
    np.testing.assert_allclose(s_ang.magnitude.to_numpy(), np.sin(ang_np), rtol=1e-5)
    np.testing.assert_allclose(e_val.magnitude.to_numpy(), np.exp(dimless_np), rtol=1e-5)
    np.testing.assert_allclose(a_sum.magnitude.to_numpy(), np.sum(area_np), rtol=1e-5)
    np.testing.assert_allclose(a_mean.magnitude.to_numpy(), np.mean(area_np), rtol=1e-5)
    np.testing.assert_allclose(a_max.magnitude.to_numpy(), np.max(area_np), rtol=1e-5)
    np.testing.assert_allclose(a_clip.magnitude.to_numpy(), np.clip(area_np, 6.0, 20.0), rtol=1e-5)
