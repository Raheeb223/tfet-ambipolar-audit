import numpy as np
import pytest

from src.physics import schenk_tat as s


def test_airy_dos_recovers_zero_field_dos_deep_in_band():
    # pi sqrt(hTheta) Fc(-x/hTheta) -> sqrt(x) for x >> hTheta (the 1/2pi vs 1/2pi^2 prefactors)
    ht = 0.02
    x = np.array([0.5, 1.0, 2.0])
    np.testing.assert_allclose(np.pi * np.sqrt(ht) * s.electro_optical(-x / ht), np.sqrt(x), rtol=2e-3)


def test_electro_optical_decays_in_gap():
    y = np.array([1.0, 3.0, 6.0])
    f = s.electro_optical(y)
    assert np.all(f > 0) and np.all(np.diff(f) < 0)
    assert f[-1] < 1e-6


def test_h_theta_value():
    # (hbar^2 q^2 F^2 / 2 m)^(1/3) at 1 MV/cm, m = 0.25 m0: hand calc 0.115 eV
    assert s.h_theta_eV(1e6) == pytest.approx(0.115, rel=0.02)


def test_gamma_zero_at_zero_field_and_monotonic():
    F = np.array([0.0, 1e3, 1e4, 1e5, 1e6, 3e6])
    g = s.gamma_schenk(F, 0.56, 300.0)
    assert g[0] == 0.0
    assert np.all(np.diff(g) > 0)
    assert g[1] < 1e-2


def test_gamma_broadcasts_and_ignores_nonpositive_energy():
    g = s.gamma_schenk(np.array([[1e6], [2e6]]), np.array([0.0, 0.3, 0.56]), 300.0)
    assert g.shape == (2, 3)
    assert np.all(g[:, 0] == 0.0) and np.all(g[:, 1:] > 0)


def test_gamma_converged_in_quadrature():
    F, Et = np.array([2e5, 1e6, 3e6]), 0.5
    np.testing.assert_allclose(s.gamma_schenk(F, Et, 300.0, panels=24),
                               s.gamma_schenk(F, Et, 300.0, panels=96), rtol=1e-6)
    # default 16 panels: 4e-5 relative, far below any physical uncertainty of the model
    np.testing.assert_allclose(s.thermal_denominator([Et], 300.0, panels=16),
                               s.thermal_denominator([Et], 300.0, panels=64), rtol=1e-4)


def test_table_matches_direct_quadrature():
    # bicubic table in (log10 F, Et) vs direct quadrature at off-grid points spanning the use range
    rng = np.random.default_rng(0)
    F = 10.0 ** rng.uniform(3.0, 7.0, 300)
    Et = rng.uniform(0.05, 1.1, 300)
    np.testing.assert_allclose(s.gamma_schenk_tab(F, Et, 300.0), s.gamma_schenk(F, Et, 300.0), rtol=1e-3)
    assert np.all(s.gamma_schenk_tab([0.0, 50.0, 1e6], [0.5, 0.5, -0.1], 300.0) == 0.0)
