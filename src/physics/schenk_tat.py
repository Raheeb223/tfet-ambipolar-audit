"""Schenk multiphonon trap-assisted tunneling: field-enhancement factor (Boltzmann form).

A physically different model class from Hurkx (src.physics.hurkx_tat): the trap captures and
emits carriers by a multiphonon transition with lattice relaxation (Huang-Rhys factor S, phonon
energy hbar*omega), and the field enters through the Franz-Keldysh (Airy) density of states
below the band edge. With E the energy measured from the trap level (E = E_t at the band edge)
and the Maxwell-Boltzmann form of the enhancement factor,

    g(F) = int_0^Et rho(E) M(E) dE / int_Et^inf rho0(E) M(E) dE,
    M(E) = I_{E/hw}(z) exp(-E / 2kT),      z = 2 S sqrt(f_B (f_B + 1)),  f_B = 1/(exp(hw/kT) - 1)
    rho0(E) = (1/2pi^2) (2m/hbar^2)^(3/2) sqrt(E - Et)
    rho(E)  = (1/2pi)   (2m/hbar^2)^(3/2) sqrt(hTheta) Fc((Et - E)/hTheta),
    hTheta = (hbar^2 q^2 F^2 / 2m)^(1/3),  Fc(y) = Ai'(y)^2 - y Ai(y)^2,

so that g = pi sqrt(hTheta) int_0^Et Fc((Et-E)/hTheta) M dE / int_Et^inf sqrt(E-Et) M dE.
Sources: A. Schenk, Solid-State Electron. 35, 1585 (1992); the Boltzmann form as written in
J. P. Mendez et al., arXiv:2610.24088 (2026), Eqs. (4)-(8), who cite X. Gao, B. Kerr, A. Huang,
J. Appl. Phys. 125, 054503 (2019). Silicon parameters S = 3.5, hbar*omega = 68 meV as used by
J. P. Mendez et al., arXiv:2410.17408. ASSUMPTION: tunneling mass m* = 0.25 m0 (the nominal
Hurkx value, so that the comparison isolates the model form); neither source states it.
The factor replaces 1 + Gamma -> 1 + g in the SRH lifetimes, exactly where Hurkx's Gamma enters.
Units: F in V/cm, energies in eV.
"""

import numpy as np
from scipy.special import airy, ive

from src.constants import HBAR_SI, K_B_EV, M0_SI, Q

S_HUANG_RHYS = 3.5
HW_EV = 0.068
M_SCHENK = 0.25

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def h_theta_eV(F, m_rel=M_SCHENK):
    """Electro-optical energy hbar*Theta (eV) at field F (V/cm)."""
    F_SI = np.abs(np.asarray(F, dtype=float)) * 100.0
    return (HBAR_SI**2 * Q**2 * F_SI**2 / (2.0 * m_rel * M0_SI)) ** (1.0 / 3.0) / Q


def electro_optical(y):
    """Fc(y) = Ai'(y)^2 - y Ai(y)^2; -> sqrt(-y)/pi for y -> -inf, decays as exp(-4/3 y^1.5)."""
    ai, aip, _, _ = airy(y)
    return aip**2 - y * ai**2


def _z(T, S, hw):
    fB = 1.0 / np.expm1(hw / (K_B_EV * T))
    return 2.0 * S * np.sqrt(fB * (fB + 1.0))


def _M(E, T, S, hw):
    """Multiphonon factor up to E-independent constants (ive = I exp(-z), z fixed)."""
    return ive(E / hw, _z(T, S, hw)) * np.exp(-E / (2.0 * K_B_EV * T))


def _gl(a, b, f, panels):
    """Composite Gauss-Legendre of f over [a, b] (arrays broadcast on a leading axis)."""
    edges = np.linspace(0.0, 1.0, panels + 1)
    tot = 0.0
    for i in range(panels):
        lo = a + (b - a) * edges[i]
        hi = a + (b - a) * edges[i + 1]
        u = 0.5 * (hi - lo)[..., None] * _GL_X + 0.5 * (hi + lo)[..., None]
        tot = tot + 0.5 * (hi - lo) * (f(u) @ _GL_W)
    return tot


def thermal_denominator(Et, T, S=S_HUANG_RHYS, hw=HW_EV, panels=16):
    """int_Et^inf sqrt(E - Et) M(E) dE (field independent), Et array (eV)."""
    Et = np.atleast_1d(np.asarray(Et, dtype=float))
    span = 40.0 * K_B_EV * T + 10.0 * hw            # M decays at least as exp(-E/2kT)
    sub = lambda u: np.sqrt(np.maximum(u - Et[:, None], 0.0)) * _M(u, T, S, hw)  # noqa: E731
    return _gl(Et, Et + span, sub, panels)


def gamma_schenk(F, Et, T, S=S_HUANG_RHYS, hw=HW_EV, m_rel=M_SCHENK, panels=24):
    """Field-enhancement factor g (dimensionless) for band-to-trap energies Et (eV, > 0).

    F and Et broadcast; g = 0 where F = 0 or Et <= 0. The numerator is integrated in the
    trap-to-band distance u = Et - E over [0, min(Et, u_max)], u_max = 30 (hTheta) ... where the
    Airy tail has fallen by > 1e-40 relative to its band-edge value.
    """
    F, Et = np.broadcast_arrays(np.abs(np.asarray(F, dtype=float)), np.asarray(Et, dtype=float))
    shp = F.shape
    F, Et = F.ravel(), Et.ravel()
    out = np.zeros(F.shape)
    ok = (F > 0) & (Et > 0)
    if not np.any(ok):
        return out.reshape(shp)
    f, e = F[ok], Et[ok]
    ht = h_theta_eV(f, m_rel)
    umax = np.minimum(e, 30.0 * ht)
    num = _gl(np.zeros_like(e), umax,
              lambda u: electro_optical(u / ht[:, None]) * _M(e[:, None] - u, T, S, hw), panels)
    # the denominator depends on Et only: evaluate on the unique levels
    ue, inv = np.unique(np.round(e, 12), return_inverse=True)
    den = thermal_denominator(ue, T, S, hw)[inv]
    out[ok] = np.pi * np.sqrt(ht) * num / den
    return out.reshape(shp)


# ------------------------------------------------------------------ tabulated form
# Direct quadrature costs ~6 ms per (F, Et) point, too slow for full-mesh post-processing over
# many solutions. g is smooth in (log10 F, Et), so it is tabulated once per (T, S, hw, m) and
# interpolated with a bicubic spline in log g; tests/test_schenk_tat.py bounds the error.
TAB_LOGF = (2.0, 7.4, 217)      # log10 F (V/cm): 1e2 .. 2.5e7, step 0.025
TAB_ET = (0.005, 1.2, 240)      # band-to-trap energy (eV), step 0.005
_TABLES = {}


def _table(T, S, hw, m_rel):
    from scipy.interpolate import RectBivariateSpline
    key = (round(float(T), 6), S, hw, m_rel)
    if key in _TABLES:
        return _TABLES[key]
    import os
    path = os.path.join("results", "cache", f"schenk_table_T{key[0]:g}_S{S:g}_hw{hw:g}_m{m_rel:g}.npz")
    lf, et = np.linspace(*TAB_LOGF), np.linspace(*TAB_ET)
    if os.path.exists(path):
        lg = np.load(path)["log_g"]
    else:
        g = gamma_schenk(10.0 ** lf[:, None], et[None, :], T, S, hw, m_rel)
        lg = np.log(np.maximum(g, 1e-300))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, log_g=lg, log10F=lf, Et=et)
    spl = RectBivariateSpline(lf, et, lg, kx=3, ky=3)
    _TABLES[key] = spl
    return spl


def gamma_schenk_tab(F, Et, T, S=S_HUANG_RHYS, hw=HW_EV, m_rel=M_SCHENK):
    """gamma_schenk from the cached table: same broadcasting and zeros; F below 1e2 V/cm gives
    g = 0 (g(1e3) < 1e-2), F above the table and Et outside it are clipped to its edge."""
    F, Et = np.broadcast_arrays(np.abs(np.asarray(F, dtype=float)), np.asarray(Et, dtype=float))
    shp = F.shape
    F, Et = F.ravel(), Et.ravel()
    out = np.zeros(F.shape)
    ok = (F >= 10.0 ** TAB_LOGF[0]) & (Et > 0)
    if np.any(ok):
        lf = np.clip(np.log10(F[ok]), TAB_LOGF[0], TAB_LOGF[1])
        e = np.clip(Et[ok], TAB_ET[0], TAB_ET[1])
        out[ok] = np.exp(_table(T, S, hw, m_rel).ev(lf, e))
    return out.reshape(shp)
