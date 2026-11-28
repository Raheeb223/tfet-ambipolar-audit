import json

import numpy as np
import pytest

from src.constants import Q
from src.physics import hurkx_tat, nonlocal_btbt
from src.devices import tfet_dd as dd


def _junction(n=400, L=40e-7, Eg=1.12, drop=2.0):
    """Abrupt-ish p+/n+ band profile with band overlap (tunneling window)."""
    x = np.linspace(0.0, L, n)
    psi = drop * 0.5 * (1 + np.tanh((x - 0.5 * L) / 2e-7))
    return x, -psi + 0.5 * Eg, -psi - 0.5 * Eg


def test_nonlocal_maps_conserve_line_current():
    x, Ec, Ev = _junction()
    Eg, A, B, P, kT, dE = 1.12, 8e17, 2.4e7, 2.5, 0.0259, 2e-3
    lines = 3
    Ecs, Evs = np.tile(Ec, (lines, 1)), np.tile(Ev, (lines, 1))
    Efn, Efp = np.full_like(Ecs, -1.5), np.full_like(Ecs, 0.5)
    w = np.array([1e-7, 2e-7, 0.5e-7])
    gn, gp, I = dd.nonlocal_maps(x, Ecs, Evs, Efn, Efp, w, A, B, Eg, P, kT, dE)
    J = nonlocal_btbt.line_current(x, Ec, Ev, A, B, Eg, P, Efn=Efn[0], Efp=Efp[0], kT=kT, dE=dE)
    assert I == pytest.approx(J * w.sum(), rel=1e-12)
    assert gn.sum() * Q == pytest.approx(I, rel=1e-12)
    assert gp.sum() * Q == pytest.approx(I, rel=1e-12)
    # electrons appear on the conduction-band (high-psi, right) side, holes on the valence side
    cx = (gn.sum(0) * x).sum() / gn.sum()
    vx = (gp.sum(0) * x).sum() / gp.sum()
    assert cx > vx


def test_nonlocal_maps_vanish_without_quasi_fermi_split():
    x, Ec, Ev = _junction()
    E = np.zeros((1, len(x)))
    gn, gp, I = dd.nonlocal_maps(x, Ec[None], Ev[None], E, E, np.ones(1), 8e17, 2.4e7, 1.12, 2.5, 0.0259, 2e-3)
    assert I == 0.0
    assert np.all(gn == 0.0) and np.all(gp == 0.0)


def test_srh_linear_matches_hurkx_rate_and_derivatives():
    rng = np.random.default_rng(1)
    n, p = 10 ** rng.uniform(0, 18, 50), 10 ** rng.uniform(0, 18, 50)
    ni, n1, p1 = 1e10, 3e10, 3e9
    tn, tp, gn, gp = 1e-7, 2e-7, 5.0, 40.0
    R, dn, dp = dd.srh_linear(n, p, ni, (1 + gn) / tn, (1 + gp) / tp, n1, p1)
    np.testing.assert_allclose(R, hurkx_tat.hurkx_srh_rate(n, p, ni, tn, tp, n1, p1, gn, gp), rtol=1e-12)
    h = 1e-6
    fd_n = (dd.srh_linear(n * (1 + h), p, ni, (1 + gn) / tn, (1 + gp) / tp, n1, p1)[0]
            - dd.srh_linear(n * (1 - h), p, ni, (1 + gn) / tn, (1 + gp) / tp, n1, p1)[0]) / (2 * h * n)
    fd_p = (dd.srh_linear(n, p * (1 + h), ni, (1 + gn) / tn, (1 + gp) / tp, n1, p1)[0]
            - dd.srh_linear(n, p * (1 - h), ni, (1 + gn) / tn, (1 + gp) / tp, n1, p1)[0]) / (2 * h * p)
    # finite differences lose ~eps/h of |R| to round-off where n dR/dn << R: tolerance on that scale
    assert np.all(np.abs(dn - fd_n) <= 1e-5 * np.abs(dn) + 1e-8 * np.abs(R) / n)
    assert np.all(np.abs(dp - fd_p) <= 1e-5 * np.abs(dp) + 1e-8 * np.abs(R) / p)


def test_quasi_fermi_energies_invert_boltzmann():
    ni, Vt = 1e10, 0.0259
    psi = np.array([-0.5, 0.0, 0.7])
    phin, phip = np.array([1.0, 0.3, 0.0]), np.array([0.0, 0.0, 0.2])
    n, p = ni * np.exp((psi - phin) / Vt), ni * np.exp((phip - psi) / Vt)
    Efn, Efp = dd.quasi_fermi_energies(psi, n, p, ni, Vt)
    np.testing.assert_allclose(Efn, -phin, atol=1e-12)
    np.testing.assert_allclose(Efp, -phip, atol=1e-12)


@pytest.mark.devsim
def test_generation_maps_reproduce_postprocessing_and_dd_matches_without_traps():
    """On a fixed-quasi-Fermi solution the source terms integrate to the audit's components;
    without interface traps the self-consistent current equals the post-processed one."""
    from src.audit import run_audit as ra
    from src.config import load_yaml
    from src.devices import tfet_2d as t
    audit = load_yaml("configs/audit_calibrated.yaml")
    calib = json.load(open(audit["calibration"]))
    cfg = ra.device_config(audit, "heterogate", 300.0)
    cfg["mesh"]["refine"] = 1
    c = ra.scenario_config(cfg, "nonlocal", 1e12, 1e-7, calib)
    dev = t.build(c)
    try:
        t.ramp_to(dev, -0.2, 1.0)
        s = t.extract(dev)
        r, _ = t.generation(s, c)
        g = dd.generation_maps(s, c)
    finally:
        dev.delete()
    per_um = lambda I: 2 * I * 1e-4   # noqa: E731
    assert per_um(g["I_it"]) == pytest.approx(r["I_it"], rel=1e-10)
    assert per_um(g["I_bulk"]) == pytest.approx(r["I_tat_bulk"], rel=1e-10)
    assert per_um(g["I_btbt"]) == pytest.approx(r["I_btbt_nonlocal"], rel=1e-6)
    c0 = ra.scenario_config(cfg, "nonlocal", 0.0, 1e-7, calib)
    res = dd.sweep(c0, [-0.2])[0]
    ref = r["I_btbt_nonlocal"] + r["I_tat_bulk"]
    assert res["I_drain"] == pytest.approx(ref, rel=0.02)
    assert res["I_source"] == pytest.approx(-res["I_drain"], rel=1e-3)
