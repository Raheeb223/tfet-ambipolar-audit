"""Quasi-Fermi-level profiles in the interface-TAT generation region (transport sanity check).

For a technique device at V_GS = -0.2 V, V_DS = 1 V and the nominal interface traps, saves along
the Si/oxide interface (row 0 of the tensor grid) the band edges, the electron and hole
quasi-Fermi energies and the interface-TAT generation rate for
  * the fixed-quasi-Fermi (FQ) solution: trap-free carriers, traps added in post-processing;
  * the self-consistent drift-diffusion (DD) solution at the same D_it.
It also records the integrated interface-TAT current of each solution and a transport bound
on the largest trap current the channel can carry (see slotboom_bound()).

Run:  python -m src.audit.dd_profiles [--devices heterogate low_drain_doping] [--mu low doping]
                                       [--dit 1e11]   (default 1e12; other densities get a suffix)
      -> results/transport_dd/profiles_<device>_<mu>.npz, profiles_summary_<mu>.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.audit import run_audit as ra
from src.config import load_yaml
from src.constants import K_B_EV, Q
from src.devices import tfet_2d as t
from src.devices import tfet_dd as dd
from src.materials import silicon

OUT = os.path.join("results", "transport_dd")
VG, D_IT = -0.2, 1e12
PATH = [0.2, 0.0, -0.2]
MOBILITY = {"low": (dd.MU_N, dd.MU_P), "doping": (dd.DOPING, dd.DOPING)}


def _cfg(name, D, audit_file="configs/audit_calibrated.yaml"):
    audit = load_yaml(audit_file)
    calib = json.load(open(audit["calibration"]))
    cfg = ra.device_config(audit, name, 300.0)
    return ra.scenario_config(cfg, "nonlocal", D, 1e-7, calib)


def interface_rate(sol, cfg):
    """Interface-TAT generation rate on row 0 (cm^-3 s^-1, + = generation)."""
    off = t.variant(cfg)
    off["physics"]["interface_traps"]["enabled"] = False
    return dd.generation_maps(sol, cfg)["Gn0"][0] - dd.generation_maps(sol, off)["Gn0"][0]


def profile(sol, cfg):
    T = sol.T
    kT = K_B_EV * T
    Eg = float(silicon.bandgap(T))
    ni = float(silicon.intrinsic_density(T))
    Efn, Efp = dd.quasi_fermi_energies(sol.psi, sol.n, sol.p, ni, kT)
    g = dd.generation_maps(sol, cfg)
    return dict(x=sol.x, Ec=(-sol.psi + 0.5 * Eg)[0], Ev=(-sol.psi - 0.5 * Eg)[0], Efn=Efn[0], Efp=Efp[0],
                n=sol.n[0], p=sol.p[0], G_it=interface_rate(sol, cfg), I_it=g["I_it"],
                np_ni2=(sol.n[0] * sol.p[0]) / ni ** 2)


def slotboom_bound(x, y, psi, T, mu_n, mu_p, x_src, x_drn, V=1.0):
    """Largest electron and hole currents (A/cm of the simulated half-structure) that can cross
    the device to their contacts once the quasi-Fermi levels are confined between the source
    (0) and drain (-V) values, for the electrostatic potential psi (ny, nx).

    With Boltzmann carriers, J_p = q mu_p p dEfp/dx = -q mu_p kT n_i e^{E_i/kT} d(e^{-Efp/kT})/dx,
    so a hole current I_p that flows without further generation from x_drn to the source obeys
    I_p <= q kT (e^{V/kT} - 1) / int_{source}^{x_drn} dx / (mu_p int n_i e^{E_i/kT} dy),
    the bound reached when the holes at x_drn are in equilibrium with the drain (Efp = Efn = -V,
    np = n_i^2, so that generation there stops). The electrons generated at x_src obey the
    mirror-image bound towards the drain. E_i = -psi; 1D columns along y, interfaces of the
    oxide excluded. A rough bound: it ignores the generation distributed along the path."""
    kT = K_B_EV * T
    ni = float(silicon.intrinsic_density(T))
    w = np.gradient(y)
    Ei = -psi
    Ap = mu_p * (ni * np.exp(Ei / kT) * w[:, None]).sum(axis=0)
    An = mu_n * (ni * np.exp(-Ei / kT) * w[:, None]).sum(axis=0)
    sp, sn = x <= x_drn, x >= x_src
    Ip = Q * kT * np.expm1(V / kT) / np.trapezoid(1.0 / Ap[sp], x[sp])
    In = Q * kT * -np.expm1(-V / kT) / np.trapezoid(1.0 / An[sn], x[sn])
    return float(In), float(Ip)


def _peak(x, G, side, xm):
    sel = x >= xm if side == "drain" else x <= xm
    return float(x[sel][np.argmax(G[sel])])


def _tag(D):
    return "" if np.isclose(D, 1e12) else f"_{D:.0e}".replace("+", "")


def _dd0(name, mu, D=D_IT):
    f = {"low": "dd_compare.csv", "doping": "dd_compare_mudoping.csv"}[mu]
    d = pd.read_csv(os.path.join(OUT, f))
    d = d[(d.device == name) & np.isclose(d.Vg, VG)]
    return float(d[d.D_it == 0].I_dd.iloc[0]), float(d[np.isclose(d.D_it, D)].I_dd.iloc[0])


def run(name, mu, D=D_IT):
    mu_n, mu_p = MOBILITY[mu]
    c = _cfg(name, D)
    fq = t.build(c)
    try:
        t.ramp_to(fq, VG, c["bias"]["V_drain"])
        s_fq = t.extract(fq)
    finally:
        fq.delete()
    p_fq = profile(s_fq, c)
    r_dd = dd.sweep(c, PATH, mu_n=mu_n, mu_p=mu_p)[-1]
    s_dd = r_dd["sol"]
    p_dd = profile(s_dd, c)
    x = s_fq.x
    xm = 0.5 * (x.min() + x.max())
    xs, xd = _peak(x, p_fq["G_it"], "source", xm), _peak(x, p_fq["G_it"], "drain", xm)
    mun = 1417.0 if mu == "doping" else mu_n                              # upper end for Masetti
    mup = 470.5 if mu == "doping" else mu_p
    b_fq = slotboom_bound(x, s_fq.y, s_fq.psi, s_fq.T, mun, mup, xs, xd)
    b_dd = slotboom_bound(x, s_dd.y, s_dd.psi, s_dd.T, mun, mup, xs, xd)
    I0, I1 = _dd0(name, mu, D)
    np.savez(os.path.join(OUT, f"profiles_{name}_{mu}{_tag(D)}.npz"),
             **{f"fq_{k}": v for k, v in p_fq.items()}, **{f"dd_{k}": v for k, v in p_dd.items()},
             y=s_fq.y, fq_psi2d=s_fq.psi, dd_psi2d=s_dd.psi, T=s_fq.T, x_src=xs, x_drn=xd,
             mu_n=mun, mu_p=mup)
    i = lambda xx: int(np.argmin(abs(x - xx)))  # noqa: E731
    return dict(device=name, mu=mu, D_it=D, x_src_nm=xs * 1e7, x_drn_nm=xd * 1e7, I_it_fq=p_fq["I_it"],
                I_it_dd=p_dd["I_it"], I_dd=r_dd["I_drain"], I_dd_csv=I1, I_dd0=I0,
                bound_n_fq=b_fq[0], bound_p_fq=b_fq[1], bound_n_dd=b_dd[0], bound_p_dd=b_dd[1],
                np_ni2_dd_src=float(p_dd["np_ni2"][i(xs)]), np_ni2_dd_drn=float(p_dd["np_ni2"][i(xd)]),
                np_ni2_fq_drn=float(p_fq["np_ni2"][i(xd)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", nargs="*", default=["heterogate", "low_drain_doping"])
    ap.add_argument("--mu", nargs="*", default=["low", "doping"])
    ap.add_argument("--dit", type=float, default=D_IT)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name in a.devices:
        for mu in a.mu:
            rows.append(run(name, mu, a.dit))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"profiles_summary_{'_'.join(a.mu)}{_tag(a.dit)}.csv"),
                                      index=False)


if __name__ == "__main__":
    main()
