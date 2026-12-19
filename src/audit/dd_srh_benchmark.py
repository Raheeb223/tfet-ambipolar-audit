"""Known-answer benchmark of the self-consistent generation coupling (src.devices.tfet_dd).

The 2D drift-diffusion solver injects trap generation into the electron and hole continuity
equations as a linearized source, G = G0 + dG/dn (n - n_ref) + dG/dp (p - p_ref), with the
rate and its derivatives from tfet_dd.srh_linear, and updates the linearization in outer
iterations. This module applies exactly that coupling (the same source expressions, the same
srh_linear, the same outer loop) to a 1D p+ / i / n+ Si diode with uniform midgap SRH traps in
every region, where the answer is known analytically:

  1. Reverse bias V_R: if every generated carrier is collected (no transport limit), the
     current is q times the generation computed with the carrier densities of the contact
     quasi-Fermi levels. For the intrinsic layer (length L, potential drop V_i = V_bi + V_R,
     taken linear, tau_n = tau_p = tau, midgap traps) this integral has the closed form
         J = q n_i L V_t (1 - e^-v) / (2 tau V_i) * 2 ln[(1 + sqrt(1 - a^2)) / a] / sqrt(1 - a^2),
     v = V_R / V_t, a = e^(-v/2); for V_R >> V_t it tends to q n_i L / (2 tau) (V_R + 2 V_t ln 2) / V_i.
     The linear-potential assumption fails within a few Debye lengths of the doped layers, so
     the closed form is exact only for V_R >> V_bi; at every bias the same integral is also
     evaluated on the solved potential with the contact quasi-Fermi levels (the fixed-quasi-
     Fermi post-processing of the TFET analysis), which must equal the self-consistent
     current when transport does not limit it. It is independent of the mobility.
  2. Zero bias: detailed balance; the net current is zero and n p = n_i^2 everywhere, however
     large the trap density (here: however short tau). This is the fully throttled limit,
     reached by the solver only through the carrier dependence of the source.
  3. Conservation: the terminal current equals q times the integrated net generation.

Run:  python -m src.audit.dd_srh_benchmark  -> results/transport_dd/srh_benchmark.csv,
                                               paper/generated/numbers_srhbench.tex
Units: cm, V, s, A/cm^2. Boltzmann statistics, constant mobility, no field enhancement.
"""

import itertools
import os

import numpy as np
import pandas as pd

from src.constants import EPS0_F_PER_CM, K_B_EV, Q
from src.devices.tfet_dd import ECE, EXT, HCE, MU_N, MU_P, srh_linear
from src.devsim_env import devsim as ds
from src.materials import silicon

from devsim.python_packages.model_create import (  # noqa: E402
    CreateEdgeModel,
    CreateEdgeModelDerivatives,
    CreateNodeModel,
    CreateNodeModelDerivative,
    CreateSolution,
)
from devsim.python_packages.simple_dd import CreateBernoulli  # noqa: E402
from devsim.python_packages.simple_physics import (  # noqa: E402
    CreateECE,
    CreateHCE,
    CreateSiliconDriftDiffusionAtContact,
    CreateSiliconPotentialOnly,
    CreateSiliconPotentialOnlyContact,
    GetContactBiasName,
)

SI, A, K = "Si", "anode", "cathode"
T = 300.0
N_DOP = 1e19            # p+ and n+ doping, cm^-3
L_CONTACT = 0.2e-4      # length of each doped layer, cm
OUT_CSV = os.path.join("results", "transport_dd", "srh_benchmark.csv")
OUT_TEX = os.path.join("paper", "generated", "numbers_srhbench.tex")
_ids = itertools.count()


def build(L_i, mu_n, mu_p):
    k = next(_ids)
    dev, mesh = f"srhb_{k}", f"srhb_mesh_{k}"
    x1, x2 = L_CONTACT, L_CONTACT + L_i
    ds.create_1d_mesh(mesh=mesh)
    for pos, ps, tag in ((0.0, 2e-7, A), (x1, 5e-8, "j1"), (0.5 * (x1 + x2), L_i / 200, "mid"),
                         (x2, 5e-8, "j2"), (x2 + L_CONTACT, 2e-7, K)):
        ds.add_1d_mesh_line(mesh=mesh, pos=pos, ps=ps, tag=tag)
    ds.add_1d_contact(mesh=mesh, name=A, tag=A, material="metal")
    ds.add_1d_contact(mesh=mesh, name=K, tag=K, material="metal")
    ds.add_1d_region(mesh=mesh, material="Si", region=SI, tag1=A, tag2=K)
    ds.finalize_mesh(mesh=mesh)
    ds.create_device(mesh=mesh, device=dev)
    ni = float(silicon.intrinsic_density(T))
    for nm, v in dict(Permittivity=silicon.EPS_R * EPS0_F_PER_CM, ElectronCharge=Q, n_i=ni,
                      V_t=K_B_EV * T, mu_n=mu_n, mu_p=mu_p).items():
        ds.set_parameter(device=dev, region=SI, name=nm, value=float(v))
    CreateNodeModel(dev, SI, "Acceptors", f"{N_DOP:g} * step({x1:g} - x)")
    CreateNodeModel(dev, SI, "Donors", f"{N_DOP:g} * step(x - {x2:g})")
    CreateNodeModel(dev, SI, "NetDoping", "Donors - Acceptors")
    # equilibrium Poisson start
    CreateSolution(dev, SI, "Potential")
    CreateSiliconPotentialOnly(dev, SI)
    for c in (A, K):
        ds.set_parameter(device=dev, name=GetContactBiasName(c), value=0.0)
        CreateSiliconPotentialOnlyContact(dev, SI, c)
    ds.solve(type="dc", absolute_error=1.0, relative_error=1e-12, maximum_iterations=60)
    for v in ("Electrons", "Holes"):
        CreateSolution(dev, SI, v)
    ds.set_node_values(device=dev, region=SI, name="Electrons", init_from="IntrinsicElectrons")
    ds.set_node_values(device=dev, region=SI, name="Holes", init_from="IntrinsicHoles")
    # the source terms of tfet_dd._si_dd, verbatim
    nn = len(ds.get_node_model_values(device=dev, region=SI, name="x"))
    for nm in EXT:
        ds.node_solution(device=dev, region=SI, name=nm)
        ds.set_node_values(device=dev, region=SI, name=nm, values=[0.0] * nn)
    pnc = "-ElectronCharge * kahan3(Holes, -Electrons, NetDoping)"
    CreateNodeModel(dev, SI, "PotentialNodeCharge", pnc)
    for v in ("Electrons", "Holes"):
        CreateNodeModelDerivative(dev, SI, "PotentialNodeCharge", pnc, v)
    for name, expr in (("ElectricField", "(Potential@n0 - Potential@n1)*EdgeInverseLength"),
                       ("PotentialEdgeFlux", "Permittivity * ElectricField")):
        CreateEdgeModel(dev, SI, name, expr)
        CreateEdgeModelDerivatives(dev, SI, name, expr, "Potential")
    ds.equation(device=dev, region=SI, name="PotentialEquation", variable_name="Potential",
                node_model="PotentialNodeCharge", edge_model="PotentialEdgeFlux", variable_update="log_damp")
    CreateBernoulli(dev, SI)
    gn = "ElectronCharge * (Gn0 + dGn_dn * (Electrons - n_ref) + dGn_dp * (Holes - p_ref))"
    gp = "-ElectronCharge * (Gp0 + dGp_dn * (Electrons - n_ref) + dGp_dp * (Holes - p_ref))"
    for name, expr in (("ElectronGeneration", gn), ("HoleGeneration", gp)):
        CreateNodeModel(dev, SI, name, expr)
        for v in ("Electrons", "Holes"):
            CreateNodeModelDerivative(dev, SI, name, expr, v)
    CreateECE(dev, SI, "mu_n")
    CreateHCE(dev, SI, "mu_p")
    for c in (A, K):
        CreateSiliconDriftDiffusionAtContact(dev, SI, c)
    ds.solve(type="dc", absolute_error=1e10, relative_error=1e-12, maximum_iterations=60)
    return dev, mesh, ni


def _get(dev, nm):
    return np.array(ds.get_node_model_values(device=dev, region=SI, name=nm))


def _current(dev):
    return sum(ds.get_contact_current(device=dev, contact=K, equation=e) for e in (ECE, HCE))


def solve_traps(dev, ni, tau, tol=1e-6, max_outer=60):
    """Outer loop of tfet_dd.solve_self_consistent with bulk SRH as the only source."""
    an = ap = 1.0 / tau
    J_old = None
    for k in range(max_outer):
        n, p = _get(dev, "Electrons"), _get(dev, "Holes")
        R, dRdn, dRdp = srh_linear(n, p, ni, an, ap, ni, ni)       # midgap traps: n1 = p1 = n_i
        vals = {"Gn0": -R, "Gp0": -R, "dGn_dn": -dRdn, "dGn_dp": -dRdp, "dGp_dn": -dRdn,
                "dGp_dp": -dRdp, "n_ref": n, "p_ref": p}
        for nm in EXT:
            ds.set_node_values(device=dev, region=SI, name=nm, values=list(vals[nm]))
        ds.solve(type="dc", absolute_error=1e10, relative_error=1e-12, maximum_iterations=60)
        J = _current(dev)
        if J_old is not None and abs(J - J_old) <= tol * max(abs(J), 1e-30):
            break
        J_old = J
    else:
        raise RuntimeError("outer iterations did not converge")
    n, p = _get(dev, "Electrons"), _get(dev, "Holes")
    R = srh_linear(n, p, ni, an, ap, ni, ni)[0]
    J_int = -Q * float(np.sum(R * _get(dev, "NodeVolume")))      # net generation, integrated
    return dict(J=J, J_int=J_int, outer=k + 1, np_dev=float(np.max(np.abs(n * p / ni**2 - 1.0))))


def fq_current(dev, ni, tau, V_R):
    """Generation current with n, p from the contact quasi-Fermi levels on the solved potential."""
    psi, Vt = _get(dev, "Potential"), K_B_EV * T
    n, p = ni * np.exp((psi - V_R) / Vt), ni * np.exp(-psi / Vt)
    R = srh_linear(n, p, ni, 1.0 / tau, 1.0 / tau, ni, ni)[0]
    return -Q * float(np.sum(R * _get(dev, "NodeVolume")))


def closed_form(ni, L, tau, V_R):
    Vt = K_B_EV * T
    Vbi = Vt * np.log(N_DOP**2 / ni**2)
    v = V_R / Vt
    a = np.exp(-v / 2)
    s = np.sqrt(1 - a * a)
    return Q * ni * L * Vt * (1 - np.exp(-v)) / (2 * tau * (Vbi + V_R)) * 2 * np.log((1 + s) / a) / s


def ramp(dev, V, step=0.1):
    """Reverse-bias the diode (cathode positive) in steps from its present bias."""
    name = GetContactBiasName(K)
    V0 = ds.get_parameter(device=dev, name=name)
    step = step if V <= 2.0 else 0.5
    for v in np.linspace(V0, V, max(2, int(round(abs(V - V0) / step)) + 1))[1:]:
        ds.set_parameter(device=dev, name=name, value=float(v))
        ds.solve(type="dc", absolute_error=1e10, relative_error=1e-12, maximum_iterations=60)


def run():
    rows = []
    mobilities = {"low": (MU_N, MU_P), "high": (1414.0, 470.5)}
    for (mob, (mn, mp)), L_um, tau in itertools.product(mobilities.items(), (0.5, 1.0, 2.0), (1e-6, 1e-8)):
        dev, mesh, ni = build(L_um * 1e-4, mn, mp)
        try:
            z = solve_traps(dev, ni, tau)                              # zero bias
            rows.append(dict(mobility=mob, L_um=L_um, tau_s=tau, V_R=0.0, J=z["J"], J_int=z["J_int"],
                             J_an=0.0, np_dev=z["np_dev"], outer=z["outer"]))
            for V in (0.5, 1.0, 2.0, 10.0, 20.0):
                ramp(dev, V)
                r = solve_traps(dev, ni, tau)
                rows.append(dict(mobility=mob, L_um=L_um, tau_s=tau, V_R=V, J=r["J"], J_int=r["J_int"],
                                 J_an=closed_form(ni, L_um * 1e-4, tau, V), J_fq=fq_current(dev, ni, tau, V),
                                 J_full=Q * ni * L_um * 1e-4 / (2 * tau), np_dev=np.nan, outer=r["outer"]))
        finally:
            ds.delete_device(device=dev)
            ds.delete_mesh(mesh=mesh)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    return df


def write_numbers(df):
    rev = df[df.V_R > 0].copy()
    rev["err"] = rev.J.abs() / rev.J_an - 1.0
    rev["fq"] = rev.J.abs() / rev.J_fq.abs() - 1.0
    rev["cons"] = (rev.J.abs() - rev.J_int.abs()).abs() / rev.J_int.abs()
    hi = rev[rev.V_R >= 10]
    lo = rev[rev.V_R <= 2]
    mob = rev.pivot_table(index=["L_um", "tau_s", "V_R"], columns="mobility", values="J")
    print(rev[["mobility", "L_um", "tau_s", "V_R", "err", "fq", "cons"]].to_string())
    z = df[df.V_R == 0]
    zrel = (z.J.abs() / (Q * silicon.intrinsic_density(T) * z.L_um * 1e-4 / (2 * z.tau_s))).max()
    N = {
        "SrhbN": f"{len(rev)}",
        "SrhbFqMaxPct": f"{100 * rev.fq.abs().max():.2g}",
        "SrhbHiErrMaxPct": f"{100 * hi.err.abs().max():.1f}",
        "SrhbLoErrMaxPct": f"{100 * lo.err.abs().max():.0f}",
        "SrhbMobPct": f"{100 * (mob['high'] / mob['low'] - 1).abs().max():.2g}",
        "SrhbConsPct": f"{100 * rev.cons.max():.1g}",
        "SrhbZeroRel": f"{zrel:.0e}".replace("e-0", "e-").replace("e-", r"\times10^{-") + "}",
        "SrhbNpDev": f"{z.np_dev.max():.0e}".replace("e-0", "e-").replace("e-", r"\times10^{-") + "}",
    }
    with open(OUT_TEX, "w", encoding="utf-8", newline="\n") as f:
        f.write("% generated by src.audit.dd_srh_benchmark -- do not edit\n")
        for k, v in N.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
    return N


if __name__ == "__main__":
    ds.set_parameter(name="info", value=False)
    ds.set_parameter(name="debug_level", value="none")
    d = run()
    print(d.to_string())
    print(write_numbers(d))
