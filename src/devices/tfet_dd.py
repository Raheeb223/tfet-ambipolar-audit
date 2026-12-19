"""Self-consistent 2D drift-diffusion with nonlocal BTBT and interface/bulk TAT generation.

The audit (src.devices.tfet_2d) solves Poisson with two fixed quasi-Fermi levels and integrates
the generation on the converged potential. This module removes that approximation: Poisson and
the electron and hole continuity equations are solved together, and the generation enters the
continuity equations as a source term:

  * nonlocal BTBT (the same path model and calibrated Kane parameters as the audit): every
    tunneling path generates its electron at the conduction-band end and its hole at the
    valence-band end of the path, so the two carriers enter different nodes. The occupation
    factor uses the LOCAL quasi-Fermi levels of the current solution at the two path ends;
  * interface TAT (Hurkx field-enhanced SRH per trap level, as tfet_2d.interface_generation)
    on the Si/oxide row, from the self-consistent n and p there;
  * bulk TAT (Hurkx-enhanced SRH, as tfet_2d.generation).

Coupling: outer (Gummel-type) iterations. In each one, the generation is evaluated on the
current solution; the TAT rates are linearized in n and p with the Hurkx enhancement factors
held fixed (G = G0 + dG/dn (n - n0) + dG/dp (p - p0), so Newton sees their strong carrier
dependence), the BTBT map is held fixed, and the coupled Poisson/continuity system is solved by
Newton. The loop stops when the drain current changes by less than `tol` (relative).

ASSUMPTIONS (logged): Boltzmann statistics, low-field mobilities only (constant, default the
low-end values of src.audit.qf_validity, which maximize the quasi-Fermi-level drops, or
doping-dependent after Masetti with mu_n = mu_p = DOPING; no field or surface degradation),
traps uncharged (as in the
main analysis), carrier contacts in equilibrium. Units: cm, V, eV; currents in A/um.
"""

import numpy as np

from src.constants import K_B_EV, Q
from src.devices import tfet_2d as t
from src.devsim_env import devsim as ds
from src.materials import silicon
from src.physics import hurkx_tat, kane_btbt, nonlocal_btbt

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
    CreateOxideContact,
    CreateSiliconDriftDiffusionAtContact,
    GetContactBiasName,
)

SI, OX, SRC, DRN = t.SI, t.OX, t.SRC, t.DRN
ECE, HCE = "ElectronContinuityEquation", "HoleContinuityEquation"
EXT = ("Gn0", "Gp0", "dGn_dn", "dGn_dp", "dGp_dn", "dGp_dp", "n_ref", "p_ref")
MU_N, MU_P = 70.0, 50.0          # cm^2/Vs, low-end (as src.audit.qf_validity)
DOPING = "doping"                 # mobility sentinel: doping-dependent (Masetti) mobility
# Newton relative-update criterion: 1e-12 for every run in the paper except the single-gate SOI
# geometry and the LDD device in the 20 nm film. Their coupled solve converges quadratically to
# a relative update of ~1e-8 and then jitters at a round-off floor of 1e-11..1e-7 without
# diverging, so 1e-12 is never met; there 1e-6 is used (src.audit.dd_check --rel-error; the
# quadratic step from it lands at ~1e-8). Control: on the double-gate reference at D_it = 1e12
# the two criteria give the same terminal currents to 4e-8 relative.
REL_ERROR = 1e-12
# Masetti et al., IEEE TED 30, 764 (1983), Si at 300 K, leading Caughey-Thomas term
# (mu_min, mu_max, C_r, alpha); the small mu_1/C_s high-doping correction is omitted
MASETTI = {"n": (68.5, 1414.0, 9.20e16, 0.711), "p": (44.9, 470.5, 2.23e17, 0.719)}


def masetti(N, carrier):
    """Low-field mobility (cm^2/Vs) at total ionized doping N (cm^-3)."""
    mn, mx, cr, a = MASETTI[carrier]
    return mn + (mx - mn) / (1.0 + (np.asarray(N, float) / cr) ** a)


# ------------------------------------------------------------------ generation ----

def _fermi(E, Ef, kT):
    return 0.5 * (1.0 - np.tanh(0.5 * (E - Ef) / kT))


def quasi_fermi_energies(psi, n, p, ni, Vt):
    """Electron and hole quasi-Fermi ENERGIES (eV, same convention as Ec = -psi + Eg/2)."""
    phin = psi - Vt * np.log(np.maximum(n, 1e-300) / ni)
    phip = psi + Vt * np.log(np.maximum(p, 1e-300) / ni)
    return -phin, -phip


def nonlocal_maps(coord, Ec, Ev, Efn, Efp, widths, A, B, Eg, P, kT, dE):
    """Pair-generation rates of the nonlocal BTBT paths along the lines of a 2D band diagram.

    Ec, Ev, Efn, Efp: (n_lines, n_coord); widths: (n_lines,) cm. Returns (gn, gp, I) where
    gn / gp (pairs s^-1 per cm of depth, same shape) put each path's electron at its
    conduction-band end and its hole at its valence-band end, and I (A/cm) is the total,
    equal to sum_j line_current(...) * widths[j] (tests/test_tfet_dd.py).
    """
    gn, gp = np.zeros_like(Ec), np.zeros_like(Ec)
    I = 0.0
    for j in range(Ec.shape[0]):
        ec, ev = Ec[j], Ev[j]
        E_lo, E_hi = ec.min(), ev.max()
        if E_hi <= E_lo:
            continue
        E = np.arange(E_lo + 0.5 * dE, E_hi, dE)
        k, xv, xc, iv, ic = nonlocal_btbt._all_paths(coord, ec, ev, E)
        if not k.size:
            continue
        F = Eg / np.abs(xc - xv)
        occ = _fermi(E[k], Efp[j][iv], kT) - _fermi(E[k], Efn[j][ic], kT)
        dJ = Q * A * F ** (P - 1.0) * np.exp(-B / F) * occ * dE        # A/cm^2 per path
        rate = dJ * widths[j] / Q                                      # pairs/s per cm depth
        np.add.at(gn[j], ic, rate)
        np.add.at(gp[j], iv, rate)
        I += float(np.sum(dJ)) * widths[j]
    return gn, gp, I


def srh_linear(n, p, ni, an, ap, n1, p1, k=1.0):
    """R = k (np - ni^2) / ((n + n1)/ap + (p + p1)/an) and its n- and p-derivatives.

    With an = sigma_n (1 + Gamma_n), ap = sigma_p (1 + Gamma_p) and k = N v_th this is the
    interface rate of tfet_2d.interface_generation; with an = (1 + Gamma_n)/tau_n,
    ap = (1 + Gamma_p)/tau_p and k = 1 it is hurkx_tat.hurkx_srh_rate. The Gammas are frozen.
    """
    D = (n + n1) / ap + (p + p1) / an
    num = n * p - ni**2
    R = k * num / D
    dRdn = k * (p * D - num / ap) / D**2
    dRdp = k * (n * D - num / an) / D**2
    return R, dRdn, dRdp


def generation_maps(sol, cfg):
    """Source terms on the tensor grid for the current solution.

    Returns dict with Gn0, Gp0 (cm^-3 s^-1, + = generation), the derivatives dGn_dn, dGn_dp,
    dGp_dn, dGp_dp, and the component currents (A/cm of the simulated structure) I_btbt,
    I_it, I_bulk evaluated on this solution.
    """
    ph = cfg["physics"]
    T = sol.T
    kT = K_B_EV * T
    Eg = float(silicon.bandgap(T))
    ni = float(silicon.intrinsic_density(T))
    Nc, Nv = float(silicon.nc(T)), float(silicon.nv(T))
    F = t.field_magnitude(sol)
    vol = sol.vol
    shp = sol.psi.shape
    out = {k: np.zeros(shp) for k in ("Gn0", "Gp0", "dGn_dn", "dGn_dp", "dGp_dn", "dGp_dp")}

    # nonlocal BTBT, rows and columns; the larger is used (as tfet_2d.generation)
    b = ph["btbt"]
    A, B = kane_btbt.kane_params_at_T(b.get("nonlocal_A_cm3s", b["A_cm3s"]), b.get("nonlocal_B_Vcm", b["B_Vcm"]),
                                      float(silicon.bandgap(300.0)), Eg)
    Ec, Ev = -sol.psi + 0.5 * Eg, -sol.psi - 0.5 * Eg
    Efn, Efp = quasi_fermi_energies(sol.psi, sol.n, sol.p, ni, kT)
    gx = nonlocal_maps(sol.x, Ec, Ev, Efn, Efp, t._row_widths(sol.y), A, B, Eg, b["P"], kT, b["nonlocal_dE_eV"])
    best = gx
    if b.get("nonlocal_vertical", False):
        gy = nonlocal_maps(sol.y, Ec.T, Ev.T, Efn.T, Efp.T, t._row_widths(sol.x), A, B, Eg, b["P"], kT,
                           b["nonlocal_dE_eV"])
        gy = (gy[0].T, gy[1].T, gy[2])
        if gy[2] > gx[2]:
            best = gy
    out["Gn0"] += best[0] / vol
    out["Gp0"] += best[1] / vol
    out["I_btbt"] = best[2]                          # A/cm (nonlocal_maps already includes q)
    out["btbt_dir"] = "y" if best is not gx else "x"

    # bulk TAT (Hurkx), G = -R
    tb = ph["tat_bulk"]
    out["I_bulk"] = 0.0
    if tb["enabled"]:
        Et = tb["trap_level_eV_from_midgap"]
        n1, p1 = ni * np.exp(Et / kT), ni * np.exp(-Et / kT)
        gn = hurkx_tat.gamma_fast(F, hurkx_tat.tunneling_energy_range(sol.n, ni, Nc, kT, 0.5 * Eg - Et), T, tb["m_tunnel"])
        gp = hurkx_tat.gamma_fast(F, hurkx_tat.tunneling_energy_range(sol.p, ni, Nv, kT, 0.5 * Eg + Et), T, tb["m_tunnel"])
        R, dn, dp = srh_linear(sol.n, sol.p, ni, (1.0 + gn) / tb["tau_n_s"], (1.0 + gp) / tb["tau_p_s"], n1, p1)
        for s in ("n", "p"):
            out[f"G{s}0"] -= R
            out[f"dG{s}_dn"] -= dn
            out[f"dG{s}_dp"] -= dp
        out["I_bulk"] = Q * float(np.sum(-R * vol))

    # interface TAT on row 0 (sheet rate -> node density with the row-0 node area)
    it = ph["interface_traps"]
    out["I_it"] = 0.0
    if it["enabled"]:
        n, p, Fi = sol.n[0], sol.p[0], F[0]
        Et, dEt = t.interface_levels(it, Eg)
        sig_n = it.get("sigma_n_cm2", it["sigma_cm2"])
        sig_p = it.get("sigma_p_cm2", it["sigma_cm2"])
        m = it.get("m_tunnel", hurkx_tat.M_HURKX)
        space = t.dit_spatial(it, sol.x, cfg)
        R, dn, dp = (np.zeros_like(n) for _ in range(3))
        for e in Et:
            N = it["D_it_cm2eV"] * t.dit_shape(it, e, Eg) * dEt * space
            n1, p1 = ni * np.exp(e / kT), ni * np.exp(-e / kT)
            if it["field_enhanced"]:
                gn = t.interface_gamma(it, Fi, hurkx_tat.tunneling_energy_range(n, ni, Nc, kT, 0.5 * Eg - e), T, m)
                gp = t.interface_gamma(it, Fi, hurkx_tat.tunneling_energy_range(p, ni, Nv, kT, 0.5 * Eg + e), T, m)
            else:
                gn = gp = 0.0
            r, a, c = srh_linear(n, p, ni, sig_n * (1.0 + gn), sig_p * (1.0 + gp), n1, p1, N * it["v_th_cms"])
            R += r; dn += a; dp += c
        w = t._row_widths(sol.x) / vol[0]
        for s in ("n", "p"):
            out[f"G{s}0"][0] -= R * w
            out[f"dG{s}_dn"][0] -= dn * w
            out[f"dG{s}_dp"][0] -= dp * w
        out["I_it"] = Q * float(np.sum(-R * t._row_widths(sol.x)))
    return out


# ---------------------------------------------------------------------- device ----

class Nodes:
    """Map between DEVSIM node order in the Si region and the (ny, nx) tensor grid."""

    def __init__(self, name):
        get = lambda nm: np.array(ds.get_node_model_values(device=name, region=SI, name=nm))  # noqa: E731
        self.name = name
        self.x, self.y = get("x"), get("y")
        self.xs = np.unique(np.round(self.x, 14))
        self.ys = np.unique(np.round(self.y, 14))
        self.ix = np.searchsorted(self.xs, np.round(self.x, 14))
        self.iy = np.searchsorted(self.ys, np.round(self.y, 14))

    def grid(self, a):
        g = np.empty((len(self.ys), len(self.xs)))
        g[self.iy, self.ix] = a
        return g

    def nodes(self, g):
        return np.ascontiguousarray(g[self.iy, self.ix])


def _si_dd(device, cfg, mu_n, mu_p):
    T = cfg["temperature_K"]
    ni = float(silicon.intrinsic_density(T))
    from src.constants import EPS0_F_PER_CM
    par = dict(Permittivity=silicon.EPS_R * EPS0_F_PER_CM, ElectronCharge=Q, n_i=ni, V_t=K_B_EV * T)
    if mu_n != DOPING:
        par.update(mu_n=mu_n, mu_p=mu_p)
    for k, v in par.items():
        ds.set_parameter(device=device, region=SI, name=k, value=float(v))
    acc, don = t.doping_expressions(cfg)
    CreateNodeModel(device, SI, "Acceptors", acc)
    if cfg["doping"].get("drain_profile"):
        xn = np.array(ds.get_node_model_values(device=device, region=SI, name="x"))
        ds.node_solution(device=device, region=SI, name="Donors")
        ds.set_node_values(device=device, region=SI, name="Donors", values=list(t.doping_numpy(cfg, xn)[1]))
    else:
        CreateNodeModel(device, SI, "Donors", don)
    CreateNodeModel(device, SI, "NetDoping", "Donors - Acceptors")
    nn = len(ds.get_node_model_values(device=device, region=SI, name="x"))
    for nm in EXT:
        ds.node_solution(device=device, region=SI, name=nm)
        ds.set_node_values(device=device, region=SI, name=nm, values=[0.0] * nn)
    for v in ("Potential", "Electrons", "Holes"):
        CreateSolution(device, SI, v)
    pnc = "-ElectronCharge * kahan3(Holes, -Electrons, NetDoping)"
    CreateNodeModel(device, SI, "PotentialNodeCharge", pnc)
    for v in ("Electrons", "Holes"):
        CreateNodeModelDerivative(device, SI, "PotentialNodeCharge", pnc, v)
    for name, expr in (("ElectricField", "(Potential@n0 - Potential@n1)*EdgeInverseLength"),
                       ("PotentialEdgeFlux", "Permittivity * ElectricField")):
        CreateEdgeModel(device, SI, name, expr)
        CreateEdgeModelDerivatives(device, SI, name, expr, "Potential")
    ds.equation(device=device, region=SI, name="PotentialEquation", variable_name="Potential",
                node_model="PotentialNodeCharge", edge_model="PotentialEdgeFlux", variable_update="log_damp")
    CreateBernoulli(device, SI)
    gn = "ElectronCharge * (Gn0 + dGn_dn * (Electrons - n_ref) + dGn_dp * (Holes - p_ref))"
    gp = "-ElectronCharge * (Gp0 + dGp_dn * (Electrons - n_ref) + dGp_dp * (Holes - p_ref))"
    for name, expr in (("ElectronGeneration", gn), ("HoleGeneration", gp)):
        CreateNodeModel(device, SI, name, expr)
        for v in ("Electrons", "Holes"):
            CreateNodeModelDerivative(device, SI, name, expr, v)
    if mu_n == DOPING:
        # node mobilities from the total doping, averaged onto the edges; they do not depend
        # on the solution variables, so their derivatives are zero
        for c, nm in (("n", "mu_n"), ("p", "mu_p")):
            mn, mx, cr, a = MASETTI[c]
            CreateNodeModel(device, SI, f"{nm}_node",
                            f"{mn} + {mx - mn} / (1 + pow((Donors + Acceptors) / {cr}, {a}))")
            ds.edge_from_node_model(device=device, region=SI, node_model=f"{nm}_node")
            CreateEdgeModel(device, SI, nm, f"0.5 * ({nm}_node@n0 + {nm}_node@n1)")
    CreateECE(device, SI, "mu_n")
    CreateHCE(device, SI, "mu_p")
    for c in (SRC, DRN):
        bias = GetContactBiasName(c)
        ds.set_parameter(device=device, name=bias, value=0.0)
        expr = f"Potential - {bias} - V_t * asinh(NetDoping / (2 * n_i))"
        name = f"{c}nodemodel"
        ds.contact_node_model(device=device, contact=c, name=name, equation=expr)
        ds.contact_node_model(device=device, contact=c, name=f"{name}:Potential", equation="1")
        ds.contact_equation(device=device, contact=c, name="PotentialEquation", node_model=name,
                            edge_charge_model="PotentialEdgeFlux")
        CreateSiliconDriftDiffusionAtContact(device, SI, c)


def build_dd(cfg, mu_n=MU_N, mu_p=MU_P):
    k = next(t._ids)
    dev = t.Device(cfg=cfg, name=f"tfetdd_{k}", mesh=f"tfetdd_mesh_{k}", has_drain_gate=False)
    dev.has_drain_gate = t._build(dev.mesh, dev.name, cfg)
    _si_dd(dev.name, cfg, mu_n, mu_p)
    t._ox_models(dev.name, cfg)
    for c in t.GATES[: 2 if dev.has_drain_gate else 1]:
        ds.set_parameter(device=dev.name, name=GetContactBiasName(c), value=0.0)
        CreateOxideContact(dev.name, OX, c)
    t._interface(dev.name)
    return dev


def _precision(on):
    for k in ("extended_solver", "extended_model", "extended_equation"):
        ds.set_parameter(name=k, value=on)


def _get(dev, region, nm):
    return np.array(ds.get_node_model_values(device=dev.name, region=region, name=nm))


def load_initial(dd, fq):
    """Copy the fixed-quasi-Fermi solution of device `fq` (same config, same bias) into `dd`."""
    for r in (SI, OX):
        if not np.allclose(_get(dd, r, "x"), _get(fq, r, "x")) or not np.allclose(_get(dd, r, "y"), _get(fq, r, "y")):
            raise RuntimeError("meshes differ")
        ds.set_node_values(device=dd.name, region=r, name="Potential", values=list(_get(fq, r, "Potential")))
    for nm in ("Electrons", "Holes"):
        ds.set_node_values(device=dd.name, region=SI, name=nm, values=list(_get(fq, SI, nm)))
    dd.set_bias(fq.Vg, fq.Vd)


def extract_dd(dev, nodes):
    g = lambda nm: nodes.grid(_get(dev, SI, nm))  # noqa: E731
    return t.Solution(x=nodes.xs, y=nodes.ys, psi=g("Potential"), n=g("Electrons"), p=g("Holes"),
                      vol=g("NodeVolume"), Vg=dev.Vg, Vd=dev.Vd, T=dev.cfg["temperature_K"])


def contact_currents(dev):
    """(I_drain, I_source) in A/um (both halves for the double gate)."""
    h = 1 if t.single_gate(dev.cfg) else 2
    out = []
    for c in (DRN, SRC):
        I = sum(ds.get_contact_current(device=dev.name, contact=c, equation=e) for e in (ECE, HCE))
        out.append(t._per_um_base(I, h))
    return tuple(out)


SOLVED = {SI: ("Potential", "Electrons", "Holes"), OX: ("Potential",)}


def _snapshot(dd):
    return {(r, nm): _get(dd, r, nm) for r, names in SOLVED.items() for nm in names}


def _restore(dd, snap):
    for (r, nm), v in snap.items():
        ds.set_node_values(device=dd.name, region=r, name=nm, values=list(v))


def _newton(dd, nodes, vals, lam=1.0):
    for nm in EXT:
        v = vals[nm] if nm in ("n_ref", "p_ref") else lam * vals[nm]
        ds.set_node_values(device=dd.name, region=SI, name=nm, values=list(nodes.nodes(v)))
    ds.solve(type="dc", absolute_error=1e10, relative_error=REL_ERROR, maximum_iterations=60)


def _newton_continued(dd, nodes, vals, lam0=1e-4, verbose=False):
    """Newton with the frozen source terms at full strength; on failure, restore and ramp the
    source strength lam geometrically from lam0 to 1 (a homotopy on the generation)."""
    snap = _snapshot(dd)
    try:
        _newton(dd, nodes, vals)
        return
    except ds.error:
        _restore(dd, snap)
    lam, fac = lam0, 10.0
    while True:
        snap = _snapshot(dd)
        try:
            _newton(dd, nodes, vals, lam)
        except ds.error:
            _restore(dd, snap)
            lam /= fac
            fac = np.sqrt(fac)
            lam *= fac
            if fac < 1.05:
                raise RuntimeError("generation homotopy failed")
            continue
        if verbose:
            print(f"    lam={lam:.3g} ok")
        if lam >= 1.0:
            return
        lam = min(1.0, lam * fac)


def solve_self_consistent(dd, cfg, nodes, tol=1e-3, max_outer=40, verbose=False, homotopy=True):
    """Outer iterations of generation update + coupled Newton solve. Returns a result dict."""
    hist = []
    I_old = None
    for k in range(max_outer):
        sol = extract_dd(dd, nodes)
        g = generation_maps(sol, cfg)
        vals = dict(g, n_ref=sol.n, p_ref=sol.p)
        if homotopy:
            _newton_continued(dd, nodes, vals, verbose=verbose)
        else:
            _newton(dd, nodes, vals)
        Id, Is = contact_currents(dd)
        h = 1 if t.single_gate(cfg) else 2
        hist.append(dict(it=k, I_drain=Id, I_source=Is,
                         I_gen=t._per_um_base(g["I_btbt"] + g["I_it"] + g["I_bulk"], h)))
        if verbose:
            print(hist[-1])
        if I_old is not None and abs(Id - I_old) <= tol * abs(Id):
            break
        I_old = Id
    else:
        raise RuntimeError("outer iterations did not converge")
    sol = extract_dd(dd, nodes)
    g = generation_maps(sol, cfg)
    h = 1 if t.single_gate(cfg) else 2
    return dict(I_drain=Id, I_source=Is, outer=len(hist), btbt_dir=g["btbt_dir"], Vg=dd.Vg,
                I_btbt=t._per_um_base(g["I_btbt"], h), I_it=t._per_um_base(g["I_it"], h),
                I_bulk=t._per_um_base(g["I_bulk"], h), sol=sol)


def _first_point(dd, cfg, nodes, verbose=False):
    """First bias point; if the direct solve fails, continue in the interface-trap density
    (D_it x 1e-4 ... x 1, factor 10, subdivided on failure), each step self-consistent."""
    snap = _snapshot(dd)
    try:
        return solve_self_consistent(dd, cfg, nodes, verbose=verbose)
    except (ds.error, RuntimeError):
        _restore(dd, snap)
    it = cfg["physics"]["interface_traps"]
    if not it["enabled"]:
        raise RuntimeError("first point failed without interface traps")
    D = it["D_it_cm2eV"]
    f, fac = 1e-4, 10.0
    while True:
        c = t.variant(cfg)
        c["physics"]["interface_traps"]["D_it_cm2eV"] = D * f
        snap = _snapshot(dd)
        try:
            r = solve_self_consistent(dd, c, nodes, verbose=verbose)
        except (ds.error, RuntimeError):
            _restore(dd, snap)
            f /= fac
            fac = np.sqrt(fac)
            f *= fac
            if fac < 1.05:
                raise RuntimeError("trap-density continuation failed")
            continue
        if f >= 1.0:
            return r
        f = min(1.0, f * fac)


class SweepError(RuntimeError):
    """Gate continuation failed; `partial` holds the points solved before the failure."""

    def __init__(self, msg, partial):
        super().__init__(msg)
        self.partial = partial


def sweep(cfg, Vg_list, Vd=None, step=0.05, min_step=0.005, verbose=False, mu_n=MU_N, mu_p=MU_P):
    """Self-consistent solutions along a gate sweep (ordered from the off state outwards).

    The first point starts from the fixed-quasi-Fermi solution; each later point is reached by
    gate-bias continuation from the previous self-consistent solution (the generated carriers
    then build up gradually, which a homotopy in the generation strength alone does not
    achieve where they are minority carriers). Returns a list of result dicts.
    """
    Vd = cfg["bias"]["V_drain"] if Vd is None else Vd
    fq = t.build(cfg)
    try:
        t.ramp_to(fq, Vg_list[0], Vd)
        dd = build_dd(cfg, mu_n, mu_p)
        nodes = Nodes(dd.name)
        load_initial(dd, fq)
    finally:
        fq.delete()
    ds.set_parameter(name="info", value=False)
    out = []
    try:
        out.append(_first_point(dd, cfg, nodes, verbose))
        for Vg in Vg_list[1:]:
            V = dd.Vg
            h = step
            while abs(Vg - V) > 1e-12:
                Vn = V + np.sign(Vg - V) * min(h, abs(Vg - V))
                snap = _snapshot(dd)
                dd.set_bias(Vn, Vd)
                try:
                    r = solve_self_consistent(dd, cfg, nodes, verbose=verbose, homotopy=False)
                    V = Vn
                    h = min(step, 1.5 * h)
                except (ds.error, RuntimeError):
                    _restore(dd, snap)
                    dd.set_bias(V, Vd)
                    h /= 2.0
                    if h < min_step:
                        raise SweepError(f"gate continuation failed at Vg={V:+.3f} -> {Vg:+.3f}", out)
            out.append(r)
    finally:
        dd.delete()
    return out
