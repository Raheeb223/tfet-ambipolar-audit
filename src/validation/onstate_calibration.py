"""Separate on-state calibration of the nonlocal BTBT model (cross-calibration test).

Question: the production nonlocal (A, B) come from Si junction data only; they reproduce the
measured ambipolar branch (Wan 2011) but underestimate the measured on-state branch (Biswas
2012). Does a calibration that *does* fit the on-state branch change the audit conclusions?

Procedure (no new device solves: every cached electrostatic solution is reduced once to
parameter-free BTBT terms, tfet_2d.btbt_terms, so any (A, B) costs only a weighted sum):
  1. ON-STATE FIT: fit (log10 A, B) at P = 2.5 to the measured on-state points of Biswas 2012
     Fig. 3 (V_GS >= 1 V, V_D = 0.5, 1.0, 1.5 V), production row/column paths, nominal SiO2
     D_it, at each a-priori implant offset (0, 10, 20 nm; 10 nm central).
  2. JOINT FIT: one (A, B) fitted to junction + on-state data together (equal weight per set).
  3. HOLD-OUT SCORES for production, on-state and joint parameters:
       - Si junction data (Fair & Wivell; Stork & Isaac), rms in decades;
       - Wan 2011 ambipolar branches, the same metrics as the paper (pooled rms over all
         devices; rms on the strongly leaking L_IN = 10 nm devices), at nominal D_it;
       - Biswas on-state, mean error and rms.
  4. AUDIT: S_0 and D_x = I_0 / a of the four techniques at V_GS = -1, -0.6, -0.2 V (300 K,
     nominal traps) with each parameter set.

Run: python -m src.validation.onstate_calibration
     -> results/validation/onstate_cal/{terms_*.npz, fits.json, scores.csv, audit.csv}
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.calibration import btbt_calibration as bc
from src.config import load_yaml
from src.devices import tfet_2d as t
from src.uq import btbt_uq

OUT = os.path.join("results", "validation", "onstate_cal")
CACHE = os.path.join("results", "validation", "cache")
CAL = os.path.join("results", "calibration", "btbt_calibration.json")
DIG = os.path.join("data", "digitized")
OFFSETS = (0.0, 10.0, 20.0)
BIS_VD = {"0p5": 0.5, "1p0": 1.0, "1p5": 1.5}
VG_MIN_ON = 1.0
D_BIS = 1e10                                  # nominal SiO2 D_it (as in the paper's check)
WAN = {"sio2": dict(L=(10, 25, 40, 50), fig="fig6b", D=1e10),
       "hfo2": dict(L=(10, 25, 50), fig="fig8a", D=1e11)}
FLOOR = 10 ** -12.7
VG_AUDIT = (-1.0, -0.6, -0.2)


# ------------------------------------------------------------------ parameter-free terms
def _reduce(path):
    """Per cached solution: nonlocal row/column terms, bulk TAT and interface slope."""
    cfg, sols = t.load_saved(path)
    c = t.variant(cfg)
    c["physics"]["btbt"]["model"] = "local"            # skip the (A, B)-dependent nonlocal sum
    c["physics"]["btbt"]["nonlocal_vertical"] = True
    c["physics"]["interface_traps"]["D_it_cm2eV"] = 1.0
    rows = []
    for s in sols:
        tm = t.btbt_terms(s, c)
        r, _ = t.generation(s, c)
        rows.append(dict(Vg=s.Vg, Vd=s.Vd, x=tm["nonlocal_x"], y=tm["nonlocal_y"],
                         tat=r["I_tat_bulk"], a=r["I_it"]))
    return rows


def terms(name, path):
    f = os.path.join(OUT, f"terms_{name}.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return list(z["rows"])
    rows = _reduce(path)
    np.savez_compressed(f, rows=np.array(rows, dtype=object))
    print("reduced", name, len(rows), flush=True)
    return rows


def i_nl(row, A, B):
    return max(t.btbt_from_terms(row["x"], A, B), t.btbt_from_terms(row["y"], A, B))


# ------------------------------------------------------------------ data sets
def biswas_measured(key):
    d = pd.read_csv(os.path.join(DIG, f"biswas2012_fig3_VD{key}.csv"))
    return d.VGS_V.to_numpy(), d.ID_Aum.to_numpy()


def wan_measured(dev, L):
    d = pd.read_csv(os.path.join(DIG, f"wan2011_{WAN[dev]['fig']}_LIN{L}.csv"))
    return d.VGS_V.to_numpy(), d.ID_Aum.to_numpy()


def biswas_res(rows, A, B):
    """Residuals log10(sim/meas) on the on-state points, all three V_D."""
    out = []
    for key, Vd in BIS_VD.items():
        Vm, Im = biswas_measured(key)
        ok = Vm >= VG_MIN_ON
        g = sorted((r for r in rows if np.isclose(r["Vd"], Vd)), key=lambda r: r["Vg"])
        Vs = np.array([r["Vg"] for r in g])
        Is = np.array([i_nl(r, A, B) + r["tat"] + D_BIS * r["a"] for r in g])
        out.append(np.log10(10 ** np.interp(Vm[ok], Vs, np.log10(Is)) / Im[ok]))
    return np.concatenate(out)


def wan_res(wterms, A, B, off):
    """{(dev, L): residuals} on the Wan ambipolar branches at nominal D_it."""
    out = {}
    for dev, spec in WAN.items():
        for L in spec["L"]:
            Vm, Im = wan_measured(dev, L)
            ok = Im > FLOOR
            if ok.sum() < 3:
                continue
            g = sorted(wterms[(dev, L, off)], key=lambda r: r["Vg"])
            Vs = np.array([r["Vg"] for r in g])
            Is = np.array([i_nl(r, A, B) + r["tat"] + spec["D"] * r["a"] for r in g])
            out[(dev, L)] = np.log10(10 ** np.interp(Vm[ok], Vs, np.log10(Is)) / Im[ok])
    return out


def junction_res(cal, A, B):
    F, J = np.array(cal["data"]["F_Vcm"]), np.array(cal["data"]["J_Acm2"])
    return np.log10(bc.j_nonlocal(F, A, B, bc.EG_300 + 1.0)) - np.log10(J)


# ------------------------------------------------------------------ fits
def _fit(resfun, p0):
    sol = least_squares(lambda p: resfun(10 ** p[0], p[1] * 1e7), x0=[p0[0], p0[1] / 1e7],
                        x_scale=[1.0, 0.1], method="trf")
    r = sol.fun
    dof = max(len(r) - 2, 1)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * float(r @ r) / dof
    sd = np.sqrt(np.diag(cov))
    return dict(A=float(10 ** sol.x[0]), log10A=float(sol.x[0]), B=float(sol.x[1] * 1e7),
                sd_log10A=float(sd[0]), sd_B=float(sd[1] * 1e7),
                m_r=float(bc.reduced_mass_from_B(sol.x[1] * 1e7)),
                rms_dec=float(np.sqrt(np.mean(r ** 2))), n=int(len(r)))


def main():
    os.makedirs(OUT, exist_ok=True)
    cal = json.load(open(CAL))
    prod = dict(A=cal["nonlocal"]["A"], B=cal["nonlocal"]["B"])
    p0 = (cal["nonlocal"]["log10A"], cal["nonlocal"]["B"])

    bterms = {off: terms(f"biswas_off{off:g}", os.path.join(CACHE, f"biswas_off{off:g}.npz"))
              for off in OFFSETS}
    wterms = {(dev, L, off): terms(f"wan_{dev}_L{L}_off{off:g}",
                                   os.path.join(CACHE, f"wan_{dev}_L{L}_off{off:g}.npz"))
              for dev, spec in WAN.items() for L in spec["L"] for off in OFFSETS}

    fits = {"production": {off: prod for off in OFFSETS}, "onstate": {}, "joint": {}}
    for off in OFFSETS:
        fits["onstate"][off] = _fit(lambda A, B: biswas_res(bterms[off], A, B), p0)
        nj, nb = len(junction_res(cal, *p0)), len(biswas_res(bterms[off], 10 ** p0[0], p0[1]))

        def joint(A, B, off=off):
            return np.concatenate([junction_res(cal, A, B) / np.sqrt(nj),
                                   biswas_res(bterms[off], A, B) / np.sqrt(nb)])
        fits["joint"][off] = _fit(joint, p0)
        print(off, "onstate", fits["onstate"][off], "\n   joint", fits["joint"][off], flush=True)

    rows = []
    for name, per_off in fits.items():
        for off in OFFSETS:
            A, B = per_off[off]["A"], per_off[off]["B"]
            rj = junction_res(cal, A, B)
            rb = biswas_res(bterms[off], A, B)
            rw = wan_res(wterms, A, B, off)
            allw = np.concatenate(list(rw.values()))
            ten = [np.sqrt(np.mean(rw[(d, 10)] ** 2)) for d in WAN]
            rows.append(dict(params=name, offset_nm=off, A=A, B=B,
                             m_r=bc.reduced_mass_from_B(B),
                             junction_rms=float(np.sqrt(np.mean(rj ** 2))),
                             junction_bias=float(rj.mean()),
                             onstate_rms=float(np.sqrt(np.mean(rb ** 2))), onstate_bias=float(rb.mean()),
                             wan_pooled_rms=float(np.sqrt(np.mean(allw ** 2))),
                             wan_pooled_bias=float(allw.mean()),
                             wan_L10_rms_min=float(min(ten)), wan_L10_rms_max=float(max(ten)),
                             **{f"wan_{d}_L{L}_bias": float(v.mean()) for (d, L), v in rw.items()}))
    scores = pd.DataFrame(rows)
    scores.to_csv(os.path.join(OUT, "scores.csv"), index=False)
    print(scores.round(2).to_string(index=False))

    # audit metrics with each parameter set (central offset only: the audit devices have none)
    audit = load_yaml("configs/audit_calibrated.yaml")
    arows = []
    for Vg in VG_AUDIT:
        tms = {d: btbt_uq.device_terms(audit, d, 300.0, Vg) for d in audit["devices"]}
        for name in fits:
            A, B = fits[name][10.0]["A"], fits[name][10.0]["B"]
            I0, a = {}, {}
            for d, (tm, i_it, i_tb) in tms.items():
                I0[d] = max(t.btbt_from_terms(tm["nonlocal_x"], A, B),
                            t.btbt_from_terms(tm["nonlocal_y"], A, B)) + i_tb
                a[d] = i_it
            for d in audit["devices"]:
                if d == "reference":
                    continue
                arows.append(dict(params=name, Vg=Vg, device=d, I0=I0[d], a=a[d],
                                  S0=float(np.log10(I0["reference"] / I0[d])),
                                  S_inf=float(np.log10(a["reference"] / a[d])),
                                  Dx=float(I0[d] / a[d]),
                                  S_1e11=float(np.log10((I0["reference"] + 1e11 * a["reference"]) /
                                                        (I0[d] + 1e11 * a[d]))),
                                  S_1e12=float(np.log10((I0["reference"] + 1e12 * a["reference"]) /
                                                        (I0[d] + 1e12 * a[d])))))
    aud = pd.DataFrame(arows)
    aud.to_csv(os.path.join(OUT, "audit.csv"), index=False)
    print(aud.to_string(index=False))
    json.dump({k: {str(o): v for o, v in d.items()} for k, d in fits.items()},
              open(os.path.join(OUT, "fits.json"), "w"), indent=1)


def _tex_num(x):
    m, e = f"{x:.1e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def write_numbers(path=os.path.join("paper", "generated", "numbers_onstate.tex")):
    """Paper macros from scores.csv / audit.csv (no recomputation)."""
    sc = pd.read_csv(os.path.join(OUT, "scores.csv"))
    au = pd.read_csv(os.path.join(OUT, "audit.csv"))
    s = {p: sc[(sc.params == p) & (sc.offset_nm == 10.0)].iloc[0] for p in sc.params.unique()}
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "all"}
    near = au[(au.Vg == -0.2) & (au.params == "onstate")]
    joint = au[au.params == "joint"].set_index(["Vg", "device"]).Dx
    prod = au[au.params == "production"].set_index(["Vg", "device"]).Dx
    jshift = float(np.abs(np.log10(joint / prod)).max())
    on1 = au[(au.Vg == -1.0) & (au.params == "onstate")]
    p1 = au[(au.Vg == -1.0) & (au.params == "production")]
    m = {
        "nOnLogA": f"{s['onstate'].A and np.log10(s['onstate'].A):.1f}",
        "nOnB": f"{s['onstate'].B / 1e6:.1f}",
        "nOnMr": f"{s['onstate'].m_r:.3f}",
        "nOnRmsOn": f"{s['onstate'].onstate_rms:.2f}",
        "nOnRmsJunc": f"{s['onstate'].junction_rms:.1f}",
        "nOnBiasJunc": f"{s['onstate'].junction_bias:.1f}",
        "nOnWanPooled": f"{s['onstate'].wan_pooled_rms:.1f}",
        "nProdWanPooled": f"{s['production'].wan_pooled_rms:.1f}",
        "nOnWanTenLo": f"{s['onstate'].wan_L10_rms_min:.1f}",
        "nOnWanTenHi": f"{s['onstate'].wan_L10_rms_max:.1f}",
        "nProdWanTenLo": f"{s['production'].wan_L10_rms_min:.1f}",
        "nProdWanTenHi": f"{s['production'].wan_L10_rms_max:.1f}",
        "nProdRmsJunc": f"{s['production'].junction_rms:.2f}",
        "nJointRmsJunc": f"{s['joint'].junction_rms:.2f}",
        "nJointShortOn": f"{-s['joint'].onstate_bias:.1f}",
        "nProdShortOn": f"{-s['production'].onstate_bias:.1f}",
        "nJointMr": f"{s['joint'].m_r:.2f}",
        # comparison table (Sec. 5.2): A, B, on-state rms and Wan rms per parameter set
        "nProdLogA": f"{np.log10(s['production'].A):.1f}",
        "nProdB": f"{s['production'].B / 1e6:.1f}",
        "nProdMr": f"{s['production'].m_r:.2f}",
        "nJointLogA": f"{np.log10(s['joint'].A):.1f}",
        "nJointB": f"{s['joint'].B / 1e6:.1f}",
        "nProdRmsOn": f"{s['production'].onstate_rms:.1f}",
        "nJointRmsOn": f"{s['joint'].onstate_rms:.1f}",
        "nJointWanPooled": f"{s['joint'].wan_pooled_rms:.1f}",
        "nJointDxShift": f"{jshift:.1f}",
        "nOnDxNearLo": _tex_num(near.Dx.min()),
        "nOnDxNearHi": _tex_num(near.Dx.max()),
        "nOnDxNearBelowTwelve": words[int((near.Dx < 1e12).sum())],
        "nOnDxNearBelowEleven": words[int((near.Dx < 1e11).sum())],
        "nOnDxOneLo": _tex_num(on1.Dx.min()),
        "nOnDxOneHi": _tex_num(on1.Dx.max()),
        "nProdDxOneLo": _tex_num(p1.Dx.min()),
        "nProdDxOneHi": _tex_num(p1.Dx.max()),
        "nOnSzeroOneLo": f"{on1.S0.min():.1f}",
        "nOnSzeroOneHi": f"{on1.S0.max():.1f}",
        "nProdSzeroOneLo": f"{p1.S0.min():.1f}",
        "nProdSzeroOneHi": f"{p1.S0.max():.1f}",
    }
    with open(path, "w") as f:
        f.write("% generated by src/validation/onstate_calibration.py -- do not edit\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(open(path).read())


if __name__ == "__main__":
    import sys
    if "--numbers" in sys.argv:
        write_numbers()
    else:
        main()
        write_numbers()
