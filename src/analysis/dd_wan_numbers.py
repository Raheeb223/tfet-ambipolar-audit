"""Self-consistent (drift-diffusion) HfO2 excess-current bias per interface-trap variant.

Inputs:  results/transport_dd/dd_wan_<mu>_L<L>_<tag>.csv   (src.audit.dd_wan)
         results/validation/wan2011_sim.csv, results/model_form/wan_variants.csv
Output:  results/validation/wan2011_dd.csv

For each variant and L_IN (10, 25 nm), D_it = 1e11 cm^-2 eV^-1, implant offset 0, nonlocal
BTBT, the post-processed (fixed quasi-Fermi) curve of Table itvar is rebuilt from the cached
solutions and multiplied by kappa(V) = I_dd / I_fqf from the self-consistent solve, with
log10 kappa interpolated linearly in Vg at the measured points (I_meas > 10^-12.7 A/um).
bias = mean log10(I_sim / I_meas) and rms over those points, exactly as in validation_figs.
fq_match_dec is the largest |log10(I_fqf / I_post-processed)| over the solved biases: it
checks that the self-consistent run used the same device as the published post-processing.
The *_ex columns repeat bias over the excess-current window only: the measured points where
the trap-free post-processed curve is more than EX_DEC decade below the measurement, i.e.
where the trap path has to supply the current (the full-curve mean also contains the BTBT
branch at large |Vg|, where every variant overestimates, and can cancel a mid-bias shortfall).

Run:  python -m src.analysis.dd_wan_numbers [--mu doping] [--D 1e12]
      (D other than 1e11 -> results/validation/wan2011_dd_D<D>.csv;
       mu other than doping -> ..._mu<mu>.csv, e.g. --mu high, the constant lattice mobility)
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from src.analysis import validation_figs as vf

DD = os.path.join("results", "transport_dd")
OUT = os.path.join("results", "validation", "wan2011_dd.csv")
D_HF = 1.0e11
EX_DEC = 1.0      # excess window: trap-free curve below the measurement by more than this


def load_dd(mu):
    fs = glob.glob(os.path.join(DD, f"dd_wan_{mu}_L*_*.csv"))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d.drop_duplicates(["variant", "L_IN_nm", "D_it", "Vg"], keep="last")


def fq_curve(sim, wv, L, variant, D):
    s = sim.merge(wv, on=["device", "L_IN_nm", "offset_nm", "Vg"], how="left")
    s["i_it_per_D"] = s[f"a_{variant}"]
    return vf.sim_curve(s, "hfo2", L, 0.0, "nonlocal", D)


def main(mu="doping", D_sel=D_HF):
    sim = pd.read_csv(vf.SIM)
    wv = pd.read_csv(os.path.join("results", "model_form", "wan_variants.csv"))
    dd = load_dd(mu)
    # one density at a time (D_it = 0 is the no-trap reference)
    dd = dd[np.isclose(dd.D_it, D_sel, rtol=1e-6) | (dd.D_it == 0)]
    rows = []
    for (v, L, D), g in dd.groupby(["variant", "L_IN_nm", "D_it"]):
        g = g.sort_values("Vg")
        n_err = int(g["error"].notna().sum()) if "error" in g else 0
        g = g[g.I_dd.notna() & g.I_fqf.notna()]
        Vm, Im = vf.measured("hfo2", int(L))
        ok = Im > vf.FLOOR
        Vm, Im = Vm[ok], Im[ok]
        Vs, Is = fq_curve(sim, wv, int(L), v if D > 0 else "nominal", D)
        fq_match = float(np.max(np.abs(np.log10(g.I_fqf.to_numpy())
                                       - np.interp(g.Vg, Vs, np.log10(Is)))))
        lk = np.interp(Vm, g.Vg, np.log10(g.I_dd / g.I_fqf))
        covered = (Vm >= g.Vg.min() - 1e-9) & (Vm <= g.Vg.max() + 1e-9)
        r_fq = np.interp(Vm, Vs, np.log10(Is)) - np.log10(Im)
        r_dd = r_fq + lk
        V0, I0 = fq_curve(sim, wv, int(L), "nominal", 0.0)
        ex = np.interp(Vm, V0, np.log10(I0)) - np.log10(Im) < -EX_DEC
        rows.append(dict(variant=v if D > 0 else "no_traps", L_IN_nm=L, D_it=D, mu=mu,
                         n_pts=len(Vm), n_outside=int((~covered).sum()), n_failed=n_err,
                         fq_match_dec=fq_match,
                         bias_fq=r_fq.mean(), bias_dd=r_dd.mean(),
                         rms_fq=np.sqrt(np.mean(r_fq ** 2)), rms_dd=np.sqrt(np.mean(r_dd ** 2)),
                         mean_log10_kappa=lk.mean(), min_log10_kappa=lk.min(),
                         n_ex=int(ex.sum()), bias_fq_ex=r_fq[ex].mean(), bias_dd_ex=r_dd[ex].mean()))
    out = pd.DataFrame(rows).drop_duplicates(["variant", "L_IN_nm"], keep="last")
    path = OUT if np.isclose(D_sel, D_HF) else OUT.replace(".csv", f"_D{D_sel:.0e}.csv")
    if mu != "doping":          # other mobilities never overwrite the review (doping) table
        path = path.replace(".csv", f"_mu{mu}.csv")
    out.to_csv(path, index=False)
    avg = out.groupby("variant")[["bias_fq", "bias_dd", "rms_dd", "bias_dd_ex", "fq_match_dec"]].agg(
        {"bias_fq": "mean", "bias_dd": "mean", "rms_dd": "mean", "bias_dd_ex": "mean", "fq_match_dec": "max"})
    avg["n_L"] = out.groupby("variant").size()
    pd.set_option("display.width", 160)
    print(out.round(3).to_string(index=False))
    print("\nmean over L (only variants with both L are comparable to Table itvar):")
    print(avg.sort_values("bias_dd").round(2).to_string())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu", default="doping")
    ap.add_argument("--D", type=float, default=D_HF)
    a = ap.parse_args()
    main(a.mu, a.D)
