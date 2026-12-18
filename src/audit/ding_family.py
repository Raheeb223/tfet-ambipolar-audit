"""Irradiation check (src.validation.ding2014) for the strong-enhancement variants it does not cover.

src.validation.ding2014 checks eight interface-trap variants (five of the strong-enhancement
family). The model-form ensemble counts the other strong variants as disfavored because they
share the strong field enhancement. This module runs them through the same check, so that the
count rests on the check, not on the assumption:

  1. post-processed (fixed quasi-Fermi): the trap slopes a_v are evaluated on the cached
     solutions of ding2014 (no re-solve) and compared with the measured change exactly as in
     ding2014.analyse/summary (gate interface only, lower end of the D_it window, least
     favourable alignment within +-ALIGN_DV);
  2. self-consistent: src.audit.dd_ding is run for the same variants (doping-dependent mobility),
     and the post-processed ratio is multiplied by the smallest throttling factor
     kappa = Delta I_dd / Delta I_fqf within +-ALIGN_DV.

"gate_only" is not run: the check already places all traps on the gate interface, so that
variant is identical to "nominal" here.

Nothing in ding2014's own outputs is changed: results go to separate files.

Run:  python -m src.audit.ding_family --fq                      -> results/validation/ding2014_family_{check,summary}.csv
      python -m src.audit.dd_ding --mu doping --tag mudoping_family_<v> --variants <v> --traps-only [--descending]
        (descending where the ascending sweep fails; sigma_n100p fails in both directions;
         direction check: --tag dircheck_sigma_1e-14 --descending agrees with the ascending run)
      python -m src.audit.ding_family --dd                       -> results/validation/ding2014_family_dd.csv
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from src.devices import tfet_2d as t
from src.validation import ding2014 as dg
from src.validation.ding2014 import ALIGN_DV

FAMILY = ("sigma_1e-14", "sigma_n100p", "sigma_p100n", "m_0.1", "u_shape", "gauss_up0.3",
          "gauss_dn0.3", "damage_x10", "damage_x10_5nm", "damage_x10_20nm")
CHECKED = ("nominal", "m_0.5", "sigma_1e-16", "gauss_mid", "schenk")
SIM = os.path.join(dg.OUT, "ding2014_family_sim.csv")
CHECK = os.path.join(dg.OUT, "ding2014_family_check.csv")
SUMMARY = os.path.join(dg.OUT, "ding2014_family_summary.csv")
DDOUT = os.path.join(dg.OUT, "ding2014_family_dd.csv")


def slopes(variants):
    """Trap slopes of the given variants on the cached ding2014 solutions (both offsets)."""
    from src.audit.model_form import IT_VARIANTS
    rows = []
    sim = pd.read_csv(os.path.join(dg.OUT, "ding2014_sim.csv"))
    for off in dg.OFFSETS_NM:
        cfg, sols = t.load_saved(os.path.join(dg.OUT, "cache", f"ding_off{off:g}.npz"))
        for s in sols:
            base = sim[np.isclose(sim.offset_nm, off) & np.isclose(sim.Vg, s.Vg)].iloc[0]
            r = dict(offset_nm=off, Vg=s.Vg, I_btbt_nl=base.I_btbt_nl, I_tat_bulk=base.I_tat_bulk)
            F = t.field_magnitude(s)
            for v in variants:            # gate interface only, as ding2014.trap_slopes(..., "_gate")
                c = t.variant(cfg)
                it = c["physics"]["interface_traps"]
                it.update(enabled=True, D_it_cm2eV=1.0)
                it.update(IT_VARIANTS[v])
                it.update(gate_only=True)
                c["physics"]["tat_bulk"]["enabled"] = False
                rr, _ = t.generation(s, c, F=F)
                r[f"a_{v}_gate"] = rr["I_it"]
            rows.append(r)
            print(off, s.Vg, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(SIM, index=False)
    return df


def check(sim, variants):
    """Same comparison as ding2014.analyse/summary, for the given variants."""
    meas, _, _ = dg.measured()
    V_anchor = dg.v_at(*dg.curve("500kHz_pre"), dg.I_ANCHOR)
    dD = (dg.DNIT / dg.DE_CP[1], dg.DNIT / dg.DE_CP[0])
    rows = []
    for off, s in sim.groupby("offset_nm"):
        s = s.sort_values("Vg")
        ok = s.I_btbt_nl > 0
        shift = float(np.interp(np.log10(dg.I_ANCHOR), np.log10(s.I_btbt_nl[ok]), s.Vg[ok])) - V_anchor
        for m in meas.itertuples():
            Vs = m.V_meas + shift
            r = dict(offset_nm=off, I_DC_pre=m.I_DC_pre, V_meas=m.V_meas, V_sim=Vs,
                     dI_meas=m.dI, dI_meas_lo=m.dI_lo, dI_meas_hi=m.dI_hi)
            for v in variants:
                col = s[f"a_{v}_gate"]
                a_at = lambda V: float(10 ** np.interp(V, s.Vg, np.log10(np.maximum(col, 1e-300))))
                r[f"dI_{v}_gate_min"] = min(a_at(Vs + k * dg.ALIGN_DV) for k in (-1, 0, 1)) * dD[0]
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(CHECK, index=False)
    d0 = df[(df.offset_nm == df.offset_nm.min()) & (df.dI_meas_hi > 0)]
    summ = pd.DataFrame([dict(variant=v, ratio_min=float((d0[f"dI_{v}_gate_min"] / d0.dI_meas_hi).min()),
                              ratio_max=float((d0[f"dI_{v}_gate_min"] / d0.dI_meas_hi).max()))
                         for v in variants])
    summ["excluded_fq"] = summ.ratio_min > 1
    summ.to_csv(SUMMARY, index=False)
    return df, summ


def kappa(ok, fq, v):
    """Self-consistent over post-processed irradiation response at each V_GS where both
    densities converged."""
    Ds = sorted(fq[fq.variant == v].D_it.unique())
    if len(Ds) < 2:
        return None
    lo, hi = Ds[0], Ds[-1]
    a = ok[ok.variant == v].pivot_table(index="Vg", columns="D_it", values="I_dd")
    b = fq[fq.variant == v].pivot_table(index="Vg", columns="D_it", values="I_fqf")
    if lo not in a or hi not in a:
        return None
    k = ((a[hi] - a[lo]) / (b[hi] - b[lo])).dropna()
    return k if len(k) else None


def k_min(k, V):
    """Smallest kappa in [V - ALIGN_DV, V + ALIGN_DV] (log-linear interpolation, window clipped
    to the converged range; kappa falls with V_GS, so clipping the low end is conservative)."""
    x = k.index.values
    lo, hi = max(V - ALIGN_DV, x.min()), min(V + ALIGN_DV, x.max())
    pts = np.r_[lo, hi, x[(x > lo) & (x < hi)]]
    return float(np.min(10 ** np.interp(pts, x, np.log10(k.values))))


def dd(variants):
    """Self-consistent correction of the post-processed ratio."""
    fs = sorted(glob.glob(os.path.join("results", "transport_dd", "dd_ding_mudoping_family_*.csv")))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df = df[df.D_it > 0]
    ok = df[df.I_dd.notna()].drop_duplicates(["variant", "D_it", "Vg"], keep="last")
    fq = df.drop_duplicates(["variant", "D_it", "Vg"], keep="last")[["variant", "D_it", "Vg", "I_fqf"]]
    chk = pd.read_csv(CHECK)
    chk = chk[(chk.offset_nm == chk.offset_nm.min()) & (chk.dI_meas_hi > 0)]
    rows = []
    for v in variants:
        k = kappa(ok, fq, v)
        if k is None:
            rows.append(dict(variant=v, converged=False))
            continue
        r = [row[f"dI_{v}_gate_min"] * k_min(k, row["V_sim"]) / row["dI_meas_hi"] for _, row in chk.iterrows()]
        rows.append(dict(variant=v, converged=True, Vg_lo=k.index.min(), Vg_hi=k.index.max(),
                         throttle_lo=float(1 / k.max()), throttle_hi=float(1 / k.min()),
                         ratio_dd_min=float(min(r)), excluded_dd=bool(min(r) > 1)))
    out = pd.DataFrame(rows)
    out.to_csv(DDOUT, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fq", action="store_true")
    ap.add_argument("--dd", action="store_true")
    a = ap.parse_args()
    if a.fq:
        # recompute the checked variants too, to confirm this path reproduces ding2014_summary.csv
        sim = slopes(CHECKED + FAMILY)
        _, summ = check(sim, CHECKED + FAMILY)
        ref = pd.read_csv(dg.OUT + "/ding2014_summary.csv").set_index("variant")
        for v in CHECKED:
            got = summ.set_index("variant").loc[v, "ratio_min"]
            print(f"reproduce {v:12s} {got:.4g} vs ding2014 {ref.loc[v, 'ratio_min']:.4g}")
        print(summ.to_string(index=False))
    if a.dd:
        print(dd(FAMILY).to_string(index=False))


if __name__ == "__main__":
    main()
