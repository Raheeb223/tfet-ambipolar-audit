"""Numbers of the self-consistent (DD) gap-filling checks quoted in the paper.

1. Irradiation check (Ding 2014) for every strong-enhancement interface variant:
   the five of src.analysis.dd_ding_numbers (numbers_dd_ding.tex) plus the ten of
   src.audit.ding_family --dd (results/validation/ding2014_family_dd.csv). "gate_only" is not
   run: the check already puts all traps on the gate interface, so it equals "nominal".
2. HfO2 excess ambipolar current (Wan 2011) self-consistently, every variant, D_it = 1e11
   (results/validation/wan2011_dd.csv) and 1e12 for nine variants (wan2011_dd_D1e+12.csv),
   from src.analysis.dd_wan_numbers.
3. Crossover densities under DD for the two off-midgap Gaussians (src.audit.dd_rank_gauss)
   next to the existing rank variants, Masetti mobility, V_g = -0.2 V, with the definitions of
   src.analysis.dd_batch_numbers (D_x: I(D_x) = 2 I(0); trap-limited if D_x < 1e11).

Outputs: paper/generated/numbers_gapfill.tex, results/transport_dd/dd_gauss_summary.csv
Run:     python -m src.analysis.gapfill_numbers
"""
import os
import re

import numpy as np
import pandas as pd

from src.analysis import dd_batch_numbers as n
from src.audit.model_form import IT_VARIANTS

VAL = os.path.join("results", "validation")
SUMMARY = os.path.join(n.DD, "dd_gauss_summary.csv")
WEAK = ("m_1.0", "m_2.0", "no_field_enh")
GAUSS = ("gauss_up0.3", "gauss_dn0.3")


def ding(N):
    strong = [v for v in IT_VARIANTS if v not in WEAK]
    txt = open(os.path.join(n.GEN, "numbers_dd_ding.tex")).read()
    old = {k: float(x) for k, x in re.findall(r"\\nDdDingRatio(\w+)Lo\}\{([\d.]+)\}", txt)}
    fam = pd.read_csv(os.path.join(VAL, "ding2014_family_dd.csv"))
    conv = fam[fam.converged.astype(bool)]
    disf_new = conv[conv.ratio_dd_min > 1]
    n_run = len(old) + len(fam)
    n_disf = sum(r > 1 for r in old.values()) + len(disf_new) + ("gate_only" in strong)
    assert n_run + 1 == len(strong), (n_run, len(strong))
    N["GapStrongN"] = len(strong)
    N["GapDingRun"] = n_run
    N["GapDingNotConv"] = int((~fam.converged.astype(bool)).sum())
    N["GapDingDisf"] = n_disf
    N["GapDingPass"] = int((conv.ratio_dd_min <= 1).sum())
    N["GapDingNewLo"] = f"{np.floor(disf_new.ratio_dd_min.min() * 10) / 10:.1f}"
    N["GapDingNewHi"] = f"{np.floor(disf_new.ratio_dd_min.max() * 10) / 10:.1f}"
    for v, t in zip(GAUSS, ("Up", "Dn")):
        N[f"GapDingGauss{t}"] = f"{np.ceil(fam.set_index('variant').ratio_dd_min[v] * 100) / 100:.2f}"


def wan(N):
    a = pd.read_csv(os.path.join(VAL, "wan2011_dd.csv"))
    b = pd.read_csv(os.path.join(VAL, "wan2011_dd_D1e+12.csv"))
    assert (a.n_failed == 0).all() and (b.n_failed == 0).all()
    ba = a[a.D_it > 0].groupby("variant").bias_dd.mean()
    bb = b[b.D_it > 0].groupby("variant").bias_dd.mean()
    N["GapWanNvar"] = len(ba)
    N["GapWanBest"] = f"{ba.max():+.2f}"
    N["GapWanBestVar"] = ba.idxmax()
    N["GapWanWorst"] = f"{ba.min():+.2f}"
    N["GapWanNoTrap"] = f"{a[a.D_it == 0].bias_dd.mean():+.2f}"
    N["GapWanNvarTwelve"] = len(bb)
    N["GapWanBestTwelve"] = f"{bb.max():+.2f}"
    g = (bb - ba).dropna()
    N["GapWanGainMax"] = f"{g.max():.2f}"
    N["GapWanShortMin"] = f"{np.floor(-max(ba.max(), bb.max()) * 10) / 10:.1f}"
    for v, t in (("nominal", "Nom"), ("m_0.5", "Mhalf"), ("m_1.0", "Mone"), ("m_2.0", "Mtwo")):
        N[f"GapWanDd{t}"] = f"{ba[v]:+.2f}"
    # excess-current window only (trap-free curve > 1 decade below the measurement): the
    # full-curve mean also averages over the BTBT branch, which every variant overestimates
    ea = a[a.D_it > 0].groupby("variant").bias_dd_ex.mean()
    eb = b[b.D_it > 0].groupby("variant").bias_dd_ex.mean()
    N["GapWanExPtsLo"] = int(a.n_ex.min())
    N["GapWanExPtsHi"] = int(a.n_ex.max())
    N["GapWanExBest"] = f"{ea.max():+.2f}"
    N["GapWanExBestVar"] = ea.idxmax()
    N["GapWanExWorst"] = f"{ea.min():+.2f}"
    N["GapWanExNom"] = f"{ea['nominal']:+.2f}"
    N["GapWanExBestTwelve"] = f"{eb.max():+.2f}"
    ka = a[a.D_it > 0].groupby("variant").mean_log10_kappa.mean()
    N["GapWanKapNom"] = f"{-ka['nominal']:.1f}"
    # the same with the constant lattice mobility (an upper bound on any scattering-limited
    # mobility): is the shortfall caused by over-throttling through a low mobility?
    f = os.path.join(VAL, "wan2011_dd_muhigh.csv")
    if os.path.exists(f):
        h = pd.read_csv(f)
        assert (h.n_failed == 0).all(), "non-converged points in the lattice-mobility runs"
        h = h[h.D_it > 0]
        assert set(h.groupby("variant").size()) == {2}, "lattice-mobility runs need both L_IN"
        hb = h.groupby("variant").bias_dd.mean()
        he = h.groupby("variant").bias_dd_ex.mean()
        hk = h.groupby("variant").mean_log10_kappa.mean()
        N["GapWanHiNvar"] = len(hb)
        N["GapWanHiBest"] = f"{hb.max():+.2f}"
        N["GapWanHiBestVar"] = hb.idxmax()
        N["GapWanHiNom"] = f"{hb['nominal']:+.2f}"
        N["GapWanHiExBest"] = f"{he.max():+.2f}"
        N["GapWanHiExBestVar"] = he.idxmax()
        N["GapWanHiExNom"] = f"{he['nominal']:+.2f}"
        N["GapWanHiExLo"] = f"{h.bias_dd_ex.min():+.2f}"
        N["GapWanHiExHi"] = f"{h.bias_dd_ex.max():+.2f}"
        N["GapWanHiExGainMax"] = f"{(he - ea.reindex(he.index)).max():.2f}"
        N["GapWanHiKapNom"] = f"{-hk['nominal']:.1f}"

def gauss(N):
    new = n.load("rank_gauss", "rank")
    assert np.isfinite(new.I_dd).all(), "non-converged points in rank_gauss"
    old = n.load("rank", "rank")
    old = old[old.mu == "doping"]
    z = pd.read_csv(os.path.join(n.DD, n.ZERO["doping"]))
    z = z[z.D_it == 0]
    Ds = sorted(new.D_it.unique())
    rows = []
    for df, vs in ((new, list(GAUSS)), (old, ["nominal", "m_0.5", "m_1.0", "m_2.0", "no_field_enh"])):
        for v in vs:
            d = df[df.key == v]
            for t in n.TECHS:
                x, f = n.dx(n.cur(z, t, 0, -0.2), Ds, [n.cur(d, t, D, -0.2) for D in Ds])
                rows.append(dict(variant=v, device=t, Dx=x, flag=f, below_1e11=f == "<" or (f == "" and x < 1e11)))
            for vg in (-1.0, -0.2):
                S0 = {t: np.log10(n.cur(z, "reference", 0, vg) / n.cur(z, t, 0, vg)) for t in n.TECHS}
                S1 = {t: np.log10(n.cur(d, "reference", 1e12, vg) / n.cur(d, t, 1e12, vg)) for t in n.TECHS}
                rows.append(dict(variant=v, device=f"order_Vg{vg}", Dx=np.nan,
                                 flag=f"{n.order(S0)} -> {n.order(S1)}", below_1e11=None))
    s = pd.DataFrame(rows)
    s.to_csv(SUMMARY, index=False)
    cnt = s[s.device.isin(n.TECHS)].groupby("variant").below_1e11.sum().astype(int)
    for v, t in (("gauss_up0.3", "GaussUp"), ("gauss_dn0.3", "GaussDn"), ("m_1.0", "Mone"),
                 ("m_2.0", "Mtwo"), ("nominal", "Nom"), ("m_0.5", "Mhalf"), ("no_field_enh", "Srh")):
        N[f"GapBelow{t}"] = int(cnt[v])
    N["GapGaussPts"] = len(new)
    return s, cnt


def main():
    N = {}
    ding(N)
    wan(N)
    s, cnt = gauss(N)
    with open(os.path.join(n.GEN, "numbers_gapfill.tex"), "w") as f:
        f.write("% generated by src/analysis/gapfill_numbers.py -- do not edit\n")
        for k, v in N.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
    for k, v in N.items():
        print(k, v)
    print("techniques with D_x < 1e11 at -0.2 V (DD, Masetti):", cnt.to_dict())


if __name__ == "__main__":
    main()
