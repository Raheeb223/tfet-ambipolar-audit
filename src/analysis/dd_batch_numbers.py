"""Self-consistent (DD) ranking-stability and geometry runs: numbers quoted in the paper.

Inputs (src.audit.dd_batch):
  results/transport_dd/rank/dd_compare_rank_<variant>_<mu>_<device>.csv
      5 devices x D_it {1e9 .. 1e12, half-decade} x 7 trap variants x 3 mobility models
  results/transport_dd/geom/dd_compare_geom_<geom>_<variant>_doping_<device>.csv
      5 devices x D_it {0, 1e10, 1e11, 1e12} x {nominal, m* = 2} x 7 device variants
Trap-free currents of the nominal device: results/transport_dd/dd_compare{,_mudoping,_muhigh}.csv.

Definitions as in src.analysis.dd_numbers: D_x is the density at which the technique current
doubles, I(D_x) = 2 I(0), from log interpolation of I - I(0) on the D_it grid; the suppression is
S = log10(I_ref / I_tech) at the same D_it; the loss is S(0) - S(1e12).

Runs that did not converge are reported, not dropped silently (printed as "failed"). The
single-gate SOI geometry and the t_si = 20 nm LDD device are solved with the Newton criterion
1e-6 instead of 1e-12 (src.devices.tfet_dd.REL_ERROR); with 1e-12 they did not converge.

Run:  python -m src.analysis.dd_batch_numbers  -> paper/generated/numbers_dd_batch.tex,
                                                  results/transport_dd/dd_batch_summary.csv
"""

import glob
import os

import numpy as np
import pandas as pd

GEN = os.path.join("paper", "generated")
DD = os.path.join("results", "transport_dd")
TECHS = ["heterogate", "low_drain_doping", "gd_underlap", "dual_wf_gate"]
LAB = dict(zip(TECHS, ["HG", "LDD", "UL", "DWF"]))
ZERO = {"low": "dd_compare.csv", "doping": "dd_compare_mudoping.csv", "high": "dd_compare_muhigh.csv"}
VARIANT_ORDER = ["damage_x10", "nominal", "sigma_1e-16", "m_0.5", "m_1.0", "m_2.0", "no_field_enh"]
GEOMS = ["tsi5", "tsi20", "lg30", "tox3", "nd5e19", "vd05", "sg"]


def load(sub, prefix):
    rows = []
    for f in sorted(glob.glob(os.path.join(DD, sub, f"dd_compare_{prefix}_*.csv"))):
        d = pd.read_csv(f)
        b = os.path.basename(f)[len(f"dd_compare_{prefix}_"):-4]
        suf = f"_{d.mu.iloc[0]}_{d.device.iloc[0]}"
        assert b.endswith(suf), f
        d["key"] = b[:-len(suf)]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def cur(d, dev, D, vg):
    s = d[(d.device == dev) & np.isclose(d.D_it, D, rtol=1e-6, atol=1.0) & np.isclose(d.Vg, vg)].I_dd
    return float(s.iloc[0]) if len(s) and np.isfinite(s.iloc[0]) else np.nan


def dx(i0, Ds, Is):
    """Current-doubling density; returns (value, flag) with flag '<', '>', '' or 'na'."""
    Is = np.asarray(Is, float)
    if not np.isfinite(i0) or not np.all(np.isfinite(Is)):
        return np.nan, "na"
    if Is[0] >= 2 * i0:
        return Ds[0], "<"
    if Is[-1] < 2 * i0:
        return Ds[-1], ">"
    k = int(np.argmax(Is >= 2 * i0))
    if Is[k - 1] <= i0:
        return Ds[k], "<"
    a, b = np.log(Is[k - 1] - i0), np.log(Is[k] - i0)
    return float(np.exp(np.log(Ds[k - 1]) + (np.log(i0) - a) / (b - a) * np.log(Ds[k] / Ds[k - 1]))), ""


def sci(x):
    e = int(np.floor(np.log10(x)))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.1f}\\times10^{{{e}}}"


def order(S):
    return ">".join(LAB[t] for t in sorted(TECHS, key=lambda t: -S[t]))


def rank_set(m, summary):
    r = load("rank", "rank")
    z = {mu: pd.read_csv(os.path.join(DD, f)) for mu, f in ZERO.items()}
    z = {mu: d[d.D_it == 0] for mu, d in z.items()}
    Ds = sorted(r.D_it.unique())
    below, stable1, stable02, ncase = {}, 0, 0, 0
    dx_nom = []
    for v in VARIANT_ORDER:
        below[v] = set(TECHS)
        for mu in ("low", "doping", "high"):
            d = r[(r.key == v) & (r.mu == mu)]
            ncase += 1
            for vg, cnt in ((-1.0, "one"), (-0.2, "two")):
                S0 = {t: np.log10(cur(z[mu], "reference", 0, vg) / cur(z[mu], t, 0, vg)) for t in TECHS}
                S1 = {t: np.log10(cur(d, "reference", 1e12, vg) / cur(d, t, 1e12, vg)) for t in TECHS}
                same = order(S0) == order(S1)
                if vg == -1.0:
                    stable1 += same
                else:
                    stable02 += same
            for t in TECHS:
                x, flag = dx(cur(z[mu], t, 0, -0.2), Ds, [cur(d, t, D, -0.2) for D in Ds])
                summary.append(dict(set="rank", variant=v, mu=mu, device=t, Dx=x, flag=flag))
                if not (flag == "<" or (flag == "" and x < 1e11)):
                    below[v].discard(t)
                if v == "nominal":
                    dx_nom.append((x, flag))
    m["DdRankNvar"] = str(len(VARIANT_ORDER))
    m["DdRankNcase"] = str(ncase)
    m["DdRankStableOne"] = str(stable1)
    m["DdRankStableTwo"] = str(stable02)
    for v, key in zip(VARIANT_ORDER, ["Dmg", "Nom", "Sig", "Mhalf", "Mone", "Mtwo", "Nofe"]):
        m[f"DdRankBelow{key}"] = str(len(below[v]))
        m[f"DdRankBelowList{key}"] = ", ".join(LAB[t] for t in TECHS if t in below[v]) or "none"
    xs = [x for x, f in dx_nom if f == ""]
    m["DdRankDxNomMax"] = sci(max(xs))
    # the weakest strong variant: m* = 0.5, largest crossover
    mh = [s for s in summary if s["set"] == "rank" and s["variant"] == "m_0.5" and s["flag"] == ""]
    m["DdRankDxMhalfMax"] = sci(max(s["Dx"] for s in mh))
    return r


def geom_set(m, summary, rank):
    g = load("geom", "geom")
    g["geom"] = g.key.str.split("_", n=1).str[0]
    g["variant"] = g.key.str.split("_", n=1).str[1]
    # nominal device, doping-dependent mobility, on the same D_it grid
    z = pd.read_csv(os.path.join(DD, ZERO["doping"]))
    nd = pd.concat([z[z.D_it == 0].assign(variant="nominal"), z[z.D_it == 0].assign(variant="m_2.0"),
                    rank[(rank.mu == "doping") & rank.key.isin(["nominal", "m_2.0"])].rename(
                        columns={"key": "variant"})])
    nd["geom"] = "nominal"
    allg = pd.concat([g, nd], ignore_index=True)
    failed = sorted({(r.geom, r.device) for r in g[g.I_dd.isna()].itertuples()})
    sg_ok = g[(g.geom == "sg")].I_dd.notna().groupby(g.device).all()
    m["DdGeomSgConverged"] = str(int(sg_ok.sum()))
    Ds = [1e10, 1e11, 1e12]
    loss_m2, ok_dx, ok1, n1 = [], [], 0, 0
    for geom in ["nominal"] + GEOMS:
        for v in ("nominal", "m_2.0"):
            d = allg[(allg.geom == geom) & ((allg.variant == v) | (allg.D_it == 0))]
            for t in TECHS:
                x, flag = dx(cur(d, t, 0, -0.2), Ds, [cur(d, t, D, -0.2) for D in Ds])
                summary.append(dict(set="geom", variant=v, mu=geom, device=t, Dx=x, flag=flag))
                if v == "nominal" and flag in ("<", ""):
                    ok_dx.append((geom, t, x, flag))
                if v == "m_2.0":
                    l0 = np.log10(cur(d, "reference", 0, -0.2) / cur(d, t, 0, -0.2))
                    l1 = np.log10(cur(d, "reference", 1e12, -0.2) / cur(d, t, 1e12, -0.2))
                    loss_m2.append(l0 - l1)
            if v == "nominal":
                S0 = {t: np.log10(cur(d, "reference", 0, -1.0) / cur(d, t, 0, -1.0)) for t in TECHS}
                S1 = {t: np.log10(cur(d, "reference", 1e12, -1.0) / cur(d, t, 1e12, -1.0)) for t in TECHS}
                n1 += 1
                ok1 += order(S0) == order(S1)
    m["DdGeomNgeom"] = str(len(GEOMS))
    m["DdGeomStableOne"] = str(ok1)
    m["DdGeomNstable"] = str(n1)
    # nominal traps: crossover in every geometry except the 5 nm film
    rest = [x for (geom, t, x, f) in ok_dx if geom != "tsi5" and f == ""]
    m["DdGeomDxNomMax"] = sci(max(rest))
    t5 = {s["device"]: s for s in summary if s["set"] == "geom" and s["mu"] == "tsi5" and s["variant"] == "nominal"}
    assert t5["heterogate"]["flag"] == ">" and t5["gd_underlap"]["flag"] == ""
    m["DdGeomTsiFiveUL"] = sci(t5["gd_underlap"]["Dx"])
    d = allg[(allg.geom == "tsi5") & ((allg.variant == "nominal") | (allg.D_it == 0))]
    m["DdGeomTsiFiveHGLoss"] = f"{np.log10(cur(d, 'heterogate', 1e12, -0.2) / cur(d, 'heterogate', 0, -0.2)):.2f}"
    gf = g[(g.geom == "tsi5") & (g.variant == "nominal") & (g.device == "heterogate") &
           np.isclose(g.Vg, -0.2) & np.isclose(g.D_it, 1e12)].iloc[0]
    m["DdGeomTsiFiveHGChoke"] = f"{gf.I_fqf_it / gf.I_dd_it:.0f}"
    m["DdGeomLossMtwoMax"] = f"{np.ceil(max(loss_m2) * 10) / 10:.1f}"
    # single-gate SOI vs the 20 nm double gate (same gate-to-back distance): every technique is
    # trap-limited with nominal traps in both, and the m* = 2 crossovers agree
    gs = {(s["mu"], s["variant"], s["device"]): s for s in summary if s["set"] == "geom"}
    assert all(gs[("sg", "nominal", t)]["flag"] == "<" for t in TECHS)
    pair = [(gs[("sg", "m_2.0", t)], gs[("tsi20", "m_2.0", t)]) for t in TECHS]
    assert all(a["flag"] == b["flag"] for a, b in pair)
    diff = [abs(a["Dx"] / b["Dx"] - 1) for a, b in pair if a["flag"] == ""]
    m["DdGeomSgTsiTwentyPct"] = f"{np.ceil(100 * max(diff)):.0f}"
    print("failed (geom, device):", failed)


def main(out=os.path.join(GEN, "numbers_dd_batch.tex")):
    m, summary = {}, []
    rank = rank_set(m, summary)
    geom_set(m, summary, rank)
    pd.DataFrame(summary).to_csv(os.path.join(DD, "dd_batch_summary.csv"), index=False, float_format="%.4g")
    os.makedirs(GEN, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("% generated by src.analysis.dd_batch_numbers -- do not edit\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
    print(open(out).read())


if __name__ == "__main__":
    main()
