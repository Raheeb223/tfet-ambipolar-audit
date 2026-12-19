"""Self-consistent check of the frozen D_it-split predictions (Sec. 6.4).

The frozen holdout predictions (src.validation.holdout, data/holdout/frozen_components.csv)
give the off-state slope s = d ln I / d ln D_it across a tenfold split centred on 1e12
cm^-2 eV^-1 (D_it = 1e12/sqrt(10) .. 1e12*sqrt(10)) at V_GS = -0.2 V from the
fixed-quasi-Fermi post-processing. This module computes the same slope from the
self-consistent drift-diffusion solution (src.audit.dd_check, doping-dependent mobility) for
the nominal (m* = 0.25) and the weak (m* = 2) interface traps at the two split densities, for
every device, and writes the macros quoted in the paper. The frozen predictions themselves are
not changed.

Run:  python -m src.audit.dd_check --mu doping --dits 3.162e11 3.162e12 --tag split_nom_mudoping
      python -m src.audit.dd_check --mu doping --m-tunnel 2 --dits 3.162e11 3.162e12 \
             --tag split_m2_mudoping
      python -m src.analysis.dd_split_numbers  -> paper/generated/numbers_dd_split.tex, tab_loss.tex

tab_loss.tex lists, per technique at V_GS = -0.2 V, the suppression lost to interface traps,
S(0) - S(D_it), from the post-processing (FQ) and the self-consistent solution (DD) for the
nominal and the weak (m* = 2) traps and the three mobility models, and the self-consistent
crossover density of the weak traps bracketed by the split densities.
"""

import os

import numpy as np
import pandas as pd

GEN = os.path.join("paper", "generated")
DD = os.path.join("results", "transport_dd")
FROZEN = os.path.join("data", "holdout", "frozen_components.csv")
VG, DC = -0.2, 1e12
DS = DC * np.array([10 ** -0.5, 10 ** 0.5])
TECHS = ["heterogate", "low_drain_doping", "gd_underlap", "dual_wf_gate"]
VARIANTS = {"Nom": ("nominal", "split_nom_mudoping"), "Mtwo": ("m_2.0", "split_m2_mudoping")}


def slope(I):
    return float(np.log(I[1] / I[0]) / np.log(DS[1] / DS[0]))


def frozen_slopes(variant):
    c = pd.read_csv(FROZEN)
    c = c[np.isclose(c.Vg, VG) & np.isclose(c.T_K, 300.0)]
    out = {}
    for dev, g in c.groupby("device"):
        v = dict(zip(g.component, g.value))
        out[dev] = slope(v["btbt"] + v["bulk_tat"] + DS * v["it:" + variant])
    return out


def dd_slopes(tag):
    d = pd.read_csv(os.path.join(DD, f"dd_compare_{tag}.csv"))
    d = d[np.isclose(d.Vg, VG)]
    out = {}
    for dev, g in d.groupby("device"):
        g = g.set_index("D_it").sort_index()
        I = [g.loc[[x for x in g.index if np.isclose(x, D, rtol=1e-6)][0], "I_dd"] for D in DS]
        out[dev] = slope(np.asarray(I, float))
    return out


def rng(vals, digits=2):
    lo, hi = min(vals), max(vals)
    # outward rounding, so that the quoted range contains the computed one
    f = 10 ** digits
    return f"{np.floor(lo * f) / f:.{digits}f}", f"{np.ceil(hi * f) / f:.{digits}f}"


def rng_tab(vals):
    """One-decimal range of values as printed (two decimals) in tab_loss.tex, rounded half up,
    so that the text quotes the table's own rounded numbers."""
    from decimal import ROUND_HALF_UP, Decimal
    r = [Decimal(f"{v:.2f}").quantize(Decimal("0.1"), ROUND_HALF_UP) for v in vals]
    return f"{min(r)}", f"{max(r)}"


def main(out=os.path.join(GEN, "numbers_dd_split.tex")):
    m, rows = {}, []
    for key, (variant, tag) in VARIANTS.items():
        fq, dd = frozen_slopes(variant), dd_slopes(tag)
        for dev in ["reference"] + TECHS:
            rows.append(dict(variant=variant, device=dev, s_frozen=fq[dev], s_dd=dd[dev]))
        m[f"SplitRefFq{key}"] = f"{fq['reference']:.2f}"
        m[f"SplitRefDd{key}"] = f"{abs(dd['reference']):.2f}"
        m[f"SplitTechFq{key}Lo"], m[f"SplitTechFq{key}Hi"] = rng([fq[t] for t in TECHS])
        m[f"SplitTechDd{key}Lo"], m[f"SplitTechDd{key}Hi"] = rng([dd[t] for t in TECHS])
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(DD, "dd_split_slopes.csv"), index=False, float_format="%.4f")
    print(tab.to_string(index=False))
    # per-technique separation of the two branches in the self-consistent solution
    p = tab.pivot(index="device", columns="variant", values="s_dd")
    gap = (p["nominal"] - p["m_2.0"]).loc[TECHS]
    m["SplitTechDdGapLo"], m["SplitTechDdGapHi"] = rng(gap.values)
    hgul = ["heterogate", "gd_underlap"]
    for key, (variant, _) in VARIANTS.items():
        m[f"SplitHgUlDd{key}Lo"], m[f"SplitHgUlDd{key}Hi"] = rng(p.loc[hgul, variant].values)
    # trap-induced loss of suppression at the lower split density, log10(I(D_lo)/I(0)), from
    # the self-consistent solution: the trap-free I(0) of the same mobility model
    z = pd.read_csv(os.path.join(DD, "dd_compare_mudoping.csv"))
    z = z[np.isclose(z.Vg, VG) & (z.D_it == 0)].set_index("device").I_dd
    for key, (variant, tag) in VARIANTS.items():
        d = pd.read_csv(os.path.join(DD, f"dd_compare_{tag}.csv"))
        d = d[np.isclose(d.Vg, VG) & np.isclose(d.D_it, DS[0], rtol=1e-6)].set_index("device").I_dd
        loss = [np.log10(d[t] / z[t]) for t in TECHS]
        m[f"SplitLossDd{key}Lo"], m[f"SplitLossDd{key}Hi"] = rng(loss, 1)
        m[f"SplitRefLossDd{key}"] = f"{abs(np.log10(d['reference'] / z['reference'])):.2f}"
    loss_table(m)
    power_table(m, p.loc[hgul, "nominal"].min() - p.loc[hgul, "m_2.0"].max())
    os.makedirs(GEN, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("% generated by src.analysis.dd_split_numbers -- do not edit\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
    print(open(out).read())


SIGMAS = (0.1, 0.2, 0.3, 0.5)      # assumed device-to-device spread of log10 I (decades)
SPANS = {"one": (-0.5, 0.0, 0.5), "two": (-1.0, 0.0, 1.0)}   # log10 D_it offsets of three splits
Z_TARGET = 3.0                     # separation of the two branches in standard errors


def power_table(m, delta):
    """Devices per split needed to separate the branches by the HG/UL slope.

    Least-squares slope of log10 I on log10 D_it with n devices at each of the split offsets x_j:
    SE(s) = sigma / sqrt(n * sum_j (x_j - xbar)^2). delta is the smallest self-consistent HG/UL
    slope difference between the nominal and the m* = 2 traps. n is the smallest integer with
    delta / SE >= Z_TARGET. delta is first rounded down to the two decimals printed in the
    caption (conservative), so the table reproduces from the printed value. The spread sigma is
    an assumption, not a measured value."""
    delta = float(np.floor(delta * 100) / 100)
    m["PowerDelta"] = f"{delta:.2f}"
    m["PowerZ"] = f"{Z_TARGET:.0f}"
    lines = []
    for sig in SIGMAS:
        cells = []
        for key, x in SPANS.items():
            sxx = float(np.sum((np.asarray(x) - np.mean(x)) ** 2))
            n = int(np.ceil((Z_TARGET * sig / delta) ** 2 / sxx))
            n = max(n, 2)
            cells.append(str(n))
            if key == "one" and np.isclose(sig, 0.3):
                se3 = sig / np.sqrt(3 * sxx)
                m["PowerSeThree"] = f"{se3:.2f}"
                m["PowerZThree"] = f"{delta / se3:.1f}"
                m["PowerNOne"] = str(n)
            if key == "two" and np.isclose(sig, 0.3):
                m["PowerNTwo"] = str(n)
        lines.append(f"{sig:.1f} & " + " & ".join(cells) + "\\\\")
    with open(os.path.join(GEN, "tab_power.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def _I(d, dev, D, col="I_dd"):
    return float(d[(d.device == dev) & np.isclose(d.D_it, D, rtol=1e-6, atol=1.0)][col].iloc[0])


def _loss(d, d0, dev, D, col):
    """S(0) - S(D): technique rise minus reference rise (the latter matters only for FQ)."""
    up = lambda k: np.log10(_I(d, k, D, col) / _I(d0, k, 0.0, col))  # noqa: E731
    return up(dev) - up("reference")


def _sci(x):
    e = int(np.floor(np.log10(x)))
    return f"{x / 10 ** e:.1f}\\times10^{{{e}}}"


def loss_table(m):
    rd = lambda f: (lambda d: d[np.isclose(d.Vg, VG)])(pd.read_csv(os.path.join(DD, f)))  # noqa: E731
    dop, low, high = rd("dd_compare_mudoping.csv"), rd("dd_compare.csv"), rd("dd_compare_muhigh.csv")
    nom, m2 = rd("dd_compare_split_nom_mudoping.csv"), rd("dd_compare_split_m2_mudoping.csv")
    lo, hi = DS
    lab = {"heterogate": "HG", "low_drain_doping": "LDD", "gd_underlap": "UL", "dual_wf_gate": "DWF"}
    lines, twelve, split = [], [], {"Nom": [], "Mtwo": [], "FqNom": [], "MtwoHi": [], "FqMtwo": []}
    for t in TECHS:
        v = [_loss(nom, dop, t, lo, "I_fqf"), _loss(nom, dop, t, lo, "I_dd"),
             _loss(low, low, t, DC, "I_dd"), _loss(dop, dop, t, DC, "I_dd"), _loss(high, high, t, DC, "I_dd"),
             _loss(m2, dop, t, lo, "I_fqf"), _loss(m2, dop, t, lo, "I_dd"), _loss(m2, dop, t, hi, "I_dd")]
        # self-consistent crossover of the weak traps: technique current doubles
        I0, I1, I2 = _I(dop, t, 0.0), _I(m2, t, lo), _I(m2, t, hi)
        if I1 >= 2 * I0:
            dx = f"$<{_sci(lo)}$"
        elif I2 < 2 * I0:
            dx = f"$>{_sci(hi)}$"
        else:   # log-log interpolation of the excess current between the split densities
            nu = np.log((I2 - I0) / (I1 - I0)) / np.log(hi / lo)
            dx = f"${_sci(lo * (I0 / (I1 - I0)) ** (1 / nu))}$"
        m[f"DxDdMtwo{lab[t]}"] = dx.strip("$")
        twelve += v[2:5]
        split["Nom"].append(v[1])
        split["Mtwo"].append(v[6])
        split["FqNom"].append(v[0])        # FQ loss at the lower split density, nominal traps
        split["MtwoHi"].append(v[7])       # DD loss at the upper split density, m* = 2
        split["FqMtwo"].append(v[5])       # FQ loss at the lower split density, m* = 2
        lines.append(f"{lab[t]} & " + " & ".join(f"{x:.2f}" for x in v) + f" & {dx}\\\\")
    # self-consistent suppression at 1e12 (nominal traps), per mobility model: S = log10(I_ref/I_tech)
    Sd = {}
    for tag, d in (("Low", low), ("Dop", dop), ("High", high)):
        Sd[tag] = [np.log10(_I(d, "reference", DC) / _I(d, t, DC)) for t in TECHS]
    allS = [x for v in Sd.values() for x in v]
    m["DdSTwelveLo"], m["DdSTwelveHi"] = f"{min(allS):.1f}", f"{max(allS):.1f}"
    m["DdSTwelveSpreadMax"] = f"{max(max(v) - min(v) for v in Sd.values()):.1f}"
    m["DdSTwelveDwfLo"] = f"{min(v[3] for v in Sd.values()):.1f}"
    m["DdSTwelveDwfHi"] = f"{max(v[3] for v in Sd.values()):.1f}"
    # the same, per mobility model (Low: constant low, Dop: doping-dependent, High: constant high)
    for tag, v in Sd.items():
        m[f"DdSTwelve{tag}Lo"], m[f"DdSTwelve{tag}Hi"] = f"{min(v):.1f}", f"{max(v):.1f}"
    # self-consistent loss at 1e12, nominal traps, over the three mobility models
    m["LossTwelveDdLo"], m["LossTwelveDdHi"] = rng_tab(twelve)
    # loss at the lower split density as printed in the table (DD, Masetti mobility)
    for key, vals in split.items():
        m[f"SplitLossDd{key}Lo"], m[f"SplitLossDd{key}Hi"] = rng_tab(vals)
    # weak traps at the lower split density: the three techniques other than DWF, and DWF
    m["SplitLossDdMtwoNoDwfHi"] = f"{max(split['Mtwo'][:3]):.2f}"
    m["SplitLossDdMtwoDwf"] = f"{split['Mtwo'][3]:.2f}"
    with open(os.path.join(GEN, "tab_loss.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
