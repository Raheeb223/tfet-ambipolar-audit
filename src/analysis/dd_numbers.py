"""Numbers and table of the self-consistent drift-diffusion check (src.audit.dd_check).

For each technique and bias: trap-free suppression S0, crossover density D_x and loss at
D_it = 1e12 from the fixed-quasi-Fermi post-processing and from the self-consistent solution
on the same mesh. The self-consistent I(D_it) need not be linear, so D_x is read directly as
the density at which the current doubles, I(D_x) = 2 I(0) (log interpolation on the D_it grid);
for the linear post-processed model D_x = I0/a is evaluated in closed form.

Run: python -m src.analysis.dd_numbers  -> paper/generated/numbers_dd.tex, tab_dd.tex
"""

import os

import numpy as np
import pandas as pd

from src.analysis.figures import GEN, SHORT, _dx

TECHS = ["heterogate", "low_drain_doping", "gd_underlap", "dual_wf_gate"]
SRC = os.path.join("results", "transport_dd", "dd_compare.csv")
SRC_MU = os.path.join("results", "transport_dd", "dd_compare_muhigh.csv")
SRC_DOP = os.path.join("results", "transport_dd", "dd_compare_mudoping.csv")


def doubling_density(D, I):
    """Smallest D on the grid interval where I(D) = 2 I(0); +-inf when outside the grid."""
    D, I = np.asarray(D, float), np.asarray(I, float)
    o = np.argsort(D)
    D, I = D[o], I[o]
    I0, target = I[0], 2.0 * I[0]
    pos = D > 0
    Dp, Ip = D[pos], I[pos]
    if Ip[0] >= target:
        return -np.inf                      # below the lowest density simulated
    for k in range(1, len(Dp)):
        if Ip[k] >= target:
            # interpolate log(I - I0) linearly in log D (exact power law between grid points)
            y0, y1 = np.log(Ip[k - 1] - I0), np.log(Ip[k] - I0)
            x0, x1 = np.log(Dp[k - 1]), np.log(Dp[k])
            return float(np.exp(x0 + (np.log(I0) - y0) * (x1 - x0) / (y1 - y0)))
    return np.inf


def metrics(df, col):
    out = {}
    for Vg, g in df.groupby("Vg"):
        piv = g.pivot_table(index="D_it", columns="device", values=col)
        ref = piv["reference"]
        for k in TECHS:
            if k not in piv:
                continue
            S = np.log10(ref / piv[k])
            out[(Vg, k)] = dict(S0=S.loc[0.0], S12=S.loc[1e12], loss=S.loc[0.0] - S.loc[1e12],
                                Dx=(piv[k].loc[0.0] * 1e12 / (piv[k].loc[1e12] - piv[k].loc[0.0])
                                    if col == "I_fqf" else doubling_density(piv.index, piv[k])),
                                ratio12=piv[k].loc[1e12] / piv[k].loc[0.0])
    return out


def _fmt_dx(v, lo=1e9, hi=1e12):
    if v == -np.inf:
        return f"<10^{{{np.log10(lo):.0f}}}"
    if v == np.inf:
        return f">10^{{{np.log10(hi):.0f}}}"
    return _dx(v)


def main():
    df = pd.read_csv(SRC)
    df = df[df.error.isna() | (df.error == "")] if "error" in df else df
    df = df[df.D_it.isin([0.0, 1e9, 1e10, 1e11, 1e12])]
    full = df.groupby(["device", "D_it"]).I_dd.apply(lambda s: s.notna().all())
    keep = full[full].index
    df = df.set_index(["device", "D_it"]).loc[keep].reset_index()
    fq, sc = metrics(df, "I_fqf"), metrics(df, "I_dd")
    N = {}
    rows = []
    for Vg, tag in ((-0.2, "Two"), (-1.0, "One")):
        for k in TECHS:
            if (Vg, k) not in sc:
                continue
            a, b = fq[(Vg, k)], sc[(Vg, k)]
            s = SHORT[k]
            N[f"DdSz{tag}{s}"], N[f"FqSz{tag}{s}"] = f"{b['S0']:.2f}", f"{a['S0']:.2f}"
            N[f"DdDx{tag}{s}"], N[f"FqDx{tag}{s}"] = _fmt_dx(b["Dx"]), _fmt_dx(a["Dx"])
            N[f"DdLoss{tag}{s}"], N[f"FqLoss{tag}{s}"] = f"{b['loss']:.1f}", f"{a['loss']:.1f}"
            rows.append(f"{s} & ${Vg:+.1f}$ & ${a['S0']:.2f}$ & ${b['S0']:.2f}$ & ${_fmt_dx(a['Dx'])}$ & "
                        f"${_fmt_dx(b['Dx'])}$ & ${a['loss']:.1f}$ & ${b['loss']:.1f}$ \\\\")
        sel = [k for k in TECHS if (Vg, k) in sc]
        if sel:
            N[f"DdSzShift{tag}"] = f"{np.ceil(100 * max(abs(sc[(Vg, k)]['S0'] - fq[(Vg, k)]['S0']) for k in sel)) / 100:.2f}"   # upper bound: round up
            N[f"DdLossMax{tag}"] = f"{max(sc[(Vg, k)]['loss'] for k in sel):.1f}"
            N[f"DdLossMin{tag}"] = f"{min(sc[(Vg, k)]['loss'] for k in sel):.1f}"
            N[f"FqLossMax{tag}"] = f"{max(fq[(Vg, k)]['loss'] for k in sel):.1f}"
            N[f"FqLossMin{tag}"] = f"{min(fq[(Vg, k)]['loss'] for k in sel):.1f}"
            dxs = [sc[(Vg, k)]["Dx"] for k in sel]
            N[f"DdDxMax{tag}"] = _fmt_dx(max(dxs))
            N[f"DdDxMin{tag}"] = _fmt_dx(min(dxs))
            fxs = [fq[(Vg, k)]["Dx"] for k in sel]
            N[f"FqDxMax{tag}"] = _fmt_dx(max(fxs))
            N[f"FqDxMin{tag}"] = _fmt_dx(min(fxs))
    # trap-free agreement and current conservation over all converged points
    z = df[(df.D_it == 0) & (df.Vg <= -0.2 + 1e-9)]          # biases at which the metrics are read
    N["DdNoTrapDevPct"] = f"{100 * np.nanmax(np.abs(z.I_dd / z.I_fqf - 1)):.0f}"
    N["DdConsPct"] = f"{100 * np.nanmax(np.abs(df.I_dd + df.I_dd_source) / np.abs(df.I_dd)):.2g}"
    # where the trap-free difference sits: BTBT (post-processed in both) vs bulk SRH/TAT
    zb = z[z.I_fqf_btbt > 0]
    N["DdNoTrapBtbtPct"] = f"{np.ceil(100 * np.nanmax(np.abs(zb.I_dd_btbt / zb.I_fqf_btbt - 1))):.0f}"
    zw = z[np.isclose(z.Vg, -0.2) & (z.device == "dual_wf_gate")].iloc[0]
    N["DdNoTrapDwfBulkShare"] = f"{100 * zw.I_fqf_bulk / zw.I_fqf:.0f}"
    N["DdNoTrapDwfPct"] = f"{100 * abs(zw.I_dd / zw.I_fqf - 1):.0f}"
    # self-consistent suppression that survives 1e12 at -0.2 V: S(1e12) = S0 - loss (low mobility)
    s12 = [sc[(-0.2, k)]["S0"] - sc[(-0.2, k)]["loss"] for k in TECHS if (-0.2, k) in sc]
    N["DdSurvTwelveLo"], N["DdSurvTwelveHi"] = f"{min(s12):.1f}", f"{max(s12):.1f}"
    # reference current vs D_it in every self-consistent file: largest fall and rise (relative)
    falls, rises = [], []
    for f in (SRC, SRC_MU, SRC_DOP):
        if not os.path.exists(f):
            continue
        q = pd.read_csv(f)
        q = q[(q.device == "reference") & q.I_dd.notna() & (q.Vg <= -0.2 + 1e-9)]   # metric biases
        for _, gq in q.groupby("Vg"):
            i0 = gq[gq.D_it == 0].I_dd
            if len(i0):
                rel = gq.I_dd / i0.iloc[0] - 1
                falls.append(-rel.min())
                rises.append(rel.max())

    def sci(v, p):
        m, e = f"{v:.{p}e}".split("e")
        return m + r"\times10^{" + str(int(e)) + "}"
    N["DdRefFallMax"] = sci(max(max(falls), 1e-30), 0)
    N["DdRefRiseMax"] = sci(max(rises), 1)
    N["DdRefRiseMaxDec"] = f"{np.ceil(1e3 * np.log10(1 + max(rises))) / 1e3:.3f}"
    # trap-current choking: post-processed / self-consistent trap increment at 1e12, -0.2 V
    g = df[np.isclose(df.Vg, -0.2)].pivot_table(index="device", columns="D_it", values=["I_fqf", "I_dd"])
    inc_fq = g["I_fqf"][1e12] - g["I_fqf"][0.0]
    inc_dd = g["I_dd"][1e12] - g["I_dd"][0.0]
    r = (inc_fq / inc_dd).reindex(TECHS).dropna()
    N["DdChokeMin"], N["DdChokeMax"] = f"{r.min():.0f}", f"{r.max():.0f}"
    # sublinearity: d log(I - I0) / d log D_it between 1e11 and 1e12 (1 for the linear model)
    ex = np.log10((g["I_dd"][1e12] - g["I_dd"][0.0]) / (g["I_dd"][1e11] - g["I_dd"][0.0]))
    ex = ex.reindex(TECHS).dropna()
    N["DdExpMin"], N["DdExpMax"] = f"{ex.min():.2f}", f"{ex.max():.2f}"
    if os.path.exists(SRC_MU):
        m = pd.read_csv(SRC_MU)
        m = m[np.isclose(m.Vg, -0.2) & np.isclose(m.D_it, 1e12)].set_index("device").I_dd
        lo = df[np.isclose(df.Vg, -0.2) & np.isclose(df.D_it, 1e12)].set_index("device").I_dd
        rr = (m / lo).reindex(TECHS).dropna()
        if len(rr):
            N["DdMuGainMin"], N["DdMuGainMax"] = f"{rr.min():.1f}", f"{rr.max():.1f}"
    if os.path.exists(SRC_DOP):
        # doping-dependent (Masetti) mobility: the physical case between the two constant bounds
        m = pd.read_csv(SRC_DOP)
        m = m[m.I_dd.notna()]
        ok = m.groupby("device").D_it.nunique()
        m = m[m.device.isin(ok[ok == ok.max()].index)]
        if "reference" in set(m.device):
            sd = metrics(m, "I_dd")
            sel = [k for k in TECHS if (-0.2, k) in sd]
            if sel:
                N["DopLossMin"] = f"{min(sd[(-0.2, k)]['loss'] for k in sel):.1f}"
                N["DopLossMax"] = f"{max(sd[(-0.2, k)]['loss'] for k in sel):.1f}"
                dxs = [sd[(-0.2, k)]["Dx"] for k in sel]
                # bounds refer to this grid (Masetti runs start at a higher nonzero D_it)
                glo, ghi = m.D_it[m.D_it > 0].min(), m.D_it.max()
                fmt = lambda v: _fmt_dx(v, lo=glo, hi=ghi)
                N["DopDxMin"], N["DopDxMax"] = fmt(min(dxs)), fmt(max(dxs))
                # upper end with its relation (renders as "D_x <rel>" in the text)
                N["DopDxMaxRel"] = N["DopDxMax"] if N["DopDxMax"][0] in "<>" else r"\le " + N["DopDxMax"]
                N["DopSzShift"] = f"{max(abs(sd[(-0.2, k)]['S0'] - sc[(-0.2, k)]['S0']) for k in sel):.2f}"
                one = [k for k in TECHS if (-1.0, k) in sd]
                N["DopLossMaxOne"] = f"{max(sd[(-1.0, k)]['loss'] for k in one):.1f}"
                N["DopDxMinOne"] = fmt(min(sd[(-1.0, k)]["Dx"] for k in one))
        a = m[np.isclose(m.Vg, -0.2) & np.isclose(m.D_it, 1e12)].set_index("device").I_dd
        b = df[np.isclose(df.Vg, -0.2) & np.isclose(df.D_it, 1e12)].set_index("device").I_dd
        rr = (a / b).reindex(TECHS).dropna()
        if len(rr):
            N["DopGainMin"], N["DopGainMax"] = f"{rr.min():.1f}", f"{rr.max():.1f}"
    with open(os.path.join(GEN, "numbers_dd.tex"), "w") as f:
        for k, v in N.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
    with open(os.path.join(GEN, "tab_dd.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")
    for k, v in N.items():
        print(k, v)


if __name__ == "__main__":
    main()
