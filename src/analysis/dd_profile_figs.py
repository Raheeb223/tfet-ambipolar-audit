"""Figure and macros for the quasi-Fermi-level check of Sec. 5.12 (src.audit.dd_profiles).

FQ post-processing keeps the contact quasi-Fermi levels (1 eV split) everywhere; the
self-consistent DD solution with interface traps lets them merge where the traps
generate. This script shows the interface profiles and tabulates np/n_i^2 at the FQ
generation peaks, and the FQ/DD interface-TAT current ratio.

Run:  python -m src.analysis.dd_profile_figs  -> paper/figs/fig_qf.pdf|png,
                                                 paper/generated/numbers_dd_profiles.tex
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analysis.figures import COL, SHORT, _save  # noqa: E402

DD = os.path.join("results", "transport_dd")
GEN = os.path.join("paper", "generated")
DEVS = ["heterogate", "dual_wf_gate"]
MU = "low"
MUS = {"low": "Low", "doping": "Dop"}


DITS = {"1e12": "", "1e11": "_1e11"}     # file suffix of each density (src.audit.dd_profiles --dit)


def _load(dev, suffix):
    f = os.path.join(DD, f"profiles_{dev}_{MU}{suffix}.npz")
    return np.load(f) if os.path.exists(f) else None


def fig():
    """Single column. (a) HG: electron and hole quasi-Fermi energies along the Si/oxide
    interface, FQ (identical at every D_it) and DD at 1e11 and 1e12; (b) np/n_i^2 on the same
    line for HG and DWF. Dotted verticals: FQ generation peaks (source and drain side)."""
    from matplotlib.lines import Line2D
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 3.2), sharex=True)
    sty = {"1e12": dict(ls="-", lw=1.2), "1e11": dict(ls=(0, (4, 1.5)), lw=1.1)}
    z12 = _load("heterogate", "")
    x = z12["fq_x"] * 1e7
    a.plot(x, z12["fq_Ec"], color="0.6", lw=0.7)
    a.plot(x, z12["fq_Ev"], color="0.6", lw=0.7)
    a.plot(x, z12["fq_Efn"], color="k", ls=":", lw=1.0)
    a.plot(x, z12["fq_Efp"], color="k", ls=":", lw=1.0)
    for lab, suf in DITS.items():
        z = _load("heterogate", suf)
        if z is not None:
            a.plot(x, z["dd_Efn"], color="C0", **sty[lab])
            a.plot(x, z["dd_Efp"], color="C3", **sty[lab])
    cols = {d: COL[d] for d in DEVS}          # same technique colors as every other figure
    for dev in DEVS:
        zz = _load(dev, "")
        xd = zz["fq_x"] * 1e7
        b.semilogy(xd, np.maximum(zz["fq_np_ni2"], 1e-30), color=cols[dev], ls=":", lw=1.0)
        for lab, suf in DITS.items():
            z = _load(dev, suf)
            if z is not None:
                b.semilogy(xd, np.maximum(z["dd_np_ni2"], 1e-30), color=cols[dev], **sty[lab])
    for p in (a, b):
        for xv in (float(z12["x_src"]) * 1e7, float(z12["x_drn"]) * 1e7):
            p.axvline(xv, color="0.6", lw=0.6, ls=":")
    a.set_ylabel("Energy (eV)")
    a.set_title("(a) HG: band edges and quasi-Fermi levels", fontsize=8, loc="left")
    a.legend(handles=[Line2D([], [], color="C0", lw=1.2, label="$E_{Fn}$"),
                      Line2D([], [], color="C3", lw=1.2, label="$E_{Fp}$"),
                      Line2D([], [], color="0.6", lw=0.7, label="$E_c$, $E_v$")],
             fontsize=6.5, frameon=False, loc="lower left", ncol=3)
    b.set_ylabel("$np/n_i^2$")
    b.set_ylim(1e-20, 1e3)
    b.set_title("(b) $np/n_i^2$ at the interface", fontsize=8, loc="left")
    b.legend(handles=[Line2D([], [], color="k", ls=":", lw=1.0, label="FQ (any $D_{it}$)"),
                      Line2D([], [], color="k", ls="-", lw=1.2, label=r"DD, $10^{12}$"),
                      Line2D([], [], color="k", ls=(0, (4, 1.5)), lw=1.1, label=r"DD, $10^{11}$"),
                      Line2D([], [], color=COL["heterogate"], lw=1.2, label="HG"),
                      Line2D([], [], color=COL["dual_wf_gate"], lw=1.2, label="DWF")],
             fontsize=6.5, frameon=False, loc="center right", ncol=1)
    b.set_xlabel("Position along the gate interface $x$ (nm)")
    fig.tight_layout()
    _save(fig, "fig_qf")


def numbers():
    N = {}
    rows = []
    for mu, tag in MUS.items():
        s = pd.read_csv(os.path.join(DD, f"profiles_summary_{mu}.csv"))
        rows.append(s)
        r = s.I_it_fq / s.I_it_dd
        N[f"QfThrottle{tag}Lo"] = f"{np.floor(r.min()):.0f}"
        N[f"QfThrottle{tag}Hi"] = f"{np.ceil(r.max()):.0f}"
    s = pd.concat(rows)
    npdd = np.minimum(s.np_ni2_dd_src, s.np_ni2_dd_drn)
    N["QfNpDdMin"] = f"{np.floor(npdd.min() * 100) / 100:.2f}"
    m, e = f"{s.np_ni2_fq_drn.max():.1e}".split("e")
    N["QfNpFq"] = f"{m}\\times10^{{{int(e)}}}"  # LaTeX form, e.g. 1.6\times10^{-17}
    # the same at 1e11 (low mobility): np/n_i^2 at the FQ drain-side generation peak, throttling
    f11 = os.path.join(DD, "profiles_summary_low_1e11.csv")
    if os.path.exists(f11):
        e = pd.read_csv(f11)
        N["QfNpDdElevenLo"] = f"{np.floor(e.np_ni2_dd_drn.min() * 100) / 100:.2f}"
        N["QfNpDdElevenHi"] = f"{np.ceil(e.np_ni2_dd_drn.max() * 100) / 100:.2f}"
        r = e.I_it_fq / e.I_it_dd
        N["QfThrottleElevenLo"], N["QfThrottleElevenHi"] = f"{np.floor(r.min()):.0f}", f"{np.ceil(r.max()):.0f}"
        lw = pd.read_csv(os.path.join(DD, "profiles_summary_low.csv"))
        N["QfNpDdTwelveLo"] = f"{np.floor(lw.np_ni2_dd_drn.min() * 100) / 100:.2f}"
        N["QfNpDdTwelveHi"] = f"{np.ceil(lw.np_ni2_dd_drn.max() * 100) / 100:.2f}"
    # interface-TAT current (A/cm, half device) vs the DD drain current (A/um)
    share = 2 * s.I_it_dd * 1e-4 / s.I_dd
    N["QfShareLo"], N["QfShareHi"] = f"{share.min():.2f}", f"{share.max():.2f}"
    with open(os.path.join(GEN, "numbers_dd_profiles.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% generated by src.analysis.dd_profile_figs -- do not edit\n")
        for k, v in N.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
    print(s[["device", "mu", "I_it_fq", "I_it_dd", "I_dd", "np_ni2_dd_src", "np_ni2_dd_drn"]].to_string(index=False))
    print(N)


if __name__ == "__main__":
    fig()
    numbers()
