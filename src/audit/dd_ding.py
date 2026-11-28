"""Self-consistent drift-diffusion check of the irradiation exclusion (src.validation.ding2014).

The exclusion compares the measured change of the trap current of the irradiated CEA-LETI
n-TFET of Ding et al. (2014) with the change predicted by the post-processed (fixed
quasi-Fermi-level) model, a_v * Delta D_it. Near the off state of the audit devices the
self-consistent solution (src.audit.dd_check) shows that transport throttles the trap current,
so the post-processed response can be too large. This module repeats the prediction for the
Ding device with the coupled Poisson/continuity solution (src.devices.tfet_dd): gate-interface
traps only, as in the exclusion, at the pre- and post-irradiation densities, on the bias range
where the comparison is made, and reports the self-consistent response next to the
post-processed one on the same mesh.

Settings (as ding2014): implant-edge offset 0, calibrated nonlocal BTBT, bulk TAT tau = 1e-7 s
off (the exclusion uses the interface term only), V_D = 1 V, charge-pumping window midpoint
0.45 eV (ASSUMPTION; the ratio of the two responses does not depend on the window). Constant
low-end mobilities by default; --mu doping uses Masetti.

Run:  python -m src.audit.dd_ding [--mu low|doping]  -> results/transport_dd/dd_ding[_mu].csv
"""

import argparse
import os
import time

import pandas as pd

from src.audit.dd_check import MOBILITY, OUT
from src.audit.model_form import IT_VARIANTS
from src.devices import tfet_2d as t
from src.devices import tfet_dd as dd
from src.validation import ding2014 as dg
from src.validation.wan2011 import calibrated

VGS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]          # simulated V_GS around the alignment anchor
DE = 0.45                                          # eV, charge-pumping window midpoint
D_PRE = dg.NIT_PRE / DE
D_POST = (dg.NIT_PRE + dg.DNIT) / DE


def config(variant):
    c = dg.device_cfg(calibrated(t.load_config(dg.CONFIG)), 0.0)
    c["physics"]["btbt"]["model"] = "nonlocal"
    c["physics"]["tat_bulk"]["enabled"] = False
    it = c["physics"]["interface_traps"]
    it.update(IT_VARIANTS[variant])
    it.update(gate_only=True)
    return c


def fixed_qf(c, D):
    dev = t.build(c)
    out = {}
    try:
        for Vg in VGS:
            t.ramp_to(dev, Vg, dg.VD)
            cc = t.variant(c)
            cc["physics"]["interface_traps"].update(enabled=D > 0, D_it_cm2eV=max(D, 1.0))
            r, _ = t.generation(t.extract(dev), cc)
            out[Vg] = r["I_total_nonlocal"]
    finally:
        dev.delete()
    return out


def run(variants, mu, tag, descending=False, densities=(0.0, D_PRE, D_POST)):
    mu_n, mu_p = MOBILITY[mu]
    path = os.path.join(OUT, f"dd_ding{'_' + tag if tag else ''}.csv")
    rows = []
    for v in variants:
        for D in densities:
            c = config(v)
            c["physics"]["interface_traps"].update(enabled=D > 0, D_it_cm2eV=max(D, 1.0))
            t0 = time.time()
            fq = fixed_qf(config(v), D)
            try:
                res = dd.sweep(c, sorted(VGS, reverse=descending), Vd=dg.VD, mu_n=mu_n, mu_p=mu_p)
                err = ""
            except RuntimeError as e:
                res, err = getattr(e, "partial", []), str(e)
            got = {round(r["Vg"], 6): r for r in res}
            for Vg in VGS:
                r = got.get(round(Vg, 6))
                rows.append(dict(variant=v, D_it=D, Vg=Vg, mu=mu, I_fqf=fq[Vg],
                                 I_dd=r["I_drain"] if r else float("nan"),
                                 I_dd_it=r["I_it"] if r else float("nan"),
                                 error="" if r else err))
            os.makedirs(OUT, exist_ok=True)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{v} D_it={D:.2e}: {time.time() - t0:.0f} s {err}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu", default="low", choices=list(MOBILITY))
    ap.add_argument("--variants", nargs="*", default=["nominal", "m_0.5"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--descending", action="store_true",
                    help="start the self-consistent sweep at the highest V_GS (easier first point)")
    ap.add_argument("--traps-only", action="store_true", help="skip the D_it = 0 case")
    ap.add_argument("--post-only", action="store_true", help="only the post-irradiation density")
    a = ap.parse_args()
    dens = (D_PRE, D_POST) if a.traps_only else (0.0, D_PRE, D_POST)
    if a.post_only:
        dens = (D_POST,)
    run(a.variants, a.mu, a.tag, a.descending, dens)


if __name__ == "__main__":
    main()
