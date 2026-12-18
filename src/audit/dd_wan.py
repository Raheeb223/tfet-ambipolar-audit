"""Self-consistent drift-diffusion check of the HfO2 excess-current test (Wan et al. 2011).

The HfO2 test (src.audit.model_form.validation, Table itvar) compares the measured ambipolar
current of the HfO2 SOI n-TFETs with L_IN <= 25 nm against the post-processed (fixed
quasi-Fermi) prediction at D_it = 1e11 cm^-2 eV^-1, implant offset 0. Near the off state of
the audit devices the self-consistent solution throttles the trap current, so the
post-processed bias of each variant may be too high. This module solves the same devices with
the coupled Poisson/continuity solution (src.devices.tfet_dd) and, on the same mesh, the
fixed-quasi-Fermi current, and reports kappa(V) = I_dd / I_fqf. The self-consistent bias of a
variant is its post-processed bias plus the mean of log10 kappa at the measured points
(src.analysis.dd_wan_numbers).

Run:  python -m src.audit.dd_wan --L 10 --variants nominal m_0.5 [--mu doping] [--D 1e12]
      -> results/transport_dd/dd_wan_<mu>_L<L>_<tag>.csv
"""

import argparse
import os
import time

import pandas as pd

from src.audit.dd_check import MOBILITY, OUT
from src.audit.model_form import IT_VARIANTS
from src.devices import tfet_2d as t
from src.devices import tfet_dd as dd
from src.validation import wan2011 as wn

D_HF = 1.0e11
VGS = wn.DEVICES["hfo2"]["Vg"]          # -0.25 ... -3.0 V, off state first


def config(L, variant, D):
    c = wn.device_cfg(wn.calibrated(t.load_config(wn.DEVICES["hfo2"]["config"])), L, 0.0)
    c["physics"]["btbt"]["model"] = "nonlocal"
    it = c["physics"]["interface_traps"]
    it.update(IT_VARIANTS[variant])
    it.update(enabled=D > 0, D_it_cm2eV=max(D, 1.0))
    return c


def fixed_qf(c):
    dev = t.build(c)
    out = {}
    try:
        for Vg in VGS:
            t.ramp_to(dev, Vg, c["bias"]["V_drain"])
            r, _ = t.generation(t.extract(dev), c)
            out[Vg] = (r["I_btbt_nonlocal"] + r.get("I_tat_bulk", 0.0) + r.get("I_it", 0.0), r.get("I_it", 0.0))
    finally:
        dev.delete()
    return out


def _claim(path, n_rows):
    """Skip a run whose output is complete or that another process is computing.

    Several processes may work through the same variant list; each claims a run by creating
    <output>.lock atomically. Returns the lock path, or None if the run should be skipped.
    A lock left by a killed process must be deleted by hand.
    """
    if os.path.exists(path) and len(pd.read_csv(path)) >= n_rows:
        print(f"{path}: complete, skipped", flush=True)
        return None
    lock = path + ".lock"
    os.makedirs(OUT, exist_ok=True)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        print(f"{path}: being computed by another process, skipped", flush=True)
        return None
    return lock


def run(L, variants, mu, densities, tag):
    mu_n, mu_p = MOBILITY[mu]
    path = os.path.join(OUT, f"dd_wan_{mu}_L{L:g}_{tag}.csv")
    lock = _claim(path, len(variants) * len(densities) * len(VGS))
    if lock is None:
        return None
    try:
        return _run(L, variants, mu_n, mu_p, mu, densities, path)
    finally:
        os.remove(lock)


def _run(L, variants, mu_n, mu_p, mu, densities, path):
    rows = []
    for v in variants:
        for D in densities:
            c = config(L, v, D)
            t0 = time.time()
            fq = fixed_qf(c)
            try:
                res = dd.sweep(c, VGS, mu_n=mu_n, mu_p=mu_p)
                err = ""
            except RuntimeError as e:
                res, err = getattr(e, "partial", []), str(e)
            got = {round(r["Vg"], 6): r for r in res}
            for Vg in VGS:
                r = got.get(round(Vg, 6))
                rows.append(dict(variant=v, L_IN_nm=L, D_it=D, Vg=Vg, mu=mu,
                                 I_fqf=fq[Vg][0], I_fqf_it=fq[Vg][1],
                                 I_dd=r["I_drain"] if r else float("nan"),
                                 I_dd_src=r["I_source"] if r else float("nan"),
                                 I_dd_it=r["I_it"] if r else float("nan"),
                                 error="" if r else err))
            os.makedirs(OUT, exist_ok=True)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"L={L} {v} D_it={D:.2e}: {time.time() - t0:.0f} s {err}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, required=True, choices=[10.0, 25.0])
    ap.add_argument("--mu", default="doping", choices=list(MOBILITY))
    ap.add_argument("--variants", nargs="*", default=["nominal"])
    ap.add_argument("--with-zero", action="store_true", help="also D_it = 0 (BTBT and bulk TAT only)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--D", type=float, default=D_HF,
                    help="interface-trap density (cm^-2 eV^-1); default the review value 1e11")
    a = ap.parse_args()
    dens = (0.0, a.D) if a.with_zero else (a.D,)
    run(a.L, a.variants, a.mu, dens, a.tag)


if __name__ == "__main__":
    main()
