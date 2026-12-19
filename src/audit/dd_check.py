"""Self-consistent drift-diffusion check of the fixed-quasi-Fermi-level post-processing.

For every audit device, gate bias and interface-trap density, compares the terminal current of
the coupled Poisson/continuity solution with nonlocal BTBT and Hurkx interface/bulk TAT
generation (src.devices.tfet_dd) with the audit's post-processed current on the same mesh
(src.devices.tfet_2d.generation on the fixed-quasi-Fermi-level solution). Calibrated nonlocal
BTBT (rows and columns), tau = 1e-7 s, uniform D_it, nominal Hurkx enhancement, 300 K.

Run:  python -m src.audit.dd_check [--refine 1] [--mu high] [--devices ...] [--dits ...]
                                  [--audit configs/geom_tsi5.yaml] [--variant m_2.0] [--out DIR]
                                  [--rel-error 1e-6]
      -> results/transport_dd/dd_compare[_<tag>].csv
--variant takes a trap-model variant name of src.audit.model_form.IT_VARIANTS (default nominal);
--audit takes any audit config (device matrix, geometry); the defaults reproduce the paper runs.
--rel-error sets the Newton relative-update criterion (default 1e-12; 1e-6 for the single-gate
SOI geometry and the 20 nm-film LDD device, see src.devices.tfet_dd.REL_ERROR).
"""

import argparse
import json
import os
import time

import pandas as pd

from src.audit import run_audit as ra
from src.config import load_yaml
from src.devices import tfet_2d as t
from src.devices import tfet_dd as dd

OUT = os.path.join("results", "transport_dd")
VGS = [0.2, 0.0, -0.2, -0.4, -0.6, -0.8, -1.0]   # sweep starts in the off-state valley
DITS = [0.0, 1e9, 1e10, 1e11, 1e12]
MOBILITY = {"low": (dd.MU_N, dd.MU_P), "high": (1417.0, 470.0),    # cm^2/Vs (n, p)
            "doping": (dd.DOPING, dd.DOPING)}                          # Masetti, doping-dependent


def fixed_qf(c, Vgs):
    dev = t.build(c)
    out = {}
    try:
        for Vg in Vgs:
            t.ramp_to(dev, Vg, c["bias"]["V_drain"])
            r, _ = t.generation(t.extract(dev), c)
            out[Vg] = r
    finally:
        dev.delete()
    return out


def run(devices, dits, refine, mu, tag, audit_file="configs/audit_calibrated.yaml", it_changes=None,
        out=OUT):
    audit = load_yaml(audit_file)
    calib = json.load(open(audit["calibration"]))
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"dd_compare{'_' + tag if tag else ''}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    rows = done.to_dict("records")
    mu_n, mu_p = MOBILITY[mu]
    for name in devices:
        cfg = ra.device_config(audit, name, 300.0)
        cfg["mesh"]["refine"] = refine
        for D in dits:
            if len(done) and ((done.device == name) & (done.D_it == D)).any():
                continue
            c = ra.scenario_config(cfg, "nonlocal", D, 1e-7, calib)
            for k, v in (it_changes or {}).items():
                c["physics"]["interface_traps"][k] = v
            t0 = time.time()
            fq = fixed_qf(c, VGS)
            try:
                res = dd.sweep(c, VGS, mu_n=mu_n, mu_p=mu_p)
                err = ""
            except RuntimeError as e:                      # record, never drop silently
                res, err = [], str(e)
            got = {round(r["Vg"], 6): r for r in res}
            for Vg in VGS:
                f = fq[Vg]
                r = got.get(round(Vg, 6))
                rows.append(dict(device=name, D_it=D, Vg=Vg, refine=refine, mu=mu,
                                 I_fqf=f["I_total_nonlocal"], I_fqf_btbt=f["I_btbt_nonlocal"],
                                 I_fqf_it=f.get("I_it", 0.0), I_fqf_bulk=f.get("I_tat_bulk", 0.0),
                                 I_dd=r["I_drain"] if r else float("nan"),
                                 I_dd_source=r["I_source"] if r else float("nan"),
                                 I_dd_btbt=r["I_btbt"] if r else float("nan"),
                                 I_dd_it=r["I_it"] if r else float("nan"),
                                 I_dd_bulk=r["I_bulk"] if r else float("nan"),
                                 outer=r["outer"] if r else -1, error=err))
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{name} D_it={D:.0e}: {time.time() - t0:.0f} s {err}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refine", type=float, default=1.0)
    ap.add_argument("--mu", default="low", choices=list(MOBILITY))
    ap.add_argument("--devices", nargs="*", default=["reference", "heterogate", "low_drain_doping",
                                                     "gd_underlap", "dual_wf_gate"])
    ap.add_argument("--dits", nargs="*", type=float, default=DITS)
    ap.add_argument("--m-tunnel", type=float, default=None, help="interface Hurkx m* (default nominal)")
    ap.add_argument("--variant", default="nominal", help="trap variant (model_form.IT_VARIANTS)")
    ap.add_argument("--audit", default="configs/audit_calibrated.yaml")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="")
    ap.add_argument("--rel-error", type=float, default=dd.REL_ERROR)
    a = ap.parse_args()
    dd.REL_ERROR = a.rel_error
    from src.audit.model_form import IT_VARIANTS
    ch = dict(IT_VARIANTS[a.variant])
    if a.m_tunnel is not None:
        ch["m_tunnel"] = a.m_tunnel
    run(a.devices, a.dits, a.refine, a.mu, a.tag, audit_file=a.audit, it_changes=ch or None, out=a.out)


if __name__ == "__main__":
    main()
