"""Batch driver for the self-consistent (DD) ranking-stability and geometry runs.

Runs src.audit.dd_check as independent processes, one job per (set, variant, mobility, device),
each writing its own CSV (no shared files), with a fixed number of parallel workers. Each process
uses one MKL thread. Jobs already complete (CSV holds every requested D_it) are skipped, so the
command can be rerun after an interruption.

Sets
  rank : 5 audit devices x D_it {1e9, 3e9, 1e10, 3e10, 1e11, 3e11, 1e12} x trap variants
         {nominal, m_0.5, m_1.0, m_2.0, no_field_enh, sigma_1e-16, damage_x10} x mobility
         {low, doping, high}. D_it = 0 does not depend on the trap variant; it is taken from the
         existing nominal runs (results/transport_dd/dd_compare[_mudoping|_muhigh].csv).
  geom : configs/geom_{tsi5,tsi20,lg30,tox3,nd5e19,sg,vd05}.yaml x 5 devices x
         D_it {0, 1e10, 1e11, 1e12} x {nominal, m_2.0}, Masetti mobility.

Run:  python -m src.audit.dd_batch [--workers 7] [--sets rank geom]
      -> results/transport_dd/rank/*.csv, results/transport_dd/geom/*.csv, logs in .../batch_logs
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

OUT = os.path.join("results", "transport_dd")
DEVICES = ["reference", "heterogate", "low_drain_doping", "gd_underlap", "dual_wf_gate"]
RANK_DITS = [1e9, 3e9, 1e10, 3e10, 1e11, 3e11, 1e12]
RANK_VARIANTS = ["nominal", "m_2.0", "m_0.5", "m_1.0", "no_field_enh", "sigma_1e-16", "damage_x10"]
MUS = ["low", "doping", "high"]
GEOMS = ["tsi5", "tsi20", "lg30", "tox3", "nd5e19", "sg", "vd05"]
GEOM_DITS = [0.0, 1e10, 1e11, 1e12]
GEOM_VARIANTS = ["nominal", "m_2.0"]
# Newton criterion above the round-off floor (src.devices.tfet_dd.REL_ERROR); device None = all
GEOM_REL_ERROR = {("sg", None): 1e-6, ("tsi20", "low_drain_doping"): 1e-6}


def jobs(sets):
    out = []
    if "rank" in sets:
        for v in RANK_VARIANTS[:2]:                       # strong vs weak first
            for mu in MUS:
                for d in DEVICES:
                    out.append(("rank", v, mu, d, "configs/audit_calibrated.yaml", RANK_DITS))
    if "geom" in sets:
        for g in GEOMS:
            for v in GEOM_VARIANTS:
                for d in DEVICES:
                    dits = GEOM_DITS if v == "nominal" else GEOM_DITS[1:]
                    out.append(("geom_" + g, v, "doping", d, f"configs/geom_{g}.yaml", dits))
    if "rank" in sets:
        for v in RANK_VARIANTS[2:]:
            for mu in MUS:
                for d in DEVICES:
                    out.append(("rank", v, mu, d, "configs/audit_calibrated.yaml", RANK_DITS))
    return out


def tag(job):
    s, v, mu, d, _, _ = job
    return f"{s}_{v}_{mu}_{d}"


def out_dir(job):
    return os.path.join(OUT, "geom" if job[0].startswith("geom") else "rank")


def complete(job):
    p = os.path.join(out_dir(job), f"dd_compare_{tag(job)}.csv")
    if not os.path.exists(p):
        return False
    df = pd.read_csv(p)
    return all((df.D_it == D).any() for D in job[5])


def run_job(job):
    if complete(job):
        return tag(job), 0, 0.0
    _, v, mu, d, audit, dits = job
    logs = os.path.join(OUT, "batch_logs")
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ, MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "src.audit.dd_check", "--mu", mu, "--devices", d,
           "--variant", v, "--audit", audit, "--out", out_dir(job), "--tag", tag(job),
           "--dits", *[repr(float(x)) for x in dits]]
    g = job[0][len("geom_"):] if job[0].startswith("geom_") else None
    rel = GEOM_REL_ERROR.get((g, d), GEOM_REL_ERROR.get((g, None)))
    if rel:
        cmd += ["--rel-error", repr(rel)]
    t0 = time.time()
    with open(os.path.join(logs, tag(job) + ".log"), "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return tag(job), rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--sets", nargs="*", default=["rank", "geom"])
    a = ap.parse_args()
    js = jobs(a.sets)
    todo = [j for j in js if not complete(j)]
    print(f"{len(js)} jobs, {len(todo)} to run, {a.workers} workers", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_job, j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            name, rc, dt = fu.result()
            print(f"[{i}/{len(todo)}] {name} rc={rc} {dt / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
