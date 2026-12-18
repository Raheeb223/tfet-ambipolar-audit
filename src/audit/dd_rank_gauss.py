"""Self-consistent (DD) rank jobs for the two off-midgap Gaussian trap variants.

These are the two strong-enhancement variants that the irradiation check
(src.audit.ding_family --dd) does not disfavour. The job is the one in src.audit.dd_batch (5 devices,
RANK_DITS, 7 gate biases, Masetti doping-dependent mobility). Output goes to
results/transport_dd/rank_gauss/, so no existing rank file is touched.

Run:  python -m src.audit.dd_rank_gauss      (about 2.5 h on 4 cores / 8 threads)
Then: python -m src.analysis.gapfill_numbers
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.audit import dd_batch as b

VARIANTS = ("gauss_up0.3", "gauss_dn0.3")


def main(workers=7):
    b.OUT_RANK = os.path.join(b.OUT, "rank_gauss")
    b.out_dir = lambda job: b.OUT_RANK
    js = [("rank", v, "doping", d, "configs/audit_calibrated.yaml", b.RANK_DITS)
          for v in VARIANTS for d in b.DEVICES]
    os.makedirs(b.OUT_RANK, exist_ok=True)
    todo = [j for j in js if not b.complete(j)]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(b.run_job, j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            n, rc, dt = fu.result()
            print(time.strftime("%H:%M"), f"[{i}/{len(todo)}] {n} rc={rc} {dt / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
