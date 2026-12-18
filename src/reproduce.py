"""One command: regenerate every table, figure and in-text number from the cached results,
then check that the numbers reproduce.

    python -m src.reproduce              # run the analysis scripts, compare with the snapshot
    python -m src.reproduce --snapshot   # (maintainers) store the current numbers as the snapshot
    python -m src.reproduce --compare    # compare only, without re-running the scripts

The simulations themselves (src.audit.*, src.validation.*; days of CPU time, see README)
write results/; this command only post-processes them. It writes paper/generated/*.tex and
paper/figs/*, then compares every \\nXxx macro with tests/expected_numbers.json and exits with
code 1 if any value differs or is missing. With --full it also runs the unit tests and the
independent checks (src.analysis.math_checks).
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "paper", "generated")
SNAP = os.path.join(ROOT, "tests", "expected_numbers.json")

# post-processing steps in dependency order (all read results/, none re-solves a device)
ANALYSIS = [
    "src.analysis.validation_figs",
    "src.analysis.extval_figs",
    "src.analysis.coverage",
    "src.analysis.figures",
    "src.analysis.checks_numbers",
    "src.analysis.dd_wan_numbers",
    "src.analysis.dd_wan_numbers --D 1e12",
    "src.analysis.dd_wan_numbers --mu high",
    "src.analysis.robustness_figs",
    "src.analysis.dd_numbers",
    "src.analysis.dd_ding_numbers",
    "src.analysis.dd_split_numbers",
    "src.analysis.dd_profile_figs",
    "src.analysis.dd_mesh_numbers",
    "src.analysis.dd_batch_numbers",
    "src.audit.ding_family --dd",   # from the cached runs; no re-solve
    "src.analysis.gapfill_numbers",
    "src.audit.ea_mass_scan --summary --numbers",   # from its cached CSV; no re-solve
    "src.analysis.math_checks",
]


def macros():
    out = {}
    for f in sorted(glob.glob(os.path.join(GEN, "*.tex"))):
        for k, v in re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}\{(.*)\}\s*$", open(f, encoding="utf-8").read(), re.M):
            out[f"{os.path.basename(f)}:{k}"] = v
    return out


def run_all(full):
    for mod in ANALYSIS:
        print(f"== {mod}", flush=True)
        r = subprocess.run([sys.executable, "-m", *mod.split()], cwd=ROOT)
        if r.returncode:
            print(f"FAILED: {mod} (exit {r.returncode})")
            return False
    if full:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)
        if r.returncode:
            return False
    return True


def compare():
    want = json.load(open(SNAP, encoding="utf-8"))
    have = macros()
    bad = [(k, v, have.get(k)) for k, v in want.items() if have.get(k) != v]
    extra = sorted(set(have) - set(want))
    for k, v, h in bad:
        print(f"DIFF {k}: expected {v!r}, got {h!r}")
    if extra:
        print(f"({len(extra)} new macros not in the snapshot, e.g. {extra[:3]})")
    print(f"{len(want) - len(bad)}/{len(want)} numbers reproduce")
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if a.snapshot:
        m = macros()
        json.dump(m, open(SNAP, "w", encoding="utf-8"), indent=0, sort_keys=True)
        print(f"snapshot of {len(m)} numbers written to {SNAP}")
        return 0
    if not a.compare and not run_all(a.full):
        return 1
    return 0 if compare() else 1


if __name__ == "__main__":
    sys.exit(main())
