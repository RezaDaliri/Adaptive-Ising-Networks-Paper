"""
run.py
------
Unified command-line entry point.
Examples:
  python3 run.py --test
  python3 run.py --exp 1 3 6 --mode quick
  python3 run.py --all --mode full
  python3 run.py --assets --mode full --dpi 600
"""

import os
import sys
import time
import argparse
import importlib

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Ensure spawned multiprocessing workers inherit project root on PYTHONPATH
_pp = os.environ.get("PYTHONPATH", "")
if ROOT_DIR not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{ROOT_DIR}{os.pathsep}{_pp}" if _pp else ROOT_DIR


EXP_MODULES = {
    1: ("Exp 01: Exact & Non-Gradient", "experiments.exp01_exact_nongrad"),
    2: ("Exp 02: Cavity Trap & Matching Selection", "experiments.exp02_cavity_and_selection"),
    3: ("Exp 03: Matching Catalog", "experiments.exp03_matching_catalog"),
    4: ("Exp 04: Basin Reachability", "experiments.exp04_basin_reachability"),
    5: ("Exp 05: Padovan Scaling", "experiments.exp05_padovan_scaling"),
    6: ("Exp 06: No-Hopf & Path Lyapunov", "experiments.exp06_no_hopf_and_lyap"),
    7: ("Exp 07: Adiabatic Gaps", "experiments.exp07_adiabatic_gaps"),
    8: ("Exp 08: Master Eq & Coupled PDMP", "experiments.exp08_master_and_pdmp"),
    9: ("Exp 09: Exhaustive Atlas, Typicality & PDMP Basins", "experiments.exp09_atlas_and_typicality"),
    10: ("Exp 10: Sensitivity, Dobrushin PDMP & Extensions", "experiments.exp10_sensitivity_and_extensions"),
}


def main():
    ap = argparse.ArgumentParser(description="Unified runner for Adaptive Ising Paper.")
    ap.add_argument("--test", action="store_true", help="Run exact theorem test suite.")
    ap.add_argument("--exp", type=int, nargs="+", choices=sorted(EXP_MODULES),
                    help="Run selected experiment numbers (1..10).")
    ap.add_argument("--all", action="store_true",
                    help="Run tests + all 10 experiments + generate figures and tables.")
    ap.add_argument("--assets", action="store_true",
                    help="Generate figures and tables from saved runs.")
    ap.add_argument("--mode", choices=("quick", "full"), default="quick")
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()

    if not (args.test or args.exp or args.all or args.assets):
        ap.print_help()
        return

    t0 = time.time()
    if args.test or args.all:
        from tests.test_theory import run_all_tests
        run_all_tests()

    exp_ids = sorted(EXP_MODULES) if args.all else (args.exp or [])
    for eid in exp_ids:
        title, mod_name = EXP_MODULES[eid]
        print(f"\n>>> Running {title} (mode={args.mode}) ...")
        ts = time.time()
        mod = importlib.import_module(mod_name)
        mod.run(mode=args.mode)
        print(f"<<< Finished {title} in {time.time() - ts:.2f} s")

    if args.assets or args.all:
        from core.figures import generate_all_figures
        from core.tables import generate_all_tables
        asset_mode = args.mode if (args.all or args.exp) else "latest"
        generate_all_figures(mode=asset_mode, png_dpi=args.dpi)
        generate_all_tables(mode=asset_mode)

    print(f"\nDONE in {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
