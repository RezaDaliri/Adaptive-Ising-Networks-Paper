# Adaptive Ising Networks: Exact Finite-Graph Verification & Simulation Suite

Official Python simulation, numerical audit, and figure/table reproduction codebase supporting the manuscript:

> **Maximal-Matching Attractors and Symmetry-Protected Adiabaticity in Adaptive Ising Networks**  
> **Reza Daliri**

> Contact: [RezaDaliri@proton.me]

> ORCID ID: [0009-0007-3963-4210] 

> arXiv DOI: [https://doi.org/***]


## Overview

This codebase evaluates the exact finite-graph Gibbs-averaged ordinary differential equations (ODEs), analytical Jacobians, spectral gaps, 2^N time-dependent master equations, and coupled piecewise-deterministic Markov processes (PDMPs) of a slow–fast adaptive Ising network without mean-field or Bethe approximations.

---

### 1-Core Numerical Capabilities & Domain Limits
```

| Component                      | Implementation                          | Hard Size Limit                                            
├────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
│ Exact Boltzmann summation      │ `core/exact.py` (`exact_observables`)   │ N ≤ 16 (`FastExactGibbsEvaluator`: N ≤ 14)
│ *Log-sum-exp exact enumeration over 2^N spin states*                     │
├────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
│ Cycle-coset Gibbs solver       │ `core/exact.py` (`CycleCosetSolver`)    │ Cycle rank r_cyc ≤ 16                       
│ *Exact O(poly(N,M) * 2^r_cyc) expansion on GF(2) even subgraphs          │
├────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
│ Closed-form forest/tree solver │ `core/tree.py`                          │ Arbitrary finite size (tested up to P_200, N = 100)
│ *Exact O(M) edge-variable factorization on forests (`tree_observables`,`FastTreeEvaluator`)
├────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
│ Log-space ODE integrator       │ `core/ode.py`                           │ Bounded by chosen Gibbs evaluator
│ *Face-invariant RK45 in u_e = ln(W_e) with chunked early-exit (`integrate_log_ode`, `scan_basins`)
├────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
│ Interval arithmetic proof      │ `core/theory.py`                        │ Analytic on [w_0, +∞)
│ *`libm`-free 2-ULP IEEE-754 outward-rounded intervals (`math.nextafter`,`certify_star_all_kappa_bounds`) 
├────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
│ Exact Heat-Bath spectral gaps  │ `core/adiabatic.py`                     │ N ≤ 11
│ *Symmetrized 2^N × 2^N generator on H_even, H_odd, H_inv (`exact_glauber_gaps`)  
├────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
│ Exact master equation          │ `core/adiabatic.py`                     │ N ≤ 9
│ *Coupled RK45 integration of (ln(W_A), q) (`evolve_master_equation_adiabatic`)
├────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
│ Coupled PDMP simulators        │ `core/adiabatic.py`                     │ Arbitrary graph; disjoint-dimer scaling tested to N = 32
│ *(1) Discrete random-scan sweeps + log-Euler;                            │
│ *(2) Exact event - driven Gillespie + closed-form logistic integration on F_M (`run_coupled_pdmp`,`run_continuous_pdmp_matching_face`)
└────────────────────────────────├─────────────────────────────────────────├────────────────────────────────────────────────────────────
```
---

### 2-Environment & Dependencies

Verified environment:
- **Python:** `3.13.5`
- **NumPy:** `2.2.4`
- **SciPy:** `1.15.3`
- **Matplotlib:** `3.10.1`

---

### 3-Repository Structure
```text
.
├── run.py                                   # Unified CLI entry point
├── core/                                    # Core simulation and verification library
│   ├── __init__.py                          # Package metadata (v2.0.0)
│   ├── graphs.py                            # Graph container, cycle basis, matching enumeration, Padovan
│   ├── exact.py                             # 2^N exact solver, analytic Jacobian, KKT checks, CycleCosetSolver
│   ├── tree.py                              # Exact forest observables, Z-matrix, reduced flow, L_path
│   ├── theory.py                            # Dimer roots, thresholds, Cayley sectors, 2-ULP interval proof
│   ├── ode.py                               # Face-aware log-RK45 solver, oscillation filter, basin scanner
│   ├── adiabatic.py                         # Spectral gaps, 2^N master equation, sweep & Gillespie PDMPs
│   ├── io.py                                # Run logger, .npz writer, SHA-256 manifest.json manager
│   ├── figures.py                           # Publication PDF/PNG plotter (reads archived runs only)
│   └── tables.py                            # Booktabs LaTeX & CSV table generator (reads archived runs only)
├── tests/
│   └── test_theory.py                       # 7 automated unit & theorem verification tests
├── experiments/
│   ├── exp01_exact_nongrad.py               # Solver cross-checks, C3 curl audits, (S_R/S_stab), interval proof
│   ├── exp02_cavity_and_selection.py        # Star cavity trap, Lambert-W0, dimer bridge, Tree(25) selection
│   ├── exp03_matching_catalog.py            # 16-motif catalog (462 checks), eternal trap, C12 coset check
│   ├── exp04_basin_reachability.py          # Parallel n=300 stratified basin scans across kappa and mu
│   ├── exp05_padovan_scaling.py             # Padovan N_MM(P_n) scaling vs cycles and stars
│   ├── exp06_no_hopf_and_lyap.py            # Real-spectrum audits, cycle balance, loopy controls, L_path
│   ├── exp07_adiabatic_gaps.py              # Exact Delta_even, Delta_odd, and protected Delta_inv = 2 gaps
│   ├── exp08_master_and_pdmp.py             # 2^N master eq (all 3 branches), PDMP scaling & N-independence
│   ├── exp09_atlas_and_typicality.py        # 995-graph atlas KKT, N ≤ 6 census, P_200 typicality, PDMP basins
│   └── exp10_sensitivity_and_extensions.py  # (p, q) sensitivity (Prop. 3), Thm 17 Dobrushin PDMP, Props 8 & 9
└── outputs/                                 # Created automatically at runtime
    ├── runs/                                # Timestamped AdIs_<EXP_ID>_<TIMESTAMP>_<TAG> : `data.npz`, `run.log`, `manifest.json`(SHA-256)
    ├── figures/                             # Generated vector .pdf and 600-DPI .png figures (fig00 - figS2)
    └── tables/                              # Generated .csv and .tex tables 1-6
```


** experiments/exp09_atlas_and_typicality.py | Pure-Python 1-WL + individualization-refinement generator verified against OEIS A001349
   and Hard Size Limit: 2 ≤ N ≤ 7 (995 connected graphs).

** experiments/exp10_sensitivity_and_extensions.py : Plasticity-law `(p, q)` sensitivity (Prop. 3), `CycleCosetSolver` Dobrushin PDMP   
   convergence, off-face `epsilon`-neighborhood Duhamel tracking (Prop. 8), and `K_2` stationary boundary transitions (Prop. 9). Hard  
   Size Limit: N ≤ 24 on C_N (r_cyc = 1)

- `outputs/figures/`: Generated vector `.pdf` and 600-DPI `.png` assets:
  - Main manuscript (`Figs. 1–8`): `fig00_model_schematic`, `fig01_cavity_trap_and_selection`, `fig02_padovan_and_catalog`, `fig03_two_stage_thresholds`, `fig04_basin_reachability`, `fig07_atlas_and_typicality`, `fig05_no_hopf_nongradient_lyap`, `fig06_adiabatic_gap_master_pdmp`.
  - Supplemental Material (`Figs. S1–S2`): `figS1_supplemental_validation`, `figS2_sensitivity_and_extensions`.
- `outputs/tables/`: Generated `.csv` and `.tex` tables mapped to the manuscript and Supplemental Material:
  - `table1_exact_and_interval_verification.*` -> `Table S2` (SM)
  - `table2_matching_catalog.*` -> `Table S1` (SM)
  - `table3_basin_reachability.*` -> `Table II` (`main.tex`)
  - `table4_adiabatic_and_pdmp.*` -> `Table IV` (`main.tex`)
  - `table5_atlas_and_typicality.*` -> `Table III` (`main.tex`)
  - `table6_sensitivity_and_extensions.*` -> `Table S3` (SM)
  - (`Table I` [symbols] and `Table V` [analytical scope] are authored directly in `main.tex`; `Table S4` [driver manifest] is authored in `supplemental.tex`.)

---

### 4-Execution commands 
(Use `--mode quick` for fast sanity checks (smaller sample counts / smaller system sizes) or `--mode full` for full publication-scale runs)

1. Run the Automated Theorem Verification Suite `tests/test_theory.py`:
`python3 run.py --test`
                                                                                                                    
2. Run Individual Experiments:
`python3 run.py --exp 1 2 6 --mode quick`
`python3 run.py --exp 9 --mode full`

3. Regenerate Figures and Tables Only (Zero Re-Simulation);
(Builds all `.pdf`/`.png` figures and `.csv`/`.tex` tables strictly from archived runs in `outputs/runs/`)
`python3 run.py --assets --mode latest --dpi 600`

4. Full End-to-End Reproduction:
(Runs all tests, executes the full experiment suite, and regenerates all figures and tables)
`python3 run.py --all --mode full --dpi 600`

---





