"""
experiments/exp03_matching_catalog.py
-------------------------------------
Exhaustive exact-Gibbs verification of Theorems across 16 graph families,
continuous two-stage mu-unfreezing curves (C6, C4+K1), eternal cavity-trap
regime (alpha_self=0, kappa=0.5 -> mu_mm=inf), and beyond-2^N C12 via 2^r.
"""

import numpy as np

from core.graphs import (
    make_path_graph, make_cycle_graph, make_complete_graph, make_random_tree,
    make_triangle_plus_tail, make_c4_plus_chord, add_isolated_vertices,
    enumerate_maximal_matchings, enumerate_all_matchings,
)
from core.exact import exact_charge_and_jacobian, certify_equilibrium_kkt, CycleCosetSolver
from core.theory import dimer_root, dimer_and_mm_thresholds, predict_matching_stability
from core.io import CoreLogger


def run(mode="quick"):
    with CoreLogger("EXP03_MATCHING_CATALOG", tag=mode) as log:
        gam, kap, alp = 1.0, 0.8, 1.2
        th = dimer_and_mm_thresholds(gamma=gam, kappa=kap, alpha_self=alp)
        mu1 = 0.5 * th["mu_mm"]
        mu2 = 0.5 * (th["mu_mm"] + th["mu_bridge"])
        mu3 = 1.25 * th["mu_bridge"]
        log.set_params(mode=mode, gamma=gam, kappa=kap, alpha_self=alp,
                       mu_mm=th["mu_mm"], mu_bridge=th["mu_bridge"])

        catalog = [
            ("P4", make_path_graph(4), True),
            ("P5", make_path_graph(5), True),
            ("P6", make_path_graph(6), True),
            ("P7", make_path_graph(7), True),
            ("P8", make_path_graph(8), False),
            ("C4", make_cycle_graph(4), True),
            ("C5", make_cycle_graph(5), True),
            ("C6", make_cycle_graph(6), True),
            ("C7", make_cycle_graph(7), False),
            ("Tree7", make_random_tree(7, seed=11), True),
            ("Tree8", make_random_tree(8, seed=22), False),
            ("TriTail", make_triangle_plus_tail(), True),
            ("C4Chord", make_c4_plus_chord(), True),
            ("K4", make_complete_graph(4), True),
            ("C4+K1", add_isolated_vertices(make_cycle_graph(4), 1), True),
            ("K2+2K1", add_isolated_vertices(make_path_graph(2), 2), True),
        ]

        total_checks, mismatches = 0, 0
        for gname, G, check_nonmax in catalog:
            mms = enumerate_maximal_matchings(G)
            test_list = enumerate_all_matchings(G) if check_nonmax else mms
            counts_mu = []
            for mu_v in (mu1, mu2, mu3):
                yd = dimer_root(mu=mu_v, gamma=gam, kappa=kap, alpha_self=alp)
                n_stab_mm = 0
                for mk in test_list:
                    pred = predict_matching_stability(G, mk, mu_v, gamma=gam, kappa=kap, alpha_self=alp)
                    W_m = np.where(mk, yd, 0.0)
                    res = exact_charge_and_jacobian(G, W_m, gamma=gam, mu=mu_v, kappa=kap, alpha_self=alp)
                    cert = certify_equilibrium_kkt(W_m, res["g"], res["J"])
                    total_checks += 1
                    if cert["certified_stable"] != pred["predicted_stable"]:
                        mismatches += 1
                    if pred["info"]["is_maximal"] and cert["certified_stable"]:
                        n_stab_mm += 1
                counts_mu.append(n_stab_mm)
            log.log(
                f"  {gname:<8s} (N={G.N}, M={G.M}, delta={G.min_degree}): N_MM={len(mms):2d} | "
                f"stable MMs at (mu1, mu2, mu3) = {tuple(counts_mu)}"
            )

        # Eternal cavity-trap regime check (alpha_self=0, kappa=0.5 -> mu_mm = inf)
        th_inf = dimer_and_mm_thresholds(gamma=1.0, kappa=0.5, alpha_self=0.0)
        assert np.isinf(th_inf["mu_mm"]) and np.isinf(th_inf["mu_bridge"])
        eternal_checks, eternal_mismatches = 0, 0
        for gn, G in (
            ("P5", make_path_graph(5)),
            ("C5", make_cycle_graph(5)),
            ("C6", make_cycle_graph(6)),
            ("TriTail", make_triangle_plus_tail()),
        ):
            for mu_hi in (0.5, 1.5):
                yd_h = dimer_root(mu=mu_hi, gamma=1.0, kappa=0.5, alpha_self=0.0)
                for mk in enumerate_all_matchings(G):
                    pred = predict_matching_stability(G, mk, mu_hi, gamma=1.0, kappa=0.5, alpha_self=0.0)
                    W_m = np.where(mk, yd_h, 0.0)
                    res = exact_charge_and_jacobian(G, W_m, gamma=1.0, mu=mu_hi, kappa=0.5, alpha_self=0.0)
                    cert = certify_equilibrium_kkt(W_m, res["g"], res["J"])
                    eternal_checks += 1
                    if cert["certified_stable"] != pred["predicted_stable"]:
                        eternal_mismatches += 1

        # Continuous mu-sweep for Figure 3 (C6 PM, C6 non-PM, C6 non-max, C4+K1 MM)
        mus = np.linspace(0.01, 1.35 * th["mu_bridge"], 35)
        C6 = make_cycle_graph(6)
        mms_c6 = enumerate_maximal_matchings(C6)
        mk_c6_pm = [mk for mk in mms_c6 if int(np.sum(mk)) == 3][0]
        mk_c6_free = [mk for mk in mms_c6 if int(np.sum(mk)) < 3][0]
        mk_c6_nonmax = np.zeros(C6.M, dtype=bool)
        mk_c6_nonmax[0] = True

        C4_iso = add_isolated_vertices(make_cycle_graph(4), 1)
        mk_c4iso = enumerate_maximal_matchings(C4_iso)[0]

        def _max_inact_eig(G_gr, mk, mu_val):
            yd = dimer_root(mu=float(mu_val), gamma=gam, kappa=kap, alpha_self=alp)
            W_m = np.where(mk, yd, 0.0)
            res = exact_charge_and_jacobian(G_gr, W_m, gamma=gam, mu=float(mu_val), kappa=kap, alpha_self=alp)
            return float(np.max(res["g"][~mk]))

        c6_pm_g = np.array([_max_inact_eig(C6, mk_c6_pm, m) for m in mus])
        c6_free_g = np.array([_max_inact_eig(C6, mk_c6_free, m) for m in mus])
        c6_nonmax_g = np.array([_max_inact_eig(C6, mk_c6_nonmax, m) for m in mus])
        c4iso_g = np.array([_max_inact_eig(C4_iso, mk_c4iso, m) for m in mus])

        # Beyond-2^N check on C12 via CycleCosetSolver (2^1 = 2 states)
        C12 = make_cycle_graph(12)
        mms_c12 = enumerate_maximal_matchings(C12)
        cs12 = CycleCosetSolver(C12)
        yd1 = dimer_root(mu=mu1, gamma=gam, kappa=kap, alpha_self=alp)
        max_c12_res = 0.0
        for mk in mms_c12:
            W12 = np.where(mk, yd1, 0.0)
            g12 = cs12.observables(W12, gamma=gam, mu=mu1, kappa=kap, alpha_self=alp)["g"]
            max_c12_res = max(max_c12_res, float(np.max(np.abs(g12[mk]))))
            assert float(np.max(g12[~mk])) < 0.0

        log.log(f"  Total exact Theorem A/B/C checks: {total_checks}, mismatches={mismatches}")
        log.log(f"  Eternal trap (alpha=0, kap=0.5, mu in {{0.5,1.5}}): checks={eternal_checks}, mismatches={eternal_mismatches}")
        log.log(f"  C12 (N=12, N_MM={len(mms_c12)}) 2^r verification: max|g_act|={max_c12_res:.2e}")

        log.save_npz(
            "data",
            mus=mus, mu_mm=np.array([th["mu_mm"]]), mu_bridge=np.array([th["mu_bridge"]]),
            c6_pm_g=c6_pm_g, c6_free_g=c6_free_g,
            c6_nonmax_g=c6_nonmax_g, c4iso_g=c4iso_g,
            total_checks=np.array([total_checks]), mismatches=np.array([mismatches]),
            eternal_checks=np.array([eternal_checks]), eternal_mismatches=np.array([eternal_mismatches]),
            c12_n_mm=np.array([len(mms_c12)]), c12_max_res=np.array([max_c12_res]),
        )
        assert mismatches == 0 and eternal_mismatches == 0 and max_c12_res < 1e-13
