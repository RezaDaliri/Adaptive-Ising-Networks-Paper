"""
experiments/exp01_exact_nongrad.py
----------------------------------
Verification of:
  1. Exact 2^N vs 2^r CycleCosetSolver vs closed tree formulas
  2. Analytical Jacobian (vs FD) & out-of-equilibrium spectral decoupling 
  3. C3 non-gradient asymmetry curve across kappa in [0, 1]
  4. Uniform W_cap box, uniqueness S_R > 0 & stability S_stab < 0 
  5. Self-certified IEEE-754 interval proof of Star No-Hopf bounds 
"""

import numpy as np

from core.graphs import (
    WeightedGraph, make_cycle_graph, make_random_tree, add_isolated_vertices,
)
from core.exact import (
    exact_observables, exact_charge_and_jacobian, exact_jacobian_fd,
    spectral_decoupling_check, certify_equilibrium_kkt, CycleCosetSolver,
)
from core.tree import tree_observables
from core.ode import integrate_until_converged
from core.theory import certify_star_all_kappa_bounds
from core.io import CoreLogger


def run(mode="quick"):
    with CoreLogger("EXP01_EXACT_NONGRAD", tag=mode) as log:
        log.set_params(mode=mode)
        rng = np.random.default_rng(101)

        # 1. Cross-check 2^N vs 2^r vs tree
        T10 = make_random_tree(10, seed=7)
        W_t = rng.uniform(0.1, 0.8, size=T10.M)
        ex_t = exact_observables(T10, W_t, beta=1.2, gamma=0.9, mu=0.1, kappa=0.4, alpha_self=1.1)
        tr_t = tree_observables(T10, W_t, beta=1.2, gamma=0.9, mu=0.1, kappa=0.4, alpha_self=1.1)
        cs_t = CycleCosetSolver(T10).observables(W_t, beta=1.2, gamma=0.9, mu=0.1, kappa=0.4, alpha_self=1.1)
        err_tree = float(max(
            np.max(np.abs(ex_t["g"] - tr_t["g"])),
            np.max(np.abs(ex_t["g"] - cs_t["g"])),
        ))

        G_lp = WeightedGraph(7, [
            (0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2),
            (4, 5), (5, 6), (6, 4), (0, 5),
        ])
        W_lp = rng.uniform(0.15, 0.75, size=G_lp.M)
        W_lp[0] = 0.0  # include boundary zero edge for spectral decoupling check
        ex_lp = exact_observables(G_lp, W_lp, beta=1.1, gamma=1.0, mu=0.15, kappa=0.35, alpha_self=1.2)
        cs_lp = CycleCosetSolver(G_lp).observables(W_lp, beta=1.1, gamma=1.0, mu=0.15, kappa=0.35, alpha_self=1.2)
        err_loopy = float(np.max(np.abs(ex_lp["g"] - cs_lp["g"])))

        res_lp = exact_charge_and_jacobian(G_lp, W_lp, beta=1.1, gamma=1.0, mu=0.15, kappa=0.35, alpha_self=1.2)
        J_fd = exact_jacobian_fd(G_lp, W_lp, beta=1.1, gamma=1.0, mu=0.15, kappa=0.35, alpha_self=1.2, h=1e-6)
        err_jac = float(np.max(np.abs(res_lp["J"] - J_fd)))
        dec = spectral_decoupling_check(W_lp, res_lp["g"], res_lp["J"], active_thresh=0.0)
        err_decouple = float(max(dec["max_row_err"], dec["max_spec_err"]))

        G_iso = add_isolated_vertices(make_cycle_graph(4), 1)
        W_iso = rng.uniform(0.2, 0.6, size=G_iso.M)
        err_iso = float(np.max(np.abs(
            exact_observables(G_iso, W_iso)["g"] - CycleCosetSolver(G_iso).observables(W_iso)["g"]
        )))

        # 2. C3 non-gradient asymmetry curve across kappa in [0, 1]
        C3 = make_cycle_graph(3)
        e01 = C3.edge_to_idx[(0, 1)]
        e12 = C3.edge_to_idx[(1, 2)]
        e02 = C3.edge_to_idx[(0, 2)]
        W_c3 = np.empty(3, dtype=float)
        W_c3[e01], W_c3[e12], W_c3[e02] = 0.16, 0.245, 0.33

        pairs_c3 = [(e01, e12), (e01, e02), (e12, e02)]
        res_k0 = exact_charge_and_jacobian(C3, W_c3, beta=0.95, gamma=1.0, kappa=0.0)
        res_k1 = exact_charge_and_jacobian(C3, W_c3, beta=0.95, gamma=1.0, kappa=1.0)
        c0 = np.array([res_k0["J"][a, b] - res_k0["J"][b, a] for a, b in pairs_c3], dtype=float)
        c1 = np.array([res_k1["J"][a, b] - res_k1["J"][b, a] for a, b in pairs_c3], dtype=float)
        slope = c1 - c0

        # Exact piecewise-linear minimum of ||curl F(kappa)||_inf over continuous kappa in [0, 1]
        cand_k = [0.0, 1.0]
        for q in range(3):
            if abs(slope[q]) > 1e-15:
                r0 = -c0[q] / slope[q]
                if 0.0 <= r0 <= 1.0:
                    cand_k.append(float(r0))
            for r in range(q + 1, 3):
                for sgn in (1.0, -1.0):
                    denom = slope[q] - sgn * slope[r]
                    if abs(denom) > 1e-15:
                        k_int = -(c0[q] - sgn * c0[r]) / denom
                        if 0.0 <= k_int <= 1.0:
                            cand_k.append(float(k_int))
        curl_at_cand = [float(np.max(np.abs(c0 + slope * kv))) for kv in cand_k]
        idx_min_curl = int(np.argmin(curl_at_cand))
        min_curl_inf = float(curl_at_cand[idx_min_curl])
        argmin_k_curl = float(cand_k[idx_min_curl])
        res_min_check = exact_charge_and_jacobian(C3, W_c3, beta=0.95, gamma=1.0, kappa=argmin_k_curl)
        curl_inf_direct = float(max(abs(res_min_check["J"][a, b] - res_min_check["J"][b, a]) for a, b in pairs_c3))
        assert abs(curl_inf_direct - min_curl_inf) < 1e-14
        kstar_12 = float(-c0[0] / slope[0]) if abs(slope[0]) > 1e-15 else np.nan
        min_abs_curl_02 = float(min(abs(c0[1]), abs(c1[1]))) if c0[1] * c1[1] > 0.0 else 0.0

        kappas = np.linspace(0.0, 1.0, 21)
        asym_D = np.empty_like(kappas)
        asym_F = np.empty_like(kappas)
        asym_F_inf = np.empty_like(kappas)
        for i, kap in enumerate(kappas):
            res = exact_charge_and_jacobian(C3, W_c3, beta=0.95, gamma=1.0, kappa=float(kap))
            asym_D[i] = float(res["D_jac"][e01, e12] - res["D_jac"][e12, e01])
            asym_F[i] = float(res["J"][e01, e12] - res["J"][e12, e01])
            asym_F_inf[i] = float(max(abs(res["J"][a, b] - res["J"][b, a]) for a, b in pairs_c3))

        # 3. Uniform box W_cap & S_uniq > 0 / S_stab < 0 on C3 interior equilibrium
        w_cap = float(np.sqrt((1.0 + 0.3) / (1.0 * 1.0 + 8.0)))
        out_c3 = integrate_until_converged(
            lambda w: exact_observables(C3, w, gamma=1.0, mu=0.3, kappa=1.0, alpha_self=8.0)["g"],
            np.array([0.2, 0.35, 0.5]), max_tau=200.0, rtol=1e-10, atol=1e-12, tol_g=1e-8,
        )
        assert out_c3["converged_fp"] and np.all(out_c3["W_final"] <= w_cap + 1e-12)
        res_eq = exact_charge_and_jacobian(C3, out_c3["W_final"], gamma=1.0, mu=0.3, kappa=1.0, alpha_self=8.0)
        cert_eq = certify_equilibrium_kkt(out_c3["W_final"], res_eq["g"], res_eq["J"])
        min_eig_s_uniq = float(np.min(np.linalg.eigvalsh(res_eq["S_uniq"])))
        max_eig_s_stab = float(np.max(np.linalg.eigvalsh(res_eq["S_stab"])))

        # 4. Certified interval bounds for Star No-Hopf 
        n_sub = 1000 if mode == "quick" else 4000
        cert = certify_star_all_kappa_bounds(n_sub_left=n_sub, n_sub_right=n_sub)

        log.log(f"  Cross-check errs: tree={err_tree:.2e}, loopy={err_loopy:.2e}, iso={err_iso:.2e}, "
                f"Jac={err_jac:.2e}, dec={err_decouple:.2e}")
        log.log(
            f"  C3 asymmetry: D_asym(kap=0)={asym_D[0]:.6f}, D_asym(kap=1)={asym_D[-1]:.6f}, "
            f"k*_12={kstar_12:.5f}, min_cont||curl_F||_inf={min_curl_inf:.6f} (at kap={argmin_k_curl:.5f}), "
            f"min|F_02-F_20|={min_abs_curl_02:.6f}"
        )
        log.log(f"  C3 S_uniq/S_stab: W_cap={w_cap:.4f}, min_eig(S_R)={min_eig_s_uniq:+.4f}, "
                f"max_eig(S_stab)={max_eig_s_stab:+.4f}, KKT={cert_eq['certified_stable']}")
        log.log(f"  Interval cert: certified={cert['certified']}, min_qpp_m1_L={cert['min_qpp_m1_on_w0_wd']:.4f}, "
                f"min_comb_L={cert['min_comb_on_w0_wd']:.4f}, min_qpp_m1_R={cert['min_qpp_m1_on_wd_2p5']:.4f}")

        log.save_npz(
            "data",
            kappas=kappas, asym_D=asym_D, asym_F=asym_F, asym_F_inf=asym_F_inf,
            min_curl_inf=np.array([min_curl_inf]), argmin_k_curl=np.array([argmin_k_curl]),
            kstar_12=np.array([kstar_12]), min_abs_curl_02=np.array([min_abs_curl_02]),
            err_tree=np.array([err_tree]), err_loopy=np.array([err_loopy]),
            err_iso=np.array([err_iso]), err_jac=np.array([err_jac]),
            err_decouple=np.array([err_decouple]),
            min_eig_s_uniq=np.array([min_eig_s_uniq]), max_eig_s_stab=np.array([max_eig_s_stab]),
            cert_min_comb=np.array([cert["min_comb_on_w0_wd"]]),
        )
        assert err_tree < 1e-13 and err_loopy < 1e-13 and err_iso < 1e-13
        assert err_jac < 1e-8 and err_decouple < 1e-12
        assert cert["certified"] is True and np.all(asym_D > 0.0) and min_curl_inf > 0.0
        assert cert_eq["certified_stable"] and min_eig_s_uniq > 0.0 and max_eig_s_stab < 0.0
