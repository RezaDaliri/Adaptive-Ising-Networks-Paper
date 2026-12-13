"""
experiments/exp02_cavity_and_selection.py
-----------------------------------------
Mechanism of the Cavity Trap & Tree Matching Selection:
  1. Star transverse eigenvalue lambda_perp(kappa, K, alpha_self) 
  2. Controlled symmetric vs transverse eigenmode perturbations on K=5 star
  3. Lambert-W0 2nd-order asymptotics for w_root(gamma)
  4. P4 two-dimer bridge growth rate lambda_bridge(mu)
  5. Reduced gradient flow L(z), Bauer-Fike gap, and Matching-Selection
     transition on RandomTree(25) (mu=0, gamma=4, kappa=1)
"""

import numpy as np

from core.graphs import (
    make_star, make_path_graph, make_random_tree, active_edge_degrees,
)
from core.tree import (
    tree_observables, tree_jacobian, reduced_flow_observables, FastTreeEvaluator,
)
from core.exact import exact_edge_deletion_lambda, certify_equilibrium_kkt
from core.theory import (
    star_symmetric_root, star_eigenmodes, star_w_root_exact_and_lambert,
    dimer_bridge_rate, dimer_and_mm_thresholds, matching_selection_threshold,
)
from core.ode import integrate_log_ode, integrate_until_converged
from core.io import CoreLogger


def run(mode="quick"):
    with CoreLogger("EXP02_CAVITY_SELECTION", tag=mode) as log:
        log.set_params(mode=mode)

        # 1. Star lambda_perp vs kappa for K in {2, 3, 5, 8} (alpha_self=0, mu=0.1)
        kappas = np.linspace(0.0, 1.0, 41)
        K_list = np.array([2, 3, 5, 8], dtype=np.int64)
        lam_perp_mat = np.empty((len(K_list), len(kappas)))
        lam_par_mat = np.empty((len(K_list), len(kappas)))

        for i, K in enumerate(K_list):
            for j, kap in enumerate(kappas):
                ws = star_symmetric_root(int(K), mu=0.1, gamma=1.0, kappa=float(kap), alpha_self=0.0)
                lp, lt = star_eigenmodes(int(K), ws, gamma=1.0, kappa=float(kap), alpha_self=0.0)
                lam_par_mat[i, j] = lp
                lam_perp_mat[i, j] = lt

        mask_half = kappas <= 0.5 + 1e-12
        min_perp_half = float(np.min(lam_perp_mat[:, mask_half]))
        log.log(f"  Star trap (alpha=0, kap<=0.5): min(lam_perp)={min_perp_half:+.6f} (>0)")

        # 2. Controlled eigenmode perturbation on K=5 star (sym vs transverse)
        K5 = 5
        S5 = make_star(K5)
        v_perp = np.array([2.0, 1.0, 0.0, -1.0, -2.0])

        def rhs_s5(kap, mu_v, alp_v):
            return FastTreeEvaluator(S5, gamma=1.0, mu=mu_v, kappa=kap, alpha_self=alp_v).g

        ws_0 = star_symmetric_root(K5, mu=0.1, kappa=0.0, alpha_self=0.0)
        out_sym_0 = integrate_log_ode(rhs_s5(0.0, 0.1, 0.0), np.full(K5, ws_0 * 1.05), tau_max=30.0, n_eval=200)
        out_prp_0 = integrate_log_ode(rhs_s5(0.0, 0.1, 0.0), ws_0 + 2e-3 * v_perp, tau_max=60.0, n_eval=200)

        ws_2 = star_symmetric_root(K5, mu=0.1, kappa=0.2, alpha_self=0.0)
        out_sym_2 = integrate_log_ode(rhs_s5(0.2, 0.1, 0.0), np.full(K5, ws_2 * 1.05), tau_max=30.0, n_eval=200)
        out_prp_2 = integrate_log_ode(rhs_s5(0.2, 0.1, 0.0), ws_2 + 2e-3 * v_perp, tau_max=80.0, n_eval=200)

        ws_res = star_symmetric_root(K5, mu=0.1, kappa=1.0, alpha_self=2.5)
        _, lt_res = star_eigenmodes(K5, ws_res, kappa=1.0, alpha_self=2.5)
        out_prp_res = integrate_log_ode(rhs_s5(1.0, 0.1, 2.5), ws_res + 2e-3 * v_perp, tau_max=80.0, n_eval=200)

        log.log(f"  K=5 kap=0.0: sym_conv={out_sym_0['converged_fp']}, perp_blew={out_prp_0['blew_up']}")
        log.log(f"  K=5 kap=0.2: sym_conv={out_sym_2['converged_fp']}, perp_n_act={int(np.sum(out_prp_2['W_final']>1e-5))}")
        log.log(f"  K=5 kap=1.0, alp=2.5: lam_perp={lt_res:+.4f}, perp_spread={np.ptp(out_prp_res['W_final']):.2e}")

        # 3. Lambert-W0 curve across gamma
        gammas = np.logspace(-4, -0.3, 25)
        w_ex_arr = np.empty_like(gammas)
        w_l1_arr = np.empty_like(gammas)
        w_l2_arr = np.empty_like(gammas)
        w_naive = 0.5 * np.log(4.0 / gammas)
        for idx, g_val in enumerate(gammas):
            we, wl1, wl2 = star_w_root_exact_and_lambert(float(g_val))
            w_ex_arr[idx], w_l1_arr[idx], w_l2_arr[idx] = we, wl1, wl2
        log.log(
            f"  Lambert-W0 max err (gamma<=0.01): naive={np.max(np.abs(w_ex_arr[gammas<=0.01]-w_naive[gammas<=0.01])):.3e}, "
            f"1st={np.max(np.abs(w_ex_arr[gammas<=0.01]-w_l1_arr[gammas<=0.01])):.3e}, "
            f"2nd={np.max(np.abs(w_ex_arr[gammas<=0.01]-w_l2_arr[gammas<=0.01])):.3e}"
        )

        # 4. P4 Dimer bridge rate vs mu (trapped vs rescued)
        P4 = make_path_graph(4)
        e_mid = P4.edge_to_idx[(1, 2)]
        mus = np.linspace(0.01, 1.0, 30)
        lam_trap, lam_resc, lam_resc_del = np.empty_like(mus), np.empty_like(mus), np.empty_like(mus)
        for idx, mv in enumerate(mus):
            lt_p, _ = dimer_bridge_rate(float(mv), gamma=1.0, kappa=0.5, alpha_self=0.0)
            lr_p, yd_r = dimer_bridge_rate(float(mv), gamma=1.0, kappa=0.8, alpha_self=1.2)
            W_d = np.full(3, yd_r)
            W_d[e_mid] = 0.0
            ld_num, _, _ = exact_edge_deletion_lambda(P4, W_d, e_mid, gamma=1.0, mu=float(mv))
            lam_trap[idx], lam_resc[idx], lam_resc_del[idx] = lt_p, lr_p, ld_num

        th_res = dimer_and_mm_thresholds(gamma=1.0, kappa=0.8, alpha_self=1.2)
        err_br = float(np.max(np.abs(lam_resc - lam_resc_del)))
        log.log(f"  P4 bridge: trap max={np.max(lam_trap):+.4f} (<0), rescue mu_bridge={th_res['mu_bridge']:.4f}, |ana-del|={err_br:.2e}")

        # 5. Tree Matching Selection Transition (RandomTree(25), mu=0, gamma=4, kappa=1)
        T25 = make_random_tree(25, seed=77)
        rng = np.random.default_rng(202)
        W0_t25 = rng.uniform(0.06, 0.24, size=T25.M)
        sel_alps = np.array([0.1, 0.4, 0.8, 1.2, 1.5, 1.8, 2.2, 2.8, 3.5, 4.5])
        sel_kmax = np.empty(len(sel_alps), dtype=np.int64)
        sel_branch_pct = np.empty(len(sel_alps), dtype=float)
        sel_c_crit = np.empty(len(sel_alps), dtype=float)
        sel_c_vals = 4.0 + sel_alps
        sel_conv = np.empty(len(sel_alps), dtype=bool)
        sel_cert = np.empty(len(sel_alps), dtype=bool)
        sel_bf_gap_act = np.empty(len(sel_alps), dtype=bool)

        for idx, alp in enumerate(sel_alps):
            ev = FastTreeEvaluator(T25, gamma=4.0, mu=0.0, kappa=1.0, alpha_self=float(alp))
            out_m = integrate_until_converged(
                ev.g, W0_t25, chunk_tau=50.0, max_tau=4000.0, prune_thresh=1e-5, tol_g=1e-6,
            )
            Wf = out_m["W_final"]
            act = Wf > 1e-5
            deg_act = active_edge_degrees(T25, act)
            sel_kmax[idx] = int(np.max(deg_act))
            sel_branch_pct[idx] = 100.0 * float(np.mean(deg_act >= 2))
            w_max_obs = float(np.max(Wf[act])) if np.any(act) else 0.0
            th_sel = matching_selection_threshold(gamma=4.0, kappa=1.0, alpha_self=float(alp), w_max=w_max_obs)
            sel_c_crit[idx] = th_sel["c_crit"]
            sel_conv[idx] = bool(out_m["converged_fp"])
            J_t = tree_jacobian(T25, Wf, gamma=4.0, mu=0.0, kappa=1.0, alpha_self=float(alp))
            g_t = tree_observables(T25, Wf, gamma=4.0, mu=0.0, kappa=1.0, alpha_self=float(alp))["g"]
            sel_cert[idx] = certify_equilibrium_kkt(Wf, g_t, J_t, active_thresh=1e-5, tol_g=1e-5)["certified_stable"]
            rf_eq = reduced_flow_observables(
                T25, Wf, gamma=4.0, mu=0.0, kappa=1.0, alpha_self=float(alp),
                active_thresh=1e-5, compute_potential=False,
            )
            nu_act = 4.0 * float(np.linalg.norm(rf_eq["M_prime"][np.ix_(act, act)], ord=2)) if np.any(act) else 0.0
            min_abs_lam = float(np.min(np.abs(rf_eq["Lambda_eigs"]))) if len(rf_eq["Lambda_eigs"]) > 0 else np.inf
            sel_bf_gap_act[idx] = bool(min_abs_lam > nu_act)

        # 3-seed check below vs above selection threshold
        seed_kmax_lo, seed_kmax_hi = [], []
        for s_idx in (11, 22, 33):
            Ts = make_random_tree(25, seed=s_idx)
            W0s = np.random.default_rng(s_idx).uniform(0.06, 0.24, size=Ts.M)
            for alp, bucket in ((0.5, seed_kmax_lo), (3.5, seed_kmax_hi)):
                ev_s = FastTreeEvaluator(Ts, gamma=4.0, mu=0.0, kappa=1.0, alpha_self=alp)
                out_s = integrate_until_converged(ev_s.g, W0s, max_tau=4000.0, prune_thresh=1e-5, tol_g=1e-6)
                assert out_s["converged_fp"]
                bucket.append(int(np.max(active_edge_degrees(Ts, out_s["W_final"] > 1e-5))))

        # Reduced-flow Lojasiewicz descent check on T25
        rf_t0 = reduced_flow_observables(T25, W0_t25, gamma=4.0, mu=0.0, kappa=1.0, alpha_self=0.5)
        out_rf = integrate_log_ode(
            lambda w: reduced_flow_observables(T25, w, gamma=4.0, mu=0.0, kappa=1.0, alpha_self=0.5, compute_potential=False)["G_red"],
            W0_t25, tau_max=100.0, n_eval=20,
        )
        L_rf_vals = [
            reduced_flow_observables(T25, out_rf["W"][k], gamma=4.0, mu=0.0, kappa=1.0, alpha_self=0.5)["L_red"]
            for k in range(len(out_rf["t"]))
        ]
        assert np.all(np.diff(L_rf_vals) <= 1e-11)

        log.log(f"  Tree(25) matching selection (gamma=4, kap=1, mu=0): "
                f"kmax={sel_kmax.tolist()}, branch%={np.round(sel_branch_pct, 1).tolist()}, "
                f"conv={int(np.sum(sel_conv))}/{len(sel_alps)}, KKT={int(np.sum(sel_cert))}/{len(sel_alps)}, "
                f"BF_gap={int(np.sum(sel_bf_gap_act))}/{len(sel_alps)}")
        log.log(f"  3-seed check: kmax(alp=0.5)={seed_kmax_lo}, kmax(alp=3.5)={seed_kmax_hi}, "
                f"L_red(0)->L_red(100)={rf_t0['L_red']:.4f}->{L_rf_vals[-1]:.4f}")

        log.save_npz(
            "data",
            kappas=kappas, K_list=K_list, lam_perp_mat=lam_perp_mat, lam_par_mat=lam_par_mat,
            t_sym0=out_sym_0["t"], W_sym0=out_sym_0["W"],
            t_prp0=out_prp_0["t"], W_prp0=out_prp_0["W"],
            t_prp2=out_prp_2["t"], W_prp2=out_prp_2["W"],
            t_prpres=out_prp_res["t"], W_prpres=out_prp_res["W"],
            gammas=gammas, w_ex=w_ex_arr, w_l1=w_l1_arr, w_l2=w_l2_arr, w_naive=w_naive,
            mus=mus, lam_trap=lam_trap, lam_resc=lam_resc,
            mu_mm_resc=np.array([th_res["mu_mm"]]), mu_bridge_resc=np.array([th_res["mu_bridge"]]),
            sel_alps=sel_alps, sel_c_vals=sel_c_vals, sel_c_crit=sel_c_crit,
            sel_kmax=sel_kmax, sel_branch_pct=sel_branch_pct,
            sel_conv=sel_conv, sel_cert=sel_cert, sel_bf_gap_act=sel_bf_gap_act,
        )
        assert min_perp_half > 0.0 and out_prp_0["blew_up"] and int(np.sum(out_prp_2["W_final"] > 1e-5)) == 1
        assert err_br < 1e-13 and np.max(lam_trap) < 0.0
        assert all(k <= 1 for k in seed_kmax_lo) and all(k >= 2 for k in seed_kmax_hi)
        below_crit = sel_c_vals < sel_c_crit - 1e-6
        assert np.all(sel_kmax[below_crit] <= 1) and np.all(sel_conv)
