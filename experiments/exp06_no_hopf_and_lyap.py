"""
experiments/exp06_no_hopf_and_lyap.py
--------------------------------------
Real-spectrum classes, cycle-balance obstruction, loopy-motif equilibrium
spectral/oscillation audit (up to tau=2000), and path-forest Lyapunov L_path:
  1. kappa=1 asymmetric trees (diagonal similarity residual & Im(eig)=0)
  2. Path forests across kappa in [0, 1] (Im(eig)=0)
  3. Cayley tree T(3, 2, 4) tridiagonal real spectrum
  4. Converged star equilibria across kappa in [0, 1] (<=2 distinct w, Im=0)
  5. S3 cycle-balance violation & loopy motifs (randW + converged eq + oscillation filter)
  6. Exact path-forest Lyapunov L_path monotonic descent & dL/dtau identity
"""

import numpy as np
from scipy.optimize import root

from core.graphs import (
    WeightedGraph, make_random_tree, make_path_graph, make_star,
    make_cayley_tree, make_triangle_plus_tail, make_c4_plus_chord,
)
from core.tree import (
    tree_observables, tree_jacobian, kappa1_tree_diagonal_similarity,
    vertex_triangle_cycle_balance, path_forest_lyapunov, FastTreeEvaluator,
)
from core.exact import exact_observables, exact_charge_and_jacobian
from core.theory import cayley_sector_matrices
from core.ode import (
    integrate_log_ode, integrate_until_converged, analyze_trajectory_oscillation,
)
from core.io import CoreLogger


def run(mode="quick"):
    n_trees = 60 if mode == "quick" else 200
    n_stars = 30 if mode == "quick" else 80
    n_loopy = 20 if mode == "quick" else 60

    with CoreLogger("EXP06_NO_HOPF_LYAP", tag=mode) as log:
        log.set_params(mode=mode, n_trees=n_trees, n_stars=n_stars, n_loopy=n_loopy)
        rng = np.random.default_rng(606)

        # 1. kappa=1 asymmetric random trees
        sym_errs_k1, im_k1 = [], []
        for idx in range(n_trees):
            N = int(rng.integers(5, 25))
            T = make_random_tree(N, seed=1000 + idx)
            W = rng.uniform(0.05, 2.2, size=T.M)
            alp = float(rng.uniform(0.0, 2.0))
            _, _, s_err = kappa1_tree_diagonal_similarity(T, W, beta=1.1, gamma=1.0, mu=0.1, alpha_self=alp)
            J = tree_jacobian(T, W, beta=1.1, gamma=1.0, mu=0.1, kappa=1.0, alpha_self=alp)
            sym_errs_k1.append(s_err)
            im_k1.append(float(np.max(np.abs(np.linalg.eigvals(J).imag))))

        # 2. Path forests across kappa in [0, 1]
        im_paths = []
        for _ in range(n_trees):
            P = make_path_graph(int(rng.integers(4, 18)))
            W = rng.uniform(0.05, 2.0, size=P.M)
            kap = float(rng.uniform(0.0, 1.0))
            J = tree_jacobian(P, W, kappa=kap, alpha_self=float(rng.uniform(0.0, 2.0)))
            im_paths.append(float(np.max(np.abs(np.linalg.eigvals(J).imag))))

        # 3. Cayley tree T(3, 2, 4) interior equilibrium & spectrum check
        Gc, lvl = make_cayley_tree(3, 2, 4)
        cay_p = dict(gamma=0.25, kappa=0.6, alpha_self=1.5, mu=0.25)
        warm_c = integrate_log_ode(
            lambda x: cayley_sector_matrices(x, 3, 2, 4, **cay_p)[1],
            np.full(4, 0.4), tau_max=60.0, n_eval=20,
        )
        sol_c = root(
            lambda u: cayley_sector_matrices(np.exp(u), 3, 2, 4, **cay_p)[1],
            np.log(warm_c["W_final"]), tol=1e-12,
        )
        assert sol_c.success, f"Cayley root failed: {sol_c.message}"
        x_cay = np.exp(sol_c.x)
        secs_c, g_cay = cayley_sector_matrices(x_cay, 3, 2, 4, **cay_p)
        assert np.max(np.abs(g_cay)) < 1e-11
        Jc = tree_jacobian(Gc, x_cay[lvl - 1], **cay_p)
        eigs_sec = np.concatenate([np.repeat(np.linalg.eigvals(M_s), m) for M_s, m in secs_c])
        cay_err = float(np.max(np.abs(np.sort_complex(np.linalg.eigvals(Jc)) - np.sort_complex(eigs_sec))))
        cay_im = float(np.max(np.abs(eigs_sec.imag)))

        # 4. Star equilibria across kappa in [0, 1]
        max_im_star, max_dist_w = 0.0, 0
        for _ in range(n_stars):
            K = int(rng.integers(3, 9))
            Sk = make_star(K)
            kap = float(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]))
            alp = float(rng.uniform(0.2, 2.0))
            W0 = rng.uniform(0.1, 0.8, size=K)
            ev = FastTreeEvaluator(Sk, gamma=1.0, mu=0.15, kappa=kap, alpha_self=alp)
            out = integrate_until_converged(ev.g, W0, max_tau=1500.0)
            assert out["converged_fp"]
            Wf = out["W_final"]
            Js = tree_jacobian(Sk, Wf, gamma=1.0, mu=0.15, kappa=kap, alpha_self=alp)
            max_im_star = max(max_im_star, float(np.max(np.abs(np.linalg.eigvals(Js).imag))))
            act_w = np.sort(Wf[Wf > 1e-4])
            if len(act_w) > 0:
                max_dist_w = max(max_dist_w, 1 + int(np.sum(np.diff(act_w) > 1e-4)))

        # 5. Cycle-balance violation on S3 & loopy controls (random W + converged eq + zigzag osc filter)
        S3 = make_star(3)
        Ws3 = np.array([0.25, 0.55, 0.90])
        kappas_cb = np.linspace(0.0, 1.0, 21)
        cb_res = np.array([
            abs(vertex_triangle_cycle_balance(tree_jacobian(S3, Ws3, kappa=float(kp), alpha_self=1.0), 0, 1, 2))
            for kp in kappas_cb
        ])

        loopy_motifs = [
            make_triangle_plus_tail(),
            make_c4_plus_chord(),
            WeightedGraph(5, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 0), (1, 3)]),
        ]
        n_loopy_complex_rand, n_loopy_complex_eq = 0, 0
        n_loopy_conv, n_sustained_osc = 0, 0
        loopy_rand_im, loopy_eq_im = [], []

        for idx in range(n_loopy):
            Gm = loopy_motifs[idx % len(loopy_motifs)]
            W0 = rng.uniform(0.15, 0.95, size=Gm.M)
            kap = float(rng.choice([0.0, 0.3, 1.0]))
            alp = float(rng.choice([1.0, 2.2]))
            mu_v = float(rng.uniform(0.1, 0.4))

            Jm_r = exact_charge_and_jacobian(Gm, W0, mu=mu_v, kappa=kap, alpha_self=alp)["J"]
            im_r = float(np.max(np.abs(np.linalg.eigvals(Jm_r).imag)))
            loopy_rand_im.append(im_r)
            if im_r > 1e-8:
                n_loopy_complex_rand += 1

            out_l = integrate_until_converged(
                lambda W, g=Gm, mv=mu_v, kp=kap, al=alp: exact_observables(g, W, mu=mv, kappa=kp, alpha_self=al)["g"],
                W0, chunk_tau=50.0, max_tau=2000.0, prune_thresh=1e-6, tol_g=1e-6,
                record_traj=True, n_eval_per_chunk=25,
            )
            if out_l["converged_fp"]:
                n_loopy_conv += 1
                Jm_eq = exact_charge_and_jacobian(Gm, out_l["W_final"], mu=mu_v, kappa=kap, alpha_self=alp)["J"]
                im_eq = float(np.max(np.abs(np.linalg.eigvals(Jm_eq).imag)))
                loopy_eq_im.append(im_eq)
                if im_eq > 1e-8:
                    n_loopy_complex_eq += 1
            else:
                loopy_eq_im.append(0.0)
                osc = analyze_trajectory_oscillation(None, out_l["W"], tail_frac=0.5, ptp_tol=1e-5, min_swings=3)
                if osc["is_oscillating"]:
                    n_sustained_osc += 1

        # 6. Path-forest exact Lyapunov L_path descent on P8 at kappa=0
        P8 = make_path_graph(8)
        W0_lyap = np.array([0.85, 0.35, 0.70, 0.25, 0.90, 0.40, 0.60])
        ev_p8 = FastTreeEvaluator(P8, beta=1.1, gamma=1.0, mu=0.1, kappa=0.0, alpha_self=1.2)
        out_p8 = integrate_until_converged(
            ev_p8.g, W0_lyap, chunk_tau=5.0, max_tau=150.0,
            prune_thresh=1e-6, tol_g=1e-8, rtol=1e-10, atol=1e-12,
            record_traj=True, n_eval_per_chunk=30,
        )
        t_lyap = out_p8["t"]
        L_lyap = np.array([
            path_forest_lyapunov(P8, out_p8["W"][k], beta=1.1, gamma=1.0, mu=0.1, alpha_self=1.2)
            for k in range(len(t_lyap))
        ])
        max_dL_pos = float(np.max(np.diff(L_lyap)))
        # Verify exact dissipation rate dL/dtau = -2 sum z_e g_e^2 via fine central FD (h=0.01)
        h_fd = 0.01
        sol_a = integrate_log_ode(ev_p8.g, W0_lyap, tau_max=1.5, n_eval=2, rtol=1e-12, atol=1e-14)
        sol_bc = integrate_log_ode(ev_p8.g, sol_a["W_final"], tau_max=2.0 * h_fd, n_eval=3, rtol=1e-12, atol=1e-14)
        W_minus, W_mid, W_plus = sol_bc["W"][0], sol_bc["W"][1], sol_bc["W"][2]
        L_minus = path_forest_lyapunov(P8, W_minus, beta=1.1, gamma=1.0, mu=0.1, alpha_self=1.2)
        L_plus = path_forest_lyapunov(P8, W_plus, beta=1.1, gamma=1.0, mu=0.1, alpha_self=1.2)
        dL_num = (L_plus - L_minus) / (2.0 * h_fd)
        g_mid = ev_p8.g(W_mid)
        dL_ana = -2.0 * float(np.sum((W_mid ** 2) * (g_mid ** 2)))
        lyap_rate_rel_err = abs(dL_num - dL_ana) / max(abs(dL_ana), 1e-12)

        log.log(f"  kappa=1 trees ({n_trees}): max sym_err={max(sym_errs_k1):.2e}, max|Im|={max(im_k1):.2e}")
        log.log(f"  Path forests ({n_trees}): max|Im|={max(im_paths):.2e}")
        log.log(f"  Cayley T(3,2,4): spec_err={cay_err:.2e}, max|Im|={cay_im:.2e}")
        log.log(f"  Star equilibria ({n_stars}): max|Im|={max_im_star:.2e}, max distinct w={max_dist_w}")
        log.log(f"  Cycle balance S3: kap=0 -> {cb_res[0]:.4f}, kap=1 -> {cb_res[-1]:.2e}")
        log.log(
            f"  Loopy controls ({n_loopy}): conv={n_loopy_conv}/{n_loopy}, "
            f"complex_randW={n_loopy_complex_rand}/{n_loopy}, complex_eq={n_loopy_complex_eq}/{n_loopy_conv}, "
            f"sustained_osc={n_sustained_osc}"
        )
        log.log(
            f"  Path L_path (P8, kap=0): L(0)={L_lyap[0]:.4f} -> L(end)={L_lyap[-1]:.4f}, "
            f"max(dL)={max_dL_pos:.2e}, rate_rel_err={lyap_rate_rel_err:.2e}"
        )

        log.save_npz(
            "data",
            sym_errs_k1=np.array(sym_errs_k1), im_k1=np.array(im_k1),
            im_paths=np.array(im_paths), kappas_cb=kappas_cb, cb_res=cb_res,
            loopy_rand_im=np.array(loopy_rand_im), loopy_eq_im=np.array(loopy_eq_im),
            n_loopy_conv=np.array([n_loopy_conv]),
            n_loopy_complex_rand=np.array([n_loopy_complex_rand]),
            n_loopy_complex_eq=np.array([n_loopy_complex_eq]),
            n_sustained_osc=np.array([n_sustained_osc]),
            t_lyap=t_lyap, L_lyap=L_lyap,
            max_dL_pos=np.array([max_dL_pos]), lyap_rate_rel_err=np.array([lyap_rate_rel_err]),
        )
        assert max(sym_errs_k1) < 1e-12 and max(im_k1) < 1e-12 and max(im_paths) < 1e-12
        assert cay_err < 1e-11 and cay_im < 1e-13 and max_im_star < 1e-11 and max_dist_w <= 2
        assert out_p8["converged_fp"] and max_dL_pos <= 1e-11
