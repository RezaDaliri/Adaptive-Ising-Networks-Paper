"""
tests/test_theory.py
--------------------
Comprehensive exact verification suite
"""

import os
import sys
import json
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.graphs import (
    WeightedGraph, make_star, make_path_graph, make_cycle_graph,
    make_random_tree, make_cayley_tree, make_c4_plus_chord, add_isolated_vertices,
    enumerate_maximal_matchings, enumerate_all_matchings,
    padovan_matching_count, padovan_asymptotics,
)
from core.exact import (
    exact_observables, exact_charge_and_jacobian, exact_jacobian_fd,
    exact_edge_deletion_lambda, spectral_decoupling_check,
    certify_equilibrium_kkt, CycleCosetSolver,
)
from core.tree import (
    tree_observables, tree_jacobian, kappa1_tree_diagonal_similarity,
    vertex_triangle_cycle_balance, reduced_flow_observables,
    path_forest_lyapunov,
)
from core.theory import (
    dimer_root, dimer_and_mm_thresholds, predict_matching_stability,
    dimer_bridge_rate, star_eigenmodes, star_w_root_exact_and_lambert,
    cayley_sector_matrices, matching_selection_threshold, bauer_fike_nu,
    certify_star_all_kappa_bounds,
)
from core.ode import (
    integrate_log_ode, integrate_until_converged,
    analyze_trajectory_oscillation, scan_basins,
)
from core.adiabatic import (
    exact_glauber_gaps, evolve_master_equation_adiabatic,
    run_coupled_pdmp, run_continuous_pdmp_matching_face,
)
from core.io import CoreLogger


def test_1_exact_coset_jacobian_and_nongrad():
    rng = np.random.default_rng(2026)

    # 1a. Tree vs 2^N vs CycleCoset (r=0)
    T = make_random_tree(9, seed=11)
    W_t = rng.uniform(0.1, 0.9, size=T.M)
    ex_t = exact_observables(T, W_t, beta=1.3, gamma=0.8, mu=0.1, kappa=0.4, alpha_self=1.1)
    tr_t = tree_observables(T, W_t, beta=1.3, gamma=0.8, mu=0.1, kappa=0.4, alpha_self=1.1, compute_G=True)
    cs_t = CycleCosetSolver(T).observables(W_t, beta=1.3, gamma=0.8, mu=0.1, kappa=0.4, alpha_self=1.1)
    assert abs(ex_t["logZ"] - tr_t["logZ"]) < 1e-13
    assert abs(ex_t["logZ"] - cs_t["logZ"]) < 1e-13
    assert np.max(np.abs(ex_t["g"] - tr_t["g"])) < 1e-14
    assert np.max(np.abs(ex_t["g"] - cs_t["g"])) < 1e-14
    assert np.max(np.abs(ex_t["G"] - tr_t["G"])) < 1e-14

    # 1b. Loopy graph (N=7, r=4) + boundary W=0 + tiny t_e=1e-14
    G_lp = WeightedGraph(7, [
        (0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2),
        (4, 5), (5, 6), (6, 4), (0, 5),
    ])
    W_lp = rng.uniform(0.1, 0.7, size=G_lp.M)
    W_lp[0] = 0.0
    W_lp[3] = 1e-14
    ex_lp = exact_observables(G_lp, W_lp, beta=1.1, gamma=1.0, mu=0.15, kappa=0.35, alpha_self=1.2)
    cs_lp = CycleCosetSolver(G_lp).observables(W_lp, beta=1.1, gamma=1.0, mu=0.15, kappa=0.35, alpha_self=1.2)
    assert np.max(np.abs(ex_lp["C"] - cs_lp["C"])) < 1e-14
    assert np.max(np.abs(ex_lp["Q"] - cs_lp["Q"])) < 1e-14
    assert np.max(np.abs(ex_lp["g"] - cs_lp["g"])) < 1e-14

    # 1c. Disconnected C4 + K1 and beyond-2^N C18 (r=1)
    G_iso = add_isolated_vertices(make_cycle_graph(4), 1)
    W_iso = rng.uniform(0.2, 0.6, size=G_iso.M)
    ex_iso = exact_observables(G_iso, W_iso)
    cs_iso = CycleCosetSolver(G_iso).observables(W_iso)
    assert np.max(np.abs(ex_iso["g"] - cs_iso["g"])) < 1e-14

    C18 = make_cycle_graph(18)
    cs18 = CycleCosetSolver(C18)
    assert cs18.rank == 1
    out18 = cs18.observables(np.full(18, 0.5), kappa=0.8, alpha_self=1.2, mu=0.1)
    assert np.all(np.isfinite(out18["g"])) and np.std(out18["C"]) < 1e-14

    # 1d. Analytical Jacobian vs FD (both interior & boundary W[0]=0), decoupling, C3 non-grad
    res_j = exact_charge_and_jacobian(G_lp, W_lp, beta=1.1, gamma=1.0, mu=0.15, kappa=0.35, alpha_self=1.2)
    J_fd = exact_jacobian_fd(G_lp, W_lp, beta=1.1, gamma=1.0, mu=0.15, kappa=0.35, alpha_self=1.2, h=1e-6)
    assert np.max(np.abs(res_j["J"] - J_fd)) < 1e-8
    dec = spectral_decoupling_check(W_lp, res_j["g"], res_j["J"])
    assert dec["max_row_err"] < 1e-15 and dec["max_spec_err"] < 1e-12

    C3 = make_cycle_graph(3)
    W_c3 = np.array([0.16, 0.33, 0.245])  # sorted edges: (0,1)=0.16, (0,2)=0.33, (1,2)=0.245
    e01, e02, e12 = C3.edge_to_idx[(0, 1)], C3.edge_to_idx[(0, 2)], C3.edge_to_idx[(1, 2)]
    r_k0 = exact_charge_and_jacobian(C3, W_c3, beta=0.95, kappa=0.0)
    r_k1 = exact_charge_and_jacobian(C3, W_c3, beta=0.95, kappa=1.0)
    assert abs((r_k0["D_jac"][e01, e12] - r_k0["D_jac"][e12, e01]) - 0.085) < 1e-14
    assert abs((r_k1["D_jac"][e01, e12] - r_k1["D_jac"][e12, e01]) - 0.0271962) < 1e-6
    for kap_t in (0.0, 0.96421, 1.0):
        rj_t = exact_charge_and_jacobian(C3, W_c3, beta=0.95, gamma=1.0, kappa=kap_t)["J"]
        curl_inf_t = max(abs(rj_t[a, b] - rj_t[b, a]) for a, b in ((e01, e12), (e01, e02), (e12, e02)))
        assert curl_inf_t > 1e-4
    r_uniq = exact_charge_and_jacobian(C3, np.full(3, 0.3), gamma=1.0, kappa=1.0, alpha_self=8.0, mu=0.3)
    assert float(np.min(np.linalg.eigvalsh(r_uniq["S_uniq"]))) > 0.0
    print("[PASS] Test 1: Exact 2^N, 2^r CycleCoset, Boundary FD, Spectral Decoupling & C3 Non-Grad")


def test_2_certified_intervals_lambert_star_cayley():
    cert = certify_star_all_kappa_bounds(n_sub_left=1500, n_sub_right=1500)
    assert cert["certified"] is True
    assert cert["min_comb_on_w0_wd"] > 1.0 and cert["tail_qpp_m1_lb_2p5_inf"] > 0.2

    for gam, tol in ((0.01, 4e-5), (0.001, 1e-6)):
        w_ex, _, w_l2 = star_w_root_exact_and_lambert(gam)
        assert abs(w_ex - w_l2) < tol

    for kap in (0.0, 0.25, 0.5):
        _, lt = star_eigenmodes(4, 0.35, kappa=kap, alpha_self=0.0)
        assert lt > 0.0

    lb, yd = dimer_bridge_rate(0.1, gamma=1.0, kappa=0.5, alpha_self=0.0)
    P4 = make_path_graph(4)
    W_d = np.array([yd, 0.0, yd])
    ld, _, _ = exact_edge_deletion_lambda(P4, W_d, P4.edge_to_idx[(1, 2)], gamma=1.0, mu=0.1)
    assert lb < 0.0 and abs(lb - ld) < 1e-14

    Gc, lvl = make_cayley_tree(3, 2, 3)
    x = np.array([0.4, 0.3, 0.25])
    secs, _ = cayley_sector_matrices(x, 3, 2, 3, gamma=1.0, kappa=0.4, alpha_self=1.2, mu=0.1)
    Jc = tree_jacobian(Gc, x[lvl - 1], gamma=1.0, kappa=0.4, alpha_self=1.2, mu=0.1)
    eigs_sec = np.concatenate([np.repeat(np.linalg.eigvals(M_s), m) for M_s, m in secs])
    assert np.max(np.abs(np.sort_complex(np.linalg.eigvals(Jc)) - np.sort_complex(eigs_sec))) < 1e-12
    print("[PASS] Test 2: Certified Interval Bounds, Lambert-W0, Star Trap & Cayley")


def test_3_reduced_flow_lojasiewicz_bf_and_matching_selection():
    from core.graphs import active_edge_degrees

    T = make_random_tree(10, seed=42)
    rng = np.random.default_rng(77)
    W = rng.uniform(0.08, 0.45, size=T.M)
    gam, mu, kap, alp = 1.2, -0.05, 0.6, 0.9

    tr = tree_observables(T, W, beta=1.0, gamma=gam, mu=mu, kappa=kap, alpha_self=alp)
    J_tr = tree_jacobian(T, W, beta=1.0, gamma=gam, mu=mu, kappa=kap, alpha_self=alp)
    rf = reduced_flow_observables(T, W, gamma=gam, mu=mu, kappa=kap, alpha_self=alp)

    # Exact identities of Section 9
    assert abs(rf["L_red"] - rf["L_vertex"]) < 1e-13
    assert np.max(np.abs((rf["G_red"] - gam * rf["eps"]) - tr["g"])) < 1e-14
    Z_half = np.diag(W)
    J_rec = np.diag(tr["g"]) - 2.0 * (Z_half @ rf["H_act"] @ Z_half) - gam * rf["M_prime"]
    assert np.max(np.abs(J_rec - J_tr)) < 1e-13

    # Lemma bounds on eps and M_prime
    d_max = T.max_degree
    w_bar = float(np.max(W))
    assert np.all(rf["eps"] >= 0.0) and np.max(rf["eps"]) <= d_max * (d_max - 1) * (w_bar ** 4) + 1e-15
    assert np.linalg.norm(rf["M_prime"], ord=2) <= 4.0 * d_max * (d_max - 1) * (w_bar ** 4) + 1e-15

    # Lojasiewicz monotonic descent of reduced flow
    out_rf = integrate_log_ode(
        lambda w: reduced_flow_observables(T, w, gamma=gam, mu=0.1, kappa=1.0, alpha_self=1.5, compute_potential=False)["G_red"],
        W, tau_max=60.0, n_eval=25,
    )
    L_vals = [
        reduced_flow_observables(T, out_rf["W"][k], gamma=gam, mu=0.1, kappa=1.0, alpha_self=1.5)["L_red"]
        for k in range(len(out_rf["t"]))
    ]
    assert np.all(np.diff(L_vals) <= 1e-12)

    # Matching selection Theorem (Sec. 9) on RandomTree(10) at mu=0
    sel = matching_selection_threshold(gamma=4.0, kappa=1.0, alpha_self=0.5, w_max=0.4)
    assert sel["selected"] is True
    out_m = integrate_until_converged(
        lambda w: tree_observables(T, w, gamma=4.0, mu=0.0, kappa=1.0, alpha_self=0.5)["g"],
        W, max_tau=1500.0, prune_thresh=1e-5, tol_g=1e-6,
    )
    assert out_m["converged_fp"] is True
    act_m = out_m["W_final"] > 1e-5
    assert int(np.max(active_edge_degrees(T, act_m))) <= 1
    J_m = tree_jacobian(T, out_m["W_final"], gamma=4.0, mu=0.0, kappa=1.0, alpha_self=0.5)
    g_m = tree_observables(T, out_m["W_final"], gamma=4.0, mu=0.0, kappa=1.0, alpha_self=0.5)["g"]
    assert certify_equilibrium_kkt(out_m["W_final"], g_m, J_m, active_thresh=1e-5, tol_g=1e-5)["certified_stable"]

    # Conservative Bauer-Fike gap certificate (lambda_min(Lambda) > nu)
    out_bf = integrate_until_converged(
        lambda w: tree_observables(T, w, gamma=0.5, mu=0.05, kappa=1.0, alpha_self=3.0)["g"],
        W, max_tau=1000.0, prune_thresh=1e-5, tol_g=1e-7,
    )
    assert out_bf["converged_fp"] is True
    rf_bf = reduced_flow_observables(T, out_bf["W_final"], gamma=0.5, mu=0.05, kappa=1.0, alpha_self=3.0)
    assert float(np.min(rf_bf["Lambda_eigs"])) > bauer_fike_nu(0.5, d_max, float(np.max(out_bf["W_final"])))
    print("[PASS] Test 3: Reduced Flow L(z)==L_vertex, M' Bounds, Bauer-Fike & Matching Selection")


def test_4_maximal_matching_theorems_ABC():
    th = dimer_and_mm_thresholds(gamma=1.0, kappa=0.8, alpha_self=1.2)
    mu1 = 0.5 * th["mu_mm"]
    mu2 = 0.5 * (th["mu_mm"] + th["mu_bridge"])
    mu3 = 1.25 * th["mu_bridge"]

    for G in (make_cycle_graph(6), add_isolated_vertices(make_cycle_graph(4), 1)):
        for mu_v in (mu1, mu2, mu3):
            yd = dimer_root(mu=mu_v, gamma=1.0, kappa=0.8, alpha_self=1.2)
            for mk in enumerate_all_matchings(G):
                pred = predict_matching_stability(G, mk, mu_v, gamma=1.0, kappa=0.8, alpha_self=1.2)
                W_m = np.where(mk, yd, 0.0)
                res = exact_charge_and_jacobian(G, W_m, gamma=1.0, mu=mu_v, kappa=0.8, alpha_self=1.2)
                cert = certify_equilibrium_kkt(W_m, res["g"], res["J"])
                assert cert["certified_stable"] == pred["predicted_stable"]

    # Eternal cavity-trap regime: alpha_self=0, kappa=0.5 -> mu_mm = inf
    th_inf = dimer_and_mm_thresholds(gamma=1.0, kappa=0.5, alpha_self=0.0)
    assert np.isinf(th_inf["mu_mm"]) and np.isinf(th_inf["mu_bridge"])
    C5 = make_cycle_graph(5)
    yd_hi = dimer_root(mu=1.5, gamma=1.0, kappa=0.5, alpha_self=0.0)
    for mk in enumerate_maximal_matchings(C5):
        res = exact_charge_and_jacobian(C5, np.where(mk, yd_hi, 0.0), gamma=1.0, mu=1.5, kappa=0.5, alpha_self=0.0)
        assert certify_equilibrium_kkt(np.where(mk, yd_hi, 0.0), res["g"], res["J"])["certified_stable"] is True
    print("[PASS] Test 4: Maximal-Matching Theorems A, B, C & Eternal Cavity-Trap Regime")


def test_5_padovan_and_basin_invariance():
    for n in range(1, 15):
        assert len(enumerate_maximal_matchings(make_path_graph(n))) == padovan_matching_count(n)
    r, C = padovan_asymptotics()
    assert abs(padovan_matching_count(18) - C * (r ** 18)) / padovan_matching_count(18) < 1e-3

    P4 = make_path_graph(4)
    rng = np.random.default_rng(5)
    starts = [rng.uniform(0.1, 1.0, size=P4.M) for _ in range(12)]
    bs = scan_basins(P4, starts, engine="auto", gamma=1.0, mu=0.1, kappa=0.4, alpha_self=0.0, n_workers=1)
    assert bs["n_maximal_matching"] == 12

    # Verify face invariance in integrate_until_converged when W0 has an exact zero edge
    W0_face = np.array([0.4, 0.0, 0.5])
    out_face = integrate_until_converged(
        lambda w: tree_observables(P4, w, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2)["g"],
        W0_face, chunk_tau=5.0, max_tau=200.0,
    )
    assert out_face["W_final"][1] == 0.0 and out_face["converged_fp"] is True
    print("[PASS] Test 5: Padovan N_MM(P_n), BasinScan & Zero-Edge Face Invariance")


def test_6_no_hopf_cycle_balance_and_path_lyapunov():
    rng = np.random.default_rng(6)
    T = make_random_tree(12, seed=19)
    W = rng.uniform(0.1, 2.0, size=T.M)
    _, _, s_err = kappa1_tree_diagonal_similarity(T, W, beta=1.1, gamma=1.0, mu=0.1, alpha_self=1.0)
    J = tree_jacobian(T, W, beta=1.1, gamma=1.0, mu=0.1, kappa=1.0, alpha_self=1.0)
    assert s_err < 1e-13 and np.max(np.abs(np.linalg.eigvals(J).imag)) < 1e-13

    S3 = make_star(3)
    Ws = np.array([0.2, 0.5, 0.9])
    assert abs(vertex_triangle_cycle_balance(tree_jacobian(S3, Ws, kappa=1.0), 0, 1, 2)) < 1e-13
    assert abs(vertex_triangle_cycle_balance(tree_jacobian(S3, Ws, kappa=0.0), 0, 1, 2)) > 1e-4

    # Path-forest exact Lyapunov L_path descent & dL/dtau = -2 sum z_e g_e^2 (Sec. 13.2)
    P6 = make_path_graph(6)
    W0_p = rng.uniform(0.2, 0.9, size=P6.M)
    out_p = integrate_until_converged(
        lambda w: tree_observables(P6, w, beta=1.1, gamma=1.0, mu=0.1, kappa=0.0, alpha_self=1.5)["g"],
        W0_p, chunk_tau=5.0, max_tau=150.0, record_traj=True, n_eval_per_chunk=25,
    )
    L_p = np.array([
        path_forest_lyapunov(P6, out_p["W"][k], beta=1.1, gamma=1.0, mu=0.1, alpha_self=1.5)
        for k in range(len(out_p["t"]))
    ])
    assert out_p["converged_fp"] is True
    assert np.all(np.diff(L_p) <= 1e-11)
    osc = analyze_trajectory_oscillation(None, out_p["W"])
    assert osc["is_oscillating"] is False
    # Negative unit check: genuine sinusoidal trajectory must be flagged
    t_syn = np.linspace(0.0, 20.0, 200)
    W_syn = np.column_stack([0.5 + 0.05 * np.sin(2.0 * t_syn), np.full_like(t_syn, 0.3)])
    assert analyze_trajectory_oscillation(None, W_syn)["is_oscillating"] is True
    print("[PASS] Test 6: Cycle-Balance, Path Lyapunov L_path Descent & Oscillation Filter")


def test_7_adiabatic_gaps_master_duhamel_pdmp_and_manifest():
    P4 = make_path_graph(4)
    mm4 = [mk for mk in enumerate_maximal_matchings(P4) if int(np.sum(mk)) == 2][0]
    C6 = make_cycle_graph(6)
    mm6 = [mk for mk in enumerate_maximal_matchings(C6) if int(np.sum(mk)) == 3][0]

    g4 = exact_glauber_gaps(P4, np.where(mm4, 2.2, 0.0), matching_mask=mm4)
    W_het = np.zeros(C6.M, dtype=float)
    W_het[mm6] = np.array([0.5, 1.3, 2.1])
    g6 = exact_glauber_gaps(C6, W_het, matching_mask=mm6)
    assert abs(g4["delta_inv"] - 2.0) < 1e-13 and g4["delta_even"] < 0.06
    assert abs(g6["delta_inv"] - 2.0) < 1e-13 and g6["delta_even"] < 0.55

    # Exact 2^N Master Eq on C6 face
    ad_c6 = evolve_master_equation_adiabatic(
        C6, np.where(mm6, 1.4, 0.0), active_mask=mm6,
        eta=0.005, t_max=8.0, n_eval=33, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2,
    )
    assert np.all(ad_c6["sqrt_chi2"] <= ad_c6["sqrt_chi2_bound_inv"] + 1e-12)
    assert np.max(ad_c6["max_inact_corr"]) < 1e-14
    assert np.all(ad_c6["max_act_corr_err"] <= ad_c6["single_dimer_duhamel_bnd"] + 1e-12)

    # Negative control: breaks G_M so joint chi2 violates Delta_inv bound,
    # YET single-dimer Duhamel bound (Corollary 1) STILL holds!
    ad_neg = evolve_master_equation_adiabatic(
        P4, np.where(mm4, 1.8, 0.0), active_mask=mm4,
        eta=0.002, t_max=8.0, n_eval=33, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2,
        q0_mode="z2_even_gM_broken",
    )
    assert ad_neg["sqrt_chi2"][-1] > ad_neg["sqrt_chi2_bound_inv"][-1]
    assert np.all(ad_neg["max_act_corr_err"] <= ad_neg["single_dimer_duhamel_bnd"] + 1e-12)

    # Branch 1: Uniform Dobrushin adiabatic bound on loopy C4+chord with Z2-odd q0
    G_dob = make_c4_plus_chord()
    ad_dob = evolve_master_equation_adiabatic(
        G_dob, np.full(G_dob.M, 0.12), eta=0.005, t_max=8.0, n_eval=33,
        gamma=1.0, mu=0.05, kappa=0.8, alpha_self=6.0, q0_mode="z2_odd_asym",
    )
    assert ad_dob["delta_dob_min"] > 0.2
    assert np.all(ad_dob["max_corr_err"] <= ad_dob["dobrushin_edge_bnd"] + 1e-12)

    # Coupled PDMP on C6 face + unified manifest test
    pdmp_f = run_coupled_pdmp(
        C6, np.where(mm6, 1.2, 0.0), active_mask=mm6, eta=0.01,
        tau_max=4.0, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2, burnin_sweeps=20, seed=7,
    )
    assert np.all(pdmp_f["W"][:, ~mm6] == 0.0)

    ct_f = run_continuous_pdmp_matching_face(
        C6, np.where(mm6, 1.2, 0.0), active_mask=mm6, eta=0.02,
        tau_max=4.0, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2, burnin_t=20.0, seed=7,
    )
    assert ct_f["W"].shape == (201, C6.M) and np.all(ct_f["W"][:, ~mm6] == 0.0)
    assert np.all(np.isfinite(ct_f["W"])) and np.all(ct_f["W"][:, mm6] > 0.0)

    with CoreLogger("TEST_THEORY", tag="verify") as log:
        log.set_params(suite="CORE", n_tests=7)
        log.save_npz("data", dummy=np.array([1.0]))
    with open(log.man_path, "r", encoding="utf-8") as mf:
        man = json.load(mf)
    assert "data.npz" in man["artifacts"] and "run.log" in man["artifacts"]
    print("[PASS] Test 7: Delta_inv=2, Master Eq, Duhamel Corollary 1, PDMP & Manifest")


def run_all_tests():
    test_1_exact_coset_jacobian_and_nongrad()
    test_2_certified_intervals_lambert_star_cayley()
    test_3_reduced_flow_lojasiewicz_bf_and_matching_selection()
    test_4_maximal_matching_theorems_ABC()
    test_5_padovan_and_basin_invariance()
    test_6_no_hopf_cycle_balance_and_path_lyapunov()
    test_7_adiabatic_gaps_master_duhamel_pdmp_and_manifest()
    print("\nALL 7 CORE THEORY TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
