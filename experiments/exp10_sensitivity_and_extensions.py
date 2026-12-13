"""
experiments/exp10_sensitivity_and_extensions.py
---------------------------------------------
Verification of referee-requested sensitivity and theoretical extensions:
  10.1 (M1) Plasticity-law sensitivity:
       (a) Self-saturation exponent p in {1.0, 1.5, 2.0, 3.0} on C6 & eternal-trap breakdown
       (b) Non-quadratic local-field penalty |h_i|^q for q in {1.0, 1.5, 2.0, 3.0} on P4 & C6
  10.2 (Thm 17) Coupled PDMP-to-ODE averaging in the Dobrushin weak-coupling interior:
       (a) C4+chord (loopy, interior start) with discrete sweep + continuous-time RK2-jump control
       (b) Cycle C_N N-independence (N in {6, 12, 24}) via CycleCosetSolver ODE
  10.3 (Props 8 & 9) Off-face epsilon-neighborhood outer-dimer Duhamel tracking on P4, and
       isolated-dimer K2 stationary concentration threshold eta_c(mu) & mu=0 null-recurrent collapse.
"""

import time
import math
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

from core.graphs import (
    make_path_graph, make_cycle_graph, make_c4_plus_chord,
    enumerate_maximal_matchings,
)
from core.exact import exact_observables, certify_equilibrium_kkt, CycleCosetSolver
from core.ode import integrate_log_ode
from core.adiabatic import single_dimer_duhamel_bound, run_coupled_pdmp, run_continuous_pdmp_matching_face
from core.io import CoreLogger


def _general_pq_observables(graph, W, beta=1.0, gamma=1.0, mu=0.0,
                            kappa=0.8, alpha_self=1.2, p=2.0, q=2.0):
    obs = exact_observables(graph, W, beta=beta, gamma=gamma, mu=mu,
                            kappa=kappa, alpha_self=alpha_self)
    M = graph.M
    if M == 0 or (abs(p - 2.0) < 1e-14 and abs(q - 2.0) < 1e-14):
        return obs

    probs = obs["probs"]
    spins_f = obs["spins"].astype(np.float64)
    W_arr = np.asarray(W, dtype=float)
    H_local = spins_f @ graph.weight_matrix(W_arr)
    u, v = graph.edges[:, 0], graph.edges[:, 1]

    if abs(q - 2.0) < 1e-14:
        D_k = obs["D_kappa"]
    else:
        Q_q = probs @ (np.abs(H_local) ** q)
        h_cu = H_local[:, u] - spins_f[:, v] * W_arr[None, :]
        h_cv = H_local[:, v] - spins_f[:, u] * W_arr[None, :]
        D0_q = 0.5 * (probs @ (np.abs(h_cu) ** q) + probs @ (np.abs(h_cv) ** q))
        D1_q = 0.5 * (Q_q[u] + Q_q[v])
        D_k = (1.0 - kappa) * D0_q + kappa * D1_q

    g = obs["C"] - gamma * D_k - alpha_self * (np.maximum(W_arr, 0.0) ** p) + mu
    return {**obs, "D_kappa": D_k, "g": g, "F": W_arr * g}


def _general_pq_jacobian_fd(graph, W, beta=1.0, gamma=1.0, mu=0.0,
                            kappa=0.8, alpha_self=1.2, p=2.0, q=2.0, h=1e-6):
    W = np.asarray(W, dtype=float)
    M = graph.M
    J = np.zeros((M, M), dtype=float)
    F0 = None
    for f in range(M):
        if W[f] >= h:
            Wp = W.copy(); Wp[f] += h
            Wm = W.copy(); Wm[f] -= h
            Fp = _general_pq_observables(graph, Wp, beta, gamma, mu, kappa, alpha_self, p, q)["F"]
            Fm = _general_pq_observables(graph, Wm, beta, gamma, mu, kappa, alpha_self, p, q)["F"]
            J[:, f] = (Fp - Fm) / (2.0 * h)
        else:
            if F0 is None:
                F0 = _general_pq_observables(graph, W, beta, gamma, mu, kappa, alpha_self, p, q)["F"]
            W1 = W.copy(); W1[f] += h
            W2 = W.copy(); W2[f] += 2.0 * h
            F1 = _general_pq_observables(graph, W1, beta, gamma, mu, kappa, alpha_self, p, q)["F"]
            F2 = _general_pq_observables(graph, W2, beta, gamma, mu, kappa, alpha_self, p, q)["F"]
            J[:, f] = (-3.0 * F0 + 4.0 * F1 - F2) / (2.0 * h)
    return J


def _dimer_root_pq(mu, beta=1.0, gamma=1.0, kappa=0.8, alpha_self=1.2, p=2.0, q=2.0):
    f = lambda y: math.tanh(beta * y) + mu - gamma * kappa * (y ** q) - alpha_self * (y ** p)
    lo, hi = 1e-8, 2.0
    while f(hi) > 0.0 and hi < 1e4:
        hi *= 2.0
    return float(brentq(f, lo, hi, xtol=1e-13))


def _thresholds_pq(beta=1.0, gamma=1.0, kappa=0.8, alpha_self=1.2, p=2.0, q=2.0):
    def g_mm(y):
        return gamma * (kappa - 0.5) * (y ** q) + alpha_self * (y ** p) - math.tanh(beta * y)

    def g_br(y):
        return gamma * (kappa - 1.0) * (y ** q) + alpha_self * (y ** p) - math.tanh(beta * y)

    def _find_pos_root(fn):
        grid = np.geomspace(1e-4, 40.0, 300)
        vals = [fn(float(y)) for y in grid]
        for k in range(len(grid) - 1):
            if vals[k] < 0.0 < vals[k + 1]:
                return float(brentq(fn, float(grid[k]), float(grid[k + 1]), xtol=1e-13))
        return np.inf

    y_mm = _find_pos_root(g_mm)
    y_br = _find_pos_root(g_br)
    mu_mm = float(0.5 * gamma * (y_mm ** q)) if np.isfinite(y_mm) else np.inf
    mu_br = float(gamma * (y_br ** q)) if np.isfinite(y_br) else np.inf
    return y_mm, mu_mm, y_br, mu_br


def _run_ct_jump_pdmp_general(graph, W0, eta, tau_max, beta=1.0, gamma=1.0,
                                mu=0.05, kappa=0.8, alpha_self=12.0,
                                burnin_t=40.0, seed=42, tau_eval=None):
    """
    Continuous-time Poisson spin-jump PDMP on an arbitrary small graph with Heun RK2
    weight integration between spin jumps (global RK2 error O(eta^2) << O(eta) bias).
    """
    N, M = graph.N, graph.M
    u_e, v_e = graph.edges[:, 0], graph.edges[:, 1]
    adj_idx = [[(int(nb), int(e_idx)) for nb, e_idx in graph.adj[i]] for i in range(N)]
    rng = np.random.default_rng(seed)

    W = np.asarray(W0, dtype=float).copy()
    spins = rng.choice(np.array([-1.0, 1.0]), size=N)

    if burnin_t > 0.0:
        t_b = 0.0
        rate_inv = 1.0 / float(N)
        while True:
            t_b += float(rng.exponential(rate_inv))
            if t_b >= burnin_t:
                break
            i = int(rng.integers(0, N))
            h = sum(W[e_idx] * spins[nb] for nb, e_idx in adj_idx[i])
            arg = -2.0 * beta * h
            p_up = 0.0 if arg > 50.0 else (1.0 if arg < -50.0 else 1.0 / (1.0 + math.exp(arg)))
            spins[i] = 1.0 if rng.random() < p_up else -1.0

    def _drift(Wv, sv):
        X = sv[u_e] * sv[v_e]
        W_mat = np.zeros((N, N), dtype=float)
        W_mat[u_e, v_e] = Wv
        W_mat[v_e, u_e] = Wv
        h_i = W_mat @ sv
        h_cu = h_i[u_e] - Wv * sv[v_e]
        h_cv = h_i[v_e] - Wv * sv[u_e]
        D0 = 0.5 * (h_cu * h_cu + h_cv * h_cv)
        D1 = 0.5 * (h_i[u_e] ** 2 + h_i[v_e] ** 2)
        Dk = (1.0 - kappa) * D0 + kappa * D1
        return Wv * (X - gamma * Dk - alpha_self * (Wv * Wv) + mu)

    def _advance_rk2(Wv, sv, dt):
        cur = Wv
        rem = dt
        while rem > 0.0:
            h_step = min(rem, 0.02)
            k1 = _drift(cur, sv)
            k2 = _drift(np.clip(cur + h_step * k1, 0.0, 25.0), sv)
            cur = np.clip(cur + 0.5 * h_step * (k1 + k2), 1e-30, 25.0)
            rem -= h_step
        return cur

    tau_grid = np.asarray(tau_eval, dtype=float)
    W_out = np.empty((len(tau_grid), M), dtype=float)
    rec_idx = 0
    while rec_idx < len(tau_grid) and tau_grid[rec_idx] <= 0.0:
        W_out[rec_idx] = W
        rec_idx += 1

    tau = 0.0
    scale_tau = float(eta) / float(N)
    while rec_idx < len(tau_grid):
        dtau = float(rng.exponential(scale_tau))
        tau_next = tau + dtau
        while rec_idx < len(tau_grid) and tau_grid[rec_idx] <= tau_next:
            W_out[rec_idx] = _advance_rk2(W, spins, float(tau_grid[rec_idx] - tau))
            rec_idx += 1
        if rec_idx >= len(tau_grid):
            break
        W = _advance_rk2(W, spins, dtau)
        tau = tau_next
        i = int(rng.integers(0, N))
        h = sum(W[e_idx] * spins[nb] for nb, e_idx in adj_idx[i])
        arg = -2.0 * beta * h
        p_up = 0.0 if arg > 50.0 else (1.0 if arg < -50.0 else 1.0 / (1.0 + math.exp(arg)))
        spins[i] = 1.0 if rng.random() < p_up else -1.0

    return W_out


def _p4_outer_dimer_master_test(eps, eta=0.01, t_max=10.0, n_eval=81):
    """Exact 16-state master equation on P4 measuring strictly outer-dimer {0, 2} error."""
    P4 = make_path_graph(4)
    W0 = np.array([0.8, max(float(eps), 0.0), 0.9])
    act = np.array([True, float(eps) > 0.0, True])
    act_idx = np.where(act)[0]

    n_states = 16
    idx_all = np.arange(n_states, dtype=np.uint32)
    bits = (idx_all[:, None] >> np.arange(4, dtype=np.uint32)) & 1
    spins_f = 2.0 * bits.astype(np.float64) - 1.0
    sigma = spins_f[:, P4.edges[:, 0]] * spins_f[:, P4.edges[:, 1]]

    # Break G_M symmetry between outer dimers (vertices 0 and 2)
    q0 = (1.0 + 0.5 * spins_f[:, 0] * spins_f[:, 2]) / n_states
    y0 = np.concatenate([np.log(W0[act_idx]), q0])
    n_act = len(act_idx)

    def _unpack(u_act):
        W = np.zeros(3, dtype=float)
        W[act_idx] = np.exp(np.clip(u_act, -200.0, 20.0))
        return W

    def rhs(_t, y):
        W = _unpack(y[:n_act])
        q = y[n_act:]
        obs = exact_observables(P4, W, beta=1.0, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2)
        du = eta * obs["g"][act_idx]
        H_local = spins_f @ P4.weight_matrix(W)
        dq = np.zeros(n_states, dtype=float)
        for i in range(4):
            flip_idx = idx_all ^ np.uint32(1 << i)
            arg = 2.0 * spins_f[:, i] * H_local[:, i]
            p_flip = 1.0 / (1.0 + np.exp(np.clip(arg, -60.0, 60.0)))
            dq += q[flip_idx] * p_flip[flip_idx] - q * p_flip
        return np.concatenate([du, dq])

    t_grid = np.linspace(0.0, t_max, n_eval)
    sol = solve_ivp(rhs, (0.0, t_max), y0, method="RK45", t_eval=t_grid, rtol=1e-9, atol=1e-11)
    W_traj = np.zeros((n_eval, 3), dtype=float)
    W_traj[:, act_idx] = np.exp(sol.y[:n_act, :].T)
    q_traj = sol.y[n_act:, :].T

    outer_err = np.empty(n_eval)
    F_outer = np.empty((n_eval, 2))
    for k in range(n_eval):
        qk = np.maximum(q_traj[k], 0.0)
        qk /= np.sum(qk)
        corr_q = qk @ sigma
        outer_err[k] = float(np.max(np.abs(corr_q[[0, 2]] - np.tanh(W_traj[k, [0, 2]]))))
        F_outer[k] = exact_observables(P4, W_traj[k], beta=1.0, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2)["F"][[0, 2]]

    dm0 = np.array([0.0 - math.tanh(W0[0]), 0.0 - math.tanh(W0[2])])
    duh_0 = single_dimer_duhamel_bound(t_grid, W_traj[:, [0, 2]], F_outer, dm0, beta=1.0, eta=eta)
    sup_w1 = np.maximum.accumulate(W_traj[:, 1])
    # On P4 outer dimers, (k_0+k_1-2)=1 and (k_2+k_3-2)=1, so |L_W X_e - L_{W_M} X_e| <= beta * W_1
    pert_bnd = duh_0 + 0.5 * (1.0 - np.exp(-2.0 * t_grid)) * sup_w1
    return float(np.max(outer_err[1:] / pert_bnd[1:])), float(outer_err[-1]), float(pert_bnd[-1])


def run(mode="quick"):
    t_start = time.perf_counter()
    n_pdmp_dob = 40 if mode == "quick" else 240
    n_pdmp_ct = 24 if mode == "quick" else 120
    n_pdmp_cn = 24 if mode == "quick" else 80
    n_k2_runs = 20 if mode == "quick" else 80

    with CoreLogger("EXP10_SENSITIVITY_EXT", tag=mode) as log:
        log.set_params(
            mode=mode, n_pdmp_dob=n_pdmp_dob, n_pdmp_ct=n_pdmp_ct,
            n_pdmp_cn=n_pdmp_cn, n_k2_runs=n_k2_runs,
        )

        # ----------------------------------------------------------
        # 10.1a: Exponent p sensitivity on C6 & eternal-trap check
        # ----------------------------------------------------------
        C6 = make_cycle_graph(6)
        mms_c6 = enumerate_maximal_matchings(C6)
        p_vals = np.array([1.0, 1.5, 2.0, 3.0])
        mu_mm_p = np.empty_like(p_vals)
        mu_br_p = np.empty_like(p_vals)
        mm_counts_p = np.empty((len(p_vals), 3), dtype=np.int64)

        log.log("  [10.1a] Exponent sensitivity -alpha_self * W_e^p (C6, kappa=0.8, alpha=1.2; p=1 uses alpha=0.5):")
        for idx, pv in enumerate(p_vals):
            alp_v = 0.5 if pv == 1.0 else 1.2
            _, mu_mm_v, _, mu_br_v = _thresholds_pq(gamma=1.0, kappa=0.8, alpha_self=alp_v, p=float(pv), q=2.0)
            mu_mm_p[idx] = mu_mm_v
            mu_br_p[idx] = mu_br_v
            if np.isfinite(mu_br_v):
                mus_test = [0.5 * mu_mm_v, 0.5 * (mu_mm_v + mu_br_v), 1.25 * mu_br_v]
            else:
                mus_test = [0.5 * mu_mm_v, 1.5 * mu_mm_v, 5.0]
            for m_i, mv in enumerate(mus_test):
                yd = _dimer_root_pq(mv, gamma=1.0, kappa=0.8, alpha_self=alp_v, p=float(pv), q=2.0)
                cnt = 0
                for mk in mms_c6:
                    Wm = np.where(mk, yd, 0.0)
                    ob = _general_pq_observables(C6, Wm, gamma=1.0, mu=mv, kappa=0.8, alpha_self=alp_v, p=float(pv))
                    Jm = _general_pq_jacobian_fd(C6, Wm, gamma=1.0, mu=mv, kappa=0.8, alpha_self=alp_v, p=float(pv))
                    if certify_equilibrium_kkt(Wm, ob["g"], Jm)["certified_stable"]:
                        cnt += 1
                mm_counts_p[idx, m_i] = cnt
            log.log(
                f"    p={pv:.1f} (alp={alp_v:.1f}, kap=0.8): mu_mm={mu_mm_v:.4f}, mu_bridge={mu_br_v:.4f}, "
                f"stable_MM={mm_counts_p[idx].tolist()}"
            )

        # Full two-stage finite transition also verified for p=1 at kappa=1.0, alpha=0.5
        _, mu_mm_p1k1, _, mu_br_p1k1 = _thresholds_pq(gamma=1.0, kappa=1.0, alpha_self=0.5, p=1.0, q=2.0)
        cnt_p1k1 = []
        for mv in (0.5 * mu_mm_p1k1, 0.5 * (mu_mm_p1k1 + mu_br_p1k1), 1.25 * mu_br_p1k1):
            yd = _dimer_root_pq(mv, gamma=1.0, kappa=1.0, alpha_self=0.5, p=1.0, q=2.0)
            c_v = 0
            for mk in mms_c6:
                Wm = np.where(mk, yd, 0.0)
                ob = _general_pq_observables(C6, Wm, gamma=1.0, mu=mv, kappa=1.0, alpha_self=0.5, p=1.0)
                Jm = _general_pq_jacobian_fd(C6, Wm, gamma=1.0, mu=mv, kappa=1.0, alpha_self=0.5, p=1.0)
                if certify_equilibrium_kkt(Wm, ob["g"], Jm)["certified_stable"]:
                    c_v += 1
            cnt_p1k1.append(c_v)
        log.log(f"    p=1.0 (alp=0.5, kap=1.0): mu_mm={mu_mm_p1k1:.4f}, mu_bridge={mu_br_p1k1:.4f}, stable_MM={cnt_p1k1}")

        # Trap breakdown check for p > 2 when alpha_self > 0 and kappa <= 1/2
        _, mu_mm_t2, _, _ = _thresholds_pq(gamma=1.0, kappa=0.2, alpha_self=0.3, p=2.0, q=2.0)
        _, mu_mm_t3, _, mu_br_t3 = _thresholds_pq(gamma=1.0, kappa=0.2, alpha_self=0.3, p=3.0, q=2.0)
        log.log(
            f"  [10.1a-trap] kappa=0.2, alpha_self=0.3: p=2 mu_mm={mu_mm_t2} (eternal), "
            f"p=3 mu_mm={mu_mm_t3:.4f}, mu_bridge={mu_br_t3:.4f} (finite!)"
        )

        # 10.1b: Non-quadratic field penalty |h_i|^q on P4 & C6
        P4 = make_path_graph(4)
        q_vals = np.array([1.0, 1.5, 2.0, 3.0])
        W_p4_int = np.array([0.31, 0.47, 0.53])
        c6_stable_q = np.empty(len(q_vals), dtype=np.int64)
        p4_max_off_j = np.empty(len(q_vals))
        log.log("  [10.1b] Non-quadratic field load |h_i|^q (C6 at mu=0.1, P4 interior Z-matrix check):")
        for idx, qv in enumerate(q_vals):
            yd_q = _dimer_root_pq(0.1, gamma=1.0, kappa=0.8, alpha_self=1.2, p=2.0, q=float(qv))
            cnt_q = 0
            for mk in mms_c6:
                Wm = np.where(mk, yd_q, 0.0)
                ob = _general_pq_observables(C6, Wm, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2, q=float(qv))
                Jm = _general_pq_jacobian_fd(C6, Wm, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2, q=float(qv))
                if certify_equilibrium_kkt(Wm, ob["g"], Jm)["certified_stable"]:
                    cnt_q += 1
            c6_stable_q[idx] = cnt_q
            Jp4 = _general_pq_jacobian_fd(P4, W_p4_int, gamma=1.0, mu=0.1, kappa=0.0, alpha_self=1.2, q=float(qv))
            p4_max_off_j[idx] = float(np.max(Jp4[~np.eye(3, dtype=bool)]))
            log.log(f"    q={qv:.1f}: C6 stable MM={cnt_q}/5, P4 max off-diag J_ef={p4_max_off_j[idx]:+.4e}")

        # ----------------------------------------------------------
        # 10.2: Theorem 17 (Dobrushin Coupled PDMP-to-ODE in interior)
        # ----------------------------------------------------------
        G_dob = make_c4_plus_chord()
        W0_dob = np.array([0.22, 0.18, 0.25, 0.20, 0.15])
        gam_d, kap_d, alp_d, mu_d = 1.0, 0.8, 12.0, 0.05
        tau_dob_max = 4.0
        etas_dob = np.array([0.04, 0.02, 0.01, 0.005])
        dob_rms_sup = np.empty_like(etas_dob)
        dob_tail_std = np.empty_like(etas_dob)
        dob_mean_err = np.empty_like(etas_dob)
        dob_mean_sem = np.empty_like(etas_dob)
        ct_dob_rms_sup = np.empty_like(etas_dob)
        ct_dob_tail_std = np.empty_like(etas_dob)
        ct_dob_mean_err = np.empty_like(etas_dob)
        ct_dob_mean_sem = np.empty_like(etas_dob)

        rhs_dob = lambda W: exact_observables(G_dob, W, gamma=gam_d, mu=mu_d, kappa=kap_d, alpha_self=alp_d)["g"]
        log.log(f"  [10.2a] Thm 17 Dobrushin PDMP on C4+chord (alpha_self=12.0, sweep n={n_pdmp_dob}, CT-RK2 n={n_pdmp_ct}):")
        for i_e, eta_v in enumerate(etas_dob):
            n_st = int(round(tau_dob_max / float(eta_v)))
            ode_dob = integrate_log_ode(rhs_dob, W0_dob, tau_max=tau_dob_max, n_eval=n_st + 1, rtol=1e-10, atol=1e-12)
            W_ode_d = ode_dob["W"]
            tau_grid_d = ode_dob["t"]
            trajs = np.empty((n_pdmp_dob, n_st + 1, G_dob.M))
            for r in range(n_pdmp_dob):
                out_p = run_coupled_pdmp(
                    G_dob, W0_dob, active_mask=None, eta=float(eta_v),
                    sweeps_per_step=1, tau_max=tau_dob_max, beta=1.0,
                    gamma=gam_d, mu=mu_d, kappa=kap_d, alpha_self=alp_d,
                    burnin_sweeps=40, seed=10200 + 1000 * i_e + r, record_every=1,
                )
                trajs[r] = out_p["W"]
            diffs = trajs - W_ode_d[None, :, :]
            dob_rms_sup[i_e] = float(np.sqrt(np.mean(np.max(np.abs(diffs), axis=1) ** 2)))
            tail_k = n_st // 2
            dob_tail_std[i_e] = float(np.mean(np.std(trajs[:, tail_k:, :], axis=0)))
            abs_mean_diff = np.abs(np.mean(trajs, axis=0) - W_ode_d)
            k_pk, e_pk = np.unravel_index(np.argmax(abs_mean_diff), abs_mean_diff.shape)
            dob_mean_err[i_e] = float(abs_mean_diff[k_pk, e_pk])
            dob_mean_sem[i_e] = float(np.std(trajs[:, k_pk, e_pk], ddof=1) / np.sqrt(n_pdmp_dob))

            trajs_ct = np.empty((n_pdmp_ct, n_st + 1, G_dob.M))
            for r in range(n_pdmp_ct):
                trajs_ct[r] = _run_ct_jump_pdmp_general(
                    G_dob, W0_dob, eta=float(eta_v), tau_max=tau_dob_max, beta=1.0,
                    gamma=gam_d, mu=mu_d, kappa=kap_d, alpha_self=alp_d,
                    burnin_t=40.0, seed=11200 + 1000 * i_e + r, tau_eval=tau_grid_d,
                )
            diffs_ct = trajs_ct - W_ode_d[None, :, :]
            ct_dob_rms_sup[i_e] = float(np.sqrt(np.mean(np.max(np.abs(diffs_ct), axis=1) ** 2)))
            ct_dob_tail_std[i_e] = float(np.mean(np.std(trajs_ct[:, tail_k:, :], axis=0)))
            abs_mean_ct = np.abs(np.mean(trajs_ct, axis=0) - W_ode_d)
            k_c, e_c = np.unravel_index(np.argmax(abs_mean_ct), abs_mean_ct.shape)
            ct_dob_mean_err[i_e] = float(abs_mean_ct[k_c, e_c])
            ct_dob_mean_sem[i_e] = float(np.std(trajs_ct[:, k_c, e_c], ddof=1) / np.sqrt(n_pdmp_ct))

            log.log(
                f"    eta={eta_v:.3f}: sweep RMS_sup={dob_rms_sup[i_e]:.4f}, std={dob_tail_std[i_e]:.4f}, "
                f"mean_err={dob_mean_err[i_e]:.4f}+/-{dob_mean_sem[i_e]:.4f} | "
                f"CT-RK2 RMS_sup={ct_dob_rms_sup[i_e]:.4f}, std={ct_dob_tail_std[i_e]:.4f}, "
                f"mean_err={ct_dob_mean_err[i_e]:.4f}+/-{ct_dob_mean_sem[i_e]:.4f}"
            )

        # 10.2b: Cycle C_N N-independence in Dobrushin regime via CycleCosetSolver
        cn_list = np.array([6, 12, 24], dtype=np.int64)
        cn_rms_sup = np.empty(len(cn_list))
        cn_tail_std = np.empty(len(cn_list))
        cn_mean_err = np.empty(len(cn_list))
        gam_c, kap_c, alp_c, mu_c, eta_c_test = 1.0, 0.8, 6.0, 0.05, 0.02
        n_st_cn = int(round(tau_dob_max / eta_c_test))
        log.log(f"  [10.2b] Thm 17 Dobrushin N-independence on cycles C_N (eta=0.02, alpha_self=6.0, n={n_pdmp_cn}):")
        for i_c, n_c in enumerate(cn_list):
            Gc = make_cycle_graph(int(n_c))
            rng_c = np.random.default_rng(10500 + int(n_c))
            W0_c = 0.25 + 0.05 * rng_c.uniform(-1.0, 1.0, size=Gc.M)
            cs = CycleCosetSolver(Gc)
            ode_c = integrate_log_ode(
                lambda W, solver=cs: solver.observables(W, gamma=gam_c, mu=mu_c, kappa=kap_c, alpha_self=alp_c)["g"],
                W0_c, tau_max=tau_dob_max, n_eval=n_st_cn + 1, rtol=1e-9, atol=1e-11,
            )
            W_ode_c = ode_c["W"]
            trajs_c = np.empty((n_pdmp_cn, n_st_cn + 1, Gc.M))
            for r in range(n_pdmp_cn):
                out_pc = run_coupled_pdmp(
                    Gc, W0_c, active_mask=None, eta=eta_c_test,
                    sweeps_per_step=1, tau_max=tau_dob_max, beta=1.0,
                    gamma=gam_c, mu=mu_c, kappa=kap_c, alpha_self=alp_c,
                    burnin_sweeps=40, seed=10600 + 1000 * i_c + r, record_every=1,
                )
                trajs_c[r] = out_pc["W"]
            diffs_c = trajs_c - W_ode_c[None, :, :]
            cn_rms_sup[i_c] = float(np.sqrt(np.mean(np.max(np.abs(diffs_c), axis=1) ** 2)))
            cn_tail_std[i_c] = float(np.mean(np.std(trajs_c[:, n_st_cn // 2:, :], axis=0)))
            cn_mean_err[i_c] = float(np.max(np.mean(np.abs(np.mean(trajs_c, axis=0) - W_ode_c), axis=1)))
            log.log(
                f"    C_{int(n_c):2d}: RMS_sup={cn_rms_sup[i_c]:.4f}, std={cn_tail_std[i_c]:.4f}, "
                f"per-edge mean_err={cn_mean_err[i_c]:.4f}"
            )

        # ----------------------------------------------------------
        # 10.3a: Prop 8 off-face epsilon-neighborhood outer-dimer Duhamel
        # ----------------------------------------------------------
        eps_list = np.array([0.0, 0.01, 0.05, 0.10])
        eps_ratio = np.empty_like(eps_list)
        eps_act_err = np.empty_like(eps_list)
        eps_pert_bnd = np.empty_like(eps_list)
        log.log("  [10.3a] Prop 8 off-face epsilon-neighborhood outer-dimer Duhamel test on P4 (eta=0.01):")
        for i_ep, ep in enumerate(eps_list):
            rmax, e_end, b_end = _p4_outer_dimer_master_test(float(ep), eta=0.01, t_max=10.0, n_eval=81)
            eps_ratio[i_ep] = rmax
            eps_act_err[i_ep] = e_end
            eps_pert_bnd[i_ep] = b_end
            log.log(f"    eps={ep:.2f}: max(err/bnd)={rmax:.4f}, end_err={e_end:.5f} <= pert_bnd={b_end:.5f}")

        # ----------------------------------------------------------
        # 10.3b: Prop 9 K2 stationary boundary-concentration eta_c(mu) & mu=0 collapse
        # ----------------------------------------------------------
        G_k2 = make_path_graph(2)
        mu_k2 = 0.2
        eta_c_k2 = (2.0 * mu_k2) / (1.0 - mu_k2 * mu_k2)
        etas_k2 = np.array([0.05, 0.20, 0.60, 1.20])
        yd_k2 = _dimer_root_pq(mu_k2, gamma=1.0, kappa=1.0, alpha_self=0.0, p=2.0, q=2.0)
        k2_low_frac = np.empty_like(etas_k2)
        k2_mean_w = np.empty_like(etas_k2)
        tau_max_k2 = 120.0 if mode == "quick" else 400.0
        tau_eval_k2 = np.linspace(40.0 if mode == "quick" else 100.0, tau_max_k2, 401)

        log.log(f"  [10.3b] Prop 9 K2 boundary transition (mu={mu_k2}, eta_c={eta_c_k2:.4f}, y*={yd_k2:.4f}):")
        for i_k, et_v in enumerate(etas_k2):
            samp = []
            for r in range(n_k2_runs):
                out_k = run_continuous_pdmp_matching_face(
                    G_k2, np.array([yd_k2]), np.array([True]), eta=float(et_v),
                    tau_max=tau_max_k2, beta=1.0, gamma=1.0, mu=mu_k2, kappa=1.0, alpha_self=0.0,
                    burnin_t=20.0, seed=10800 + 100 * i_k + r, tau_eval=tau_eval_k2,
                )
                samp.append(out_k["W"][:, 0])
            all_s = np.concatenate(samp)
            k2_low_frac[i_k] = float(np.mean(all_s < 0.05 * yd_k2))
            k2_mean_w[i_k] = float(np.mean(all_s))
            log.log(f"    eta={et_v:.2f} ({'<' if et_v < eta_c_k2 else '>'} eta_c): P(W<0.05y*)={k2_low_frac[i_k]:.4f}, E[W]={k2_mean_w[i_k]:.4f}")

        # mu=0 diffusive collapse toward delta_0 check
        yd_k2_0 = _dimer_root_pq(0.0, gamma=1.0, kappa=1.0, alpha_self=0.0, p=2.0, q=2.0)
        tau_eval_0 = np.array([0.0, 50.0, 200.0, tau_max_k2], dtype=float)
        end_w0 = []
        for r in range(n_k2_runs):
            out_k0 = run_continuous_pdmp_matching_face(
                G_k2, np.array([yd_k2_0]), np.array([True]), eta=0.8,
                tau_max=tau_max_k2, beta=1.0, gamma=1.0, mu=0.0, kappa=1.0, alpha_self=0.0,
                burnin_t=20.0, seed=10950 + r, tau_eval=tau_eval_0,
            )
            end_w0.append(float(out_k0["W"][-1, 0]))
        end_w0 = np.array(end_w0)
        k2_mu0_end_mean = float(np.mean(end_w0))
        k2_mu0_frac_low = float(np.mean(end_w0 < 0.05 * yd_k2_0))
        log.log(
            f"    mu=0.0, eta=0.8 (y*(0)={yd_k2_0:.4f}, tau={tau_max_k2:.0f}): "
            f"E[W]={k2_mu0_end_mean:.4f}, P(W<0.05y*)={k2_mu0_frac_low:.4f} (null-recurrent collapse)"
        )

        log.log(f"  Completed Exp 10 in {time.perf_counter() - t_start:.2f} s")

        log.save_npz(
            "data",
            p_vals=p_vals, mu_mm_p=mu_mm_p, mu_br_p=mu_br_p, mm_counts_p=mm_counts_p,
            mu_mm_p1k1=np.array([mu_mm_p1k1]), mu_br_p1k1=np.array([mu_br_p1k1]),
            mu_mm_t2=np.array([mu_mm_t2]), mu_mm_t3=np.array([mu_mm_t3]), mu_br_t3=np.array([mu_br_t3]),
            q_vals=q_vals, c6_stable_q=c6_stable_q, p4_max_off_j=p4_max_off_j,
            etas_dob=etas_dob, dob_rms_sup=dob_rms_sup, dob_tail_std=dob_tail_std,
            dob_mean_err=dob_mean_err, dob_mean_sem=dob_mean_sem,
            ct_dob_rms_sup=ct_dob_rms_sup, ct_dob_tail_std=ct_dob_tail_std,
            ct_dob_mean_err=ct_dob_mean_err, ct_dob_mean_sem=ct_dob_mean_sem,
            cn_list=cn_list, cn_rms_sup=cn_rms_sup, cn_tail_std=cn_tail_std, cn_mean_err=cn_mean_err,
            eps_list=eps_list, eps_ratio=eps_ratio, eps_act_err=eps_act_err, eps_pert_bnd=eps_pert_bnd,
            mu_k2=np.array([mu_k2]), eta_c_k2=np.array([eta_c_k2]), yd_k2=np.array([yd_k2]),
            etas_k2=etas_k2, k2_low_frac=k2_low_frac, k2_mean_w=k2_mean_w,
            k2_mu0_end_mean=np.array([k2_mu0_end_mean]), k2_mu0_frac_low=np.array([k2_mu0_frac_low]),
        )
        assert float(np.max(eps_ratio)) <= 1.0 + 1e-9
