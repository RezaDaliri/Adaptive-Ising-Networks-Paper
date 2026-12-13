"""
core/adiabatic.py
-------------------
Symmetry-sector spectral gaps (Delta_even, Delta_odd, Delta_inv=2),
exact 2^N time-dependent master equation, N-independent single-dimer
Duhamel tracking bound, and unified-time coupled Heat-Bath
PDMP simulator (1 sweep = 1 unit of microscopic time t).
"""

import math
import numpy as np
from scipy.integrate import solve_ivp

from core.exact import exact_observables
from core.graphs import classify_matching


def exact_glauber_gaps(graph, W, beta=1.0, matching_mask=None, face_tol=1e-12):
    """
    Build exact 2^N x 2^N symmetrized Heat-Bath operator (-L_W) and extract:
      - Delta_even, Delta_odd (global Z2 symmetry)
      - Delta_inv (component-wise G_M = Z2^r symmetry on matching face F_M)
    """
    N = graph.N
    if N > 11:
        raise ValueError(f"N={N} too large for 2^N generator matrix (limit 11).")
    W = np.asarray(W, dtype=float)
    n_states = 1 << N
    half = n_states >> 1

    obs = exact_observables(graph, W, beta=beta)
    probs = obs["probs"]
    sqrt_pi = np.sqrt(np.maximum(probs, 1e-300))

    idx_all = np.arange(n_states, dtype=np.uint32)
    bits = (idx_all[:, None] >> np.arange(N, dtype=np.uint32)) & 1
    spins_f = 2.0 * bits.astype(np.float64) - 1.0
    H_local = spins_f @ graph.weight_matrix(W)

    L_sym = np.zeros((n_states, n_states), dtype=float)
    for i in range(N):
        flip_idx = idx_all ^ np.uint32(1 << i)
        arg = 2.0 * beta * spins_f[:, i] * H_local[:, i]
        p_flip = 1.0 / (1.0 + np.exp(np.clip(arg, -60.0, 60.0)))
        L_sym[idx_all, idx_all] += p_flip
        L_sym[idx_all, flip_idx] -= p_flip * (sqrt_pi[idx_all] / sqrt_pi[flip_idx])

    L_even = 0.5 * (
        (L_sym[:half, :half] + L_sym[:half, half:][:, ::-1])
        + (L_sym[:half, :half] + L_sym[:half, half:][:, ::-1]).T
    )
    L_odd = 0.5 * (
        (L_sym[:half, :half] - L_sym[:half, half:][:, ::-1])
        + (L_sym[:half, :half] - L_sym[:half, half:][:, ::-1]).T
    )

    eigs_even = np.linalg.eigvalsh(L_even)
    eigs_odd = np.linalg.eigvalsh(L_odd)
    delta_even = float(eigs_even[1]) if half >= 2 else np.inf
    delta_odd = float(eigs_odd[0])

    delta_inv = np.nan
    eigs_inv = None
    if matching_mask is not None:
        mm = np.asarray(matching_mask, dtype=bool)
        if not classify_matching(graph, mm)["is_matching"]:
            raise ValueError("matching_mask must define a valid matching.")
        if np.any(~mm) and float(np.max(W[~mm])) > face_tol:
            raise ValueError("Delta_inv requires W to lie on the matching boundary face F_M (W[~mm] == 0).")
        act_edges = np.where(mm)[0]
        m_act = len(act_edges)
        if m_act == 0:
            delta_inv = np.inf
            eigs_inv = np.array([0.0])
        else:
            orb = np.zeros(n_states, dtype=np.int64)
            for k, e_idx in enumerate(act_edges):
                u_e, v_e = int(graph.edges[e_idx, 0]), int(graph.edges[e_idx, 1])
                diff_bit = ((idx_all >> u_e) ^ (idx_all >> v_e)) & 1
                orb |= (diff_bit.astype(np.int64) << k)
            n_orb = 1 << m_act
            P_inv = np.zeros((n_states, n_orb), dtype=float)
            P_inv[idx_all, orb] = 1.0 / np.sqrt(float(1 << (N - m_act)))
            L_inv = P_inv.T @ L_sym @ P_inv
            L_inv = 0.5 * (L_inv + L_inv.T)
            eigs_inv = np.linalg.eigvalsh(L_inv)
            delta_inv = float(eigs_inv[1])

    return {
        "delta_even": delta_even, "delta_odd": delta_odd,
        "delta_gap": min(delta_even, delta_odd),
        "delta_inv": delta_inv,
        "eigs_even": eigs_even, "eigs_odd": eigs_odd, "eigs_inv": eigs_inv,
    }


def single_dimer_duhamel_bound(t_grid, W_act_traj, F_act_traj, delta_m0,
                               beta=1.0, eta=0.01):
    """
    Exact N-independent Duhamel single-dimer marginal tracking bound:
      |q_t(X_e) - tanh(beta W_e(t))| <= e^{-2t} |delta_m0_e|
          + (eta/2)*(1 - e^{-2t}) * sup_{s<=t} [beta sech^2(beta W_e(s)) |F_e(W(s))|].
    """
    t_grid = np.asarray(t_grid, dtype=float)
    W_act_traj = np.asarray(W_act_traj, dtype=float)
    F_act_traj = np.asarray(F_act_traj, dtype=float)
    delta_m0 = np.asarray(delta_m0, dtype=float)
    if W_act_traj.shape[1] == 0:
        return np.zeros_like(t_grid)
    sech2 = 1.0 - np.tanh(beta * W_act_traj) ** 2
    inst = beta * sech2 * np.abs(F_act_traj)
    sup_inst = np.maximum.accumulate(inst, axis=0)
    e_m2t = np.exp(-2.0 * t_grid)[:, None]
    bnd_edges = e_m2t * np.abs(delta_m0)[None, :] + 0.5 * eta * (1.0 - e_m2t) * sup_inst
    return np.max(bnd_edges, axis=1)


def dobrushin_edge_tracking_bound(graph, t_grid, W_traj, F_traj, tv0,
                                  beta=1.0, eta=0.01):
    """
    Uniform Dobrushin adiabatic tracking bound for edge observables X_e:
      |q_t(X_e) - pi_{W(t)}(X_e)| <= 4 e^{-delta_Dob t} ||q_0 - pi_{W(0)}||_TV
          + (4 beta eta G_max / delta_Dob^2) * (1 - e^{-delta_Dob t}).
    """
    t_grid = np.asarray(t_grid, dtype=float)
    W_traj = np.asarray(W_traj, dtype=float)
    F_traj = np.asarray(F_traj, dtype=float)
    N, M = graph.N, graph.M
    n_eval = len(t_grid)
    if M == 0:
        return np.zeros(n_eval, dtype=float), np.ones(n_eval, dtype=float), np.zeros(n_eval, dtype=float)

    u_e, v_e = graph.edges[:, 0], graph.edges[:, 1]
    inst_delta = np.empty(n_eval, dtype=float)
    inst_gmax = np.empty(n_eval, dtype=float)
    for k in range(n_eval):
        row_r = np.zeros(N, dtype=float)
        th_k = np.tanh(beta * W_traj[k])
        np.add.at(row_r, u_e, th_k)
        np.add.at(row_r, v_e, th_k)
        inst_delta[k] = 1.0 - float(np.max(row_r))

        g_node = np.zeros(N, dtype=float)
        abs_f = np.abs(F_traj[k])
        np.add.at(g_node, u_e, abs_f)
        np.add.at(g_node, v_e, abs_f)
        inst_gmax[k] = float(np.max(g_node))

    delta_dob_t = np.minimum.accumulate(inst_delta)
    gmax_t = np.maximum.accumulate(inst_gmax)
    bnd = np.full(n_eval, np.nan, dtype=float)
    valid = delta_dob_t > 0.0
    if np.any(valid):
        e_dt = np.exp(-delta_dob_t[valid] * t_grid[valid])
        bnd[valid] = (
            4.0 * e_dt * float(tv0)
            + (4.0 * beta * eta * gmax_t[valid] / (delta_dob_t[valid] ** 2)) * (1.0 - e_dt)
        )
    return bnd, delta_dob_t, gmax_t


def evolve_master_equation_adiabatic(graph, W0, active_mask=None, eta=0.01,
                                     t_max=15.0, n_eval=81, beta=1.0,
                                     gamma=1.0, mu=0.0, kappa=0.5, alpha_self=1.2,
                                     q0_mode="uniform"):
    """
    Integrate exact 2^N Heat-Bath master equation dq/dt = L_{W(t)}^* q coupled
    with dW_e/dt = eta * F_e(W(t)) on active_mask.
    q0_mode:
      - 'uniform'          : G_M-symmetric and globally Z2-even
      - 'gibbs'            : instantaneous Gibbs at t=0
      - 'z2_even_gM_broken': globally Z2-even, breaks G_M across first two active edges
      - 'z2_odd_asym'      : breaks global Z2 symmetry
    """
    N, M = graph.N, graph.M
    if N > 9:
        raise ValueError(f"N={N} exceeds master-equation audit limit (9).")
    W0 = np.asarray(W0, dtype=float)
    if active_mask is None:
        act_mask = W0 > 0.0
    else:
        act_mask = np.asarray(active_mask, dtype=bool)
        if np.any(W0[act_mask] <= 0.0):
            raise ValueError("Active edges require W0 > 0.")

    act_idx = np.where(act_mask)[0]
    inact_idx = np.where(~act_mask)[0]
    is_matching_face = (len(act_idx) > 0) and classify_matching(graph, act_mask)["is_matching"]

    n_states = 1 << N
    idx_all = np.arange(n_states, dtype=np.uint32)
    bits = (idx_all[:, None] >> np.arange(N, dtype=np.uint32)) & 1
    spins_f = 2.0 * bits.astype(np.float64) - 1.0
    if M > 0:
        u_e, v_e = graph.edges[:, 0], graph.edges[:, 1]
        sigma = spins_f[:, u_e] * spins_f[:, v_e]
    else:
        sigma = np.empty((n_states, 0), dtype=np.float64)

    W0_face = np.zeros(M, dtype=float)
    W0_face[act_idx] = W0[act_idx]
    obs0 = exact_observables(graph, W0_face, beta=beta, gamma=gamma, mu=mu,
                             kappa=kappa, alpha_self=alpha_self)

    if q0_mode == "uniform":
        q0 = np.full(n_states, 1.0 / n_states, dtype=float)
    elif q0_mode == "gibbs":
        q0 = obs0["probs"].copy()
    elif q0_mode == "z2_even_gM_broken":
        if len(act_idx) < 2:
            raise ValueError("z2_even_gM_broken requires >= 2 active edges.")
        u0 = int(graph.edges[act_idx[0], 0])
        u1 = int(graph.edges[act_idx[1], 0])
        q0 = (1.0 + 0.5 * spins_f[:, u0] * spins_f[:, u1]) / n_states
    elif q0_mode == "z2_odd_asym":
        q0 = (1.0 + 0.5 * spins_f[:, 0]) / n_states
    else:
        raise ValueError(f"Unknown q0_mode: {q0_mode}")

    y0 = np.concatenate([np.log(W0_face[act_idx]), q0])
    n_act = len(act_idx)

    def _unpack(u_act):
        W = np.zeros(M, dtype=float)
        if n_act > 0:
            W[act_idx] = np.exp(np.clip(u_act, -200.0, 20.0))
        return W

    def rhs(_t, y):
        u_act, q = y[:n_act], y[n_act:]
        W = _unpack(u_act)
        obs = exact_observables(graph, W, beta=beta, gamma=gamma, mu=mu,
                                kappa=kappa, alpha_self=alpha_self)
        du = eta * obs["g"][act_idx]

        H_local = spins_f @ graph.weight_matrix(W)
        dq = np.zeros(n_states, dtype=float)
        for i in range(N):
            flip_idx = idx_all ^ np.uint32(1 << i)
            arg = 2.0 * beta * spins_f[:, i] * H_local[:, i]
            p_flip = 1.0 / (1.0 + np.exp(np.clip(arg, -60.0, 60.0)))
            dq += q[flip_idx] * p_flip[flip_idx] - q * p_flip
        return np.concatenate([du, dq])

    t_grid = np.linspace(0.0, t_max, n_eval)
    sol = solve_ivp(rhs, (0.0, t_max), y0, method="RK45", t_eval=t_grid,
                    rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise RuntimeError(f"Master equation failed: {sol.message}")

    W_traj = np.zeros((n_eval, M), dtype=float)
    if n_act > 0:
        W_traj[:, act_idx] = np.exp(sol.y[:n_act, :].T)
    q_traj = sol.y[n_act:, :].T

    chi2_obs = np.empty(n_eval)
    tv_dist = np.empty(n_eval)
    max_corr_err = np.empty(n_eval)
    max_act_corr_err = np.empty(n_eval)
    max_inact_corr = np.empty(n_eval)
    delta_even = np.empty(n_eval)
    delta_odd = np.empty(n_eval)
    delta_inv = np.empty(n_eval)
    gamma_even = np.empty(n_eval)
    gamma_inv = np.empty(n_eval)
    l2_l_dot = np.empty(n_eval)
    F_traj = np.zeros((n_eval, M), dtype=float)
    delta_m0_act = np.zeros(n_act, dtype=float)

    for k in range(n_eval):
        Wk = W_traj[k]
        qk = np.maximum(q_traj[k], 0.0)
        qk /= np.sum(qk)
        obsk = exact_observables(graph, Wk, beta=beta, gamma=gamma, mu=mu,
                                 kappa=kappa, alpha_self=alpha_self)
        pik = obsk["probs"]
        chi2_obs[k] = float(np.sum((qk - pik) ** 2 / np.maximum(pik, 1e-300)))
        tv_dist[k] = 0.5 * float(np.sum(np.abs(qk - pik)))

        corr_q = qk @ sigma if M > 0 else np.array([], dtype=float)
        if k == 0 and n_act > 0:
            delta_m0_act = corr_q[act_idx] - obsk["C"][act_idx]
        max_corr_err[k] = float(np.max(np.abs(corr_q - obsk["C"]))) if M > 0 else 0.0
        max_act_corr_err[k] = float(np.max(np.abs(corr_q[act_idx] - obsk["C"][act_idx]))) if n_act > 0 else 0.0
        max_inact_corr[k] = float(np.max(np.abs(corr_q[inact_idx]))) if len(inact_idx) > 0 else 0.0

        gp = exact_glauber_gaps(graph, Wk, beta=beta,
                                matching_mask=(act_mask if is_matching_face else None))
        delta_even[k] = gp["delta_even"]
        delta_odd[k] = gp["delta_odd"]
        delta_inv[k] = gp["delta_inv"]

        Fk = obsk["F"]
        if M > 0:
            F_traj[k] = Fk
        linf_bnd = 2.0 * beta * eta * float(np.sum(np.abs(Fk)))
        gamma_even[k] = delta_even[k] - 0.5 * linf_bnd
        gamma_inv[k] = (delta_inv[k] - 0.5 * linf_bnd) if is_matching_face else np.nan
        l2_l_dot[k] = eta * float(np.sqrt(max(beta * float(Fk @ obsk["R"] @ Fk), 0.0)))

    def _bound(gmin):
        if not np.isfinite(gmin) or gmin <= 0.0:
            return np.full(n_eval, np.nan)
        sup_l2 = np.maximum.accumulate(l2_l_dot)
        return (np.exp(-gmin * t_grid) * np.sqrt(chi2_obs[0])
                + (sup_l2 / gmin) * (1.0 - np.exp(-gmin * t_grid)))

    if is_matching_face and n_act > 0:
        duhamel_bnd = single_dimer_duhamel_bound(
            t_grid, W_traj[:, act_idx], F_traj[:, act_idx],
            delta_m0_act, beta=beta, eta=eta,
        )
    else:
        duhamel_bnd = np.full(n_eval, np.nan)

    dob_bnd, delta_dob_t, gmax_t = dobrushin_edge_tracking_bound(
        graph, t_grid, W_traj, F_traj, tv_dist[0], beta=beta, eta=eta,
    )

    return {
        "t": t_grid, "W": W_traj, "chi2": chi2_obs,
        "sqrt_chi2": np.sqrt(chi2_obs),
        "tv_dist": tv_dist,
        "max_corr_err": max_corr_err,
        "max_act_corr_err": max_act_corr_err,
        "max_inact_corr": max_inact_corr,
        "single_dimer_duhamel_bnd": duhamel_bnd,
        "dobrushin_edge_bnd": dob_bnd,
        "delta_dob_min": float(delta_dob_t[-1]),
        "dobrushin_gmax": float(gmax_t[-1]),
        "delta_even": delta_even, "delta_odd": delta_odd, "delta_inv": delta_inv,
        "gamma_min_even": float(np.min(gamma_even)),
        "gamma_min_inv": float(np.min(gamma_inv)) if is_matching_face else np.nan,
        "sqrt_chi2_bound_even": _bound(float(np.min(gamma_even))),
        "sqrt_chi2_bound_inv": _bound(float(np.min(gamma_inv))) if is_matching_face else np.full(n_eval, np.nan),
    }


def run_coupled_pdmp(graph, W0, active_mask=None, eta=0.01, sweeps_per_step=1,
                     tau_max=40.0, beta=1.0, gamma=1.0, mu=0.0, kappa=0.5,
                     alpha_self=1.2, burnin_sweeps=0, w_blowup=25.0, seed=42,
                     record_every=None):
    """
    Unified-time coupled Heat-Bath PDMP simulator:
      - 1 sweep = N uniform single-spin Heat-Bath updates = 1 unit of fast time t.
      - Each step runs `sweeps_per_step` sweeps and advances weights by dtau = eta * sweeps_per_step.
      - Edges outside active_mask remain identically 0.0.
    """
    N, M = graph.N, graph.M
    W = np.asarray(W0, dtype=float).copy()
    act_mask = (np.ones(M, dtype=bool) if active_mask is None
                else np.asarray(active_mask, dtype=bool))
    if M > 0:
        W[~act_mask] = 0.0
    W_mat = graph.weight_matrix(W)
    rng = np.random.default_rng(seed)
    adj_idx = [[(int(nb), int(e_idx)) for nb, e_idx in graph.adj[i]] for i in range(N)]
    u_e = graph.edges[:, 0] if M > 0 else np.empty(0, dtype=np.int64)
    v_e = graph.edges[:, 1] if M > 0 else np.empty(0, dtype=np.int64)
    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=N).tolist()

    def _sweep(n_sw):
        samples = np.empty((n_sw, N), dtype=np.float64)
        for sw in range(n_sw):
            idxs = rng.integers(0, N, size=N)
            accs = rng.random(N)
            for k in range(N):
                i = int(idxs[k])
                h = 0.0
                for nb, e_idx in adj_idx[i]:
                    h += W[e_idx] * spins[nb]
                arg = -2.0 * beta * h
                p_up = 0.0 if arg > 50.0 else (1.0 if arg < -50.0 else 1.0 / (1.0 + math.exp(arg)))
                spins[i] = 1 if accs[k] < p_up else -1
            samples[sw] = spins
        return samples

    if burnin_sweeps > 0:
        _sweep(int(burnin_sweeps))

    dtau = float(eta) * float(sweeps_per_step)
    n_steps = max(1, int(round(tau_max / dtau)))
    rec_every = max(1, n_steps // 200) if record_every is None else int(record_every)
    hist_tau, hist_W = [0.0], [W.copy()]

    for step in range(1, n_steps + 1):
        S_sam = _sweep(int(sweeps_per_step))
        if M > 0:
            H_s = S_sam @ W_mat
            X_mean = np.mean(S_sam[:, u_e] * S_sam[:, v_e], axis=0)
            Q_mean = np.mean(H_s * H_s, axis=0)
            Eu_mean = np.mean((H_s[:, u_e] - S_sam[:, v_e] * W[None, :]) ** 2, axis=0)
            Ev_mean = np.mean((H_s[:, v_e] - S_sam[:, u_e] * W[None, :]) ** 2, axis=0)

            D0 = 0.5 * (Eu_mean + Ev_mean)
            D1 = 0.5 * (Q_mean[u_e] + Q_mean[v_e])
            Dk = (1.0 - kappa) * D0 + kappa * D1
            g = X_mean - gamma * Dk - alpha_self * (W * W) + mu

            W[act_mask] = np.clip(
                W[act_mask] * np.exp(np.clip(dtau * g[act_mask], -5.0, 5.0)),
                1e-30, w_blowup,
            )
            W[~act_mask] = 0.0
            W_mat[u_e, v_e] = W
            W_mat[v_e, u_e] = W

        if step % rec_every == 0 or step == n_steps:
            hist_tau.append(step * dtau)
            hist_W.append(W.copy())

    return {
        "tau": np.array(hist_tau, dtype=float),
        "W": np.array(hist_W, dtype=float),
        "W_final": W,
        "dtau": dtau,
        "eta": float(eta),
        "sweeps_per_step": int(sweeps_per_step),
    }


def run_continuous_pdmp_matching_face(graph, W0, active_mask, eta=0.01,
                                      tau_max=8.0, beta=1.0, gamma=1.0,
                                      mu=0.1, kappa=0.8, alpha_self=1.2,
                                      burnin_t=40.0, w_blowup=25.0,
                                      seed=42, tau_eval=None):
    """
    Exact continuous-time event-driven (Gillespie) PDMP simulator on F_M :
      - Total Poisson spin-resampling rate on m = |M| disjoint dimers is 2*m.
      - Between consecutive spin jumps, d(W_e^2)/dtau = 2 W_e^2 (a_e - c W_e^2)
        with a_e = X_e + mu is integrated analytically in closed form.
    """
    M = graph.M
    W0 = np.asarray(W0, dtype=float)
    act_mask = np.asarray(active_mask, dtype=bool)
    if not classify_matching(graph, act_mask)["is_matching"]:
        raise ValueError("active_mask must define a valid matching.")
    act_idx = np.where(act_mask)[0]
    m = len(act_idx)
    if m == 0 or np.any(W0[act_idx] <= 0.0):
        raise ValueError("Matching face requires nonempty matching with W0[active_mask] > 0.")

    c = float(gamma * kappa + alpha_self)
    if c <= 0.0:
        raise ValueError("Exact logistic integration on F_M requires c = gamma*kappa + alpha_self > 0.")
    if float(eta) <= 0.0 or float(beta) <= 0.0:
        raise ValueError("eta and beta must be strictly positive.")

    tau_grid = np.linspace(0.0, float(tau_max), 201) if tau_eval is None else np.asarray(tau_eval, dtype=float)
    if tau_grid.ndim != 1 or len(tau_grid) == 0 or tau_grid[0] < 0.0 or np.any(np.diff(tau_grid) < 0.0):
        raise ValueError("tau_eval must be a non-empty, non-decreasing 1D array with tau_eval[0] >= 0.")

    n_grid = len(tau_grid)
    W_out = np.zeros((n_grid, M), dtype=float)

    rng = np.random.default_rng(seed)
    W_act0 = W0[act_idx].copy()
    z = [float(w * w) for w in W_act0]
    X = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(m)]

    if burnin_t > 0.0:
        t_b = 0.0
        scale_b = 1.0 / (2.0 * m)
        p_up0 = [1.0 / (1.0 + math.exp(-2.0 * beta * float(w))) for w in W_act0]
        while True:
            t_b += float(rng.exponential(scale_b))
            if t_b >= burnin_t:
                break
            k = int(rng.integers(0, m))
            X[k] = 1.0 if rng.random() < p_up0[k] else -1.0

    z_cap = float(w_blowup * w_blowup)

    def _advance_z(z_cur, X_cur, dtau):
        if dtau <= 0.0:
            return z_cur[:]
        z_next = [0.0] * m
        two_c_dt = 2.0 * c * dtau
        for k in range(m):
            dt_x = 2.0 * (X_cur[k] + mu) * dtau
            zk = z_cur[k]
            if dt_x >= 0.0:
                e_neg = math.exp(-dt_x)
                phi1_neg = (-math.expm1(-dt_x) / dt_x) if dt_x > 1e-7 else (
                    1.0 - 0.5 * dt_x + (dt_x * dt_x) / 6.0 - (dt_x ** 3) / 24.0
                )
                zk_new = zk / (e_neg + two_c_dt * zk * phi1_neg)
            else:
                e_pos = math.exp(dt_x)
                phi1_pos = (math.expm1(dt_x) / dt_x) if dt_x < -1e-7 else (
                    1.0 + 0.5 * dt_x + (dt_x * dt_x) / 6.0 + (dt_x ** 3) / 24.0
                )
                zk_new = (zk * e_pos) / (1.0 + two_c_dt * zk * phi1_pos)
            if zk_new < 1e-60:
                zk_new = 1e-60
            elif zk_new > z_cap:
                zk_new = z_cap
            z_next[k] = zk_new
        return z_next

    rec_idx = 0
    while rec_idx < n_grid and tau_grid[rec_idx] <= 0.0:
        for k in range(m):
            W_out[rec_idx, act_idx[k]] = math.sqrt(z[k])
        rec_idx += 1

    tau = 0.0
    scale_tau = float(eta) / (2.0 * m)
    while rec_idx < n_grid:
        dtau = float(rng.exponential(scale_tau))
        tau_next = tau + dtau
        while rec_idx < n_grid and tau_grid[rec_idx] <= tau_next:
            z_rec = _advance_z(z, X, float(tau_grid[rec_idx] - tau))
            for k in range(m):
                W_out[rec_idx, act_idx[k]] = math.sqrt(z_rec[k])
            rec_idx += 1
        if rec_idx >= n_grid:
            break
        z = _advance_z(z, X, dtau)
        tau = tau_next
        k = int(rng.integers(0, m))
        wk = math.sqrt(z[k])
        p_up = 1.0 / (1.0 + math.exp(-2.0 * beta * wk))
        X[k] = 1.0 if rng.random() < p_up else -1.0

    return {
        "tau": tau_grid,
        "W": W_out,
        "W_final": W_out[-1].copy(),
        "eta": float(eta),
        "continuous_time": True,
    }
