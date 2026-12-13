"""
core/exact.py
-------------------
Exact 2^N Boltzmann enumeration, analytical charge derivatives and full-model
Jacobian, boundary spectral decoupling & KKT certification, and exact O(2^r)
cycle-coset Gibbs solver.
"""

import numpy as np
from core.graphs import fundamental_cycle_basis


def exact_observables(graph, W, beta=1.0, gamma=1.0, mu=0.0,
                      kappa=0.0, alpha_self=0.0):
    """Exact Boltzmann enumeration over all 2^N spin configurations (N <= 16)."""
    N, M = graph.N, graph.M
    if N > 16:
        raise ValueError(f"N={N} exceeds 2^N exact enumeration limit (16).")
    W = np.asarray(W, dtype=float)
    W_mat = graph.weight_matrix(W)

    states = np.arange(1 << N, dtype=np.uint32)[:, None]
    bits = (states >> np.arange(N, dtype=np.uint32)) & 1
    spins = (2 * bits.astype(np.int8) - 1)
    spins_f = spins.astype(np.float64)

    if M > 0:
        u, v = graph.edges[:, 0], graph.edges[:, 1]
        sigma = spins_f[:, u] * spins_f[:, v]
        exponent = beta * (sigma @ W)
    else:
        sigma = np.empty((1 << N, 0), dtype=np.float64)
        exponent = np.zeros(1 << N, dtype=np.float64)

    m_max = float(np.max(exponent))
    w_raw = np.exp(exponent - m_max)
    sum_w = float(np.sum(w_raw))
    logZ = float(np.log(sum_w) + m_max)
    Z = float(np.exp(logZ)) if logZ < 700.0 else np.inf
    probs = w_raw / sum_w

    m = probs @ spins_f
    G = (spins_f.T * probs) @ spins_f
    H_local = spins_f @ W_mat
    Q = probs @ (H_local * H_local)

    if M > 0:
        u, v = graph.edges[:, 0], graph.edges[:, 1]
        C = G[u, v].copy()
        h_cav_u = H_local[:, u] - spins_f[:, v] * W[None, :]
        h_cav_v = H_local[:, v] - spins_f[:, u] * W[None, :]
        E_cav_u = probs @ (h_cav_u * h_cav_u)
        E_cav_v = probs @ (h_cav_v * h_cav_v)
        E_cav = np.column_stack([E_cav_u, E_cav_v])

        D0 = 0.5 * (E_cav_u + E_cav_v)
        D1 = 0.5 * (Q[u] + Q[v])
        D_kappa = (1.0 - kappa) * D0 + kappa * D1

        g = C - gamma * D_kappa - alpha_self * (W * W) + mu
        F = W * g
        E_sig = (sigma.T * probs) @ sigma
        R = beta * (E_sig - np.outer(C, C))
    else:
        C = np.array([], dtype=float)
        E_cav = np.empty((0, 2), dtype=float)
        D0 = D1 = D_kappa = g = F = np.array([], dtype=float)
        R = np.empty((0, 0), dtype=float)

    return {
        "logZ": logZ, "Z": Z, "free_energy": float(-logZ / beta),
        "probs": probs, "spins": spins, "m": m,
        "G": G, "C": C, "Q": Q, "E_cav": E_cav,
        "D0": D0, "D1": D1, "D_kappa": D_kappa,
        "g": g, "F": F, "R": R,
    }


def exact_charge_and_jacobian(graph, W, beta=1.0, gamma=1.0, mu=0.0,
                              kappa=0.0, alpha_self=0.0):
    """Exact analytical charge derivatives and full-model Jacobian."""
    N, M = graph.N, graph.M
    W = np.asarray(W, dtype=float)
    obs = exact_observables(graph, W, beta=beta, gamma=gamma, mu=mu,
                            kappa=kappa, alpha_self=alpha_self)
    if M == 0:
        empty = np.empty((0, 0), dtype=float)
        return {
            **obs, "dQ": np.empty((N, 0), dtype=float), "D0_jac": empty,
            "D1_jac": empty, "D_jac": empty, "A": empty, "J": empty,
            "S_stab": empty, "S_uniq": empty,
        }

    probs = obs["probs"]
    spins_f = obs["spins"].astype(np.float64)
    H_local = spins_f @ graph.weight_matrix(W)
    u, v = graph.edges[:, 0], graph.edges[:, 1]
    sig_c = (spins_f[:, u] * spins_f[:, v]) - obs["C"][None, :]

    H2_c = (H_local * H_local) - obs["Q"][None, :]
    dQ = beta * ((H2_c.T * probs) @ sig_c)
    for f in range(M):
        uf, vf = int(u[f]), int(v[f])
        dQ[uf, f] += 2.0 * float(probs @ (H_local[:, uf] * spins_f[:, vf]))
        dQ[vf, f] += 2.0 * float(probs @ (H_local[:, vf] * spins_f[:, uf]))

    h_cav_u = H_local[:, u] - spins_f[:, v] * W[None, :]
    h_cav_v = H_local[:, v] - spins_f[:, u] * W[None, :]
    dE_u = beta * (((h_cav_u * h_cav_u - obs["E_cav"][None, :, 0]).T * probs) @ sig_c)
    dE_v = beta * (((h_cav_v * h_cav_v - obs["E_cav"][None, :, 1]).T * probs) @ sig_c)

    for e in range(M):
        ue, ve = int(u[e]), int(v[e])
        for nb, f in graph.adj[ue]:
            if f != e:
                dE_u[e, f] += 2.0 * float(probs @ (h_cav_u[:, e] * spins_f[:, nb]))
        for nb, f in graph.adj[ve]:
            if f != e:
                dE_v[e, f] += 2.0 * float(probs @ (h_cav_v[:, e] * spins_f[:, nb]))

    D0_jac = 0.5 * (dE_u + dE_v)
    D1_jac = 0.5 * (dQ[u, :] + dQ[v, :])
    D_jac = (1.0 - kappa) * D0_jac + kappa * D1_jac

    A = obs["R"] - gamma * D_jac - np.diag(2.0 * alpha_self * W)
    J = np.diag(obs["g"]) + W[:, None] * A

    Dw_half = np.sqrt(np.maximum(W, 0.0))
    S_stab = (Dw_half[:, None] * (0.5 * (A + A.T))) * Dw_half[None, :]
    S_uniq = -0.5 * (A + A.T)

    return {
        **obs, "dQ": dQ, "D0_jac": D0_jac, "D1_jac": D1_jac, "D_jac": D_jac,
        "A": A, "J": J, "S_stab": S_stab, "S_uniq": S_uniq,
    }


def exact_jacobian_fd(graph, W, beta=1.0, gamma=1.0, mu=0.0,
                      kappa=0.0, alpha_self=0.0, h=1e-6):
    """
    Finite-difference Jacobian dF_e/dW_f: central difference for W[f] >= h,
    and 2nd-order forward difference (-3F(W)+4F(W+h)-F(W+2h))/(2h) on boundary W[f] < h.
    """
    W = np.asarray(W, dtype=float)
    M = graph.M
    J = np.zeros((M, M), dtype=float)
    F0 = None
    for f in range(M):
        if W[f] >= h:
            Wp = W.copy(); Wp[f] += h
            Wm = W.copy(); Wm[f] -= h
            Fp = exact_observables(graph, Wp, beta=beta, gamma=gamma, mu=mu,
                                   kappa=kappa, alpha_self=alpha_self)["F"]
            Fm = exact_observables(graph, Wm, beta=beta, gamma=gamma, mu=mu,
                                   kappa=kappa, alpha_self=alpha_self)["F"]
            J[:, f] = (Fp - Fm) / (2.0 * h)
        else:
            if F0 is None:
                F0 = exact_observables(graph, W, beta=beta, gamma=gamma, mu=mu,
                                       kappa=kappa, alpha_self=alpha_self)["F"]
            W1 = W.copy(); W1[f] += h
            W2 = W.copy(); W2[f] += 2.0 * h
            F1 = exact_observables(graph, W1, beta=beta, gamma=gamma, mu=mu,
                                   kappa=kappa, alpha_self=alpha_self)["F"]
            F2 = exact_observables(graph, W2, beta=beta, gamma=gamma, mu=mu,
                                   kappa=kappa, alpha_self=alpha_self)["F"]
            J[:, f] = (-3.0 * F0 + 4.0 * F1 - F2) / (2.0 * h)
    return J


def exact_edge_deletion_lambda(graph, W, e_idx, beta=1.0, gamma=1.0, mu=0.0):
    W = np.asarray(W, dtype=float)
    u, v = int(graph.edges[e_idx, 0]), int(graph.edges[e_idx, 1])
    G_del, keep_mask = graph.remove_edge(e_idx)
    obs_del = exact_observables(G_del, W[keep_mask], beta=beta, gamma=gamma, mu=mu, kappa=0.0)
    C_del = float(obs_del["G"][u, v])
    D_del = float(0.5 * (obs_del["Q"][u] + obs_del["Q"][v]))
    return C_del - gamma * D_del + mu, C_del, D_del


def spectral_decoupling_check(W, g, J, active_thresh=0.0):
    """
    Verify boundary spectral decoupling (Sec. 6.3) at arbitrary W >= 0:
      sigma(J(W)) == sigma(J_AA(W)) U {g_e(W) : e not in A}.
    """
    W = np.asarray(W, dtype=float)
    g = np.asarray(g, dtype=float)
    J = np.asarray(J, dtype=float)
    act = W > active_thresh
    inact = ~act
    if len(W) == 0:
        return {"max_row_err": 0.0, "max_spec_err": 0.0}

    row_err = 0.0
    if np.any(inact):
        J_inact = J[inact, :]
        expected = np.diag(g)[inact, :]
        row_err = float(np.max(np.abs(J_inact - expected)))

    eigs_full = np.linalg.eigvals(J)
    parts = []
    if np.any(act):
        parts.append(np.linalg.eigvals(J[np.ix_(act, act)]))
    if np.any(inact):
        parts.append(g[inact].astype(np.complex128))
    eigs_dec = np.concatenate(parts) if parts else np.empty(0, dtype=np.complex128)
    spec_err = float(np.max(np.abs(np.sort_complex(eigs_full) - np.sort_complex(eigs_dec))))
    return {"max_row_err": row_err, "max_spec_err": spec_err}


def certify_equilibrium_kkt(W, g, J, active_thresh=1e-7, tol_g=1e-8,
                            tol_boundary=-1e-9, tol_eig=-1e-9):
    """Exact KKT & Hurwitz stability certificate."""
    W = np.asarray(W, dtype=float)
    g = np.asarray(g, dtype=float)
    J = np.asarray(J, dtype=float)
    act = W > active_thresh
    inact = ~act

    max_g_act = float(np.max(np.abs(g[act]))) if np.any(act) else 0.0
    max_g_inact = float(np.max(g[inact])) if np.any(inact) else -np.inf
    if np.any(act):
        eigs_act = np.linalg.eigvals(J[np.ix_(act, act)])
        max_re_eig = float(np.max(eigs_act.real))
    else:
        max_re_eig = -np.inf

    eq_ok = max_g_act < tol_g
    bnd_ok = (not np.any(inact)) or (max_g_inact < tol_boundary)
    hurwitz_ok = (not np.any(act)) or (max_re_eig < tol_eig)
    return {
        "certified_stable": bool(eq_ok and bnd_ok and hurwitz_ok),
        "eq_ok": bool(eq_ok),
        "boundary_ok": bool(bnd_ok),
        "hurwitz_ok": bool(hurwitz_ok),
        "n_active": int(np.sum(act)),
        "max_g_active": max_g_act,
        "max_g_inactive": max_g_inact,
        "max_re_eig_active": max_re_eig,
    }


class FastExactGibbsEvaluator:
    """Precomputed vectorized 2^N evaluator returning only g(W) for fast basin scans."""

    def __init__(self, graph, beta=1.0, gamma=1.0, mu=0.0, kappa=0.0, alpha_self=0.0):
        N, M = graph.N, graph.M
        if N > 14:
            raise ValueError(f"N={N} exceeds FastExactGibbsEvaluator limit (14).")
        self.N, self.M = N, M
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.mu = float(mu)
        self.kappa = float(kappa)
        self.alpha_self = float(alpha_self)

        states = np.arange(1 << N, dtype=np.uint32)[:, None]
        bits = (states >> np.arange(N, dtype=np.uint32)) & 1
        self.spins_f = 2.0 * bits.astype(np.float64) - 1.0
        if M > 0:
            self.u = graph.edges[:, 0]
            self.v = graph.edges[:, 1]
            self.sigma = self.spins_f[:, self.u] * self.spins_f[:, self.v]
        else:
            self.u = np.array([], dtype=np.int64)
            self.v = np.array([], dtype=np.int64)
            self.sigma = np.empty((1 << N, 0), dtype=np.float64)

    def g(self, W):
        if self.M == 0:
            return np.array([], dtype=float)
        W = np.asarray(W, dtype=float)
        exponent = self.beta * (self.sigma @ W)
        m_max = float(np.max(exponent))
        w_raw = np.exp(exponent - m_max)
        probs = w_raw / float(np.sum(w_raw))

        C = probs @ self.sigma
        W_mat = np.zeros((self.N, self.N), dtype=float)
        W_mat[self.u, self.v] = W
        W_mat[self.v, self.u] = W
        H_local = self.spins_f @ W_mat
        Q = probs @ (H_local * H_local)

        h_cu = H_local[:, self.u] - self.spins_f[:, self.v] * W[None, :]
        h_cv = H_local[:, self.v] - self.spins_f[:, self.u] * W[None, :]
        D0 = 0.5 * (probs @ (h_cu * h_cu) + probs @ (h_cv * h_cv))
        D1 = 0.5 * (Q[self.u] + Q[self.v])
        D_k = (1.0 - self.kappa) * D0 + self.kappa * D1
        return C - self.gamma * D_k - self.alpha_self * (W * W) + self.mu


class CycleCosetSolver:
    """
    Exact O(2^r) cycle-coset Gibbs solver (r = M - N + c(G)),
    handling W_e = 0 and tiny t_e without division by zero.
    """

    def __init__(self, graph, max_rank=16):
        self.graph = graph
        basis, rank = fundamental_cycle_basis(graph)
        if rank > max_rank:
            raise ValueError(f"Cycle rank r={rank} exceeds max_rank={max_rank}.")
        self.rank = rank
        self.n_states = 1 << rank
        if rank > 0:
            states = np.arange(self.n_states, dtype=np.uint32)[:, None]
            bits = ((states >> np.arange(rank, dtype=np.uint32)) & 1).astype(np.int64)
            self.F_masks = ((bits @ basis.astype(np.int64)) & 1).astype(bool)
        else:
            self.F_masks = np.zeros((1, graph.M), dtype=bool)

        pairs = {}
        for i in range(graph.N):
            inc = graph.adj[i]
            for a in range(len(inc)):
                m, e1 = inc[a]
                for b in range(a + 1, len(inc)):
                    l, e2 = inc[b]
                    key = (m, l) if m < l else (l, m)
                    if key not in pairs:
                        pairs[key] = (e1, e2)
        self.two_hop_pairs = pairs

    def _coset_sum(self, p_edges, t, prod_pos, zero_count, is_zero):
        for e in p_edges:
            if (not is_zero[e]) and (t[e] <= 1e-12):
                m_xor = self.F_masks.copy()
                m_xor[:, p_edges] ^= True
                vals = np.where(m_xor, t[None, :], 1.0)
                return float(np.sum(np.prod(vals, axis=1)))

        zc = zero_count.copy()
        mult = np.ones_like(prod_pos)
        for e in p_edges:
            in_F = self.F_masks[:, e]
            if is_zero[e]:
                zc += np.where(in_F, -1, 1)
            else:
                mult *= np.where(in_F, 1.0 / t[e], t[e])
        valid = (zc == 0)
        return float(np.sum(prod_pos[valid] * mult[valid]))

    def observables(self, W, beta=1.0, gamma=1.0, mu=0.0,
                    kappa=0.0, alpha_self=0.0):
        G_gr = self.graph
        N, M = G_gr.N, G_gr.M
        W = np.asarray(W, dtype=float)
        if W.shape != (M,):
            raise ValueError(f"W must have shape ({M},), got {W.shape}")
        if not np.all(np.isfinite(W)) or np.any(W < 0.0):
            raise ValueError("Weights must be finite and non-negative.")
        if M == 0:
            return {
                "logZ": float(N * np.log(2.0)), "Xi": 1.0,
                "C": np.array([], dtype=float), "Q": np.zeros(N, dtype=float),
                "E_cav": np.empty((0, 2), dtype=float),
                "D0": np.array([], dtype=float), "D1": np.array([], dtype=float),
                "D_kappa": np.array([], dtype=float),
                "g": np.array([], dtype=float), "F": np.array([], dtype=float),
            }

        bW = beta * W
        t = np.tanh(bW)
        is_zero = (t == 0.0)

        if np.any(is_zero):
            zero_count = np.sum(self.F_masks[:, is_zero], axis=1, dtype=np.int64)
        else:
            zero_count = np.zeros(self.n_states, dtype=np.int64)

        pos_idx = ~is_zero
        if np.any(pos_idx):
            t_pos = t[pos_idx]
            vals_pos = np.where(self.F_masks[:, pos_idx], t_pos[None, :], 1.0)
            prod_pos = np.prod(vals_pos, axis=1)
        else:
            prod_pos = np.ones(self.n_states, dtype=float)

        Xi = float(np.sum(prod_pos[zero_count == 0]))
        logZ = float(N * np.log(2.0) + np.sum(np.logaddexp(bW, -bW) - np.log(2.0)) + np.log(Xi))

        C = np.empty(M, dtype=float)
        for e in range(M):
            C[e] = self._coset_sum([e], t, prod_pos, zero_count, is_zero) / Xi

        G2hop = {}
        for key, (e1, e2) in self.two_hop_pairs.items():
            G2hop[key] = self._coset_sum([e1, e2], t, prod_pos, zero_count, is_zero) / Xi

        Q = np.zeros(N, dtype=float)
        for i in range(N):
            inc = G_gr.adj[i]
            s_val = sum(W[e] * W[e] for _, e in inc)
            for a in range(len(inc)):
                m, em = inc[a]
                for b in range(a + 1, len(inc)):
                    l, el = inc[b]
                    key = (m, l) if m < l else (l, m)
                    s_val += 2.0 * W[em] * W[el] * G2hop[key]
            Q[i] = s_val

        u_edges, v_edges = G_gr.edges[:, 0], G_gr.edges[:, 1]
        E_cav_u = np.empty(M, dtype=float)
        E_cav_v = np.empty(M, dtype=float)
        for e in range(M):
            for arr, center, excl in (
                (E_cav_u, int(u_edges[e]), int(v_edges[e])),
                (E_cav_v, int(v_edges[e]), int(u_edges[e])),
            ):
                inc = [(nb, idx) for nb, idx in G_gr.adj[center] if nb != excl]
                s_val = sum(W[idx] * W[idx] for _, idx in inc)
                for a in range(len(inc)):
                    m, em = inc[a]
                    for b in range(a + 1, len(inc)):
                        l, el = inc[b]
                        key = (m, l) if m < l else (l, m)
                        s_val += 2.0 * W[em] * W[el] * G2hop[key]
                arr[e] = s_val

        E_cav = np.column_stack([E_cav_u, E_cav_v])
        D0 = 0.5 * (E_cav_u + E_cav_v)
        D1 = 0.5 * (Q[u_edges] + Q[v_edges])
        D_kappa = (1.0 - kappa) * D0 + kappa * D1
        g = C - gamma * D_kappa - alpha_self * (W * W) + mu

        return {
            "logZ": logZ, "Xi": Xi, "C": C, "Q": Q, "E_cav": E_cav,
            "D0": D0, "D1": D1, "D_kappa": D_kappa, "g": g, "F": W * g,
        }
