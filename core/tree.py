"""
core/tree.py
------------------
Closed-form forest/tree observables, analytical Z-matrix Jacobian,
kappa=1 diagonal similarity, Kolmogorov cycle-balance audit,
reduced gradient flow L(z) / Bauer-Fike M', and path-forest
Lyapunov functional L_path.
"""

import math
import numpy as np
from scipy.integrate import quad


def tree_observables(graph, W, beta=1.0, gamma=1.0, mu=0.0,
                     kappa=0.0, alpha_self=0.0, compute_G=False):
    if not graph.is_forest():
        raise ValueError("tree_observables requires a forest/tree.")
    N, M = graph.N, graph.M
    W = np.asarray(W, dtype=float)
    if W.shape != (M,) or np.any(W < 0.0) or not np.all(np.isfinite(W)):
        raise ValueError("Weights must be finite, non-negative, and have shape (M,).")
    c_comp = graph.num_components()

    if M > 0:
        bW = beta * W
        theta = np.tanh(bW)
        sech2 = 1.0 - theta * theta
        p = W * theta
        v = (W * W) * sech2
        logZ = c_comp * np.log(2.0) + float(np.sum(np.logaddexp(bW, -bW)))
    else:
        theta = p = v = np.array([], dtype=float)
        logZ = c_comp * np.log(2.0)

    A = np.zeros(N, dtype=float)
    V = np.zeros(N, dtype=float)
    if M > 0:
        u, v_node = graph.edges[:, 0], graph.edges[:, 1]
        np.add.at(A, u, p)
        np.add.at(A, v_node, p)
        np.add.at(V, u, v)
        np.add.at(V, v_node, v)
    Q = A * A + V

    if M > 0:
        u, v_node = graph.edges[:, 0], graph.edges[:, 1]
        S_u = A[u] - p
        R_u = np.maximum(V[u] - v, 0.0)
        S_v = A[v_node] - p
        R_v = np.maximum(V[v_node] - v, 0.0)
        E_cav = np.column_stack([S_u * S_u + R_u, S_v * S_v + R_v])
        D0 = 0.5 * (E_cav[:, 0] + E_cav[:, 1])
        Delta = W * W + p * (S_u + S_v)
        D1 = D0 + Delta
        D_kappa = D0 + kappa * Delta
        g = theta - gamma * D_kappa - alpha_self * (W * W) + mu
        F = W * g
    else:
        E_cav = np.empty((0, 2), dtype=float)
        D0 = D1 = D_kappa = Delta = g = F = S_u = S_v = np.array([], dtype=float)

    out = {
        "logZ": logZ, "C": theta.copy(), "Q": Q, "E_cav": E_cav,
        "D0": D0, "D1": D1, "D_kappa": D_kappa, "Delta": Delta,
        "A": A, "V": V, "p": p, "v": v, "S_u": S_u, "S_v": S_v,
        "g": g, "F": F,
    }
    if compute_G:
        G = np.eye(N, dtype=float)
        for a in range(N):
            for b in range(a + 1, N):
                path = graph.path_edges(a, b)
                val = 0.0 if path is None else float(np.prod(theta[path]))
                G[a, b] = G[b, a] = val
        out["G"] = G
    return out


def tree_jacobian(graph, W, beta=1.0, gamma=1.0, mu=0.0,
                  kappa=0.0, alpha_self=0.0):
    obs = tree_observables(graph, W, beta=beta, gamma=gamma, mu=mu,
                           kappa=kappa, alpha_self=alpha_self)
    M = graph.M
    if M == 0:
        return np.empty((0, 0), dtype=float)

    W = np.asarray(W, dtype=float)
    bW = beta * W
    t = np.tanh(bW)
    sech2 = 1.0 - t * t
    p, S_u, S_v, g = obs["p"], obs["S_u"], obs["S_v"], obs["g"]
    r = t + bW * sech2
    u_deriv = 2.0 * W * sech2 * (1.0 - bW * t)

    J = np.zeros((M, M), dtype=float)
    for e in range(M):
        i, j = int(graph.edges[e, 0]), int(graph.edges[e, 1])
        dD_row = np.zeros(M, dtype=float)
        for _, f in graph.adj[i]:
            if f != e:
                dD_row[f] += S_u[e] * r[f] + 0.5 * u_deriv[f] + kappa * p[e] * r[f]
        for _, f in graph.adj[j]:
            if f != e:
                dD_row[f] += S_v[e] * r[f] + 0.5 * u_deriv[f] + kappa * p[e] * r[f]
        dD_row[e] += kappa * (2.0 * W[e] + r[e] * (S_u[e] + S_v[e]))
        J[e, :] = -W[e] * gamma * dD_row
        J[e, e] += g[e] + W[e] * (beta * sech2[e] - 2.0 * alpha_self * W[e])
    return J


def kappa1_tree_diagonal_similarity(graph, W, beta=1.0, gamma=1.0, mu=0.0,
                                    alpha_self=0.0, active_thresh=1e-12):
    """Positive diagonal similarity D on active tree edges at kappa=1."""
    W = np.asarray(W, dtype=float)
    obs = tree_observables(graph, W, beta=beta, gamma=gamma, mu=mu,
                           kappa=1.0, alpha_self=alpha_self)
    J = tree_jacobian(graph, W, beta=beta, gamma=gamma, mu=mu,
                      kappa=1.0, alpha_self=alpha_self)
    act_idx = np.where(W > active_thresh)[0]
    if len(act_idx) == 0:
        return np.array([], dtype=float), np.empty((0, 0), dtype=float), 0.0

    bW = beta * W
    t = np.tanh(bW)
    sech2 = 1.0 - t * t
    r = t + bW * sech2
    u_d = 2.0 * W * sech2 * (1.0 - bW * t)
    T_node = obs["A"]

    c_node = np.ones(graph.N, dtype=float)
    visited = [False] * graph.N
    act_set = set(act_idx.tolist())
    for root_v in range(graph.N):
        if visited[root_v]:
            continue
        visited[root_v] = True
        queue, head = [root_v], 0
        while head < len(queue):
            i = queue[head]
            head += 1
            for j, e_idx in graph.adj[i]:
                if e_idx in act_set and not visited[j]:
                    A_ei = T_node[i] * r[e_idx] + 0.5 * u_d[e_idx]
                    A_ej = T_node[j] * r[e_idx] + 0.5 * u_d[e_idx]
                    c_node[j] = c_node[i] * (A_ej / A_ei)
                    visited[j] = True
                    queue.append(j)

    d_act = np.empty(len(act_idx), dtype=float)
    for k, e_idx in enumerate(act_idx):
        i = int(graph.edges[e_idx, 0])
        A_ei = T_node[i] * r[e_idx] + 0.5 * u_d[e_idx]
        d_act[k] = np.sqrt(c_node[i] * W[e_idx] / A_ei)

    J_act = J[np.ix_(act_idx, act_idx)]
    J_sym = (J_act / d_act[:, None]) * d_act[None, :]
    sym_err = float(np.max(np.abs(J_sym - J_sym.T)))
    return d_act, J_sym, sym_err


def vertex_triangle_cycle_balance(J, e1, e2, e3):
    """Kolmogorov cycle product (J_{21}J_{32}J_{13}) / (J_{12}J_{23}J_{31}) - 1."""
    num = J[e2, e1] * J[e3, e2] * J[e1, e3]
    den = J[e1, e2] * J[e2, e3] * J[e3, e1]
    if abs(den) < 1e-30:
        return np.nan
    return float(num / den - 1.0)


def _int_u_tanh_bu(w, beta=1.0):
    """Exact integral 2 * int_0^w u * tanh(beta * u) du = int_0^{w^2} tanh(beta * sqrt(s)) ds."""
    if w <= 0.0:
        return 0.0
    val, _ = quad(lambda u: u * math.tanh(beta * u), 0.0, float(w), epsabs=1e-13, epsrel=1e-13)
    return 2.0 * float(val)


def reduced_flow_observables(graph, W, gamma=1.0, mu=0.0, kappa=0.0,
                             alpha_self=0.0, active_thresh=1e-8,
                             compute_potential=True):
    """
    Reduced gradient flow quantities at beta = 1:
      - G_red: gradient drift G_e = tanh(W_e) + mu - c z_e - (gamma/2) sum_{f~e} z_f
      - L_red, L_vertex: exact scalar potential L(z) and vertex-energy form
      - H_act: Hessian on active edges W > active_thresh
      - eps, M_prime, nu, Lambda_eigs (exact on forests; g_tree = G_red - gamma*eps)
    """
    M = graph.M
    W = np.asarray(W, dtype=float)
    if W.shape != (M,) or np.any(W < 0.0) or not np.all(np.isfinite(W)):
        raise ValueError("Weights must be finite, non-negative, and have shape (M,).")

    c = gamma * kappa + alpha_self
    alpha_p = c - gamma
    if M == 0:
        empty = np.empty((0, 0), dtype=float)
        return {
            "G_red": np.array([], dtype=float),
            "L_red": 0.0, "L_vertex": 0.0,
            "Z_v": np.zeros(graph.N, dtype=float),
            "H_act": empty, "Lambda_eigs": np.array([], dtype=float),
            "eps": np.array([], dtype=float), "M_prime": empty, "nu": 0.0,
        }

    z = W * W
    B_inc = graph.incidence_matrix()
    Z_v = B_inc @ z
    sum_adj_z = (B_inc.T @ Z_v) - 2.0 * z
    G_red = np.tanh(W) + mu - c * z - 0.5 * gamma * sum_adj_z

    if compute_potential:
        int_h = np.array([_int_u_tanh_bu(float(w), beta=1.0) for w in W], dtype=float)
        A_L = graph.line_graph_adjacency()
        pair_term = 0.25 * gamma * float(z @ A_L @ z)
        L_red = float(-np.sum(int_h + mu * z - 0.5 * c * (z * z)) + pair_term)
        L_vertex = float(-np.sum(int_h + mu * z - 0.5 * alpha_p * (z * z)) + 0.25 * gamma * float(np.sum(Z_v * Z_v)))
    else:
        A_L = graph.line_graph_adjacency()
        L_red = L_vertex = np.nan

    act = W > active_thresh
    if np.any(act):
        W_a = W[act]
        sech2_a = 1.0 - np.tanh(W_a) ** 2
        h_prime_a = sech2_a / (2.0 * W_a)
        H_act = np.diag(c - h_prime_a) + 0.5 * gamma * A_L[np.ix_(act, act)]
        Z_half = np.diag(W_a)
        sym_mat = 2.0 * (Z_half @ H_act @ Z_half)
        sym_mat = 0.5 * (sym_mat + sym_mat.T)
        Lambda_eigs = np.linalg.eigvalsh(sym_mat)
    else:
        H_act = np.empty((0, 0), dtype=float)
        Lambda_eigs = np.array([], dtype=float)

    d_max = graph.max_degree
    w_bar = float(np.max(W))
    nu = float(4.0 * gamma * d_max * max(d_max - 1, 0) * (w_bar ** 4))

    eps = np.full(M, np.nan, dtype=float)
    M_prime = np.full((M, M), np.nan, dtype=float)
    if graph.is_forest():
        t = np.tanh(W)
        sech2 = 1.0 - t * t
        p = W * t
        r = t + W * sech2
        A_node = np.zeros(graph.N, dtype=float)
        u_ed, v_ed = graph.edges[:, 0], graph.edges[:, 1]
        np.add.at(A_node, u_ed, p)
        np.add.at(A_node, v_ed, p)
        Su = A_node[u_ed] - p
        Sv = A_node[v_ed] - p

        sum_p2_node = np.zeros(graph.N, dtype=float)
        np.add.at(sum_p2_node, u_ed, p * p)
        np.add.at(sum_p2_node, v_ed, p * p)
        P_u = np.maximum(Su * Su - (sum_p2_node[u_ed] - p * p), 0.0)
        P_v = np.maximum(Sv * Sv - (sum_p2_node[v_ed] - p * p), 0.0)
        eps = 0.5 * (P_u + P_v) + kappa * p * (Su + Sv)

        M_prime = np.zeros((M, M), dtype=float)
        for e in range(M):
            i, j = int(u_ed[e]), int(v_ed[e])
            M_prime[e, e] = kappa * W[e] * r[e] * (Su[e] + Sv[e])
            for _, f in graph.adj[i]:
                if f != e:
                    M_prime[e, f] = W[e] * r[f] * ((Su[e] - p[f]) + kappa * p[e])
            for _, f in graph.adj[j]:
                if f != e:
                    M_prime[e, f] = W[e] * r[f] * ((Sv[e] - p[f]) + kappa * p[e])

    return {
        "G_red": G_red, "L_red": L_red, "L_vertex": L_vertex, "Z_v": Z_v,
        "H_act": H_act, "Lambda_eigs": Lambda_eigs,
        "eps": eps, "M_prime": M_prime, "nu": nu,
    }


def path_forest_lyapunov(graph, W, beta=1.0, gamma=1.0, mu=0.0, alpha_self=0.0):
    """Exact global Lyapunov function L_path(z) on path forests (Delta_max <= 2, kappa=0)."""
    if graph.max_degree > 2 or not graph.is_forest():
        raise ValueError("path_forest_lyapunov requires a forest of paths (max_degree <= 2).")
    M = graph.M
    if M == 0:
        return 0.0
    W = np.asarray(W, dtype=float)
    z = W * W
    int_h = np.array([_int_u_tanh_bu(float(w), beta=beta) for w in W], dtype=float)
    A_L = graph.line_graph_adjacency()
    return float(-np.sum(int_h + mu * z - 0.5 * alpha_self * (z * z)) + 0.25 * gamma * float(z @ A_L @ z))


class FastTreeEvaluator:
    """Precomputed O(M) forest/tree evaluator returning only g(W) without BFS checks."""

    def __init__(self, graph, beta=1.0, gamma=1.0, mu=0.0, kappa=0.0, alpha_self=0.0):
        if not graph.is_forest():
            raise ValueError("FastTreeEvaluator requires a forest/tree.")
        self.N, self.M = graph.N, graph.M
        self.u = graph.edges[:, 0] if self.M > 0 else np.array([], dtype=np.int64)
        self.v = graph.edges[:, 1] if self.M > 0 else np.array([], dtype=np.int64)
        self.beta, self.gamma, self.mu = float(beta), float(gamma), float(mu)
        self.kappa, self.alpha_self = float(kappa), float(alpha_self)

    def g(self, W):
        if self.M == 0:
            return np.array([], dtype=float)
        W = np.asarray(W, dtype=float)
        bW = self.beta * W
        theta = np.tanh(bW)
        sech2 = 1.0 - theta * theta
        p = W * theta
        v_e = (W * W) * sech2
        A = np.zeros(self.N, dtype=float)
        V = np.zeros(self.N, dtype=float)
        np.add.at(A, self.u, p)
        np.add.at(A, self.v, p)
        np.add.at(V, self.u, v_e)
        np.add.at(V, self.v, v_e)
        Su = A[self.u] - p
        Sv = A[self.v] - p
        Ru = np.maximum(V[self.u] - v_e, 0.0)
        Rv = np.maximum(V[self.v] - v_e, 0.0)
        D0 = 0.5 * (Su * Su + Ru + Sv * Sv + Rv)
        Delta = W * W + p * (Su + Sv)
        return theta - self.gamma * (D0 + self.kappa * Delta) - self.alpha_self * (W * W) + self.mu
