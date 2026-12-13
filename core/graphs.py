"""
core/graphs.py
--------------------
Simple finite undirected weighted graph container, canonical constructors,
incidence / line-graph operators, GF(2) fundamental cycle basis,
maximal-matching classification & backtracking enumeration, and Padovan
path combinatorics.
"""

import numpy as np


class WeightedGraph:
    """
    Simple finite undirected graph G = (V, E), |V| = N >= 1, |E| = M >= 0.
    Not necessarily connected. Edges stored canonically as (u, v) with u < v.
    """

    def __init__(self, N, edge_list):
        if int(N) < 1:
            raise ValueError("N must be >= 1.")
        self.N = int(N)

        seen = set()
        canon = []
        for u, v in edge_list:
            u, v = int(u), int(v)
            if not (0 <= u < self.N and 0 <= v < self.N):
                raise ValueError(f"Vertex out of range [0, {self.N - 1}]: ({u}, {v})")
            if u == v:
                raise ValueError(f"Self-loop detected at vertex {u}.")
            e = (u, v) if u < v else (v, u)
            if e in seen:
                raise ValueError(f"Duplicate edge detected: {e}")
            seen.add(e)
            canon.append(e)

        canon.sort()
        self.M = len(canon)
        self.edges = np.array(canon, dtype=np.int64).reshape(self.M, 2)
        self.edge_to_idx = {e: idx for idx, e in enumerate(canon)}
        self.adj = [[] for _ in range(self.N)]
        for idx, (u, v) in enumerate(canon):
            self.adj[u].append((v, idx))
            self.adj[v].append((u, idx))
        self.degrees = np.array([len(self.adj[i]) for i in range(self.N)], dtype=np.int64)

    @property
    def min_degree(self):
        return int(np.min(self.degrees))

    @property
    def max_degree(self):
        return int(np.max(self.degrees))

    @property
    def has_isolated_vertices(self):
        return bool(np.any(self.degrees == 0))

    def connected_components(self):
        visited = [False] * self.N
        comps = []
        for start in range(self.N):
            if visited[start]:
                continue
            comp, stack = [], [start]
            visited[start] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v, _ in self.adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)
            comps.append(comp)
        return comps

    def num_components(self):
        return len(self.connected_components())

    def cycle_rank(self):
        return self.M - self.N + self.num_components()

    def is_forest(self):
        return self.M == self.N - self.num_components()

    def is_tree(self):
        return self.num_components() == 1 and self.M == self.N - 1

    def weight_matrix(self, W):
        W = np.asarray(W, dtype=float)
        if W.shape != (self.M,):
            raise ValueError(f"W must have shape ({self.M},), got {W.shape}")
        if not np.all(np.isfinite(W)) or np.any(W < 0.0):
            raise ValueError("Weights must be finite and non-negative.")
        W_mat = np.zeros((self.N, self.N), dtype=float)
        if self.M > 0:
            u, v = self.edges[:, 0], self.edges[:, 1]
            W_mat[u, v] = W
            W_mat[v, u] = W
        return W_mat

    def incidence_matrix(self):
        """Unsigned vertex-edge incidence matrix B_inc in {0, 1}^{N x M}."""
        B = np.zeros((self.N, self.M), dtype=float)
        if self.M > 0:
            e_idx = np.arange(self.M)
            B[self.edges[:, 0], e_idx] = 1.0
            B[self.edges[:, 1], e_idx] = 1.0
        return B

    def line_graph_adjacency(self):
        """Adjacency matrix A_{L(G)} = B_inc^T B_inc - 2 I_M of the line graph."""
        if self.M == 0:
            return np.empty((0, 0), dtype=float)
        B = self.incidence_matrix()
        return B.T @ B - 2.0 * np.eye(self.M, dtype=float)

    def remove_edge(self, e_idx):
        if not (0 <= e_idx < self.M):
            raise IndexError(f"Edge index {e_idx} out of range [0, {self.M - 1}]")
        remaining = [tuple(self.edges[k]) for k in range(self.M) if k != e_idx]
        keep_mask = np.ones(self.M, dtype=bool)
        keep_mask[e_idx] = False
        return WeightedGraph(self.N, remaining), keep_mask

    def path_edges(self, a, b):
        if a == b:
            return []
        parent = {int(a): None}
        queue = [int(a)]
        head = 0
        target = int(b)
        while head < len(queue):
            u = queue[head]
            head += 1
            for v, e_idx in self.adj[u]:
                if v not in parent:
                    parent[v] = (u, e_idx)
                    if v == target:
                        path = []
                        cur = target
                        while parent[cur] is not None:
                            pu, pe = parent[cur]
                            path.append(pe)
                            cur = pu
                        path.reverse()
                        return path
                    queue.append(v)
        return None


# ------------------------------------------------------------------
# Canonical Graph Constructors
# ------------------------------------------------------------------

def make_star(K):
    if int(K) < 0:
        raise ValueError("Star leaf count K must be >= 0.")
    return WeightedGraph(int(K) + 1, [(0, j) for j in range(1, int(K) + 1)])


def make_path_graph(N):
    if int(N) < 1:
        raise ValueError("Path graph requires N >= 1.")
    return WeightedGraph(int(N), [(i, i + 1) for i in range(int(N) - 1)])


def make_cycle_graph(N):
    if int(N) < 3:
        raise ValueError("Cycle graph requires N >= 3.")
    return WeightedGraph(int(N), [(i, (i + 1) % int(N)) for i in range(int(N))])


def make_complete_graph(N):
    if int(N) < 1:
        raise ValueError("Complete graph requires N >= 1.")
    return WeightedGraph(int(N), [(i, j) for i in range(int(N)) for j in range(i + 1, int(N))])


def make_random_tree(N, seed=0):
    if int(N) < 1:
        raise ValueError("Random tree requires N >= 1.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(int(N))
    edges = [(int(perm[i]), int(perm[int(rng.integers(0, i))])) for i in range(1, int(N))]
    return WeightedGraph(int(N), edges)


def make_cayley_tree(K, b, L):
    """Finite rooted Cayley tree T(K, b, L); returns (graph, edge_levels)."""
    if K < 1 or b < 1 or L < 1:
        raise ValueError("Cayley tree requires K >= 1, b >= 1, L >= 1.")
    edges_lvl = {}
    nxt = 1
    frontier = []
    for _ in range(K):
        edges_lvl[(0, nxt)] = 1
        frontier.append(nxt)
        nxt += 1
    for lvl in range(2, L + 1):
        new_frontier = []
        for u in frontier:
            for _ in range(b):
                edges_lvl[(u, nxt)] = lvl
                new_frontier.append(nxt)
                nxt += 1
        frontier = new_frontier
    G = WeightedGraph(nxt, list(edges_lvl.keys()))
    edge_lvl = np.array([edges_lvl[(int(u), int(v))] for u, v in G.edges], dtype=np.int64)
    return G, edge_lvl


def make_triangle_plus_tail():
    return WeightedGraph(4, [(0, 1), (0, 2), (1, 2), (2, 3)])


def make_c4_plus_chord():
    return WeightedGraph(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])


def make_two_triangles_bridge():
    """6-vertex loopy motif: two triangles connected by bridge (2, 3)."""
    return WeightedGraph(6, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)])


def add_isolated_vertices(graph, k_iso):
    k_iso = int(k_iso)
    if k_iso < 0:
        raise ValueError("k_iso must be >= 0.")
    return WeightedGraph(graph.N + k_iso, [tuple(e) for e in graph.edges])


# ------------------------------------------------------------------
# Cycle Basis & Active Subgraph Helpers
# ------------------------------------------------------------------

def fundamental_cycle_basis(graph):
    """Fundamental cycle basis over GF(2) via BFS spanning forest."""
    N, M = graph.N, graph.M
    if M == 0:
        return np.zeros((0, 0), dtype=np.uint8), 0

    visited = [False] * N
    parent = [None] * N
    depth = [0] * N
    is_tree_edge = np.zeros(M, dtype=bool)

    for root_v in range(N):
        if visited[root_v]:
            continue
        visited[root_v] = True
        queue, head = [root_v], 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v, e_idx in graph.adj[u]:
                if not visited[v]:
                    visited[v] = True
                    parent[v] = (u, e_idx)
                    depth[v] = depth[u] + 1
                    is_tree_edge[e_idx] = True
                    queue.append(v)

    chords = np.where(~is_tree_edge)[0]
    rank = len(chords)
    basis = np.zeros((rank, M), dtype=np.uint8)
    for r_idx, e_ch in enumerate(chords):
        u, v = int(graph.edges[e_ch, 0]), int(graph.edges[e_ch, 1])
        basis[r_idx, e_ch] = 1
        while depth[u] > depth[v]:
            pu, pe = parent[u]
            basis[r_idx, pe] = 1
            u = pu
        while depth[v] > depth[u]:
            pv, pe = parent[v]
            basis[r_idx, pe] = 1
            v = pv
        while u != v:
            pu, peu = parent[u]
            pv, pev = parent[v]
            basis[r_idx, peu] = 1
            basis[r_idx, pev] = 1
            u, v = pu, pv
    return basis, rank


def active_edge_degrees(graph, active_mask):
    deg = np.zeros(graph.N, dtype=np.int64)
    if graph.M > 0:
        mask = np.asarray(active_mask, dtype=bool)
        if np.any(mask):
            edges_act = graph.edges[mask]
            np.add.at(deg, edges_act[:, 0], 1)
            np.add.at(deg, edges_act[:, 1], 1)
    return deg


# ------------------------------------------------------------------
# Matching Classification, Enumeration & Padovan Combinatorics
# ------------------------------------------------------------------

def classify_matching(graph, edge_mask):
    """
    Classify a candidate matching mask M_cal on G:
      - is_matching, is_maximal, is_perfect
      - free_vertices, non_isolated_free_vertices, isolated_free_vertices
      - type0_edges (free-free), type1_edges (dimer-dimer), type2_edges (matched-free)
    """
    edge_mask = np.asarray(edge_mask, dtype=bool)
    deg_M = active_edge_degrees(graph, edge_mask)
    is_match = bool(np.all(deg_M <= 1))

    type0, type1, type2 = [], [], []
    if is_match and graph.M > 0:
        for e_idx in np.where(~edge_mask)[0]:
            u, v = int(graph.edges[e_idx, 0]), int(graph.edges[e_idx, 1])
            du, dv = deg_M[u], deg_M[v]
            if du == 0 and dv == 0:
                type0.append(int(e_idx))
            elif du == 1 and dv == 1:
                type1.append(int(e_idx))
            else:
                type2.append(int(e_idx))

    is_max = bool(is_match and len(type0) == 0)
    free_v = [int(i) for i in range(graph.N) if deg_M[i] == 0]
    non_iso_free = [i for i in free_v if graph.degrees[i] > 0]
    iso_free = [i for i in free_v if graph.degrees[i] == 0]
    is_perfect = bool(is_match and len(free_v) == 0)

    return {
        "is_matching": is_match,
        "is_maximal": is_max,
        "is_perfect": is_perfect,
        "n_matched_edges": int(np.sum(edge_mask)),
        "free_vertices": free_v,
        "non_isolated_free_vertices": non_iso_free,
        "isolated_free_vertices": iso_free,
        "type0_edges": np.array(type0, dtype=np.int64),
        "type1_edges": np.array(type1, dtype=np.int64),
        "type2_edges": np.array(type2, dtype=np.int64),
    }


def enumerate_maximal_matchings(graph, limit=100000):
    """Exact backtracking enumeration of all maximal matchings of G."""
    M, N = graph.M, graph.N
    if M == 0:
        return [np.zeros(0, dtype=bool)]

    edges = [(int(u), int(v)) for u, v in graph.edges]
    last_edge = [-1] * N
    for idx, (u, v) in enumerate(edges):
        last_edge[u] = idx
        last_edge[v] = idx

    check_at = [[] for _ in range(M + 1)]
    for e_idx, (u, v) in enumerate(edges):
        check_at[max(last_edge[u], last_edge[v]) + 1].append((e_idx, u, v))

    used = [False] * N
    cur = [False] * M
    results = []

    def backtrack(idx):
        for e_chk, a, b in check_at[idx]:
            if not cur[e_chk] and not used[a] and not used[b]:
                return
        if idx == M:
            if limit is not None and len(results) >= limit:
                raise RuntimeError(f"Maximal matching count exceeded limit={limit}.")
            results.append(np.array(cur, dtype=bool))
            return
        u, v = edges[idx]
        if not used[u] and not used[v]:
            used[u] = used[v] = True
            cur[idx] = True
            backtrack(idx + 1)
            cur[idx] = False
            used[u] = used[v] = False
        backtrack(idx + 1)

    backtrack(0)
    return results


def enumerate_all_matchings(graph, limit=100000):
    """Enumerate all matchings (maximal and non-maximal)."""
    M, N = graph.M, graph.N
    if M == 0:
        return [np.zeros(0, dtype=bool)]

    edges = [(int(u), int(v)) for u, v in graph.edges]
    used = [False] * N
    cur = [False] * M
    results = []

    def backtrack(idx):
        if idx == M:
            if limit is not None and len(results) >= limit:
                raise RuntimeError(f"Matching count exceeded limit={limit}.")
            results.append(np.array(cur, dtype=bool))
            return
        u, v = edges[idx]
        if not used[u] and not used[v]:
            used[u] = used[v] = True
            cur[idx] = True
            backtrack(idx + 1)
            cur[idx] = False
            used[u] = used[v] = False
        backtrack(idx + 1)

    backtrack(0)
    return results


def padovan_matching_count(n):
    """
    Exact count a_n = N_MM(P_n) via recurrence a_n = a_{n-2} + a_{n-3},
    with a_0 = a_1 = a_2 = 1.
    """
    n = int(n)
    if n < 0:
        raise ValueError("n must be >= 0.")
    a = [1, 1, 1]
    if n <= 2:
        return a[n]
    for _ in range(3, n + 1):
        a.append(a[-2] + a[-3])
    return a[n]


def padovan_asymptotics():
    """Return plastic constant r and asymptotic prefactor C = (r^2+r+1)/(2r+3)."""
    roots = np.roots([1.0, 0.0, -1.0, -1.0])
    real_roots = roots[np.abs(roots.imag) < 1e-12].real
    r = float(np.max(real_roots))
    C = (r * r + r + 1.0) / (2.0 * r + 3.0)
    return r, float(C)
