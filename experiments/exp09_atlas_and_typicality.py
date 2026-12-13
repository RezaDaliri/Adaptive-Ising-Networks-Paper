"""
experiments/exp09_atlas_and_typicality.py
-----------------------------------------
Comprehensive Atlas Verification, Large-Scale Typicality, and PDMP Basin Audit:
  1. Exhaustive non-isomorphic connected graph atlas (pure Python, OEIS A001349):
     - Exact 2^N KKT-Hurwitz verification of Theorems 5-7 across all 995 connected
       graphs on 2 <= N <= 7 (full) / 142 graphs on 2 <= N <= 6 (quick).
     - Multistart ODE attractor census across all 142 connected graphs on 2 <= N <= 6
       comparing cavity-trap (kappa=0.25, alpha=0) vs rescued (kappa=0.8, alpha=1.2).
  2. Large-tree typicality on paths P_n (up to n=200) and random trees (N=50, 100):
     - Maximal-matching capture, distinctness, and unmatched-vertex fraction u_n
       benchmarked against 1D Flory RSA jamming (e^-2 ~ 0.1353) and uniform
       Padovan maximal-matching ensemble (~ 0.1770).
  3. Paired ODE vs coupled-PDMP basin validation on C6 (mu=0.28, mu=0.12) and
     Loopy6 (kappa=0.75) across eta in {0.02, 0.005} using identical initializations.
"""

import os
import math
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from core.graphs import (
    WeightedGraph, make_path_graph, make_cycle_graph, make_random_tree,
    make_two_triangles_bridge, classify_matching, enumerate_maximal_matchings,
    enumerate_all_matchings, padovan_asymptotics,
)
from core.exact import exact_charge_and_jacobian, certify_equilibrium_kkt
from core.theory import dimer_root, dimer_and_mm_thresholds, predict_matching_stability
from core.tree import FastTreeEvaluator
from core.ode import integrate_until_converged, scan_basins
from core.adiabatic import run_coupled_pdmp
from core.io import CoreLogger


# ------------------------------------------------------------------
# Pure-Python Connected Graph Atlas Generator (Zero External Deps)
# ------------------------------------------------------------------

OEIS_A001349 = {1: 1, 2: 1, 3: 2, 4: 6, 5: 21, 6: 112, 7: 853}


def _refine_colors(N, adj, colors):
    """Exact 1-WL color refinement preserving canonical rank order."""
    while True:
        sigs = [
            (colors[v], tuple(sorted(colors[u] for u in adj[v])))
            for v in range(N)
        ]
        uniq = sorted(set(sigs))
        if len(uniq) == len(set(colors)):
            rank = {s: idx for idx, s in enumerate(uniq)}
            return [rank[s] for s in sigs]
        rank = {s: idx for idx, s in enumerate(uniq)}
        colors = [rank[s] for s in sigs]


def _canonical_search(N, adj, colors):
    """Individualization-refinement returning exact minimum upper-triangular bitmask."""
    n_colors = len(set(colors))
    if n_colors == N:
        perm = [0] * N
        for v, c in enumerate(colors):
            perm[c] = v
        mask = 0
        bit = 0
        for i in range(N):
            ad_ui = adj[perm[i]]
            for j in range(i + 1, N):
                if perm[j] in ad_ui:
                    mask |= (1 << bit)
                bit += 1
        return mask

    buckets = [[] for _ in range(n_colors)]
    for v, c in enumerate(colors):
        buckets[c].append(v)

    target_c = -1
    best_len = N + 1
    for c_idx, b in enumerate(buckets):
        if 1 < len(b) < best_len:
            best_len = len(b)
            target_c = c_idx

    best_mask = None
    for v in buckets[target_c]:
        c_next = colors[:]
        c_next[v] = -1
        c_ref = _refine_colors(N, adj, c_next)
        m = _canonical_search(N, adj, c_ref)
        if best_mask is None or m < best_mask:
            best_mask = m
    return best_mask


def _canonical_graph_key(N, edges):
    M = len(edges)
    if M == (N * (N - 1)) // 2:
        return (1 << M) - 1
    adj = [set() for _ in range(N)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    init_c = _refine_colors(N, adj, [len(adj[v]) for v in range(N)])
    return _canonical_search(N, adj, init_c)


def generate_connected_atlas(max_N):
    """
    Generate all non-isomorphic simple connected graphs for 1 <= N <= max_N,
    verified against OEIS A001349.
    """
    atlas = {1: [WeightedGraph(1, [])]}
    for n in range(2, max_N + 1):
        seen = set()
        graphs_n = []
        n_prev = n - 1
        full_mask = (1 << n_prev) - 1
        for gp in atlas[n_prev]:
            base_edges = [(int(u), int(v)) for u, v in gp.edges]
            for s_mask in range(1, full_mask + 1):
                new_edges = base_edges + [
                    (u, n_prev) for u in range(n_prev) if (s_mask >> u) & 1
                ]
                key = _canonical_graph_key(n, new_edges)
                if key not in seen:
                    seen.add(key)
                    graphs_n.append(WeightedGraph(n, new_edges))
        if n in OEIS_A001349 and len(graphs_n) != OEIS_A001349[n]:
            raise RuntimeError(
                f"Atlas count mismatch at N={n}: got {len(graphs_n)}, expected {OEIS_A001349[n]}"
            )
        atlas[n] = graphs_n
    return atlas


# ------------------------------------------------------------------
# Shared Helpers & Top-Level Multiprocessing Workers
# ------------------------------------------------------------------

def _make_starts(M, n_starts, seed):
    rng = np.random.default_rng(seed)
    starts = []
    for i in range(n_starts):
        kind = i % 3
        if kind == 0:
            starts.append(rng.uniform(0.05, 1.2, size=M))
        elif kind == 1:
            starts.append(np.exp(rng.uniform(np.log(0.01), np.log(1.5), size=M)))
        else:
            starts.append(0.5 * rng.uniform(0.85, 1.15, size=M))
    return starts


def _parallel_map(worker_fn, tasks):
    if len(tasks) == 0:
        return []
    max_w = min(os.cpu_count() or 1, 8, len(tasks))
    if max_w <= 1:
        return [worker_fn(t) for t in tasks]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as pool:
        return list(pool.map(worker_fn, tasks))


def _atlas_kkt_worker(task):
    graphs_batch = task["graphs"]
    gam = task["gamma"]
    kap = task["kappa"]
    alp = task["alpha_self"]
    mus_res = task["mus_rescued"]
    yds_res = task["yds_rescued"]
    mu_et = task["mu_eternal"]
    yd_et = task["yd_eternal"]

    total_checks = 0
    mismatches = 0
    et_checks = 0
    et_mismatches = 0
    n_pm_graphs = 0
    sum_n_mm = 0

    for G in graphs_batch:
        mms = enumerate_maximal_matchings(G)
        mm_bits = {"".join("1" if b else "0" for b in mk) for mk in mms}
        sum_n_mm += len(mms)
        if any(int(np.sum(mk)) * 2 == G.N for mk in mms):
            n_pm_graphs += 1

        for mk in mms:
            for mu_v, yd in zip(mus_res, yds_res):
                pred = predict_matching_stability(G, mk, mu_v, gamma=gam, kappa=kap, alpha_self=alp)
                W_m = np.where(mk, yd, 0.0)
                res = exact_charge_and_jacobian(G, W_m, gamma=gam, mu=mu_v, kappa=kap, alpha_self=alp)
                cert = certify_equilibrium_kkt(W_m, res["g"], res["J"])
                total_checks += 1
                if cert["certified_stable"] != pred["predicted_stable"]:
                    mismatches += 1

            pred_e = predict_matching_stability(G, mk, mu_et, gamma=1.0, kappa=0.5, alpha_self=0.0)
            W_e = np.where(mk, yd_et, 0.0)
            res_e = exact_charge_and_jacobian(G, W_e, gamma=1.0, mu=mu_et, kappa=0.5, alpha_self=0.0)
            cert_e = certify_equilibrium_kkt(W_e, res_e["g"], res_e["J"])
            et_checks += 1
            if cert_e["certified_stable"] != pred_e["predicted_stable"]:
                et_mismatches += 1

        all_ms = enumerate_all_matchings(G)
        non_mms = [mk for mk in all_ms if "".join("1" if b else "0" for b in mk) not in mm_bits]
        mu_yd_pairs = list(zip(mus_res, yds_res)) if G.N <= 6 else [(mus_res[0], yds_res[0])]
        for mk in non_mms:
            for mu_v, yd in mu_yd_pairs:
                pred = predict_matching_stability(G, mk, mu_v, gamma=gam, kappa=kap, alpha_self=alp)
                W_m = np.where(mk, yd, 0.0)
                res = exact_charge_and_jacobian(G, W_m, gamma=gam, mu=mu_v, kappa=kap, alpha_self=alp)
                cert = certify_equilibrium_kkt(W_m, res["g"], res["J"])
                total_checks += 1
                if cert["certified_stable"] != pred["predicted_stable"]:
                    mismatches += 1

    return {
        "total_checks": total_checks, "mismatches": mismatches,
        "et_checks": et_checks, "et_mismatches": et_mismatches,
        "n_pm_graphs": n_pm_graphs, "sum_n_mm": sum_n_mm,
    }


def _count_distinct_attractors(runs, tol_dup=1e-3):
    mm_supports = set()
    nonmatch_clusters = {}
    for r in runs:
        if not r["converged"]:
            continue
        if r["is_maximal_matching"]:
            mm_supports.add(r["support_bits"])
        else:
            sb = r["support_bits"]
            wf = r["W_final"]
            reps = nonmatch_clusters.setdefault(sb, [])
            if not any(np.max(np.abs(wf - ref)) < tol_dup for ref in reps):
                reps.append(wf)
    return len(mm_supports), sum(len(v) for v in nonmatch_clusters.values())


def _atlas_basin_worker(task):
    rows = []
    n_starts = task["n_starts"]
    regimes = task["regimes"]
    for g_idx, G in task["indexed_graphs"]:
        starts = _make_starts(G.M, n_starts, seed=91000 + g_idx)
        n_mm_tot = len(enumerate_maximal_matchings(G))
        rec = {
            "g_idx": g_idx, "N": G.N, "M": G.M,
            "is_tree": G.is_tree(), "n_mm_tot": n_mm_tot,
        }
        for reg_name, reg_p in regimes:
            bs = scan_basins(
                G, starts, engine="auto",
                beta=1.0, gamma=reg_p["gamma"], mu=reg_p["mu"],
                kappa=reg_p["kappa"], alpha_self=reg_p["alpha_self"],
                tau1=250.0, tau2=2250.0, prune_thresh=1e-5, tol_g=1e-6,
                n_workers=1,
            )
            n_mm_dist, n_nm_dist = _count_distinct_attractors(bs["runs"])
            rec[reg_name] = {
                "conv_frac": bs["n_converged"] / float(n_starts),
                "mm_frac": bs["n_maximal_matching"] / float(n_starts),
                "nonmax_frac": bs["n_nonmaximal_matching"] / float(n_starts),
                "nonmatch_frac": bs["n_nonmatching"] / float(n_starts),
                "n_mm_dist": n_mm_dist,
                "n_nm_dist": n_nm_dist,
            }
        rows.append(rec)
    return rows


def _long_tree_batch_worker(task):
    G = task["graph"]
    reg_p = task["params"]
    starts_batch = task["starts"]
    kinds_batch = task["kinds"]
    max_tau = task["max_tau"]

    ev = FastTreeEvaluator(
        G, beta=1.0, gamma=reg_p["gamma"], mu=reg_p["mu"],
        kappa=reg_p["kappa"], alpha_self=reg_p["alpha_self"],
    )
    n_b = len(starts_batch)
    conv_arr = np.zeros(n_b, dtype=bool)
    is_mm_arr = np.zeros(n_b, dtype=bool)
    is_match_arr = np.zeros(n_b, dtype=bool)
    unmatched_arr = np.full(n_b, np.nan, dtype=float)
    mm_bits_list = []

    for idx, W0 in enumerate(starts_batch):
        out = integrate_until_converged(
            ev.g, W0, chunk_tau=100.0, max_tau=max_tau,
            prune_thresh=1e-5, tol_g=1e-6,
        )
        conv = bool(out["converged_fp"])
        conv_arr[idx] = conv
        if conv:
            supp = out["W_final"] > 1e-5
            info = classify_matching(G, supp)
            is_match_arr[idx] = info["is_matching"]
            is_mm_arr[idx] = info["is_maximal"]
            unmatched_arr[idx] = (G.N - 2 * info["n_matched_edges"]) / float(G.N)
            if info["is_maximal"]:
                mm_bits_list.append("".join("1" if b else "0" for b in supp))

    return {
        "key": task["key"],
        "kinds": kinds_batch,
        "conv": conv_arr,
        "is_mm": is_mm_arr,
        "is_match": is_match_arr,
        "unmatched": unmatched_arr,
        "mm_bits_list": mm_bits_list,
    }


def _pdmp_basin_worker(task):
    G = task["graph"]
    reg_p = task["params"]
    res = run_coupled_pdmp(
        G, task["W0"], active_mask=None, eta=task["eta"],
        sweeps_per_step=1, tau_max=task["tau_max"],
        beta=1.0, gamma=reg_p["gamma"], mu=reg_p["mu"],
        kappa=reg_p["kappa"], alpha_self=reg_p["alpha_self"],
        burnin_sweeps=40, seed=task["seed"],
    )
    W_hist = res["W"]
    tail_start = max(1, int(0.85 * len(W_hist)))
    W_tail = np.mean(W_hist[tail_start:], axis=0)

    supp_05 = W_tail > 0.05
    supp_02 = W_tail > 0.02
    supp_10 = W_tail > 0.10
    info = classify_matching(G, supp_05)
    min_act = float(np.min(W_tail[supp_05])) if np.any(supp_05) else np.inf
    max_inact = float(np.max(W_tail[~supp_05])) if np.any(~supp_05) else 0.0

    return {
        "is_mm": bool(info["is_maximal"]),
        "is_pm": bool(info["is_perfect"]),
        "is_matching": bool(info["is_matching"]),
        "supp_bits": "".join("1" if b else "0" for b in supp_05),
        "thresh_agree_02": bool(np.array_equal(supp_05, supp_02)),
        "thresh_agree_10": bool(np.array_equal(supp_05, supp_10)),
        "min_act": min_act,
        "max_inact": max_inact,
    }


# ------------------------------------------------------------------
# Main Experiment Driver
# ------------------------------------------------------------------

def run(mode="quick"):
    t_start = time.perf_counter()
    max_N_kkt = 6 if mode == "quick" else 7
    max_N_basin = 5 if mode == "quick" else 6
    n_starts_atlas = 18 if mode == "quick" else 36
    path_ns = np.array([10, 20, 50, 100] if mode == "quick" else [10, 20, 50, 100, 150, 200], dtype=np.int64)
    tree_Ns = np.array([30, 50] if mode == "quick" else [50, 100], dtype=np.int64)
    n_starts_tree = 36 if mode == "quick" else 120
    n_pdmp = 30 if mode == "quick" else 120

    with CoreLogger("EXP09_ATLAS_TYPICALITY", tag=mode) as log:
        log.set_params(
            mode=mode, max_N_kkt=max_N_kkt, max_N_basin=max_N_basin,
            n_starts_atlas=n_starts_atlas, path_ns=path_ns.tolist(),
            tree_Ns=tree_Ns.tolist(), n_starts_tree=n_starts_tree, n_pdmp=n_pdmp,
        )

        # ----------------------------------------------------------
        # 9.1a: Exhaustive Connected Graph Atlas KKT Check
        # ----------------------------------------------------------
        t0 = time.perf_counter()
        atlas = generate_connected_atlas(max_N_kkt)
        all_graphs_kkt = [G for n in range(2, max_N_kkt + 1) for G in atlas[n]]
        all_graphs_basin = [G for n in range(2, max_N_basin + 1) for G in atlas[n]]

        gam, kap, alp = 1.0, 0.8, 1.2
        th = dimer_and_mm_thresholds(gamma=gam, kappa=kap, alpha_self=alp)
        mus_res = [0.5 * th["mu_mm"], 0.5 * (th["mu_mm"] + th["mu_bridge"]), 1.25 * th["mu_bridge"]]
        yds_res = [dimer_root(mu=m, gamma=gam, kappa=kap, alpha_self=alp) for m in mus_res]
        mu_et = 1.0
        yd_et = dimer_root(mu=mu_et, gamma=1.0, kappa=0.5, alpha_self=0.0)

        n_batches = min(max(os.cpu_count() or 1, 1) * 2, len(all_graphs_kkt))
        kkt_batches = [
            {
                "graphs": [all_graphs_kkt[int(i)] for i in ch],
                "gamma": gam, "kappa": kap, "alpha_self": alp,
                "mus_rescued": mus_res, "yds_rescued": yds_res,
                "mu_eternal": mu_et, "yd_eternal": yd_et,
            }
            for ch in np.array_split(np.arange(len(all_graphs_kkt)), n_batches) if len(ch) > 0
        ]
        kkt_parts = _parallel_map(_atlas_kkt_worker, kkt_batches)
        kkt_checks = sum(p["total_checks"] for p in kkt_parts)
        kkt_mismatches = sum(p["mismatches"] for p in kkt_parts)
        et_checks = sum(p["et_checks"] for p in kkt_parts)
        et_mismatches = sum(p["et_mismatches"] for p in kkt_parts)
        n_pm_graphs = sum(p["n_pm_graphs"] for p in kkt_parts)
        sum_n_mm = sum(p["sum_n_mm"] for p in kkt_parts)

        log.log(
            f"  [9.1a] Connected Atlas (2<=N<={max_N_kkt}, {len(all_graphs_kkt)} graphs, "
            f"sum N_MM={sum_n_mm}, has_PM={n_pm_graphs}) [{time.perf_counter()-t0:.1f}s]: "
            f"rescued KKT={kkt_checks} (mismatches={kkt_mismatches}), "
            f"eternal KKT={et_checks} (mismatches={et_mismatches})"
        )

        # ----------------------------------------------------------
        # 9.1b: Multistart ODE Attractor Census (2 <= N <= max_N_basin)
        # ----------------------------------------------------------
        t0 = time.perf_counter()
        regimes_91b = [
            ("trap", {"gamma": 1.0, "kappa": 0.25, "alpha_self": 0.0, "mu": 0.1}),
            ("rescued", {"gamma": 1.0, "kappa": 0.8, "alpha_self": 1.2, "mu": 0.1}),
        ]
        indexed_b = list(enumerate(all_graphs_basin))
        n_b_batches = min(max(os.cpu_count() or 1, 1) * 4, len(indexed_b))
        b_tasks = [
            {
                "indexed_graphs": [indexed_b[int(i)] for i in ch],
                "n_starts": n_starts_atlas,
                "regimes": regimes_91b,
            }
            for ch in np.array_split(np.arange(len(indexed_b)), n_b_batches) if len(ch) > 0
        ]
        basin_rows = []
        for part in _parallel_map(_atlas_basin_worker, b_tasks):
            basin_rows.extend(part)
        basin_rows.sort(key=lambda r: r["g_idx"])

        dt_91b = time.perf_counter() - t0
        for rname, _ in regimes_91b:
            min_conv = min(r[rname]["conv_frac"] for r in basin_rows)
            mean_mm_frac = float(np.mean([r[rname]["mm_frac"] for r in basin_rows]))
            n_full_mm = sum(1 for r in basin_rows if r[rname]["nonmatch_frac"] == 0.0 and r[rname]["nonmax_frac"] == 0.0)
            n_has_nm = sum(1 for r in basin_rows if r[rname]["n_nm_dist"] > 0)
            n_trees_has_nm = sum(1 for r in basin_rows if r["is_tree"] and r[rname]["n_nm_dist"] > 0)
            mean_nm_dist = float(np.mean([r[rname]["n_nm_dist"] for r in basin_rows]))
            log.log(
                f"  [9.1b] Census (2<=N<={max_N_basin}, {len(basin_rows)} graphs, n_starts={n_starts_atlas}) "
                f"[{rname}, {dt_91b:.1f}s]: min_conv={min_conv*100:.1f}%, mean_MM_share={mean_mm_frac*100:.1f}%, "
                f"pure_MM_graphs={n_full_mm}/{len(basin_rows)}, "
                f"graphs_with_nonmatch={n_has_nm}/{len(basin_rows)} (trees={n_trees_has_nm}), "
                f"mean_nonmatch_attr={mean_nm_dist:.2f}"
            )

        # ----------------------------------------------------------
        # 9.2: Large-Path & Random-Tree Typicality vs Flory & Padovan
        # ----------------------------------------------------------
        t0 = time.perf_counter()
        r_pad, _ = padovan_asymptotics()
        u_flory = float(math.exp(-2.0))
        u_padovan = float(1.0 - 2.0 * (r_pad + 1.0) / (2.0 * r_pad + 3.0))

        regimes_92 = [
            ("trap", {"gamma": 1.0, "kappa": 0.20, "alpha_self": 0.0, "mu": 0.1}),
            ("rescued", {"gamma": 1.0, "kappa": 0.80, "alpha_self": 1.2, "mu": 0.1}),
        ]

        batch_sz = 12
        lt_tasks = []
        for r_idx, (_, reg_p) in enumerate(regimes_92):
            for p_idx, n_val in enumerate(path_ns):
                Gp = make_path_graph(int(n_val))
                starts = _make_starts(Gp.M, n_starts_tree, seed=92000 + 100 * r_idx + p_idx)
                kinds = np.array([i % 3 for i in range(n_starts_tree)], dtype=np.int64)
                for b0 in range(0, n_starts_tree, batch_sz):
                    lt_tasks.append({
                        "key": ("path", r_idx, p_idx),
                        "graph": Gp, "params": reg_p,
                        "starts": starts[b0:b0 + batch_sz],
                        "kinds": kinds[b0:b0 + batch_sz],
                        "max_tau": 4000.0,
                    })
            for t_idx, n_val in enumerate(tree_Ns):
                Gt = make_random_tree(int(n_val), seed=700 + t_idx)
                starts = _make_starts(Gt.M, n_starts_tree, seed=92500 + 100 * r_idx + t_idx)
                kinds = np.array([i % 3 for i in range(n_starts_tree)], dtype=np.int64)
                for b0 in range(0, n_starts_tree, batch_sz):
                    lt_tasks.append({
                        "key": ("tree", r_idx, t_idx),
                        "graph": Gt, "params": reg_p,
                        "starts": starts[b0:b0 + batch_sz],
                        "kinds": kinds[b0:b0 + batch_sz],
                        "max_tau": 4000.0,
                    })

        lt_parts = _parallel_map(_long_tree_batch_worker, lt_tasks)
        grouped = {}
        for part in lt_parts:
            grouped.setdefault(part["key"], []).append(part)

        def _merge_lt(key):
            parts = grouped[key]
            kinds = np.concatenate([p["kinds"] for p in parts])
            conv = np.concatenate([p["conv"] for p in parts])
            is_mm = np.concatenate([p["is_mm"] for p in parts])
            unmatched = np.concatenate([p["unmatched"] for p in parts])
            mm_set = set()
            for p in parts:
                mm_set.update(p["mm_bits_list"])
            return kinds, conv, is_mm, unmatched, len(mm_set)

        n_reg92 = len(regimes_92)
        n_pn = len(path_ns)
        path_conv = np.empty((n_reg92, n_pn))
        path_mm_frac = np.empty((n_reg92, n_pn))
        path_u_mean = np.empty((n_reg92, n_pn))
        path_u_sem = np.empty((n_reg92, n_pn))
        path_u_ens = np.empty((n_reg92, n_pn, 3))
        path_distinct = np.empty((n_reg92, n_pn), dtype=np.int64)

        dt_92 = time.perf_counter() - t0
        for r_idx, (rname, _) in enumerate(regimes_92):
            log.log(
                f"  [9.2-Path] [{rname}, {dt_92:.1f}s] P_n={path_ns.tolist()} "
                f"(Flory={u_flory:.4f}, Padovan={u_padovan:.4f}):"
            )
            for p_idx, n_val in enumerate(path_ns):
                kinds, conv, is_mm, unmatched, n_dist = _merge_lt(("path", r_idx, p_idx))
                path_conv[r_idx, p_idx] = float(np.mean(conv))
                path_mm_frac[r_idx, p_idx] = float(np.mean(conv & is_mm))
                valid_u = unmatched[conv & is_mm]
                path_u_mean[r_idx, p_idx] = float(np.mean(valid_u)) if len(valid_u) > 0 else np.nan
                path_u_sem[r_idx, p_idx] = (
                    float(np.std(valid_u, ddof=1) / np.sqrt(len(valid_u))) if len(valid_u) > 1 else np.nan
                )
                for k_ens in range(3):
                    vals_k = unmatched[conv & is_mm & (kinds == k_ens)]
                    path_u_ens[r_idx, p_idx, k_ens] = float(np.mean(vals_k)) if len(vals_k) > 0 else np.nan
                path_distinct[r_idx, p_idx] = n_dist
                log.log(
                    f"    n={int(n_val):3d}: conv={path_conv[r_idx,p_idx]*100:5.1f}%, "
                    f"MM={path_mm_frac[r_idx,p_idx]*100:5.1f}%, "
                    f"u_n={path_u_mean[r_idx,p_idx]:.4f}+/-{path_u_sem[r_idx,p_idx]:.4f}, "
                    f"ens={np.round(path_u_ens[r_idx,p_idx], 4).tolist()}, "
                    f"distinct={path_distinct[r_idx,p_idx]}/{n_starts_tree}"
                )

        n_tn = len(tree_Ns)
        tree_conv = np.empty((n_reg92, n_tn))
        tree_mm_frac = np.empty((n_reg92, n_tn))
        tree_u_mean = np.empty((n_reg92, n_tn))
        tree_u_sem = np.empty((n_reg92, n_tn))
        tree_distinct = np.empty((n_reg92, n_tn), dtype=np.int64)

        for r_idx, (rname, _) in enumerate(regimes_92):
            for t_idx, n_val in enumerate(tree_Ns):
                _, conv, is_mm, unmatched, n_dist = _merge_lt(("tree", r_idx, t_idx))
                tree_conv[r_idx, t_idx] = float(np.mean(conv))
                tree_mm_frac[r_idx, t_idx] = float(np.mean(conv & is_mm))
                valid_u = unmatched[conv & is_mm]
                tree_u_mean[r_idx, t_idx] = float(np.mean(valid_u)) if len(valid_u) > 0 else np.nan
                tree_u_sem[r_idx, t_idx] = (
                    float(np.std(valid_u, ddof=1) / np.sqrt(len(valid_u))) if len(valid_u) > 1 else np.nan
                )
                tree_distinct[r_idx, t_idx] = n_dist
                log.log(
                    f"  [9.2-Tree] [{rname}] N={int(n_val):3d}: conv={tree_conv[r_idx,t_idx]*100:5.1f}%, "
                    f"MM={tree_mm_frac[r_idx,t_idx]*100:5.1f}%, "
                    f"u_N={tree_u_mean[r_idx,t_idx]:.4f}+/-{tree_u_sem[r_idx,t_idx]:.4f}, "
                    f"distinct={tree_distinct[r_idx,t_idx]}/{n_starts_tree}"
                )

        # ----------------------------------------------------------
        # 9.3: Paired ODE vs Coupled-PDMP Basin Validation
        # ----------------------------------------------------------
        t0 = time.perf_counter()
        C6 = make_cycle_graph(6)
        L6 = make_two_triangles_bridge()
        pdmp_cases = [
            ("C6_mu028", C6, {"gamma": 1.0, "kappa": 0.8, "alpha_self": 1.2, "mu": 0.28}, [0.02, 0.005], 180.0, 93100),
            ("Loopy6_k075", L6, {"gamma": 1.0, "kappa": 0.75, "alpha_self": 0.0, "mu": 0.1}, [0.02, 0.005], 180.0, 93200),
        ]
        if mode == "full":
            pdmp_cases.append(
                ("C6_mu012", C6, {"gamma": 1.0, "kappa": 0.8, "alpha_self": 1.2, "mu": 0.12}, [0.01], 180.0, 93300)
            )

        pdmp_summary = {}
        for cname, G_c, params_c, eta_list, tau_max_c, seed_c in pdmp_cases:
            starts_c = _make_starts(G_c.M, n_pdmp, seed=seed_c)
            bs_ode = scan_basins(
                G_c, starts_c, engine="auto", beta=1.0,
                gamma=params_c["gamma"], mu=params_c["mu"],
                kappa=params_c["kappa"], alpha_self=params_c["alpha_self"],
                tau1=250.0, tau2=1250.0, prune_thresh=1e-5, tol_g=1e-6,
            )
            ode_runs = bs_ode["runs"]
            ode_pm = float(np.mean([r["converged"] and r["is_perfect_matching"] for r in ode_runs]))
            ode_mm = float(np.mean([r["converged"] and r["is_maximal_matching"] for r in ode_runs]))
            ode_nm = float(np.mean([r["converged"] and not r["is_matching"] for r in ode_runs]))
            log.log(
                f"  [9.3] {cname} ODE (n={n_pdmp}): PM={ode_pm*100:5.1f}%, "
                f"MM={ode_mm*100:5.1f}%, nonmatch={ode_nm*100:5.1f}%"
            )

            case_dict = {"ode_pm": ode_pm, "ode_mm": ode_mm, "ode_nm": ode_nm, "by_eta": {}}
            for e_idx, eta_val in enumerate(eta_list):
                tasks_c = [
                    {
                        "graph": G_c, "W0": starts_c[s], "params": params_c,
                        "eta": float(eta_val), "tau_max": float(tau_max_c),
                        "seed": seed_c + 1000 * (e_idx + 1) + s,
                    }
                    for s in range(n_pdmp)
                ]
                res_c = _parallel_map(_pdmp_basin_worker, tasks_c)
                pdmp_pm = float(np.mean([r["is_pm"] for r in res_c]))
                pdmp_mm = float(np.mean([r["is_mm"] for r in res_c]))
                pdmp_nm = float(np.mean([not r["is_matching"] for r in res_c]))
                paired_cls_agree = float(np.mean([
                    (r["is_mm"] == bool(ode_runs[s]["converged"] and ode_runs[s]["is_maximal_matching"]))
                    and (r["is_pm"] == bool(ode_runs[s]["converged"] and ode_runs[s]["is_perfect_matching"]))
                    and (r["is_matching"] == bool(ode_runs[s]["converged"] and ode_runs[s]["is_matching"]))
                    for s, r in enumerate(res_c)
                ]))
                paired_supp_agree = float(np.mean([
                    r["supp_bits"] == ode_runs[s]["support_bits"]
                    for s, r in enumerate(res_c)
                ]))
                th_agree = float(np.mean([r["thresh_agree_02"] and r["thresh_agree_10"] for r in res_c]))
                min_act_all = float(min(r["min_act"] for r in res_c))
                max_inact_all = float(max(r["max_inact"] for r in res_c))
                log.log(
                    f"        PDMP eta={eta_val:.3f}: PM={pdmp_pm*100:5.1f}%, MM={pdmp_mm*100:5.1f}%, "
                    f"nonmatch={pdmp_nm*100:5.1f}% | class_agree={paired_cls_agree*100:5.1f}%, "
                    f"supp_agree={paired_supp_agree*100:5.1f}%, thresh_stable={th_agree*100:5.1f}% "
                    f"(gap: max_inact={max_inact_all:.2e}, min_act={min_act_all:.3f})"
                )
                case_dict["by_eta"][float(eta_val)] = {
                    "pm": pdmp_pm, "mm": pdmp_mm, "nm": pdmp_nm,
                    "class_agree": paired_cls_agree, "supp_agree": paired_supp_agree,
                    "thresh_agree": th_agree,
                    "min_act": min_act_all, "max_inact": max_inact_all,
                }
            pdmp_summary[cname] = case_dict
        log.log(f"  [9.3] Completed PDMP basin validation in {time.perf_counter()-t0:.1f}s")

        b_N = np.array([r["N"] for r in basin_rows], dtype=np.int64)
        b_M = np.array([r["M"] for r in basin_rows], dtype=np.int64)
        b_tree = np.array([r["is_tree"] for r in basin_rows], dtype=bool)
        b_n_mm_tot = np.array([r["n_mm_tot"] for r in basin_rows], dtype=np.int64)
        b_trap_conv = np.array([r["trap"]["conv_frac"] for r in basin_rows], dtype=float)
        b_trap_mm = np.array([r["trap"]["mm_frac"] for r in basin_rows], dtype=float)
        b_trap_nm_dist = np.array([r["trap"]["n_nm_dist"] for r in basin_rows], dtype=np.int64)
        b_resc_conv = np.array([r["rescued"]["conv_frac"] for r in basin_rows], dtype=float)
        b_resc_mm = np.array([r["rescued"]["mm_frac"] for r in basin_rows], dtype=float)
        b_resc_mm_dist = np.array([r["rescued"]["n_mm_dist"] for r in basin_rows], dtype=np.int64)
        b_resc_nm_dist = np.array([r["rescued"]["n_nm_dist"] for r in basin_rows], dtype=np.int64)

        log.log(f"  Completed Exp 09 in {time.perf_counter() - t_start:.2f} s")

        log.save_npz(
            "data",
            kkt_n_graphs=np.array([len(all_graphs_kkt)]),
            kkt_checks=np.array([kkt_checks]), kkt_mismatches=np.array([kkt_mismatches]),
            et_checks=np.array([et_checks]), et_mismatches=np.array([et_mismatches]),
            atlas_n_pm_graphs=np.array([n_pm_graphs]), atlas_sum_n_mm=np.array([sum_n_mm]),
            b_N=b_N, b_M=b_M, b_tree=b_tree, b_n_mm_tot=b_n_mm_tot,
            b_trap_conv=b_trap_conv, b_trap_mm=b_trap_mm, b_trap_nm_dist=b_trap_nm_dist,
            b_resc_conv=b_resc_conv, b_resc_mm=b_resc_mm,
            b_resc_mm_dist=b_resc_mm_dist, b_resc_nm_dist=b_resc_nm_dist,
            path_ns=path_ns, u_flory=np.array([u_flory]), u_padovan=np.array([u_padovan]),
            path_conv=path_conv, path_mm_frac=path_mm_frac,
            path_u_mean=path_u_mean, path_u_sem=path_u_sem,
            path_u_ens=path_u_ens, path_distinct=path_distinct,
            tree_Ns=tree_Ns, tree_conv=tree_conv, tree_mm_frac=tree_mm_frac,
            tree_u_mean=tree_u_mean, tree_u_sem=tree_u_sem, tree_distinct=tree_distinct,
            pdmp_c6_ode_pm=np.array([pdmp_summary["C6_mu028"]["ode_pm"]]),
            pdmp_c6_ode_nm=np.array([pdmp_summary["C6_mu028"]["ode_nm"]]),
            pdmp_c6_02_pm=np.array([pdmp_summary["C6_mu028"]["by_eta"][0.02]["pm"]]),
            pdmp_c6_02_nm=np.array([pdmp_summary["C6_mu028"]["by_eta"][0.02]["nm"]]),
            pdmp_c6_02_agree=np.array([pdmp_summary["C6_mu028"]["by_eta"][0.02]["class_agree"]]),
            pdmp_c6_005_pm=np.array([pdmp_summary["C6_mu028"]["by_eta"][0.005]["pm"]]),
            pdmp_c6_005_nm=np.array([pdmp_summary["C6_mu028"]["by_eta"][0.005]["nm"]]),
            pdmp_c6_005_agree=np.array([pdmp_summary["C6_mu028"]["by_eta"][0.005]["class_agree"]]),
            pdmp_l6_ode_mm=np.array([pdmp_summary["Loopy6_k075"]["ode_mm"]]),
            pdmp_l6_ode_nm=np.array([pdmp_summary["Loopy6_k075"]["ode_nm"]]),
            pdmp_l6_02_mm=np.array([pdmp_summary["Loopy6_k075"]["by_eta"][0.02]["mm"]]),
            pdmp_l6_02_nm=np.array([pdmp_summary["Loopy6_k075"]["by_eta"][0.02]["nm"]]),
            pdmp_l6_02_agree=np.array([pdmp_summary["Loopy6_k075"]["by_eta"][0.02]["class_agree"]]),
            pdmp_l6_005_mm=np.array([pdmp_summary["Loopy6_k075"]["by_eta"][0.005]["mm"]]),
            pdmp_l6_005_nm=np.array([pdmp_summary["Loopy6_k075"]["by_eta"][0.005]["nm"]]),
            pdmp_l6_005_agree=np.array([pdmp_summary["Loopy6_k075"]["by_eta"][0.005]["class_agree"]]),
            **(
                {
                    "pdmp_c6_lo_ode_pm": np.array([pdmp_summary["C6_mu012"]["ode_pm"]]),
                    "pdmp_c6_lo_01_pm": np.array([pdmp_summary["C6_mu012"]["by_eta"][0.01]["pm"]]),
                    "pdmp_c6_lo_01_agree": np.array([pdmp_summary["C6_mu012"]["by_eta"][0.01]["class_agree"]]),
                }
                if mode == "full" else {}
            ),
        )

        assert kkt_mismatches == 0 and et_mismatches == 0
        assert float(np.min(path_conv[0])) > 0.98 and float(np.min(tree_conv[0])) > 0.98
        assert float(np.min(path_conv[1])) > 0.80 and float(np.min(tree_conv[1])) > 0.80


if __name__ == "__main__":
    run(mode="quick")
