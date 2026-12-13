"""
experiments/exp04_basin_reachability.py
---------------------------------------
Dynamical accessibility & basin-of-attraction scans from generic
strictly positive initial weights W(0) > 0 across kappa and mu,
with per-ensemble sensitivity breakdown (Uniform, Log-uniform, Near-homog.).
"""

import time
import numpy as np

from core.graphs import (
    make_path_graph, make_cycle_graph, make_random_tree,
    make_two_triangles_bridge, enumerate_maximal_matchings,
)
from core.theory import dimer_and_mm_thresholds
from core.ode import scan_basins
from core.io import CoreLogger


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


def run(mode="quick"):
    n_starts = 80 if mode == "quick" else 300
    with CoreLogger("EXP04_BASIN_SCAN", tag=mode) as log:
        log.set_params(mode=mode, n_starts=n_starts)

        ens_names = ["Uniform[0.05,1.2]", "Log-unif[0.01,1.5]", "Near-homog[0.5]"]
        ens_counts = np.array([sum(1 for s in range(n_starts) if s % 3 == k) for k in range(3)], dtype=np.int64)

        graphs_cfg = [
            ("P5", make_path_graph(5), "auto"),
            ("C5", make_cycle_graph(5), "auto"),
            ("C6", make_cycle_graph(6), "auto"),
            ("AsymTree6", make_random_tree(6, seed=7), "auto"),
            ("Loopy6", make_two_triangles_bridge(), "auto"),
        ]
        kappas = np.array([0.10, 0.25, 0.50, 0.75, 1.00])
        mm_frac = np.empty((len(graphs_cfg), len(kappas)))
        mm_frac_ens = np.empty((len(graphs_cfg), len(kappas), 3))
        conv_frac = np.empty((len(graphs_cfg), len(kappas)))
        distinct_obs = np.empty((len(graphs_cfg), len(kappas)), dtype=np.int64)

        log.log(f"  [4.1] Basin scan across kappa (alpha_self=0, mu=0.1, n_starts={n_starts}):")
        for i, (gname, G, eng) in enumerate(graphs_cfg):
            tg = time.time()
            starts = _make_starts(G.M, n_starts, seed=400 + i)
            n_mm_tot = len(enumerate_maximal_matchings(G))
            for j, kap in enumerate(kappas):
                bs = scan_basins(
                    G, starts, engine=eng, beta=1.0, gamma=1.0,
                    mu=0.1, kappa=float(kap), alpha_self=0.0,
                    tau1=250.0, tau2=1250.0, prune_thresh=1e-5, tol_g=1e-6,
                )
                mm_frac[i, j] = bs["mm_capture_fraction"]
                conv_frac[i, j] = bs["n_converged"] / float(bs["n_total"])
                distinct_obs[i, j] = bs["n_distinct_mm_observed"]
                for k_ens in range(3):
                    cnt_k = max(int(ens_counts[k_ens]), 1)
                    n_mm_k = sum(
                        1 for idx_s, r in enumerate(bs["runs"])
                        if (idx_s % 3 == k_ens) and r["converged"] and r["is_maximal_matching"]
                    )
                    mm_frac_ens[i, j, k_ens] = n_mm_k / float(cnt_k)
            log.log(
                f"    {gname:<10s} (N_MM={n_mm_tot}, {time.time() - tg:.2f}s): "
                f"mm_frac={np.round(mm_frac[i], 3)}, distinct={distinct_obs[i].tolist()}, "
                f"conv_min={np.min(conv_frac[i]):.3f}"
            )
            if np.min(mm_frac[i]) < 1.0:
                for j, kap in enumerate(kappas):
                    if mm_frac[i, j] < 1.0:
                        log.log(
                            f"      kap={kap:.2f} by-ens {ens_names}: "
                            f"{np.round(mm_frac_ens[i, j] * 100.0, 1).tolist()}%"
                        )

        C6 = make_cycle_graph(6)
        th = dimer_and_mm_thresholds(gamma=1.0, kappa=0.8, alpha_self=1.2)
        mms_c6 = enumerate_maximal_matchings(C6)
        pm_bits = {"".join("1" if b else "0" for b in mk) for mk in mms_c6 if int(np.sum(mk)) == 3}
        free_bits = {"".join("1" if b else "0" for b in mk) for mk in mms_c6 if int(np.sum(mk)) < 3}

        mus_b = np.array([0.05, 0.12, 0.28, 0.52, 0.90])
        starts_c6 = _make_starts(C6.M, n_starts, seed=499)
        pm_cap = np.empty_like(mus_b)
        free_cap = np.empty_like(mus_b)
        other_cap = np.empty_like(mus_b)
        c6_conv = np.empty_like(mus_b)
        pm_cap_ens = np.empty((len(mus_b), 3))
        free_cap_ens = np.empty((len(mus_b), 3))
        other_cap_ens = np.empty((len(mus_b), 3))

        log.log(f"  [4.2] C6 basin capture vs mu (mu_mm={th['mu_mm']:.4f}, mu_bridge={th['mu_bridge']:.4f}):")
        for idx, mv in enumerate(mus_b):
            bs = scan_basins(
                C6, starts_c6, engine="auto", beta=1.0, gamma=1.0,
                mu=float(mv), kappa=0.8, alpha_self=1.2,
                tau1=250.0, tau2=1250.0, prune_thresh=1e-5, tol_g=1e-6,
            )
            n_pm = sum(cnt for b, cnt in bs["mm_support_counts"].items() if b in pm_bits)
            n_fr = sum(cnt for b, cnt in bs["mm_support_counts"].items() if b in free_bits)
            n_ot = bs["n_converged"] - n_pm - n_fr
            pm_cap[idx] = n_pm / float(n_starts)
            free_cap[idx] = n_fr / float(n_starts)
            other_cap[idx] = n_ot / float(n_starts)
            c6_conv[idx] = bs["n_converged"] / float(n_starts)
            for k_ens in range(3):
                cnt_k = max(int(ens_counts[k_ens]), 1)
                runs_k = [r for idx_s, r in enumerate(bs["runs"]) if idx_s % 3 == k_ens and r["converged"]]
                n_pm_k = sum(1 for r in runs_k if r["support_bits"] in pm_bits)
                n_fr_k = sum(1 for r in runs_k if r["support_bits"] in free_bits)
                n_ot_k = len(runs_k) - n_pm_k - n_fr_k
                pm_cap_ens[idx, k_ens] = n_pm_k / float(cnt_k)
                free_cap_ens[idx, k_ens] = n_fr_k / float(cnt_k)
                other_cap_ens[idx, k_ens] = n_ot_k / float(cnt_k)
            log.log(
                f"    mu={mv:.2f}: PM={pm_cap[idx]*100:5.1f}% {np.round(pm_cap_ens[idx]*100,1).tolist()}, "
                f"nonPM_MM={free_cap[idx]*100:5.1f}%, other={other_cap[idx]*100:5.1f}%, conv={c6_conv[idx]*100:5.1f}%"
            )

        log.save_npz(
            "data",
            graph_names=np.array([g[0] for g in graphs_cfg]),
            ens_names=np.array(ens_names), ens_counts=ens_counts,
            kappas=kappas, mm_frac=mm_frac, mm_frac_ens=mm_frac_ens,
            conv_frac=conv_frac, distinct_obs=distinct_obs,
            mus_b=mus_b, pm_cap=pm_cap, free_cap=free_cap, other_cap=other_cap,
            pm_cap_ens=pm_cap_ens, free_cap_ens=free_cap_ens, other_cap_ens=other_cap_ens,
            c6_conv=c6_conv, mu_mm=np.array([th["mu_mm"]]), mu_bridge=np.array([th["mu_bridge"]]),
        )
        assert float(np.min(conv_frac)) > 0.95 and float(np.min(c6_conv)) > 0.95
