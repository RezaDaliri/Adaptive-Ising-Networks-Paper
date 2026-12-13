"""
core/ode.py
-------------
Face-aware RK45 log-weight ODE integrator, chunked early-exit convergence,
true oscillation detector (sign changes of g_e), and parallel BasinScanner
"""

import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import solve_ivp

from core.graphs import classify_matching
from core.exact import FastExactGibbsEvaluator, CycleCosetSolver
from core.tree import FastTreeEvaluator


def integrate_log_ode(rhs_fn, W0, tau_max=100.0, active_mask=None,
                      w_blowup=25.0, n_eval=200, rtol=1e-8, atol=1e-10,
                      prune_thresh=1e-6, tol_g=1e-6):
    """
    Integrate dW_e/dtau = W_e * g_e(W) in log-space u_e = ln(W_e) on active_mask.
    Edges outside active_mask stay identically 0.0 throughout integration.
    """
    W0 = np.asarray(W0, dtype=float)
    M = len(W0)
    if np.any(W0 < 0.0):
        raise ValueError("Initial weights must be non-negative.")

    if active_mask is None:
        act_init = W0 > 0.0
    else:
        act_init = np.asarray(active_mask, dtype=bool)
        if np.any(W0[act_init] <= 0.0):
            raise ValueError("Weights on active_mask must be strictly positive.")

    act_idx = np.where(act_init)[0]
    if len(act_idx) == 0 or tau_max <= 0.0:
        n_pts = max(2, int(n_eval))
        t_grid = np.linspace(0.0, max(0.0, float(tau_max)), n_pts)
        W_traj = np.tile(W0, (n_pts, 1)) if M > 0 else np.empty((n_pts, 0), dtype=float)
        if M > 0:
            W_traj[:, ~act_init] = 0.0
            W_end = W_traj[-1].copy()
            g_end = np.asarray(rhs_fn(W_end), dtype=float)
            eff_act = W_end > prune_thresh
            max_g_act = float(np.max(np.abs(g_end[eff_act]))) if np.any(eff_act) else 0.0
            regrow = bool(np.any(g_end[~eff_act] > 0.0)) if np.any(~eff_act) else False
            conv = (max_g_act < tol_g) and (not regrow)
        else:
            W_end = np.zeros(0, dtype=float)
            max_g_act = 0.0
            conv = True
        return {
            "t": t_grid, "W": W_traj, "W_final": W_end,
            "blew_up": False, "tau_end": float(max(0.0, tau_max)),
            "max_g_active": max_g_act, "converged_fp": conv,
        }

    u0 = np.log(W0[act_idx])
    u_blow = float(np.log(w_blowup))
    u_clip_hi = max(4.0, u_blow + 2.0)

    def _unpack(u_act):
        W_full = np.zeros(M, dtype=float)
        W_full[act_idx] = np.exp(np.minimum(u_act, u_clip_hi))
        return W_full

    def rhs(_tau, u_act):
        g_full = np.asarray(rhs_fn(_unpack(u_act)), dtype=float)
        return g_full[act_idx]

    def blowup_event(_tau, u_act):
        return u_blow - float(np.max(u_act))

    blowup_event.terminal = True
    blowup_event.direction = -1

    sol = solve_ivp(
        rhs, (0.0, float(tau_max)), u0, method="RK45",
        events=blowup_event, rtol=rtol, atol=atol,
        dense_output=(n_eval > 2),
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    blew_up = len(sol.t_events[0]) > 0
    tau_end = float(sol.t[-1])
    if n_eval > 2:
        t_grid = np.linspace(0.0, tau_end, n_eval)
        u_traj = sol.sol(t_grid).T
        W_traj = np.zeros((n_eval, M), dtype=float)
        W_traj[:, act_idx] = np.exp(np.minimum(u_traj, u_clip_hi))
        W_end = W_traj[-1].copy()
    else:
        t_grid = np.array([0.0, tau_end], dtype=float)
        W_end = _unpack(sol.y[:, -1])
        W_start = np.zeros(M, dtype=float)
        W_start[act_idx] = W0[act_idx]
        W_traj = np.vstack([W_start, W_end])

    g_end = np.asarray(rhs_fn(W_end), dtype=float)
    eff_act = W_end > prune_thresh
    max_g_act = float(np.max(np.abs(g_end[eff_act]))) if np.any(eff_act) else 0.0
    regrow = bool(np.any(g_end[~eff_act] > 0.0)) if np.any(~eff_act) else False

    return {
        "t": t_grid,
        "W": W_traj,
        "W_final": W_end,
        "blew_up": blew_up,
        "tau_end": tau_end,
        "max_g_active": max_g_act,
        "converged_fp": (not blew_up) and (max_g_act < tol_g) and (not regrow),
    }


def integrate_until_converged(rhs_fn, W0, chunk_tau=25.0, max_tau=1500.0,
                              active_mask=None, w_blowup=25.0,
                              prune_thresh=1e-5, tol_g=1e-6,
                              rtol=1e-7, atol=1e-9, record_traj=False,
                              n_eval_per_chunk=20):
    """
    Integrate in chunks of chunk_tau and stop immediately upon KKT convergence.
    Locks the active face across chunks so zero edges remain identically 0.0.
    """
    W0 = np.asarray(W0, dtype=float)
    fixed_act = (W0 > 0.0) if active_mask is None else np.asarray(active_mask, dtype=bool)
    W_cur = W0.copy()
    W_cur[~fixed_act] = 0.0

    tau_total = 0.0
    n_chunks = max(1, int(np.ceil(max_tau / chunk_tau)))
    out = None
    t_hist = [np.array([0.0], dtype=float)] if record_traj else None
    W_hist = [W_cur.copy()[None, :]] if record_traj else None
    n_ev = int(n_eval_per_chunk) if record_traj else 2

    for _ in range(n_chunks):
        dt = min(chunk_tau, max_tau - tau_total)
        if dt <= 1e-12:
            break
        out = integrate_log_ode(
            rhs_fn, W_cur, tau_max=dt, active_mask=fixed_act,
            w_blowup=w_blowup, n_eval=n_ev, rtol=rtol, atol=atol,
            prune_thresh=prune_thresh, tol_g=tol_g,
        )
        if record_traj:
            t_hist.append(tau_total + out["t"][1:])
            W_hist.append(out["W"][1:])
        tau_total += out["tau_end"]
        W_cur = out["W_final"].copy()
        if out["converged_fp"] or out["blew_up"]:
            break
        W_cur[fixed_act] = np.maximum(W_cur[fixed_act], 1e-100)
        W_cur[~fixed_act] = 0.0

    if out is None:
        out = integrate_log_ode(
            rhs_fn, W_cur, tau_max=0.0, active_mask=fixed_act,
            prune_thresh=prune_thresh, tol_g=tol_g,
        )
    out["tau_end"] = tau_total
    if record_traj and t_hist is not None:
        out["t"] = np.concatenate(t_hist)
        out["W"] = np.vstack(W_hist)
    return out


def integrate_two_stage(rhs_fn, W0, tau1=250.0, tau2=1250.0,
                        prune_thresh=1e-6, tol_g=1e-6, **kwargs):
    """Compatibility wrapper calling chunked integrate_until_converged."""
    return integrate_until_converged(
        rhs_fn, W0, chunk_tau=min(40.0, float(tau1)), max_tau=float(tau1 + tau2),
        prune_thresh=prune_thresh, tol_g=tol_g,
        rtol=kwargs.get("rtol", 1e-7), atol=kwargs.get("atol", 1e-9),
        active_mask=kwargs.get("active_mask", None),
        w_blowup=kwargs.get("w_blowup", 25.0),
        record_traj=kwargs.get("record_traj", False),
    )


def analyze_trajectory_oscillation(rhs_fn, W_traj, tail_frac=0.5,
                                   ptp_tol=1e-5, active_tol=1e-7, min_swings=3):
    """
    Distinguish genuine sustained oscillations from slow monotonic relaxation
    or numerical solver ripple using a zigzag swing counter on W_e(tau):
    only alternating peak-to-trough reversals larger than `ptp_tol` count.
    """
    W_traj = np.asarray(W_traj, dtype=float)
    n_pts, M = W_traj.shape
    start = max(0, min(n_pts - 2, int((1.0 - tail_frac) * n_pts)))
    W_tail = W_traj[start:]
    if len(W_tail) < 4 or M == 0:
        return {"tail_ptp": 0.0, "max_swings": 0, "is_oscillating": False}

    tail_ptp = float(np.max(np.ptp(W_tail, axis=0)))
    max_swings = 0
    for e in range(M):
        w = W_tail[:, e]
        if np.max(w) <= active_tol:
            continue
        min_v = max_v = float(w[0])
        trend = 0
        extreme = float(w[0])
        swings = 0
        for val in w[1:]:
            v = float(val)
            if trend == 0:
                if v < min_v:
                    min_v = v
                if v > max_v:
                    max_v = v
                if v - min_v > ptp_tol:
                    trend = 1
                    extreme = v
                elif max_v - v > ptp_tol:
                    trend = -1
                    extreme = v
            elif trend == 1:
                if v > extreme:
                    extreme = v
                elif extreme - v > ptp_tol:
                    swings += 1
                    trend = -1
                    extreme = v
            else:
                if v < extreme:
                    extreme = v
                elif v - extreme > ptp_tol:
                    swings += 1
                    trend = 1
                    extreme = v
        max_swings = max(max_swings, swings)

    is_osc = bool(tail_ptp > ptp_tol and max_swings >= min_swings)
    return {"tail_ptp": tail_ptp, "max_swings": max_swings, "is_oscillating": is_osc}


def _make_rhs_evaluator(G, engine, params):
    if engine == "auto":
        if G.is_forest():
            return FastTreeEvaluator(G, **params).g
        if G.N <= 10:
            return FastExactGibbsEvaluator(G, **params).g
        cs = CycleCosetSolver(G)
        return lambda W: cs.observables(W, **params)["g"]
    if engine == "tree":
        return FastTreeEvaluator(G, **params).g
    if engine == "coset":
        cs = CycleCosetSolver(G)
        return lambda W: cs.observables(W, **params)["g"]
    return FastExactGibbsEvaluator(G, **params).g


def _basin_batch_worker(batch_task):
    G = batch_task["graph"]
    rhs = _make_rhs_evaluator(G, batch_task["engine"], batch_task["params"])
    max_tau = batch_task["max_tau"]
    prune_thresh = batch_task["prune_thresh"]
    tol_g = batch_task["tol_g"]

    batch_out = []
    for W0 in batch_task["W0_list"]:
        out = integrate_until_converged(
            rhs, W0, chunk_tau=25.0, max_tau=max_tau,
            prune_thresh=prune_thresh, tol_g=tol_g,
        )
        Wf = out["W_final"]
        supp = Wf > prune_thresh
        info = classify_matching(G, supp)
        batch_out.append({
            "W_final": Wf,
            "support_bits": "".join("1" if b else "0" for b in supp),
            "converged": bool(out["converged_fp"]),
            "blew_up": bool(out["blew_up"]),
            "is_matching": info["is_matching"],
            "is_maximal_matching": info["is_maximal"],
            "is_perfect_matching": info["is_perfect"],
            "n_active": int(np.sum(supp)),
        })
    return batch_out


def scan_basins(graph, starts_list, engine="auto", beta=1.0, gamma=1.0,
                mu=0.1, kappa=0.4, alpha_self=1.2,
                tau1=250.0, tau2=1250.0, prune_thresh=1e-5, tol_g=1e-6,
                n_workers=None):
    """Fast batched basin-of-attraction scan from generic positive weights."""
    params = dict(beta=beta, gamma=gamma, mu=mu, kappa=kappa, alpha_self=alpha_self)
    max_tau = float(tau1 + tau2)
    starts = [np.asarray(W0, dtype=float) for W0 in starts_list]
    n_tot = len(starts)

    if n_workers is None:
        n_workers = 1 if n_tot <= 100 else min(os.cpu_count() or 1, 4)

    if n_workers <= 1:
        res = _basin_batch_worker({
            "graph": graph, "W0_list": starts, "engine": engine,
            "params": params, "max_tau": max_tau,
            "prune_thresh": prune_thresh, "tol_g": tol_g,
        })
    else:
        chunks = np.array_split(np.arange(n_tot), n_workers)
        tasks = [
            {"graph": graph, "W0_list": [starts[int(i)] for i in ch],
             "engine": engine, "params": params, "max_tau": max_tau,
             "prune_thresh": prune_thresh, "tol_g": tol_g}
            for ch in chunks if len(ch) > 0
        ]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as pool:
            res = []
            for part in pool.map(_basin_batch_worker, tasks):
                res.extend(part)

    n_conv = sum(1 for r in res if r["converged"])
    n_mm = sum(1 for r in res if r["converged"] and r["is_maximal_matching"])
    n_nonmax = sum(1 for r in res if r["converged"] and r["is_matching"] and not r["is_maximal_matching"])
    n_nonmatch = sum(1 for r in res if r["converged"] and not r["is_matching"])

    mm_counts = {}
    for r in res:
        if r["converged"] and r["is_maximal_matching"]:
            b = r["support_bits"]
            mm_counts[b] = mm_counts.get(b, 0) + 1

    return {
        "n_total": n_tot, "n_converged": n_conv,
        "n_maximal_matching": n_mm, "n_nonmaximal_matching": n_nonmax,
        "n_nonmatching": n_nonmatch,
        "mm_capture_fraction": n_mm / max(n_tot, 1),
        "n_distinct_mm_observed": len(mm_counts),
        "mm_support_counts": mm_counts,
        "runs": res,
    }
