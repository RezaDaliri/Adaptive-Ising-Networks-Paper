"""
experiments/exp08_master_and_pdmp.py
------------------------------------
Time-Dependent 2^N Master Equation, Single-Dimer Duhamel Bound, & Coupled PDMP:
  1. C6 3-dimer matching-face master equation tracking (G_M-sym q0), P4 G_M-broken
     negative control, and K=4 ordered star.
  2. Coupled PDMP vs exact ODE on C6 face across eta (240 seeds in full) verifying
     both O(eta) mean bias and O(sqrt(eta)) pathwise fluctuations.
  3. N-independence scaling test on matching faces P_4, P_8, P_16, P_32.
  4. Interior-start PDMP on P4 & stochastic two-step destabilization check on C6.
"""

import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from core.graphs import (
    make_path_graph, make_cycle_graph, make_star,
    make_c4_plus_chord, enumerate_maximal_matchings,
)
from core.exact import exact_observables
from core.tree import FastTreeEvaluator
from core.theory import dimer_root, dimer_and_mm_thresholds
from core.ode import integrate_log_ode
from core.adiabatic import (
    evolve_master_equation_adiabatic, run_coupled_pdmp, run_continuous_pdmp_matching_face,
)
from core.io import CoreLogger


def _pdmp_worker(task):
    return run_coupled_pdmp(
        task["graph"], task["W0"], active_mask=task["active_mask"],
        eta=task["eta"], sweeps_per_step=1, tau_max=task["tau_max"],
        gamma=task["gamma"], kappa=task["kappa"], alpha_self=task["alpha_self"],
        mu=task["mu"], burnin_sweeps=task["burnin"], seed=task["seed"],
    )


def _ct_pdmp_worker(task):
    return run_continuous_pdmp_matching_face(
        task["graph"], task["W0"], active_mask=task["active_mask"],
        eta=task["eta"], tau_max=task["tau_max"],
        gamma=task["gamma"], kappa=task["kappa"], alpha_self=task["alpha_self"],
        mu=task["mu"], burnin_t=task["burnin"], seed=task["seed"],
        tau_eval=task["tau_eval"],
    )


def _parallel_run(worker_fn, tasks):
    max_w = min(os.cpu_count() or 1, 8, len(tasks))
    if max_w <= 1:
        return [worker_fn(t) for t in tasks]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as pool:
        return list(pool.map(worker_fn, tasks))


def _interp_pdmp_traj(run_dict, t_target, mask):
    W_sub = run_dict["W"][:, mask]
    if len(run_dict["tau"]) == len(t_target) and np.allclose(run_dict["tau"], t_target, atol=1e-12):
        return W_sub
    return np.column_stack([
        np.interp(t_target, run_dict["tau"], W_sub[:, j]) for j in range(W_sub.shape[1])
    ])


def run(mode="quick"):
    n_seeds_eta = 80 if mode == "quick" else 240
    n_seeds_N = 24 if mode == "quick" else 80
    N_list = np.array([4, 8, 16] if mode == "quick" else [4, 8, 16, 32], dtype=np.int64)

    with CoreLogger("EXP08_MASTER_PDMP", tag=mode) as log:
        log.set_params(
            mode=mode, n_seeds_eta=n_seeds_eta,
            n_seeds_N=n_seeds_N, N_list=N_list.tolist(),
        )

        # 1a. Exact 2^N Master Eq on C6 3-dimer matching face (G_M-symmetric q0)
        C6 = make_cycle_graph(6)
        mm6 = [mk for mk in enumerate_maximal_matchings(C6) if int(np.sum(mk)) == 3][0]
        ad_c6 = evolve_master_equation_adiabatic(
            C6, np.where(mm6, 1.4, 0.0), active_mask=mm6,
            eta=0.005, t_max=10.0, n_eval=61,
            gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2, q0_mode="uniform",
        )

        # 1b. Negative control on P4 2-dimer matching face (globally Z2-even, breaks G_M)
        P4 = make_path_graph(4)
        mm4 = [mk for mk in enumerate_maximal_matchings(P4) if int(np.sum(mk)) == 2][0]
        ad_p4_neg = evolve_master_equation_adiabatic(
            P4, np.where(mm4, 1.8, 0.0), active_mask=mm4,
            eta=0.002, t_max=10.0, n_eval=61,
            gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2, q0_mode="z2_even_gM_broken",
        )

        # 1c. Connected ordered Star K=4 (global Z2 even-sector bound)
        S4 = make_star(4)
        ad_s4 = evolve_master_equation_adiabatic(
            S4, np.full(4, 1.4), eta=0.005, t_max=10.0, n_eval=61,
            gamma=0.3, mu=0.2, kappa=1.0, alpha_self=0.5, q0_mode="uniform",
        )

        # 1d. Branch 1: Uniform Dobrushin contraction on loopy C4+chord (Z2-odd q0)
        G_dob = make_c4_plus_chord()
        ad_dob = evolve_master_equation_adiabatic(
            G_dob, np.full(G_dob.M, 0.12), eta=0.005, t_max=10.0, n_eval=61,
            gamma=1.0, mu=0.05, kappa=0.8, alpha_self=6.0, q0_mode="z2_odd_asym",
        )

        log.log(
            f"  [8.1a] C6 matching face (G_M sym): gamma_min_inv={ad_c6['gamma_min_inv']:.3f}, "
            f"max(sqrt_chi2/bnd)[t>0]={np.max(ad_c6['sqrt_chi2'][1:] / ad_c6['sqrt_chi2_bound_inv'][1:]):.4f}, "
            f"max(dimer_err/duhamel)[t>0]={np.max(ad_c6['max_act_corr_err'][1:] / np.maximum(ad_c6['single_dimer_duhamel_bnd'][1:], 1e-15)):.4f}, "
            f"max|inact_corr|={np.max(ad_c6['max_inact_corr']):.2e}"
        )
        log.log(
            f"  [8.1b] P4 G_M-broken neg control: sqrt_chi2(end)={ad_p4_neg['sqrt_chi2'][-1]:.4f} "
            f"> inv_bnd(end)={ad_p4_neg['sqrt_chi2_bound_inv'][-1]:.4f}, "
            f"max(dimer_err/duhamel)[t>0]={np.max(ad_p4_neg['max_act_corr_err'][1:] / np.maximum(ad_p4_neg['single_dimer_duhamel_bnd'][1:], 1e-15)):.4f}, "
            f"dimer_err(end)={ad_p4_neg['max_act_corr_err'][-1]:.4f} <= duhamel={ad_p4_neg['single_dimer_duhamel_bnd'][-1]:.4f}"
        )
        log.log(
            f"  [8.1c] Ordered Star K=4: gamma_min_even={ad_s4['gamma_min_even']:.3f}, "
            f"max(sqrt_chi2/bnd)[t>0]={np.max(ad_s4['sqrt_chi2'][1:] / ad_s4['sqrt_chi2_bound_even'][1:]):.4f}"
        )
        log.log(
            f"  [8.1d] Dobrushin C4+chord (Z2-odd q0): delta_Dob={ad_dob['delta_dob_min']:.3f}, "
            f"max(edge_err/dob_bnd)={np.max(ad_dob['max_corr_err'] / ad_dob['dobrushin_edge_bnd']):.4f}"
        )

        # 2. Coupled PDMP vs exact-Gibbs ODE on C6 matching face across eta
        tau_max_face = 8.0
        W0_c6 = np.where(mm6, 1.2, 0.0)
        ode_c6 = integrate_log_ode(
            lambda W: exact_observables(C6, W, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2)["g"],
            W0_c6, tau_max=tau_max_face, active_mask=mm6, n_eval=201,
        )
        etas = np.array([0.04, 0.02, 0.01, 0.005])
        tasks = [
            {"graph": C6, "W0": W0_c6, "active_mask": mm6, "eta": float(e),
             "tau_max": tau_max_face, "gamma": 1.0, "kappa": 0.8, "alpha_self": 1.2,
             "mu": 0.1, "burnin": 40, "seed": 8000 + 1000 * idx + s}
            for idx, e in enumerate(etas) for s in range(n_seeds_eta)
        ]
        raw = _parallel_run(_pdmp_worker, tasks)

        mean_traj_err = np.empty(len(etas))
        mean_traj_err_sem = np.empty(len(etas))
        sup_rms = np.empty(len(etas))
        tail_bias = np.empty(len(etas))
        tail_bias_sem = np.empty(len(etas))
        tail_std = np.empty(len(etas))
        pdmp_mean_W_by_eta = {}
        w_ode_sym = np.mean(ode_c6["W"][:, mm6], axis=1)
        w_ode_final = float(np.mean(ode_c6["W_final"][mm6]))

        for idx, e in enumerate(etas):
            runs_e = raw[idx * n_seeds_eta:(idx + 1) * n_seeds_eta]
            W_stack = np.array([_interp_pdmp_traj(r, ode_c6["t"], mm6) for r in runs_e], dtype=float)
            W_mean_traj = np.mean(W_stack, axis=0)
            pdmp_mean_W_by_eta[float(e)] = W_mean_traj[:, 0]

            seed_dimer_avg = np.mean(W_stack, axis=2)  # average 3 symmetric dimers per seed
            diff_1d = np.abs(np.mean(seed_dimer_avg, axis=0) - w_ode_sym)
            t_pk = int(np.argmax(diff_1d))
            mean_traj_err[idx] = float(diff_1d[t_pk])
            mean_traj_err_sem[idx] = float(np.std(seed_dimer_avg[:, t_pk], ddof=1) / np.sqrt(n_seeds_eta))

            sq_sup = np.max((W_stack - ode_c6["W"][None, :, mm6]) ** 2, axis=1)
            sup_rms[idx] = float(np.sqrt(np.mean(sq_sup)))

            seed_tail_means = np.mean(W_stack[:, 100:, :], axis=(1, 2))
            tail_bias[idx] = abs(float(np.mean(seed_tail_means)) - w_ode_final)
            tail_bias_sem[idx] = float(np.std(seed_tail_means, ddof=1) / np.sqrt(n_seeds_eta))
            tail_std[idx] = float(np.std(W_stack[:, 100:, :]))

            log.log(
                f"  [8.2] PDMP C6 face (n={n_seeds_eta}) eta={e:.3f}: "
                f"sup_rms={sup_rms[idx]:.4f}, "
                f"max_mean_err={mean_traj_err[idx]:.4f}+/-{mean_traj_err_sem[idx]:.4f}, "
                f"tail_bias={tail_bias[idx]:.4f}+/-{tail_bias_sem[idx]:.4f}, fluc_std={tail_std[idx]:.4f}"
            )

        # 2b. Exact continuous-time Gillespie PDMP control on C6 face
        ct_tasks = [
            {"graph": C6, "W0": W0_c6, "active_mask": mm6, "eta": float(e),
             "tau_max": tau_max_face, "gamma": 1.0, "kappa": 0.8, "alpha_self": 1.2,
             "mu": 0.1, "burnin": 40.0, "seed": 18000 + 1000 * idx + s, "tau_eval": ode_c6["t"]}
            for idx, e in enumerate(etas) for s in range(n_seeds_eta)
        ]
        ct_raw = _parallel_run(_ct_pdmp_worker, ct_tasks)
        ct_sup_rms = np.empty(len(etas))
        ct_mean_traj_err = np.empty(len(etas))
        ct_mean_traj_err_sem = np.empty(len(etas))
        ct_tail_bias = np.empty(len(etas))
        ct_tail_bias_sem = np.empty(len(etas))
        ct_tail_std = np.empty(len(etas))

        for idx, e in enumerate(etas):
            runs_ct = ct_raw[idx * n_seeds_eta:(idx + 1) * n_seeds_eta]
            W_ct = np.array([r["W"][:, mm6] for r in runs_ct], dtype=float)
            seed_dimer_avg = np.mean(W_ct, axis=2)
            diff_1d = np.abs(np.mean(seed_dimer_avg, axis=0) - w_ode_sym)
            t_pk = int(np.argmax(diff_1d))
            ct_mean_traj_err[idx] = float(diff_1d[t_pk])
            ct_mean_traj_err_sem[idx] = float(np.std(seed_dimer_avg[:, t_pk], ddof=1) / np.sqrt(n_seeds_eta))
            ct_sup_rms[idx] = float(np.sqrt(np.mean(np.max((W_ct - ode_c6["W"][None, :, mm6]) ** 2, axis=1))))
            seed_tail_means = np.mean(W_ct[:, 100:, :], axis=(1, 2))
            ct_tail_bias[idx] = abs(float(np.mean(seed_tail_means)) - w_ode_final)
            ct_tail_bias_sem[idx] = float(np.std(seed_tail_means, ddof=1) / np.sqrt(n_seeds_eta))
            ct_tail_std[idx] = float(np.std(W_ct[:, 100:, :]))
            log.log(
                f"  [8.2-CT] Gillespie PDMP C6 (n={n_seeds_eta}) eta={e:.3f}: "
                f"sup_rms={ct_sup_rms[idx]:.4f}, "
                f"max_mean_err={ct_mean_traj_err[idx]:.4f}+/-{ct_mean_traj_err_sem[idx]:.4f}, "
                f"tail_bias={ct_tail_bias[idx]:.4f}+/-{ct_tail_bias_sem[idx]:.4f}, fluc_std={ct_tail_std[idx]:.4f}"
            )

        # 3. N-independence test on matching faces P_4, P_8, P_16, P_32 (eta=0.02, burnin=40)
        scale_mean_err = np.empty(len(N_list))
        scale_mean_err_sem = np.empty(len(N_list))
        scale_fluc_std = np.empty(len(N_list))
        ct_scale_mean_err = np.empty(len(N_list))
        ct_scale_mean_err_sem = np.empty(len(N_list))
        ct_scale_fluc_std = np.empty(len(N_list))
        for i_n, N_val in enumerate(N_list):
            PN = make_path_graph(int(N_val))
            mmN = np.zeros(PN.M, dtype=bool)
            mmN[0::2] = True  # N/2 disjoint dimers
            W0_N = np.where(mmN, 1.4, 0.0)
            evN = FastTreeEvaluator(PN, gamma=1.0, mu=0.1, kappa=0.8, alpha_self=1.2)
            odeN = integrate_log_ode(evN.g, W0_N, tau_max=8.0, active_mask=mmN, n_eval=201)

            tasks_N = [
                {"graph": PN, "W0": W0_N, "active_mask": mmN, "eta": 0.02,
                 "tau_max": 8.0, "gamma": 1.0, "kappa": 0.8, "alpha_self": 1.2,
                 "mu": 0.1, "burnin": 40, "seed": 95000 + 1000 * i_n + s}
                for s in range(n_seeds_N)
            ]
            runs_N = _parallel_run(_pdmp_worker, tasks_N)
            W_st_N = np.array([_interp_pdmp_traj(r, odeN["t"], mmN) for r in runs_N], dtype=float)
            mean_over_seeds = np.mean(W_st_N, axis=0)  # (201, N/2)
            per_tau_avg_err = np.mean(np.abs(mean_over_seeds - odeN["W"][:, mmN]), axis=1)
            k_pk = int(np.argmax(per_tau_avg_err))
            scale_mean_err[i_n] = float(per_tau_avg_err[k_pk])
            seed_dimer_avg = np.mean(W_st_N[:, k_pk, :], axis=1)
            scale_mean_err_sem[i_n] = float(np.std(seed_dimer_avg, ddof=1) / np.sqrt(n_seeds_N))
            scale_fluc_std[i_n] = float(np.mean(np.std(W_st_N[:, 100:, :], axis=(0, 1))))
            log.log(
                f"  [8.3] N-independence P_{int(N_val)} ({int(N_val)//2} dimers, eta=0.02): "
                f"mean_err={scale_mean_err[i_n]:.4f}+/-{scale_mean_err_sem[i_n]:.4f}, "
                f"fluc_std={scale_fluc_std[i_n]:.4f}"
            )

            ct_tasks_N = [
                {"graph": PN, "W0": W0_N, "active_mask": mmN, "eta": 0.02,
                 "tau_max": 8.0, "gamma": 1.0, "kappa": 0.8, "alpha_self": 1.2,
                 "mu": 0.1, "burnin": 40.0, "seed": 195000 + 1000 * i_n + s, "tau_eval": odeN["t"]}
                for s in range(n_seeds_N)
            ]
            ct_runs_N = _parallel_run(_ct_pdmp_worker, ct_tasks_N)
            W_ct_N = np.array([r["W"][:, mmN] for r in ct_runs_N], dtype=float)
            ct_mean_seeds = np.mean(W_ct_N, axis=0)
            ct_per_tau = np.mean(np.abs(ct_mean_seeds - odeN["W"][:, mmN]), axis=1)
            k_ct = int(np.argmax(ct_per_tau))
            ct_scale_mean_err[i_n] = float(ct_per_tau[k_ct])
            ct_seed_avg = np.mean(W_ct_N[:, k_ct, :], axis=1)
            ct_scale_mean_err_sem[i_n] = float(np.std(ct_seed_avg, ddof=1) / np.sqrt(n_seeds_N))
            ct_scale_fluc_std[i_n] = float(np.mean(np.std(W_ct_N[:, 100:, :], axis=(0, 1))))
            log.log(
                f"  [8.3-CT] Gillespie N-indep P_{int(N_val)} ({int(N_val)//2} dimers, eta=0.02): "
                f"mean_err={ct_scale_mean_err[i_n]:.4f}+/-{ct_scale_mean_err_sem[i_n]:.4f}, "
                f"fluc_std={ct_scale_fluc_std[i_n]:.4f}"
            )

        # 4. Generic interior-start PDMP vs exact ODE on P4 & C6 stochastic two-step check
        W0_p4 = np.array([0.45, 0.15, 0.55])
        ode_p4 = integrate_log_ode(
            lambda W: exact_observables(P4, W, gamma=1.0, kappa=0.2, alpha_self=0.0, mu=0.1)["g"],
            W0_p4, tau_max=20.0, n_eval=201,
        )
        pdmp_p4 = run_coupled_pdmp(
            P4, W0_p4, eta=0.005, sweeps_per_step=1, tau_max=20.0,
            gamma=1.0, kappa=0.2, alpha_self=0.0, mu=0.1, burnin_sweeps=40, seed=99,
        )
        p4_tail_diff = float(np.max(np.abs(np.mean(pdmp_p4["W"][120:], axis=0) - ode_p4["W_final"])))

        # C6 stochastic two-step check from perturbed non-PM maximal matching (eps=0.02 on inactive edges)
        th6 = dimer_and_mm_thresholds(gamma=1.0, kappa=0.8, alpha_self=1.2)
        mm6_free = [mk for mk in enumerate_maximal_matchings(C6) if int(np.sum(mk)) == 2][0]
        mu_lo = 0.08
        mu_mid = 0.35
        yd_lo = dimer_root(mu=mu_lo, gamma=1.0, kappa=0.8, alpha_self=1.2)
        yd_mid = dimer_root(mu=mu_mid, gamma=1.0, kappa=0.8, alpha_self=1.2)
        pdmp_c6_lo = run_coupled_pdmp(
            C6, np.where(mm6_free, yd_lo, 0.02), eta=0.01, sweeps_per_step=1, tau_max=50.0,
            gamma=1.0, kappa=0.8, alpha_self=1.2, mu=mu_lo, burnin_sweeps=40, seed=301,
        )
        pdmp_c6_mid = run_coupled_pdmp(
            C6, np.where(mm6_free, yd_mid, 0.02), eta=0.01, sweeps_per_step=1, tau_max=50.0,
            gamma=1.0, kappa=0.8, alpha_self=1.2, mu=mu_mid, burnin_sweeps=40, seed=302,
        )
        n_act_lo = int(np.sum(pdmp_c6_lo["W_final"] > 0.05))
        n_act_mid = int(np.sum(pdmp_c6_mid["W_final"] > 0.05))
        log.log(f"  [8.4] PDMP P4 interior tail diff = {p4_tail_diff:.4f}")
        log.log(
            f"  [8.4] PDMP C6 non-PM stability (mu_mm={th6['mu_mm']:.3f}): "
            f"mu={mu_lo}->n_act={n_act_lo}, mu={mu_mid}->n_act={n_act_mid}"
        )

        log.save_npz(
            "data",
            t_c6=ad_c6["t"], c6_chi2=ad_c6["sqrt_chi2"], c6_bnd_inv=ad_c6["sqrt_chi2_bound_inv"],
            c6_dimer_err=ad_c6["max_act_corr_err"], c6_duhamel_bnd=ad_c6["single_dimer_duhamel_bnd"],
            t_p4_neg=ad_p4_neg["t"], p4n_chi2=ad_p4_neg["sqrt_chi2"], p4n_bnd_inv=ad_p4_neg["sqrt_chi2_bound_inv"],
            p4n_dimer_err=ad_p4_neg["max_act_corr_err"], p4n_duhamel_bnd=ad_p4_neg["single_dimer_duhamel_bnd"],
            t_s4=ad_s4["t"], s4_chi2=ad_s4["sqrt_chi2"], s4_bnd_even=ad_s4["sqrt_chi2_bound_even"],
            t_dob=ad_dob["t"], dob_edge_err=ad_dob["max_corr_err"], dob_edge_bnd=ad_dob["dobrushin_edge_bnd"],
            tau_c6_ode=ode_c6["t"], w_c6_ode=ode_c6["W"][:, mm6][:, 0],
            etas=etas, sup_rms=sup_rms,
            mean_traj_err=mean_traj_err, mean_traj_err_sem=mean_traj_err_sem,
            tail_bias=tail_bias, tail_bias_sem=tail_bias_sem, tail_std=tail_std,
            ct_sup_rms=ct_sup_rms,
            ct_mean_traj_err=ct_mean_traj_err, ct_mean_traj_err_sem=ct_mean_traj_err_sem,
            ct_tail_bias=ct_tail_bias, ct_tail_bias_sem=ct_tail_bias_sem, ct_tail_std=ct_tail_std,
            w_pdmp_004=pdmp_mean_W_by_eta[0.04], w_pdmp_0005=pdmp_mean_W_by_eta[0.005],
            N_list=N_list, scale_mean_err=scale_mean_err,
            scale_mean_err_sem=scale_mean_err_sem, scale_fluc_std=scale_fluc_std,
            ct_scale_mean_err=ct_scale_mean_err,
            ct_scale_mean_err_sem=ct_scale_mean_err_sem, ct_scale_fluc_std=ct_scale_fluc_std,
            tau_p4=ode_p4["t"], W_p4_ode=ode_p4["W"], tau_p4_pdmp=pdmp_p4["tau"], W_p4_pdmp=pdmp_p4["W"],
            n_act_c6_lo=np.array([n_act_lo]), n_act_c6_mid=np.array([n_act_mid]),
        )
        assert np.all(ad_c6["sqrt_chi2"] <= ad_c6["sqrt_chi2_bound_inv"] + 1e-12)
        assert np.all(ad_s4["sqrt_chi2"] <= ad_s4["sqrt_chi2_bound_even"] + 1e-12)
        assert ad_dob["delta_dob_min"] > 0.2 and np.all(ad_dob["max_corr_err"] <= ad_dob["dobrushin_edge_bnd"] + 1e-12)
        assert np.all(ad_p4_neg["max_act_corr_err"] <= ad_p4_neg["single_dimer_duhamel_bnd"] + 1e-12)
        assert ad_p4_neg["sqrt_chi2"][-1] > 2.0 * ad_p4_neg["sqrt_chi2_bound_inv"][-1]
        assert tail_std[-1] < tail_std[0] and sup_rms[-1] < sup_rms[0]
        assert ct_tail_std[-1] < ct_tail_std[0] and ct_sup_rms[-1] < ct_sup_rms[0]
        assert p4_tail_diff < 0.08 and n_act_lo == 2 and n_act_mid >= 3
