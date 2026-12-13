"""
experiments/exp07_adiabatic_gaps.py
-----------------------------------
Adiabatic Spectral Gap Separation :
  1. Matching faces (P4 2-dimer, C6 3-dimer, homogeneous & inhomogeneous):
     Delta_inv = 2 identically vs exponential decay of global Delta_even and Delta_odd.
  2. Connected stars (K=1..6): Delta_even >= 1 vs exponential decay of Delta_odd.
"""

import numpy as np

from core.graphs import make_path_graph, make_cycle_graph, make_star, enumerate_maximal_matchings
from core.adiabatic import exact_glauber_gaps
from core.io import CoreLogger


def run(mode="quick"):
    with CoreLogger("EXP07_ADIABATIC_GAPS", tag=mode) as log:
        n_w = 14 if mode == "quick" else 22
        ws = np.linspace(0.1, 2.4, n_w)
        log.set_params(mode=mode, n_w=n_w)

        P4 = make_path_graph(4)
        mm4 = [mk for mk in enumerate_maximal_matchings(P4) if int(np.sum(mk)) == 2][0]
        C6 = make_cycle_graph(6)
        mm6 = [mk for mk in enumerate_maximal_matchings(C6) if int(np.sum(mk)) == 3][0]

        p4_inv, p4_even, p4_odd = np.empty(n_w), np.empty(n_w), np.empty(n_w)
        c6_inv, c6_even, c6_odd = np.empty(n_w), np.empty(n_w), np.empty(n_w)
        for i, w in enumerate(ws):
            g4 = exact_glauber_gaps(P4, np.where(mm4, float(w), 0.0), matching_mask=mm4)
            p4_inv[i], p4_even[i], p4_odd[i] = g4["delta_inv"], g4["delta_even"], g4["delta_odd"]

            g6 = exact_glauber_gaps(C6, np.where(mm6, float(w), 0.0), matching_mask=mm6)
            c6_inv[i], c6_even[i], c6_odd[i] = g6["delta_inv"], g6["delta_even"], g6["delta_odd"]

        W_het = np.zeros(C6.M, dtype=float)
        W_het[mm6] = np.array([0.4, 1.2, 2.0])
        g6_het = exact_glauber_gaps(C6, W_het, matching_mask=mm6)

        K_stars = np.array([1, 2, 3, 4, 5, 6] if mode == "full" else [1, 2, 3, 4], dtype=np.int64)
        star_even = np.empty((len(K_stars), n_w))
        star_odd = np.empty((len(K_stars), n_w))
        star_odd_bnd = np.empty((len(K_stars), n_w))
        for i, K in enumerate(K_stars):
            Sk = make_star(int(K))
            for j, w in enumerate(ws):
                gs = exact_glauber_gaps(Sk, np.full(int(K), float(w)))
                star_even[i, j] = gs["delta_even"]
                star_odd[i, j] = gs["delta_odd"]
                star_odd_bnd[i, j] = (2 * int(K) + 1) * (2 ** int(K)) * np.exp(-max(2.0 * w, K * w))

        log.log(f"  P4 2-dimer: max|Delta_inv-2|={np.max(np.abs(p4_inv - 2.0)):.2e}, Delta_even(w=2.4)={p4_even[-1]:.2e}")
        log.log(f"  C6 3-dimer: max|Delta_inv-2|={np.max(np.abs(c6_inv - 2.0)):.2e}, Delta_even(w=2.4)={c6_even[-1]:.2e}")
        log.log(f"  C6 inhomog [0.4,1.2,2.0]: Delta_inv={g6_het['delta_inv']:.12f}, Delta_even={g6_het['delta_even']:.4e}")
        log.log(
            f"  Stars K={K_stars.tolist()}: min(Delta_even)={np.min(star_even):.6f} (>=1), "
            f"max(Delta_odd/bnd)={np.max(star_odd / star_odd_bnd):.4f}"
        )

        log.save_npz(
            "data",
            ws=ws, p4_inv=p4_inv, p4_even=p4_even, p4_odd=p4_odd,
            c6_inv=c6_inv, c6_even=c6_even, c6_odd=c6_odd,
            c6_het_inv=np.array([g6_het["delta_inv"]]), c6_het_even=np.array([g6_het["delta_even"]]),
            K_stars=K_stars, star_even=star_even, star_odd=star_odd, star_odd_bnd=star_odd_bnd,
        )
        assert np.max(np.abs(p4_inv - 2.0)) < 1e-12 and np.max(np.abs(c6_inv - 2.0)) < 1e-12
        assert abs(g6_het["delta_inv"] - 2.0) < 1e-12
        assert float(np.min(star_even)) >= 1.0 - 1e-12 and float(np.max(star_odd / star_odd_bnd)) <= 1.0 + 1e-12
