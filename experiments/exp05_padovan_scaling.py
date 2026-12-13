"""
experiments/exp05_padovan_scaling.py
------------------------------------
Exact combinatorial maximal-matching scaling on paths P_n (Padovan recurrence
and plastic constant r ~ 1.324718) contrasted with cycles C_n and linear stars.
"""

import numpy as np

from core.graphs import (
    make_path_graph, make_cycle_graph,
    enumerate_maximal_matchings, padovan_matching_count, padovan_asymptotics,
)
from core.io import CoreLogger


def run(mode="quick"):
    with CoreLogger("EXP05_PADOVAN_SCALING", tag=mode) as log:
        n_enum_max = 18 if mode == "quick" else 22
        n_asymp_max = 30
        r, C = padovan_asymptotics()
        log.set_params(mode=mode, n_enum_max=n_enum_max, n_asymp_max=n_asymp_max, r=r, C=C)

        ns_enum = np.arange(2, n_enum_max + 1, dtype=np.int64)
        path_enum = np.array([len(enumerate_maximal_matchings(make_path_graph(int(n)))) for n in ns_enum], dtype=np.int64)
        path_rec = np.array([padovan_matching_count(int(n)) for n in ns_enum], dtype=np.int64)
        assert np.array_equal(path_enum, path_rec)

        ns_all = np.arange(2, n_asymp_max + 1, dtype=np.int64)
        path_all = np.array([padovan_matching_count(int(n)) for n in ns_all], dtype=np.int64)
        path_asymp = C * (r ** ns_all)
        star_all = ns_all - 1

        ns_cyc = np.arange(3, n_enum_max + 1, dtype=np.int64)
        cyc_enum = np.array([len(enumerate_maximal_matchings(make_cycle_graph(int(n)))) for n in ns_cyc], dtype=np.int64)

        rel_asymp_err = np.abs(path_all - path_asymp) / path_all
        log.log(f"  Plastic constant r={r:.9f}, prefactor C={C:.6f}")
        log.log(f"  Exact enum matches Padovan up to n={n_enum_max} (N_MM(P_{n_enum_max})={path_enum[-1]})")
        log.log(f"  N_MM(P_30)={path_all[-1]} vs asymp={path_asymp[-1]:.2f} (rel err={rel_asymp_err[-1]:.2e})")
        log.log(f"  Contrast at n=30: N_MM(K_{{1,29}})={star_all[-1]} (linear)")

        log.save_npz(
            "data",
            ns_enum=ns_enum, path_enum=path_enum,
            ns_all=ns_all, path_all=path_all, path_asymp=path_asymp, star_all=star_all,
            ns_cyc=ns_cyc, cyc_enum=cyc_enum,
            r=np.array([r]), C=np.array([C]),
        )
