"""
core/theory.py
--------------------
Analytical predictions and self-certified IEEE-754 interval bounds:
  - Dimer root y*(mu), thresholds mu_mm and mu_bridge
  - Three-case matching stability predictor
  - Reduced-flow matching-selection threshold & Bauer-Fike gap nu
  - Star transverse eigenvalue lambda_perp & 2nd-order Lambert-W0 asymptotics
  - Cayley tree tridiagonal sector matrices
  - OutwardInterval 2-ULP certification for Star No-Hopf
"""

import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw
from core.graphs import classify_matching


# ------------------------------------------------------------------
# Dimer, Thresholds, Matching Theorems & Selection
# ------------------------------------------------------------------

def dimer_root(mu=0.0, beta=1.0, gamma=1.0, kappa=0.5, alpha_self=0.0):
    if mu < 0.0:
        raise ValueError("Unique positive dimer root theorem applies to mu >= 0.")
    c = gamma * kappa + alpha_self
    if c <= 0.0:
        raise ValueError("Dimer positive root requires c = gamma*kappa + alpha_self > 0.")
    f = lambda y: np.tanh(beta * y) + mu - c * y * y
    lo = min(1e-10, 0.01 * beta / c)
    hi = max(2.0, np.sqrt((1.0 + abs(mu)) / c) * 2.0 + 1.0)
    return float(brentq(f, lo, hi, xtol=min(1e-14, 0.1 * lo), rtol=1e-14))


def dimer_and_mm_thresholds(beta=1.0, gamma=1.0, kappa=0.5, alpha_self=0.0):
    c = gamma * kappa + alpha_self
    A_mm = c - 0.5 * gamma
    A_br = c - gamma

    if A_mm <= 0.0:
        y_mm, mu_mm = np.inf, np.inf
    else:
        y_mm = float(brentq(
            lambda y: np.tanh(beta * y) / (y * y) - A_mm,
            1e-8, max(5.0, 2.0 / np.sqrt(A_mm) + 2.0), xtol=1e-14,
        ))
        mu_mm = float(0.5 * gamma * y_mm * y_mm)

    if A_br <= 0.0:
        y_br, mu_bridge = np.inf, np.inf
    else:
        y_br = float(brentq(
            lambda y: np.tanh(beta * y) / (y * y) - A_br,
            1e-8, max(5.0, 2.0 / np.sqrt(A_br) + 2.0), xtol=1e-14,
        ))
        mu_bridge = float(gamma * y_br * y_br)

    return {
        "c": c, "A_mm": A_mm, "A_br": A_br,
        "y_mm": y_mm, "mu_mm": mu_mm,
        "y_br": y_br, "mu_bridge": mu_bridge,
    }


def predict_matching_stability(graph, edge_mask, mu, beta=1.0, gamma=1.0,
                               kappa=0.5, alpha_self=0.0):
    """Exact theoretical stability prediction"""
    info = classify_matching(graph, edge_mask)
    if not info["is_matching"]:
        return {"predicted_stable": False, "reason": "not_a_matching", "info": info}
    if not info["is_maximal"]:
        if mu > 0.0:
            return {"predicted_stable": False, "reason": "non_maximal_mu_pos", "info": info}
        if mu == 0.0:
            return {"predicted_stable": False, "reason": "non_maximal_marginal_mu0", "info": info}

    th = dimer_and_mm_thresholds(beta=beta, gamma=gamma, kappa=kappa, alpha_self=alpha_self)
    has_t1 = len(info["type1_edges"]) > 0
    has_t2 = len(info["type2_edges"]) > 0

    if has_t2 and mu >= th["mu_mm"] - 1e-12:
        return {"predicted_stable": False, "reason": "type2_unfrozen", "info": info}
    if has_t1 and mu >= th["mu_bridge"] - 1e-12:
        return {"predicted_stable": False, "reason": "type1_bridge_unfrozen", "info": info}
    return {"predicted_stable": True, "reason": "stable_matching", "info": info}


def dimer_bridge_rate(mu, beta=1.0, gamma=1.0, kappa=0.5, alpha_self=0.0):
    yd = dimer_root(mu=mu, beta=beta, gamma=gamma, kappa=kappa, alpha_self=alpha_self)
    return float(mu - gamma * yd * yd), yd


def matching_selection_threshold(gamma=1.0, kappa=1.0, alpha_self=0.0, w_max=1.0):
    """
    Matching selection criterion in mu <= 0 (beta=1):
      c / gamma < (1 + q) / (2*(1 - q)),  q = w_max / sinh(2*w_max).
    """
    c = gamma * kappa + alpha_self
    if w_max <= 1e-12:
        q = 0.5
    else:
        q = float(w_max / np.sinh(2.0 * w_max))
    crit_ratio = (1.0 + q) / (2.0 * (1.0 - q))
    c_crit = gamma * crit_ratio
    alpha_self_crit = c_crit - gamma * kappa
    return {
        "c": c,
        "c_over_gamma": c / gamma,
        "q": q,
        "crit_ratio": crit_ratio,
        "c_crit": c_crit,
        "alpha_self_crit": alpha_self_crit,
        "selected": (c / gamma) < crit_ratio,
    }


def bauer_fike_nu(gamma, d_max, w_bar):
    return float(4.0 * gamma * d_max * max(d_max - 1, 0) * (w_bar ** 4))


# ------------------------------------------------------------------
# Stars & Cayley Trees
# ------------------------------------------------------------------

def star_symmetric_root(K, mu=0.0, beta=1.0, gamma=1.0, kappa=0.0, alpha_self=0.0):
    def g(w):
        t = np.tanh(beta * w)
        d0 = 0.5 * gamma * w * w * (K - 1) * (1.0 + (K - 2) * t * t)
        dl = gamma * kappa * w * w * (1.0 + (K - 1) * t * t)
        return t - d0 - dl - alpha_self * w * w + mu

    w_hi = 5.0
    while g(w_hi) > 0:
        w_hi *= 2.0
    return float(brentq(g, 1e-10, w_hi, xtol=1e-14))


def star_eigenmodes(K, w, beta=1.0, gamma=1.0, kappa=0.0, alpha_self=0.0):
    bw = beta * w
    t = np.tanh(bw)
    sech2 = 1.0 - t * t
    p = w * t
    r = t + bw * sech2
    u = 2.0 * w * sech2 * (1.0 - bw * t)
    a = w * (beta * sech2 - gamma * kappa * (2.0 * w + (K - 1) * p * r) - 2.0 * alpha_self * w)
    b = -gamma * w * ((K - 1) * p * r + 0.5 * u + kappa * p * r)
    return float(a + (K - 1) * b), float(a - b)


def star_w_root_exact_and_lambert(gamma):
    """Exact root of sech^2(w) = gamma*w and 2nd-order Lambert-W0 asymptotic."""
    w_exact = float(brentq(lambda w: (1.0 / np.cosh(w)) ** 2 - gamma * w, 1e-10, 100.0, xtol=1e-14))
    W0 = float(lambertw(8.0 / gamma).real)
    w_lambert = 0.5 * W0
    w_lambert_corr = 0.5 * W0 - (gamma / 8.0) * (W0 * W0) / (W0 + 1.0)
    return w_exact, w_lambert, w_lambert_corr


def cayley_sector_matrices(x, K, b, L, gamma=1.0, kappa=0.0, alpha_self=0.0, mu=0.0):
    """Exact tridiagonal sector decomposition of Cayley tree T(K, b, L)."""
    x = np.asarray(x, dtype=float)
    t = np.tanh(x)
    sech2 = 1.0 - t * t
    p = x * t
    v = (x * x) * sech2
    r = t + x * sech2
    u_d = 2.0 * x * sech2 * (1.0 - x * t)

    Si, Sj = np.zeros(L), np.zeros(L)
    Ri, Rj = np.zeros(L), np.zeros(L)
    Si[0], Ri[0] = (K - 1) * p[0], (K - 1) * v[0]
    for l in range(1, L):
        Si[l] = p[l - 1] + (b - 1) * p[l]
        Ri[l] = v[l - 1] + (b - 1) * v[l]
    for l in range(L - 1):
        Sj[l], Rj[l] = b * p[l + 1], b * v[l + 1]

    D0 = 0.5 * (Si * Si + Ri + Sj * Sj + Rj)
    De = x * x + p * (Si + Sj)
    g = t + mu - gamma * (D0 + kappa * De) - alpha_self * (x * x)
    Jee = g + x * (sech2 - 2.0 * alpha_self * x - gamma * kappa * (2.0 * x + r * (Si + Sj)))

    def A_cpl(l, m, S_sh):
        return -gamma * x[l] * (S_sh * r[m] + 0.5 * u_d[m] + kappa * p[l] * r[m])

    sectors = []
    T_sym = np.zeros((L, L), dtype=float)
    for l in range(L):
        n_l = (K - 1) if l == 0 else (b - 1)
        T_sym[l, l] = Jee[l] + n_l * A_cpl(l, l, Si[l])
        if l >= 1:
            T_sym[l, l - 1] = A_cpl(l, l - 1, Si[l])
        if l < L - 1:
            T_sym[l, l + 1] = b * A_cpl(l, l + 1, Sj[l])
    sectors.append((T_sym, 1))

    for s in range(L):
        dim = L - s
        T_s = np.zeros((dim, dim), dtype=float)
        for a in range(dim):
            l = s + a
            n_ls = -1 if a == 0 else (b - 1)
            T_s[a, a] = Jee[l] + n_ls * A_cpl(l, l, Si[l])
            if a >= 1:
                T_s[a, a - 1] = A_cpl(l, l - 1, Si[l])
            if a < dim - 1:
                T_s[a, a + 1] = b * A_cpl(l, l + 1, Sj[l])
        mult = (K - 1) if s == 0 else (b - 1) * K * (b ** (s - 1))
        if mult > 0:
            sectors.append((T_s, mult))
    return sectors, g


# ------------------------------------------------------------------
# Outward-Rounded 2-ULP Interval Arithmetic Certification
# ------------------------------------------------------------------

def _dn(x):
    return math.nextafter(math.nextafter(float(x), -math.inf), -math.inf)


def _up(x):
    return math.nextafter(math.nextafter(float(x), math.inf), math.inf)


class OutwardInterval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        if hi is None:
            self.lo = float(lo)
            self.hi = float(lo)
        else:
            if lo > hi:
                raise ValueError(f"Invalid interval [{lo}, {hi}]")
            self.lo = float(lo)
            self.hi = float(hi)

    def __add__(self, other):
        o = other if isinstance(other, OutwardInterval) else OutwardInterval(other)
        return OutwardInterval(_dn(self.lo + o.lo), _up(self.hi + o.hi))

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = other if isinstance(other, OutwardInterval) else OutwardInterval(other)
        return OutwardInterval(_dn(self.lo - o.hi), _up(self.hi - o.lo))

    def __rsub__(self, other):
        o = other if isinstance(other, OutwardInterval) else OutwardInterval(other)
        return o.__sub__(self)

    def __mul__(self, other):
        o = other if isinstance(other, OutwardInterval) else OutwardInterval(other)
        prods = (
            self.lo * o.lo, self.lo * o.hi,
            self.hi * o.lo, self.hi * o.hi,
        )
        return OutwardInterval(_dn(min(prods)), _up(max(prods)))

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        o = other if isinstance(other, OutwardInterval) else OutwardInterval(other)
        if o.lo <= 0.0 <= o.hi:
            raise ZeroDivisionError(f"Division by interval containing 0: [{o.lo}, {o.hi}]")
        inv = OutwardInterval(_dn(1.0 / o.hi), _up(1.0 / o.lo))
        return self.__mul__(inv)


def iv_exp_0_5(x_iv):
    """
    Rigorous libm-free IEEE-754 enclosure of exp(x) for x in [0, 5.0]
    using only +, *, / (each <= 0.5 ULP in IEEE-754) via x/16 scaling,
    exact-integer Horner Taylor polynomial of degree 10, and bound exp(y) < 1.5 on [0, 0.3125].
    """
    if x_iv.lo < 0.0 or x_iv.hi > 5.1:
        raise ValueError(f"iv_exp_0_5 requires x in [0, 5.1], got [{x_iv.lo}, {x_iv.hi}]")
    y_iv = x_iv / OutwardInterval(16.0)
    p = OutwardInterval(1.0)
    for k in range(10, 0, -1):
        p = OutwardInterval(1.0) + (y_iv / OutwardInterval(float(k))) * p
    y_hi = OutwardInterval(y_iv.hi)
    y_pow = OutwardInterval(1.0)
    for _ in range(11):
        y_pow = y_pow * y_hi
    rem_ub = (OutwardInterval(1.5) * y_pow) / OutwardInterval(39916800.0)
    z = p + OutwardInterval(0.0, rem_ub.hi)
    for _ in range(4):
        z = z * z
    return z


def iv_tanh_pos(w_iv):
    """Rigorous libm-free enclosure of tanh(w) = 1 - 2/(exp(2w)+1) for w in [0, 2.5]."""
    if w_iv.lo < 0.0 or w_iv.hi > 2.55:
        raise ValueError(f"iv_tanh_pos requires w in [0, 2.55], got [{w_iv.lo}, {w_iv.hi}]")
    e_lo = iv_exp_0_5(OutwardInterval(2.0) * OutwardInterval(w_iv.lo)).lo
    e_hi = iv_exp_0_5(OutwardInterval(2.0) * OutwardInterval(w_iv.hi)).hi
    t_lo = max(0.0, (OutwardInterval(1.0) - OutwardInterval(2.0) / (OutwardInterval(e_lo) + 1.0)).lo)
    t_hi = min(1.0, (OutwardInterval(1.0) - OutwardInterval(2.0) / (OutwardInterval(e_hi) + 1.0)).hi)
    return OutwardInterval(t_lo, t_hi)


def iv_sech2_pos(t_iv):
    t2 = t_iv * t_iv
    return OutwardInterval(max(0.0, _dn(1.0 - t2.hi)), min(1.0, _up(1.0 - t2.lo)))


def certify_star_all_kappa_bounds(n_sub_left=2000, n_sub_right=2000):
    """Self-certified outward-rounded proof of Upsilon''(w) > 1 and Star No-Hopf inequalities."""
    lo, hi = 0.6, 0.7
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if 3.0 * math.tanh(mid) ** 2 < 1.0:
            lo = mid
        else:
            hi = mid
    w0_lo, w0_hi = _dn(lo), _up(hi)
    t_w0_lo = iv_tanh_pos(OutwardInterval(w0_lo))
    t_w0_hi = iv_tanh_pos(OutwardInterval(w0_hi))
    if not ((3.0 * (t_w0_lo * t_w0_lo)).hi < 1.0 and (3.0 * (t_w0_hi * t_w0_hi)).lo > 1.0):
        raise RuntimeError("Failed to self-certify w0 enclosure.")

    lo, hi = 1.15, 1.25
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if mid * math.tanh(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    wd_lo, wd_hi = _dn(lo), _up(hi)
    if not ((OutwardInterval(wd_lo) * iv_tanh_pos(OutwardInterval(wd_lo))).hi < 1.0
            and (OutwardInterval(wd_hi) * iv_tanh_pos(OutwardInterval(wd_hi))).lo > 1.0):
        raise RuntimeError("Failed to self-certify w_dagger enclosure.")

    min_qpp_minus_1_left = math.inf
    min_comb_left = math.inf
    cut = _dn(wd_lo - 1e-5)
    grid_L = [w0_lo + (cut - w0_lo) * k / n_sub_left for k in range(n_sub_left + 1)]
    for k in range(n_sub_left):
        w_iv = OutwardInterval(_dn(grid_L[k]), _up(grid_L[k + 1]))
        t_iv = iv_tanh_pos(w_iv)
        s_iv = iv_sech2_pos(t_iv)
        t2_iv = t_iv * t_iv
        w2_iv = w_iv * w_iv

        qpp_m1 = 2.0 * (t2_iv + 4.0 * w_iv * t_iv * s_iv + w2_iv * s_iv * (1.0 - 3.0 * t2_iv)) - 1.0
        min_qpp_minus_1_left = min(min_qpp_minus_1_left, qpp_m1.lo)

        denom_wt = 1.0 - w_iv * t_iv
        phi_iv = (t_iv + w_iv * s_iv) / (2.0 * s_iv * denom_wt)
        qp_mw = w_iv * (2.0 * t2_iv + 2.0 * w_iv * t_iv * s_iv - 1.0)
        comb = qpp_m1 * phi_iv - qp_mw
        min_comb_left = min(min_comb_left, comb.lo)

    w_sliv = OutwardInterval(cut, wd_hi)
    t_sliv = iv_tanh_pos(w_sliv)
    s_sliv = iv_sech2_pos(t_sliv)
    t2_sliv = t_sliv * t_sliv
    w2_sliv = w_sliv * w_sliv
    qpp_m1_s = 2.0 * (t2_sliv + 4.0 * w_sliv * t_sliv * s_sliv + w2_sliv * s_sliv * (1.0 - 3.0 * t2_sliv)) - 1.0
    min_qpp_minus_1_left = min(min_qpp_minus_1_left, qpp_m1_s.lo)

    one_m_wt_hi = (1.0 - OutwardInterval(cut) * iv_tanh_pos(OutwardInterval(cut))).hi
    denom_sliv_hi = (2.0 * s_sliv * OutwardInterval(one_m_wt_hi)).hi
    phi_sliv_lo = ((t_sliv + w_sliv * s_sliv) / OutwardInterval(denom_sliv_hi)).lo
    qp_mw_s = w_sliv * (2.0 * t2_sliv + 2.0 * w_sliv * t_sliv * s_sliv - 1.0)
    comb_sliv = qpp_m1_s * OutwardInterval(phi_sliv_lo) - OutwardInterval(qp_mw_s.hi)
    min_comb_left = min(min_comb_left, comb_sliv.lo)

    min_qpp_minus_1_right = math.inf
    grid_R = [wd_lo + (2.5 - wd_lo) * k / n_sub_right for k in range(n_sub_right + 1)]
    for k in range(n_sub_right):
        w_iv = OutwardInterval(_dn(grid_R[k]), _up(grid_R[k + 1]))
        t_iv = iv_tanh_pos(w_iv)
        s_iv = iv_sech2_pos(t_iv)
        t2_iv = t_iv * t_iv
        w2_iv = w_iv * w_iv
        qpp_m1 = 2.0 * (t2_iv + 4.0 * w_iv * t_iv * s_iv + w2_iv * s_iv * (1.0 - 3.0 * t2_iv)) - 1.0
        min_qpp_minus_1_right = min(min_qpp_minus_1_right, qpp_m1.lo)

    t_2p5 = iv_tanh_pos(OutwardInterval(2.5))
    t2_tail = t_2p5 * t_2p5
    exp_m5_iv = OutwardInterval(1.0) / iv_exp_0_5(OutwardInterval(5.0))
    w2s_tail_ub = OutwardInterval(25.0) * exp_m5_iv
    tail_iv = 2.0 * ((t2_tail - 0.5) - 2.0 * OutwardInterval(0.0, w2s_tail_ub.hi))
    tail_lb = tail_iv.lo

    certified = (
        min_qpp_minus_1_left > 0.0
        and min_comb_left > 0.0
        and min_qpp_minus_1_right > 0.0
        and tail_lb > 0.0
    )
    return {
        "certified": bool(certified),
        "w0_enclosure": (w0_lo, w0_hi),
        "w_dagger_enclosure": (wd_lo, wd_hi),
        "min_qpp_m1_on_w0_wd": min_qpp_minus_1_left,
        "min_comb_on_w0_wd": min_comb_left,
        "min_qpp_m1_on_wd_2p5": min_qpp_minus_1_right,
        "tail_qpp_m1_lb_2p5_inf": tail_lb,
    }
