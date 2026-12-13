"""
core/figures.py
-----------------
Generate publication-grade vector PDF and 600-DPI PNG figures
strictly from archived runs under outputs/runs/ (zero re-simulation), plus
a pure-vector schematic diagram:
  - fig00_model_schematic.{pdf,png}
  - fig01_cavity_trap_and_selection.{pdf,png}
  - fig02_padovan_and_catalog.{pdf,png}
  - fig03_two_stage_thresholds.{pdf,png}
  - fig04_basin_reachability.{pdf,png}
  - fig05_no_hopf_nongradient_lyap.{pdf,png}
  - fig06_adiabatic_gap_master_pdmp.{pdf,png}
  - figS1_supplemental_validation.{pdf,png}
  - figS2_sensitivity_and_extensions.{pdf,png}
"""

import os
import re
import logging
import argparse
import numpy as np
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch, Circle

from core.io import FIG_DIR, find_latest_run


PAL = {
    "blue": "#0072B2",
    "red": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "black": "#111111",
    "grey": "#666666",
}


def configure_aps_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.85,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def parse_exp03_catalog_log(log_path):
    rows = []
    if not os.path.exists(log_path):
        return rows
    pat = re.compile(
        r"^\s*(\S+)\s+\(N=(\d+),\s*M=(\d+),\s*delta=(\d+)\):\s*"
        r"N_MM=\s*(\d+)\s*\|\s*stable MMs at \(mu1, mu2, mu3\) = \((\d+),\s*(\d+),\s*(\d+)\)"
    )
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.match(line)
            if m:
                rows.append({
                    "name": m.group(1),
                    "N": int(m.group(2)),
                    "M": int(m.group(3)),
                    "delta": int(m.group(4)),
                    "n_mm": int(m.group(5)),
                    "c1": int(m.group(6)),
                    "c2": int(m.group(7)),
                    "c3": int(m.group(8)),
                })
    return rows


def save_pub_figure(fig, stem, png_dpi=600):
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=png_dpi, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return pdf_path, png_path

def make_fig00_schematic():
    """
    Pure-vector 3-panel schematic diagram sized for full-width revtex4-2
    figure* (7.0 in printed width), summarizing:
      (a) Local Hebbian vs quadratic cavity/full-field competition (kappa)
      (b) Maximal-matching pruning, inactive edge types (0/I/II), and two thresholds
      (c) Component-wise G_M symmetry protection (Delta_inv = 2) on face F_M
    """
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.55), constrained_layout=True)

    for ax in axes:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 6.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CCCCCC")
            sp.set_linewidth(0.8)

    # (a) Local Field-Load Plasticity
    ax = axes[0]
    ax.set_title(r"(a) Plasticity & Loading ($\kappa \in [0,1]$)", fontsize=9.5)
    ax.text(
        5.0, 5.98,
        r"$\dot{W}_e = \eta W_e\,[X_e - \gamma\widehat{D}_e^{(\kappa)} - \alpha_{\rm self}W_e^2 + \mu]$",
        ha="center", va="center", fontsize=8.3, color=PAL["black"],
    )
    pts = {"m1": (1.45, 4.95), "m2": (1.45, 2.25), "i": (4.35, 3.60), "j": (7.95, 3.60)}
    ax.plot([pts["m1"][0], pts["i"][0]], [pts["m1"][1], pts["i"][1]], color=PAL["amber"], lw=2.0, zorder=2)
    ax.plot([pts["m2"][0], pts["i"][0]], [pts["m2"][1], pts["i"][1]], color=PAL["amber"], lw=2.0, zorder=2)
    ax.plot([pts["i"][0], pts["j"][0]], [pts["i"][1], pts["j"][1]], color=PAL["blue"], lw=3.2, zorder=2)
    ax.text(3.15, 4.82, r"$W_{im_1}$", ha="center", va="center", fontsize=8.2, color=PAL["red"])
    ax.text(3.15, 2.38, r"$W_{im_2}$", ha="center", va="center", fontsize=8.2, color=PAL["red"])
    ax.text(6.15, 4.06, r"$W_e > 0$", ha="center", va="center", fontsize=8.3, color=PAL["blue"])
    ax.text(6.15, 3.08, r"$X_e = s_i s_j$", ha="center", va="center", fontsize=8.1, color=PAL["black"])
    for lbl, (vx, vy) in pts.items():
        ec = PAL["blue"] if lbl in ("i", "j") else PAL["amber"]
        ax.add_patch(Circle((vx, vy), radius=0.43, facecolor="white", edgecolor=ec, lw=1.6, zorder=4))
        txt = r"$m_1$" if lbl == "m1" else (r"$m_2$" if lbl == "m2" else rf"${lbl}$")
        ax.text(vx, vy, txt, ha="center", va="center", fontsize=8.4, zorder=5)
    ax.add_patch(FancyBboxPatch(
        (0.25, 0.22), 9.5, 1.44, boxstyle="round,pad=0.10,rounding_size=0.18",
        facecolor="#F7F9FB", edgecolor="#D0D7DE", lw=0.9, zorder=1,
    ))
    ax.text(5.0, 1.24, r"$\kappa=0$: cavity $h_{i\setminus j}^2$ (lateral inhibition)",
            ha="center", va="center", fontsize=7.6, color=PAL["black"])
    ax.text(5.0, 0.62, r"$\kappa=1$: full $h_i^2$ (self-sat. $c=\gamma\kappa+\alpha_{\rm self}$)",
            ha="center", va="center", fontsize=7.6, color=PAL["black"])

    # (b) Edge Types & Two-Stage Thresholds
    ax = axes[1]
    ax.set_title(r"(b) Matchings & Thresholds ($\mu \geq 0$)", fontsize=9.5)
    ax.plot([0.9, 2.3], [4.68, 4.68], color=PAL["red"], ls=":", lw=2.1, zorder=2)
    for vx in (0.9, 2.3):
        ax.add_patch(Circle((vx, 4.68), 0.26, facecolor="white", edgecolor=PAL["grey"], lw=1.3, zorder=4))
    ax.text(1.6, 5.62, "Type 0\n(free-free)", ha="center", va="center", fontsize=7.6, color=PAL["black"])
    ax.text(1.6, 3.80, r"$\lambda^{(0)}=\mu>0$" + "\n(Thm 6)", ha="center", va="center", fontsize=7.3, color=PAL["red"])

    ax.plot([3.75, 4.75], [4.68, 4.68], color=PAL["blue"], ls="-", lw=3.0, zorder=2)
    ax.plot([4.75, 5.95], [4.68, 4.68], color=PAL["amber"], ls="--", lw=1.8, zorder=2)
    for vx in (3.75, 4.75):
        ax.add_patch(Circle((vx, 4.68), 0.26, facecolor=PAL["blue"], edgecolor=PAL["blue"], lw=1.2, zorder=4))
    ax.add_patch(Circle((5.95, 4.68), 0.26, facecolor="white", edgecolor=PAL["grey"], lw=1.3, zorder=4))
    ax.text(4.85, 5.62, "Type II\n(dimer-free)", ha="center", va="center", fontsize=7.6, color=PAL["black"])
    ax.text(4.85, 3.80, r"$\lambda^{\rm (II)}<0$" + "\n" + r"($\mu<\mu_{\rm mm}$)",
            ha="center", va="center", fontsize=7.3, color=PAL["amber"])

    ax.plot([7.05, 7.80], [4.68, 4.68], color=PAL["blue"], ls="-", lw=3.0, zorder=2)
    ax.plot([8.85, 9.60], [4.68, 4.68], color=PAL["blue"], ls="-", lw=3.0, zorder=2)
    ax.plot([7.80, 8.85], [4.68, 4.68], color=PAL["green"], ls="--", lw=1.8, zorder=2)
    for vx in (7.05, 7.80, 8.85, 9.60):
        ax.add_patch(Circle((vx, 4.68), 0.24, facecolor=PAL["blue"], edgecolor=PAL["blue"], lw=1.2, zorder=4))
    ax.text(8.32, 5.62, "Type I\n(dimer-dimer)", ha="center", va="center", fontsize=7.6, color=PAL["black"])
    ax.text(8.32, 3.80, r"$\lambda^{\rm (I)}<0$" + "\n" + r"($\mu<\mu_{\rm bridge}$)",
            ha="center", va="center", fontsize=7.3, color=PAL["green"])

    bar_y, bar_h = 1.78, 0.66
    segs = [
        (0.45, 3.20, "#DCEAF7", PAL["blue"], r"All $N_{\rm MM}(G)$", r"$\geq C_{\rm P}\rho_{\rm P}^n$ on $P_n$"),
        (3.65, 3.00, "#DCF2EB", PAL["green"], "Perfect only", r"$\delta_{\min}\geq 1$"),
        (6.65, 2.90, "#FCE8DF", PAL["red"], "Non-matching", "bridges grow"),
    ]
    for x0, w0, fc, ec, top_lbl, bot_lbl in segs:
        ax.add_patch(FancyBboxPatch(
            (x0, bar_y), w0, bar_h, boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, lw=1.1, zorder=2,
        ))
        cx = x0 + 0.5 * w0
        ax.text(cx, bar_y + 0.5 * bar_h, top_lbl, ha="center", va="center", fontsize=7.5, color=ec)
        ax.text(cx, 1.08, bot_lbl, ha="center", va="center", fontsize=7.3, color="#444444")
    for tx in (0.45, 3.65, 6.65):
        ax.plot([tx, tx], [bar_y + bar_h, bar_y + bar_h + 0.14], color=PAL["grey"], lw=0.9)
    ax.text(0.45, 2.78, r"$\mu=0$", ha="center", va="center", fontsize=7.9, color=PAL["black"])
    ax.text(3.65, 2.78, r"$\mu_{\rm mm}$", ha="center", va="center", fontsize=8.1, color=PAL["amber"])
    ax.text(6.65, 2.78, r"$\mu_{\rm bridge}$", ha="center", va="center", fontsize=8.1, color=PAL["green"])
    ax.text(9.45, 2.78, r"$\mu$", ha="center", va="center", fontsize=8.1, color=PAL["black"])

    # (c) Component-wise G_M Symmetry Protection on F_M
    ax = axes[2]
    ax.set_title(r"(c) Symmetry Protection on $\mathcal{F}_{\mathcal{M}}$", fontsize=9.5)
    ax.add_patch(FancyBboxPatch(
        (0.60, 4.22), 3.20, 1.60, boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor="#F4F8FC", edgecolor=PAL["blue"], ls="--", lw=1.0, zorder=1,
    ))
    ax.plot([1.25, 3.20], [5.14, 5.14], color=PAL["blue"], lw=3.0, zorder=3)
    for vx, sl in ((1.25, r"$s_1$"), (3.20, r"$s_2$")):
        ax.add_patch(Circle((vx, 5.14), 0.34, facecolor="white", edgecolor=PAL["blue"], lw=1.4, zorder=4))
        ax.text(vx, 5.14, sl, ha="center", va="center", fontsize=7.4, zorder=5)
    ax.text(2.22, 4.48, r"$W_1>0,\ \Theta_{C_1}$", ha="center", va="center", fontsize=7.5, color=PAL["blue"])

    ax.add_patch(FancyBboxPatch(
        (6.20, 4.22), 3.20, 1.60, boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor="#F4F8FC", edgecolor=PAL["blue"], ls="--", lw=1.0, zorder=1,
    ))
    ax.plot([6.80, 8.75], [5.14, 5.14], color=PAL["blue"], lw=3.0, zorder=3)
    for vx, sl in ((6.80, r"$s_3$"), (8.75, r"$s_4$")):
        ax.add_patch(Circle((vx, 5.14), 0.34, facecolor="white", edgecolor=PAL["blue"], lw=1.4, zorder=4))
        ax.text(vx, 5.14, sl, ha="center", va="center", fontsize=7.4, zorder=5)
    ax.text(7.78, 4.48, r"$W_2>0,\ \Theta_{C_2}$", ha="center", va="center", fontsize=7.5, color=PAL["blue"])

    ax.plot([3.54, 6.46], [5.14, 5.14], color=PAL["grey"], ls=":", lw=1.6, zorder=2)
    ax.text(5.0, 5.52, r"$W_f = 0$", ha="center", va="center", fontsize=7.7, color=PAL["grey"])
    ax.text(5.0, 3.62,
            r"Flips $\mathcal{G}_{\mathcal{M}}\simeq\mathbb{Z}_2^{N_{\rm comp}(\mathcal{M})}$ preserve $X_e=s_is_j$",
            ha="center", va="center", fontsize=7.4, color=PAL["black"])

    ax.add_patch(FancyBboxPatch(
        (0.28, 1.90), 9.44, 1.15, boxstyle="round,pad=0.08,rounding_size=0.16",
        facecolor="#FDF0EA", edgecolor=PAL["red"], lw=1.0, zorder=1,
    ))
    ax.text(5.0, 2.47, r"Global $\mathbb{Z}_2$: $\Delta_{\rm even} \leq 2(1-\tanh\beta w) \to 0$",
            ha="center", va="center", fontsize=7.7, color=PAL["red"])

    ax.add_patch(FancyBboxPatch(
        (0.28, 0.25), 9.44, 1.35, boxstyle="round,pad=0.08,rounding_size=0.16",
        facecolor="#EAF7F2", edgecolor=PAL["green"], lw=1.1, zorder=1,
    ))
    ax.text(5.0, 1.18, r"$\mathcal{G}_{\mathcal{M}}$-invariant: $\Delta_{\rm inv} = 2$ (exact, $\forall\,w, N$)",
            ha="center", va="center", fontsize=7.7, color=PAL["green"])
    ax.text(5.0, 0.60, r"PDMP $\to$ ODE on $\mathcal{F}_{\mathcal{M}}$: $O(\sqrt{\eta})$ RMS, $O(\eta)$ bias",
            ha="center", va="center", fontsize=7.5, color=PAL["black"])

    return save_pub_figure(fig, "fig00_model_schematic")
    
def make_fig01(d02):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7), constrained_layout=True)

    # (a) Star transverse eigenvalue vs kappa
    kaps = d02["kappas"]
    K_list = d02["K_list"]
    lp_mat = d02["lam_perp_mat"]
    cols = [PAL["blue"], PAL["green"], PAL["amber"], PAL["red"]]
    for i, K in enumerate(K_list):
        axes[0].plot(kaps, lp_mat[i], color=cols[i], label=fr"$K={int(K)}$")
    axes[0].axvspan(0.0, 0.5, color=PAL["red"], alpha=0.09, label=r"trap ($\kappa\leq 1/2$)")
    axes[0].axhline(0.0, color=PAL["black"], ls=":", lw=1.0)
    axes[0].axvline(0.5, color=PAL["grey"], ls="--", lw=1.0)
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel(r"$\kappa$")
    axes[0].set_ylabel(r"$\lambda_\perp$")
    axes[0].set_title(r"(a) Star Transverse Instability ($\alpha_{\rm self}=0$)")
    axes[0].legend(frameon=False, loc="upper right", ncol=2)
    axes[0].grid(alpha=0.22)

    # (b) Controlled transverse perturbation on K=5 star
    t0, W0 = d02["t_prp0"], np.maximum(d02["W_prp0"], 1e-4)
    t2, W2 = d02["t_prp2"], np.maximum(d02["W_prp2"], 1e-4)
    tr, Wr = d02["t_prpres"], np.maximum(d02["W_prpres"], 1e-4)
    axes[1].semilogy(t0, np.max(W0, axis=1), color=PAL["red"], ls="-", label=r"$\kappa=0$ (blow-up)")
    axes[1].semilogy(t2, np.max(W2, axis=1), color=PAL["blue"], ls="-", label=r"$\kappa=0.2$ (winner)")
    axes[1].semilogy(t2, np.min(W2, axis=1), color=PAL["sky"], ls="--", label=r"$\kappa=0.2$ (pruned)")
    axes[1].semilogy(tr, np.max(Wr, axis=1), color=PAL["green"], ls="-.", label=r"$\kappa=1,\,\alpha_{\rm self}=2.5$")
    axes[1].set_ylim(1e-3, 35.0)
    axes[1].set_xlim(0.0, 45.0)
    axes[1].set_xlabel(r"$\tau = \eta t$")
    axes[1].set_ylabel(r"$W_e(\tau)$")
    axes[1].set_title(r"(b) Transverse Perturbation ($K=5$)")
    axes[1].legend(frameon=False, loc="lower left")
    axes[1].grid(alpha=0.22, which="both")

    # (c) Tree Matching Selection Transition 
    c_vals = d02["sel_c_vals"] / 4.0  # c / gamma
    c_crit_ratio = d02["sel_c_crit"] / 4.0
    kmax = d02["sel_kmax"]
    br_pct = d02["sel_branch_pct"]
    ax2 = axes[2]
    ax2_r = ax2.twinx()
    l1, = ax2.plot(c_vals, br_pct, "o-", color=PAL["blue"], ms=4.5, label=r"Branching vertices ($k_{\rm eff}\geq 2$)")
    l2, = ax2_r.plot(c_vals, kmax, "s--", color=PAL["red"], ms=4.0, label=r"$k_{\max}^{\rm eff}$")
    lines = [l1, l2]
    if np.any(kmax <= 1):
        l3 = ax2.axvline(float(c_crit_ratio[kmax <= 1][-1]), color=PAL["grey"], ls="-.", lw=1.1,
                         label=r"Selection threshold $(1+\psi_{\max})/[2(1-\psi_{\max})]$")
        lines.append(l3)
    ax2.set_xlabel(r"$c/\gamma$ ($\mu=0, \gamma=4, \kappa=1$)")
    ax2.set_ylabel("Branching vertices (%)", color=PAL["blue"])
    ax2_r.set_ylabel(r"Max active degree $k_{\max}^{\rm eff}$", color=PAL["red"])
    ax2_r.set_ylim(0.5, max(2.6, float(np.max(kmax)) + 0.5))
    ax2_r.set_yticks([1, 2, 3] if np.max(kmax) >= 3 else [1, 2])
    ax2.set_title(r"(c) Matching Selection on Tree ($N=25$)")
    ax2.legend(lines, [ln.get_label() for ln in lines], frameon=False, loc="upper left", fontsize=7.0)
    ax2.grid(alpha=0.22)

    return save_pub_figure(fig, "fig01_cavity_trap_and_selection")


def make_fig02(d05, cat_rows, d03):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)

    ns_e, path_e = d05["ns_enum"], d05["path_enum"]
    ns_a, path_a, path_as = d05["ns_all"], d05["path_all"], d05["path_asymp"]
    star_a = d05["star_all"]
    ns_c, cyc_e = d05["ns_cyc"], d05["cyc_enum"]
    r_val = float(d05["r"][0])

    axes[0].semilogy(ns_a, path_a, "-", color=PAL["grey"], lw=1.2, label="Padovan recurrence")
    axes[0].semilogy(ns_e, path_e, "o", color=PAL["blue"], ms=4.2, label=r"Exact enum $N_{\rm MM}(P_n)$")
    axes[0].semilogy(ns_a, path_as, "--", color=PAL["red"], lw=1.4,
                     label=fr"Asymptotic $C_{{\rm P}}\,\rho_{{\rm P}}^n$ ($\rho_{{\rm P}}\approx {r_val:.4f}$)")
    axes[0].semilogy(ns_c, cyc_e, "s", color=PAL["green"], ms=3.5, mfc="none",
                     label=r"Cycles $N_{\rm MM}(C_n)$")
    axes[0].semilogy(ns_a, star_a, "-.", color=PAL["amber"], lw=1.5,
                     label=r"Stars $K_{1,n-1}$ ($n-1$)")
    axes[0].set_xlabel(r"Number of vertices $n$")
    axes[0].set_ylabel(r"$N_{\rm MM}(G)$")
    axes[0].set_title(r"(a) Exponential Multiplicity on Paths vs Stars")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].grid(alpha=0.22, which="both")

    pick = ["P5", "P6", "C5", "C6", "Tree7", "TriTail", "K4", "C4+K1", "K2+2K1"]
    row_map = {r["name"]: r for r in cat_rows}
    sel_rows = [row_map[k] for k in pick if k in row_map] or cat_rows[:9]

    if sel_rows:
        x = np.arange(len(sel_rows))
        w_bar = 0.24
        n_mm = [r["n_mm"] for r in sel_rows]
        c1 = [r["c1"] for r in sel_rows]
        c2 = [r["c2"] for r in sel_rows]
        c3 = [r["c3"] for r in sel_rows]
        axes[1].bar(x - w_bar, c1, width=w_bar, color=PAL["blue"],
                    label=r"$\mu_1 < \mu_{\rm mm}$ ($= N_{\rm MM}$)")
        axes[1].bar(x, c2, width=w_bar, color=PAL["green"],
                    label=r"$\mu_{\rm mm} < \mu_2 < \mu_{\rm bridge}$")
        axes[1].bar(x + w_bar, c3, width=w_bar, color=PAL["red"],
                    label=r"$\mu_3 > \mu_{\rm bridge}$")
        axes[1].plot(x - w_bar, n_mm, "ko", ms=3.5, label=r"$N_{\rm MM}(G)$")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([r["name"] for r in sel_rows], rotation=28, ha="right")
        axes[1].set_ylabel("Certified Hurwitz MM Equilibria")
        n_chk = int(d03["total_checks"][0])
        mism = int(d03["mismatches"][0])
        axes[1].set_title(fr"(b) Exact-Gibbs Catalog ({n_chk} KKT checks, {mism} mismatches)")
        axes[1].legend(frameon=False, loc="upper right")
        axes[1].grid(alpha=0.22, axis="y")
    else:
        axes[1].text(0.5, 0.5, "No exp03 log rows found", ha="center", va="center")

    return save_pub_figure(fig, "fig02_padovan_and_catalog")


def make_fig03(d03):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)

    mus = d03["mus"]
    mu_mm = float(d03["mu_mm"][0])
    mu_bg = float(d03["mu_bridge"][0])

    axes[0].plot(mus, d03["c6_nonmax_g"], color=PAL["red"], ls=":", lw=1.8,
                 label=r"Non-maximal ($\lambda^{\rm (0)}=\mu>0$, Thm 6)")
    axes[0].plot(mus, d03["c6_free_g"], color=PAL["amber"], ls="-", lw=1.8,
                 label=r"Non-PM Maximal ($\lambda^{\rm (II)}$, Thm 7(1)–(2))")
    axes[0].plot(mus, d03["c6_pm_g"], color=PAL["blue"], ls="--", lw=1.8,
                 label=r"Perfect Matching ($\lambda^{\rm (I)}$, Thm 7(2))")
    axes[0].axhline(0.0, color=PAL["black"], ls="-", lw=0.9)
    axes[0].axvline(mu_mm, color=PAL["amber"], ls="-.", lw=1.0, label=fr"$\mu_{{\rm mm}}={mu_mm:.4f}$")
    axes[0].axvline(mu_bg, color=PAL["blue"], ls="-.", lw=1.0, label=fr"$\mu_{{\rm bridge}}={mu_bg:.4f}$")
    axes[0].set_xlim(float(mus[0]), float(mus[-1]))
    axes[0].set_xlabel(r"$\mu$")
    axes[0].set_ylabel(r"$\max_{e\notin \mathcal{M}}\,g_e(W^{(\mathcal{M})})$")
    axes[0].set_title(r"(a) $C_6$ Two-Stage Transition & Converse ($\delta_{\min}=2$)")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].grid(alpha=0.22)

    axes[1].plot(mus, d03["c6_free_g"], color=PAL["amber"], ls="--", lw=1.7,
                 label=r"$C_6$ non-PM (has Type II edge)")
    axes[1].plot(mus, d03["c4iso_g"], color=PAL["green"], ls="-", lw=2.0,
                 label=r"$C_4 + K_1$ MM (isolated $K_1$, Type I only)")
    axes[1].axhline(0.0, color=PAL["black"], ls="-", lw=0.9)
    axes[1].axvline(mu_mm, color=PAL["amber"], ls="-.", lw=1.0, label=r"$\mu_{\rm mm}$")
    axes[1].axvline(mu_bg, color=PAL["green"], ls="-.", lw=1.0, label=r"$\mu_{\rm bridge}$")
    axes[1].set_xlim(float(mus[0]), float(mus[-1]))
    axes[1].set_xlabel(r"$\mu$")
    axes[1].set_ylabel(r"$\max_{e\notin \mathcal{M}}\,g_e(W^{(\mathcal{M})})$")
    axes[1].set_title(r"(b) Disconnected Isolated-Vertex Exception (Thm 7(3))")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(alpha=0.22)

    return save_pub_figure(fig, "fig03_two_stage_thresholds")


def make_fig04(d04):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), constrained_layout=True)

    gnames = [str(x) for x in d04["graph_names"]]
    kaps = d04["kappas"]
    mm_frac = d04["mm_frac"] * 100.0
    styles = [
        (PAL["blue"], "o-"),
        (PAL["green"], "s--"),
        (PAL["red"], "^-."),
        (PAL["purple"], "d:"),
        (PAL["amber"], "v-"),
    ]
    for i, gname in enumerate(gnames):
        col, st = styles[i % len(styles)]
        axes[0].plot(kaps, mm_frac[i], st, color=col, ms=5, label=gname)
    axes[0].axvspan(0.0, 0.5, color=PAL["red"], alpha=0.08, label=r"$\kappa \leq 1/2$ trap")
    axes[0].axvline(0.5, color=PAL["grey"], ls="--", lw=1.0)
    axes[0].set_xlim(float(kaps[0]) - 0.03, float(kaps[-1]) + 0.03)
    axes[0].set_ylim(-3.0, 105.0)
    axes[0].set_xlabel(r"$\kappa$")
    axes[0].set_ylabel("Maximal-matching capture (%)")
    axes[0].set_title(r"(a) Basin Capture from Positive Starts ($\alpha_{\rm self}=0$)")
    axes[0].legend(frameon=False, loc="lower left", ncol=2)
    axes[0].grid(alpha=0.22)

    mus_b = d04["mus_b"]
    pm_cap = d04["pm_cap"] * 100.0
    free_cap = d04["free_cap"] * 100.0
    other_cap = d04["other_cap"] * 100.0
    mu_mm = float(d04["mu_mm"][0])
    mu_bg = float(d04["mu_bridge"][0])

    axes[1].plot(mus_b, pm_cap, "o-", color=PAL["blue"], ms=5.5, label="Perfect matchings (PM)")
    axes[1].plot(mus_b, free_cap, "s--", color=PAL["amber"], ms=5.5, label="Non-PM maximal matchings")
    axes[1].plot(mus_b, other_cap, "^:", color=PAL["red"], ms=5.5, label="Connected / non-matching")
    axes[1].axvline(mu_mm, color=PAL["amber"], ls="-.", lw=1.1, label=fr"$\mu_{{\rm mm}}={mu_mm:.4f}$")
    axes[1].axvline(mu_bg, color=PAL["blue"], ls="-.", lw=1.1, label=fr"$\mu_{{\rm bridge}}={mu_bg:.4f}$")
    axes[1].set_ylim(-3.0, 105.0)
    axes[1].set_xlabel(r"$\mu$")
    axes[1].set_ylabel("Converged basin share (%)")
    axes[1].set_title(r"(b) $C_6$ Basin Reorganization Across Thresholds")
    axes[1].legend(frameon=False, loc="center right")
    axes[1].grid(alpha=0.22)

    return save_pub_figure(fig, "fig04_basin_reachability")


def make_fig05(d06, d01):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), constrained_layout=True)

    # (a) No-Hopf classes vs loopy random-W and loopy converged-equilibrium controls
    rng_jit = np.random.default_rng(1)
    groups = [
        (r"Tree $\kappa=1$" + "\n" + r"$\|D^{-1}JD-(\cdot)^{\mathsf{T}}\|$", np.maximum(d06["sym_errs_k1"], 1e-16), PAL["blue"]),
        (r"Tree $\kappa=1$" + "\n" + r"$\max|\mathrm{Im}\,\lambda|$", np.maximum(d06["im_k1"], 1e-16), PAL["green"]),
        (r"Paths $\kappa\in[0,1]$" + "\n" + r"$\max|\mathrm{Im}\,\lambda|$", np.maximum(d06["im_paths"], 1e-16), PAL["sky"]),
        (r"Loopy (rand $W$)" + "\n" + r"$\max|\mathrm{Im}\,\lambda|$", np.maximum(d06["loopy_rand_im"], 1e-16), PAL["amber"]),
        (r"Loopy (eq $W^*$)" + "\n" + r"$\max|\mathrm{Im}\,\lambda|$", np.maximum(d06["loopy_eq_im"], 1e-16), PAL["red"]),
    ]
    for pos, (_, vals, col) in enumerate(groups):
        xj = pos + rng_jit.uniform(-0.15, 0.15, size=len(vals))
        axes[0].semilogy(xj, vals, "o", color=col, ms=2.8, alpha=0.65)
        axes[0].plot([pos - 0.24, pos + 0.24], [np.max(vals), np.max(vals)], "-", color=PAL["black"], lw=1.4)
    axes[0].axhline(1e-12, color=PAL["grey"], ls=":", lw=1.0)
    axes[0].set_xticks(range(len(groups)))
    axes[0].set_xticklabels([g[0] for g in groups], fontsize=6.8)
    axes[0].set_ylim(5e-17, 5.0)
    axes[0].set_ylabel("Spectral / symmetry residual")
    n_osc = int(d06["n_sustained_osc"][0])
    axes[0].set_title(fr"(a) No-Hopf Audit (sustained osc. = {n_osc})")
    axes[0].grid(alpha=0.22, which="both", axis="y")

    # (b) Cycle balance on S3 & C3 non-gradient asymmetry across kappa
    kcb = d06["kappas_cb"]
    cbr = np.maximum(d06["cb_res"], 1e-16)
    kap01 = d01["kappas"]
    ax1 = axes[1]
    ax1_r = ax1.twinx()
    l1, = ax1.semilogy(kcb, cbr, "o-", color=PAL["blue"], ms=3.3, label=r"$|\Pi_{\rm cycle}-1|$ ($S_3$)")
    l2, = ax1_r.plot(kap01, d01["asym_D"], "s--", color=PAL["red"], ms=3.2,
                     label=r"$\mathcal{D}_{12}^{(\kappa)}-\mathcal{D}_{21}^{(\kappa)}$ ($C_3$)")
    ax1.set_xlabel(r"$\kappa$")
    ax1.set_ylabel(r"$S_3$ cycle-balance residual", color=PAL["blue"])
    ax1_r.set_ylabel(r"$C_3$ charge asymmetry", color=PAL["red"])
    ax1.set_title(r"(b) Cycle Balance vs Non-Gradientness")
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], frameon=False, loc="lower left", fontsize=7.2)
    ax1.grid(alpha=0.22, which="both")

    # (c) Exact path-forest Lyapunov L_path(tau) descent on P8 (kappa=0)
    t_ly = d06["t_lyap"]
    L_ly = d06["L_lyap"]
    axes[2].plot(t_ly, L_ly - L_ly[-1], "o-", color=PAL["green"], ms=2.2, lw=1.6,
                 label=r"$\mathcal{L}_{\rm path}(\tau) - \mathcal{L}_{\rm path}(\infty)$")
    axes[2].axhline(0.0, color=PAL["black"], ls=":", lw=1.0)
    axes[2].set_xlim(0.0, min(40.0, float(t_ly[-1])))
    axes[2].set_xlabel(r"$\tau = \eta t$")
    axes[2].set_ylabel(r"$\mathcal{L}_{\rm path}(\tau) - \mathcal{L}_{\rm path}(\infty)$")
    axes[2].set_title(r"(c) Path-Forest Lyapunov Descent ($P_8, \kappa=0$)")
    axes[2].legend(frameon=False, loc="upper right")
    axes[2].grid(alpha=0.22)

    return save_pub_figure(fig, "fig05_no_hopf_nongradient_lyap")


def make_fig06(d07, d08):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Spectral gaps: Delta_inv = 2 vs vanishing Delta_even & Delta_odd
    ws = d07["ws"]
    ax_a.semilogy(ws, d07["c6_inv"], "-", color=PAL["black"], lw=2.0,
                  label=r"$\Delta_{\rm inv}=2$ ($\mathcal{G}_{\mathcal{M}}$, $P_4$ & $C_6$)")
    ax_a.semilogy(ws, d07["p4_even"], "-", color=PAL["blue"], lw=2.4, alpha=0.75,
                  label=r"$\Delta_{\rm even}^{\rm global}$ ($P_4$ 2-dimer)")
    ax_a.semilogy(ws, d07["c6_even"], "o", color=PAL["green"], ms=4.2, mfc="none",
                  label=r"$\Delta_{\rm even}^{\rm global}$ ($C_6$ 3-dimer, overlaps $P_4$)")
    ax_a.semilogy(ws, d07["c6_odd"], "^:", color=PAL["red"], ms=3.5,
                  label=r"$\Delta_{\rm odd}$ ($C_6$ 3-dimer)")
    ax_a.set_ylim(3e-3, 4.0)
    ax_a.set_xlabel(r"Active dimer weight $w$")
    ax_a.set_ylabel("Heat-Bath spectral gap")
    ax_a.set_title(r"(a) Gap Protection Under $\mathcal{G}_{\mathcal{M}} \simeq \mathbb{Z}_2^{N_{\rm comp}(\mathcal{M})}$")
    ax_a.legend(frameon=False, loc="lower left", fontsize=7.2)
    ax_a.grid(alpha=0.22, which="both")

    # (b) Exact 2^N master equation tracking 
    t_c6 = d08["t_c6"]
    ax_b.semilogy(t_c6, np.maximum(d08["c6_chi2"], 1e-16), "o", color=PAL["blue"], ms=3.0,
                  label=r"$C_6$ $\mathcal{G}_{\mathcal{M}}$-sym: $\sqrt{\chi^2}$")
    ax_b.semilogy(t_c6, np.maximum(d08["c6_bnd_inv"], 1e-16), "-", color=PAL["blue"], lw=1.6,
                  label=r"$C_6$ $\Delta_{\rm inv}=2$ bound")
    ax_b.semilogy(d08["t_s4"], np.maximum(d08["s4_chi2"], 1e-16), "s", color=PAL["green"], ms=2.8,
                  label=r"Star $K=4$ ($\mathbb{Z}_2$): $\sqrt{\chi^2}$")
    ax_b.semilogy(d08["t_s4"], np.maximum(d08["s4_bnd_even"], 1e-16), "--", color=PAL["green"], lw=1.4,
                  label=r"Star $\mathcal{H}_{\rm even}$ bound")
    ax_b.semilogy(d08["t_p4_neg"], np.maximum(d08["p4n_chi2"], 1e-16), "^-", color=PAL["red"], ms=2.8,
                  label=r"$P_4$ neg ctrl ($\mathcal{G}_{\mathcal{M}}$-broken)")
    ax_b.semilogy(d08["t_p4_neg"], np.maximum(d08["p4n_dimer_err"], 1e-16), "d", color=PAL["amber"], ms=2.8,
                  label=r"$P_4$ neg ctrl single-dimer err")
    ax_b.semilogy(d08["t_p4_neg"], np.maximum(d08["p4n_duhamel_bnd"], 1e-16), ":", color=PAL["amber"], lw=1.5,
                  label=r"Duhamel single-dimer bound")
    if "t_dob" in d08.files:
        ax_b.semilogy(d08["t_dob"], np.maximum(d08["dob_edge_err"], 1e-16), "v", color=PAL["purple"], ms=2.6,
                      label=r"Dobrushin $C_4$+chord err")
        ax_b.semilogy(d08["t_dob"], np.maximum(d08["dob_edge_bnd"], 1e-16), "-.", color=PAL["purple"], lw=1.3,
                      label=r"Dobrushin bound (Thm. 13)")
    ax_b.set_ylim(1e-4, 25.0)
    ax_b.set_xlabel(r"Microscopic time $t$ (sweeps)")
    ax_b.set_ylabel(r"Tracking error / $\sqrt{\chi^2}$")
    ax_b.set_title(r"(b) Exact $2^N$ Master Eq. (All 3 Branches)")
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
                loc="upper right", fontsize=5.9, ncol=2)
    ax_b.grid(alpha=0.22, which="both")

    # (c) Coupled PDMP convergence on C6 face: O(eta) mean bias & O(sqrt(eta)) pathwise RMS
    etas = d08["etas"]
    errs = d08["mean_traj_err"]
    errs_sem = d08["mean_traj_err_sem"]
    tb = d08["tail_bias"]
    tb_sem = d08["tail_bias_sem"]
    fstd = d08["tail_std"]

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    if "sup_rms" in d08.files:
        ax_c.loglog(etas, d08["sup_rms"], "v-", color=PAL["purple"], ms=4.8,
                    label=r"$(\mathbb{E}[\sup_\tau|W_{\rm PDMP}-W_{\rm ODE}|^2])^{1/2}$")
    ax_c.errorbar(etas, fstd, marker="^", ls="-", color=PAL["red"], ms=5.0,
                  label=r"Pathwise $\mathrm{std}(W_{\rm PDMP})$")
    ax_c.errorbar(etas, errs, yerr=errs_sem, marker="o", ls="-", color=PAL["blue"], ms=5.0, capsize=2.5,
                  label=r"$\max_\tau|\mathbb{E}[W_{\rm PDMP}] - W_{\rm ODE}|$")
    ax_c.errorbar(etas, tb, yerr=tb_sem, marker="s", ls="--", color=PAL["green"], ms=4.2, capsize=2.5,
                  label="Late-time tail bias")
    ax_c.loglog(etas, fstd[-1] * np.sqrt(etas / etas[-1]), ":", color=PAL["red"], lw=1.1, label=r"$\propto \eta^{1/2}$")
    ax_c.loglog(etas, errs[0] * (etas / etas[0]), ":", color=PAL["grey"], lw=1.2, label=r"$\propto \eta^1$")
    ax_c.set_xlim(float(np.min(etas)) * 0.85, float(np.max(etas)) * 1.15)
    ax_c.set_ylim(5e-5, 3.0)
    ax_c.set_xticks(etas)
    ax_c.xaxis.set_major_formatter(mticker.FuncFormatter(lambda val, _pos: f"{val:g}"))
    ax_c.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_c.set_xlabel(r"Time-scale separation $\eta$")
    ax_c.set_ylabel("Error / fluctuation amplitude")
    ax_c.set_title(r"(c) Coupled PDMP $\to$ Exact ODE ($C_6$ Face, Thm 16)")
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
                loc="upper left", fontsize=5.8)
    ax_c.grid(alpha=0.22, which="both")

    ax_in = ax_c.inset_axes([0.53, 0.13, 0.43, 0.35])
    ax_in.plot(d08["tau_c6_ode"], d08["w_c6_ode"], "-", color=PAL["black"], lw=1.4, label="ODE")
    ax_in.plot(d08["tau_c6_ode"], d08["w_pdmp_004"], ":", color=PAL["red"], lw=1.2, label=r"$\eta=0.04$")
    ax_in.plot(d08["tau_c6_ode"], d08["w_pdmp_0005"], "--", color=PAL["blue"], lw=1.2, label=r"$\eta=0.005$")
    ax_in.set_xlabel(r"$\tau$", fontsize=6.5, labelpad=1)
    ax_in.set_ylabel(r"$W_e$", fontsize=6.5, labelpad=1)
    ax_in.tick_params(labelsize=6.0)
    ax_in.legend(frameon=False, fontsize=5.5, loc="upper right")

    # (d) Per-dimer N-independence on matching faces P4..P32
    Ns = d08["N_list"]
    s_err = d08["scale_mean_err"]
    s_sem = d08["scale_mean_err_sem"]
    s_std = d08["scale_fluc_std"]
    ax_d.set_xscale("log", base=2)
    ax_d.set_yscale("log")
    ax_d.errorbar(Ns, s_std, marker="^", ls="-", color=PAL["red"], ms=5.5,
                  label=r"Sweep $\mathrm{std}(W_e)$ ($\eta=0.02$)")
    ax_d.errorbar(Ns, s_err, yerr=s_sem, marker="o", ls="-", color=PAL["blue"], ms=5.5, capsize=3.0,
                  label=r"Sweep dimer mean err")
    if "ct_scale_fluc_std" in d08.files:
        ax_d.plot(Ns, d08["ct_scale_fluc_std"], "^", color=PAL["black"], ms=6.2, mfc="none",
                  label=r"CT Gillespie $\mathrm{std}(W_e)$")
        ax_d.errorbar(Ns, d08["ct_scale_mean_err"], yerr=d08["ct_scale_mean_err_sem"],
                      fmt="o", color=PAL["green"], ms=6.2, mfc="none", capsize=2.5,
                      label=r"CT Gillespie mean err")
    ax_d.set_xticks(Ns)
    ax_d.set_xticklabels([fr"$P_{{{int(n)}}}$" for n in Ns])
    ax_d.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_d.set_ylim(1e-3, 0.25)
    ax_d.set_xlabel(r"Path matching face ($N$ vertices, $N/2$ dimers)")
    ax_d.set_ylabel("PDMP error / fluctuation")
    ax_d.set_title(r"(d) Per-Dimer $N$-Independence on $\mathcal{F}_{\mathcal{M}}$ ($N \leq 32$)")
    ax_d.legend(frameon=False, loc="lower left", ncol=2, fontsize=6.7)
    ax_d.grid(alpha=0.22, which="both")

    return save_pub_figure(fig, "fig06_adiabatic_gap_master_pdmp")


def make_figS1(d02, d07, d08):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.0), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Lambert-W0 error vs gamma
    gams = d02["gammas"]
    ax_a.loglog(gams, np.abs(d02["w_ex"] - d02["w_naive"]), ":", color=PAL["red"],
                label=r"$\frac{1}{2}\ln(4/\gamma)$")
    ax_a.loglog(gams, np.abs(d02["w_ex"] - d02["w_l1"]), "--", color=PAL["amber"],
                label=r"1st-order $\frac{1}{2}W_0(8/\gamma)$")
    ax_a.loglog(gams, np.abs(d02["w_ex"] - d02["w_l2"]), "o-", color=PAL["blue"], ms=3.5,
                label=r"2nd-order $W_0$ correction")
    ax_a.set_xlabel(r"$\gamma$")
    ax_a.set_ylabel(r"$|w_{\rm root} - w_{\rm asymp}|$")
    ax_a.set_title(r"(a) Star $\kappa=1$ $w_{\rm root}(\gamma)$ Asymptotics")
    ax_a.legend(frameon=False, loc="lower right")
    ax_a.grid(alpha=0.22, which="both")

    # (b) Dimer bridge rate on P4
    mus = d02["mus"]
    mu_bg = float(d02["mu_bridge_resc"][0])
    ax_b.plot(mus, d02["lam_trap"], color=PAL["red"], ls="--",
              label=r"Trapped ($\kappa=0.5,\alpha_{\rm self}=0$)")
    ax_b.plot(mus, d02["lam_resc"], color=PAL["blue"], ls="-",
              label=r"Rescued ($\kappa=0.8,\alpha_{\rm self}=1.2$)")
    ax_b.axhline(0.0, color=PAL["black"], ls=":", lw=1.0)
    ax_b.axvline(mu_bg, color=PAL["blue"], ls="-.", lw=1.0,
                 label=fr"$\mu_{{\rm bridge}}={mu_bg:.4f}$")
    ax_b.set_xlim(float(mus[0]), float(mus[-1]))
    ax_b.set_xlabel(r"$\mu$")
    ax_b.set_ylabel(r"$\lambda_{\rm bridge}$")
    ax_b.set_title(r"(b) Isolated-Dimer Bridge Growth ($P_4$)")
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="lower left")
    ax_b.grid(alpha=0.22)

    # (c) Star Delta_even >= 1 vs Delta_odd across K
    ws = d07["ws"]
    K_stars = d07["K_stars"]
    cols = [PAL["blue"], PAL["green"], PAL["amber"], PAL["red"], PAL["purple"], PAL["sky"]]
    for i, K in enumerate(K_stars):
        c = cols[i % len(cols)]
        ax_c.semilogy(ws, d07["star_even"][i], "-", color=c, label=fr"$\Delta_{{\rm even}}\ (K={int(K)})$")
        ax_c.semilogy(ws, d07["star_odd"][i], "--", color=c, alpha=0.8)
    ax_c.plot([], [], "--", color=PAL["grey"], alpha=0.8, label=r"$\Delta_{\rm odd}$ (color-matched)")
    ax_c.axhline(1.0, color=PAL["black"], ls=":", lw=1.2)
    ax_c.set_xlabel(r"$w$")
    ax_c.set_ylabel("Star spectral gap")
    ax_c.set_title(r"(c) Connected Star $\Delta_{\rm even}\geq 1$ vs $\Delta_{\rm odd}$")
    ax_c.legend(frameon=False, loc="lower left", fontsize=6.5, ncol=2)
    ax_c.grid(alpha=0.22, which="both")

    # (d) Interior generic PDMP vs exact ODE on P4
    for e, col, lbl in ((0, PAL["blue"], r"$W_{01}$"), (1, PAL["red"], r"$W_{12}$ (pruned)"), (2, PAL["green"], r"$W_{23}$")):
        ax_d.plot(d08["tau_p4"], d08["W_p4_ode"][:, e], "-", color=col, lw=1.8, label=f"ODE {lbl}")
        ax_d.plot(d08["tau_p4_pdmp"], d08["W_p4_pdmp"][:, e], "--", color=col, lw=1.1, alpha=0.85)
    ax_d.plot([], [], "--", color=PAL["grey"], lw=1.1, label="PDMP (color-matched)")
    ax_d.set_xlabel(r"$\tau = \eta t$")
    ax_d.set_ylabel(r"$W_e(\tau)$")
    ax_d.set_title(r"(d) $P_4$ Interior PDMP ($\eta=0.005$) vs Exact ODE")
    ax_d.legend(frameon=False, loc="center right")
    ax_d.grid(alpha=0.22)

    return save_pub_figure(fig, "figS1_supplemental_validation")


def make_fig07_atlas_typicality(d09):
    """
    3-panel figure from Exp 09:
      (a) Matching basin share vs path size n & random trees (trap vs rescued) + atlas note
      (b) Unmatched-vertex fraction u_n on paths (trap) vs Flory RSA (e^-2) & Padovan
      (c) Paired ODE vs coupled-PDMP basin share on C6 (mu=0.28) and Loopy6 (kappa=0.75)
    """
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8), constrained_layout=True)
    ax_a, ax_b, ax_c = axes[0], axes[1], axes[2]

    # (a) Matching capture scaling across path length n & trees
    p_ns = d09["path_ns"]
    t_ns = d09["tree_Ns"]
    ax_a.plot(p_ns, d09["path_mm_frac"][0] * 100.0, "o-", color=PAL["blue"], ms=4.5,
              label=r"Paths $P_n$ (trap: $\kappa=0.2,\alpha_{\rm self}=0$)")
    ax_a.plot(p_ns, d09["path_mm_frac"][1] * 100.0, "s--", color=PAL["red"], ms=4.5,
              label=r"Paths $P_n$ (rescued: $\kappa=0.8,\alpha_{\rm self}=1.2$)")
    ax_a.plot(t_ns, d09["tree_mm_frac"][0] * 100.0, "^", color=PAL["sky"], ms=6.2,
              label="Random trees (trap)")
    ax_a.plot(t_ns, d09["tree_mm_frac"][1] * 100.0, "v", color=PAL["amber"], ms=6.2,
              label="Random trees (rescued)")

    n_b = int(len(d09["b_N"]))
    max_nb = int(np.max(d09["b_N"]))
    trap_mean = float(np.mean(d09["b_trap_mm"]) * 100.0)
    resc_mean = float(np.mean(d09["b_resc_mm"]) * 100.0)
    ax_a.text(
        0.97, 0.27,
        fr"Atlas ($2\leq N\leq {max_nb}$, {n_b} graphs):" + "\n"
        + fr"trap mean MM = {trap_mean:.1f}%" + "\n"
        + fr"rescued mean MM = {resc_mean:.1f}%",
        transform=ax_a.transAxes, ha="right", va="center", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F9FB", edgecolor="#D0D7DE", lw=0.7),
    )
    ax_a.set_ylim(-5.0, 108.0)
    ax_a.set_xlabel(r"System size $n$ ($N$)")
    ax_a.set_ylabel("Maximal-matching share (%)")
    ax_a.set_title(r"(a) Typicality: Cavity Trap vs Self-Saturation")
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
                loc="center right", bbox_to_anchor=(0.98, 0.62), fontsize=6.6)
    ax_a.grid(alpha=0.22)

    # (b) Unmatched vertex fraction u_n on paths in trap regime
    ax_b.errorbar(p_ns, d09["path_u_mean"][0], yerr=d09["path_u_sem"][0],
                  marker="o", ls="-", color=PAL["black"], ms=4.5, capsize=2.5,
                  label="All starts (mean)")
    ax_b.plot(p_ns, d09["path_u_ens"][0, :, 0], "s--", color=PAL["blue"], ms=3.8, alpha=0.85,
              label="Uniform starts")
    ax_b.plot(p_ns, d09["path_u_ens"][0, :, 1], "d:", color=PAL["green"], ms=4.0, alpha=0.85,
              label="Log-uniform starts")
    ax_b.plot(p_ns, d09["path_u_ens"][0, :, 2], "^-.", color=PAL["purple"], ms=4.0, alpha=0.85,
              label="Near-homog. starts")
    u_fl = float(d09["u_flory"][0])
    u_pd = float(d09["u_padovan"][0])
    ax_b.axhline(u_fl, color=PAL["grey"], ls="-.", lw=1.2,
                 label=fr"1D Flory RSA ($e^{{-2}}={u_fl:.4f}$)")
    ax_b.axhline(u_pd, color=PAL["red"], ls="--", lw=1.2,
                 label=fr"Uniform Padovan (${u_pd:.4f}$)")
    ax_b.set_ylim(0.06, 0.255)
    ax_b.set_xlabel(r"Path length $n$")
    ax_b.set_ylabel(r"Unmatched vertex fraction $u_n$")
    ax_b.set_title(r"(b) Typical Defect Density on $P_n$ (Trap)")
    ax_b.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.2)
    ax_b.grid(alpha=0.22)

    # (c) Paired ODE vs Coupled-PDMP Basin Share
    x = np.arange(2)
    w_bar = 0.25
    ode_vals = np.array([float(d09["pdmp_c6_ode_pm"][0]), float(d09["pdmp_l6_ode_mm"][0])]) * 100.0
    p005_vals = np.array([float(d09["pdmp_c6_005_pm"][0]), float(d09["pdmp_l6_005_mm"][0])]) * 100.0
    p02_vals = np.array([float(d09["pdmp_c6_02_pm"][0]), float(d09["pdmp_l6_02_mm"][0])]) * 100.0

    b1 = ax_c.bar(x - w_bar, ode_vals, width=w_bar, color=PAL["blue"], label=r"Exact ODE ($\eta\to 0^+$)")
    b2 = ax_c.bar(x, p005_vals, width=w_bar, color=PAL["green"], label=r"PDMP ($\eta=0.005$)")
    b3 = ax_c.bar(x + w_bar, p02_vals, width=w_bar, color=PAL["amber"], label=r"PDMP ($\eta=0.020$)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_c.text(bar.get_x() + 0.5 * bar.get_width(), h + 1.8, f"{h:.1f}%",
                      ha="center", va="bottom", fontsize=6.5)

    ax_c.set_xticks(x)
    ax_c.set_xticklabels([r"$C_6$ ($\mu=0.28$)", r"Loopy6 ($\kappa=0.75$)"])
    ax_c.set_ylim(0.0, 122.0)
    ax_c.set_ylabel("Maximal-matching share (%)")
    ax_c.set_title(r"(c) Paired ODE vs Coupled PDMP Basins")
    ax_c.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax_c.grid(alpha=0.22, axis="y")

    return save_pub_figure(fig, "fig07_atlas_and_typicality")

def make_figS2_sensitivity_and_extensions(d10):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), constrained_layout=True)
    ax_a, ax_b, ax_c = axes[0], axes[1], axes[2]

    # (a) Exponent p sensitivity on C6
    p_vals = d10["p_vals"]
    mu_br = np.where(np.isfinite(d10["mu_br_p"]), d10["mu_br_p"], np.nan)
    ax_a.plot(p_vals, d10["mu_mm_p"], "o-", color=PAL["amber"], label=r"$\mu_{\rm mm}^{(p)}$")
    ax_a.plot(p_vals, mu_br, "s--", color=PAL["blue"], label=r"$\mu_{\rm bridge}^{(p)}$ ($p>1$)")
    ax_a.set_xlabel(r"Saturation exponent $p$ ($-\alpha_{\rm self}W_e^p$)")
    ax_a.set_ylabel("Transition threshold")
    ax_a.set_title(r"(a) Two-Stage Hierarchy Across $p$ ($C_6$)")
    ax_a.legend(frameon=False, loc="upper left")
    ax_a.grid(alpha=0.22)

    # (b) Dobrushin PDMP-to-ODE on C4+chord (Thm 17)
    etas = d10["etas_dob"]
    ax_b.loglog(etas, d10["dob_rms_sup"], "v-", color=PAL["purple"], label=r"Sweep $\mathrm{RMS}_{\sup}$")
    ax_b.loglog(etas, d10["dob_tail_std"], "^-", color=PAL["red"], label=r"Sweep tail $\mathrm{std}$")
    ax_b.errorbar(etas, d10["dob_mean_err"], yerr=d10["dob_mean_sem"], marker="o", ls="-",
                  color=PAL["blue"], capsize=2.5, label=r"Sweep $\max|\mathbb{E}[W]-W_{\rm ODE}|$")
    if "ct_dob_tail_std" in d10.files:
        ax_b.loglog(etas, d10["ct_dob_tail_std"], "^", color=PAL["black"], mfc="none", ms=5.8,
                    label=r"CT-RK2 tail $\mathrm{std}$")
    if "ct_dob_mean_err" in d10.files:
        ax_b.errorbar(etas, d10["ct_dob_mean_err"], yerr=d10["ct_dob_mean_sem"],
                      fmt="o", color=PAL["green"], mfc="none", ms=5.8, capsize=2.2,
                      label=r"CT-RK2 mean err")
    ax_b.loglog(etas, d10["dob_tail_std"][-1] * np.sqrt(etas / etas[-1]), ":", color=PAL["red"], lw=1.1, label=r"$\propto\eta^{1/2}$")
    ax_b.loglog(etas, d10["dob_mean_err"][0] * (etas / etas[0]), ":", color=PAL["grey"], lw=1.2, label=r"$\propto\eta^{1}$")
    ax_b.set_xticks(etas)
    ax_b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    ax_b.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_xlim(float(np.min(etas)) * 0.85, float(np.max(etas)) * 1.15)
    ax_b.set_ylim(1e-4, 1.5)
    ax_b.set_xlabel(r"Time-scale separation $\eta$")
    ax_b.set_ylabel("Error / fluctuation")
    ax_b.set_title(r"(b) Dobrushin PDMP ($C_4$+chord, Thm 17)")
    ax_b.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.6)
    ax_b.grid(alpha=0.22, which="both")

    # (c) K2 stationary concentration threshold eta_c(mu) (Prop 9)
    etas_k2 = d10["etas_k2"]
    eta_c = float(d10["eta_c_k2"][0])
    ax_c.plot(etas_k2, d10["k2_low_frac"] * 100.0, "o-", color=PAL["blue"], label=r"$P(W < 0.05 y^*)$ (%)")
    ax_c.axvline(eta_c, color=PAL["red"], ls="--", lw=1.2, label=fr"$\eta_c(\mu)={eta_c:.4f}$")
    ax_c.set_xlabel(r"Time-scale separation $\eta$")
    ax_c.set_ylabel(r"Near-zero occupancy (%)")
    ax_c.set_title(r"(c) $K_2$ Stationary Transition ($\mu=0.2$, Prop 9)")
    ax_c.legend(frameon=False, loc="upper left")
    ax_c.grid(alpha=0.22)

    return save_pub_figure(fig, "figS2_sensitivity_and_extensions")

def generate_all_figures(mode="latest", png_dpi=600):
    configure_aps_style()
    p01, _, _, _ = find_latest_run("EXP01_EXACT_NONGRAD", mode=mode)
    p02, _, _, _ = find_latest_run("EXP02_CAVITY_SELECTION", mode=mode)
    p03, log03, _, _ = find_latest_run("EXP03_MATCHING_CATALOG", mode=mode)
    p04, _, _, _ = find_latest_run("EXP04_BASIN_SCAN", mode=mode)
    p05, _, _, _ = find_latest_run("EXP05_PADOVAN_SCALING", mode=mode)
    p06, _, _, _ = find_latest_run("EXP06_NO_HOPF_LYAP", mode=mode)
    p07, _, _, _ = find_latest_run("EXP07_ADIABATIC_GAPS", mode=mode)
    p08, _, _, _ = find_latest_run("EXP08_MASTER_PDMP", mode=mode)

    d01, d02, d03, d04 = np.load(p01), np.load(p02), np.load(p03), np.load(p04)
    d05, d06, d07, d08 = np.load(p05), np.load(p06), np.load(p07), np.load(p08)
    cat_rows = parse_exp03_catalog_log(log03)

    outputs = [
        make_fig00_schematic(),
        make_fig01(d02),
        make_fig02(d05, cat_rows, d03),
        make_fig03(d03),
        make_fig04(d04),
        make_fig05(d06, d01),
        make_fig06(d07, d08),
        make_figS1(d02, d07, d08),
    ]
    try:
        p09, _, _, _ = find_latest_run("EXP09_ATLAS_TYPICALITY", mode=mode)
        d09 = np.load(p09)
        outputs.append(make_fig07_atlas_typicality(d09))
    except FileNotFoundError:
        pass
    try:
        p10, _, _, _ = find_latest_run("EXP10_SENSITIVITY_EXT", mode=mode)
        d10 = np.load(p10)
        outputs.append(make_figS2_sensitivity_and_extensions(d10))
    except FileNotFoundError:
        pass

    for pdf_p, png_p in outputs:
        print(f"[FIG] {pdf_p} | {png_p} (dpi={png_dpi})")
    return outputs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("latest", "quick", "full"), default="latest")
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    generate_all_figures(mode=args.mode, png_dpi=args.dpi)
