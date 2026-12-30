#!/usr/bin/env python3
"""
make_q2_figures.py — Publication-Grade Figures for Combinatorial Pair Design Paper

Generates 3 vector PDF + 300-DPI PNG figures directly from verified JSON outputs
(zero fabricated points, zero internal names, Okabe-Ito colorblind-safe palette):
  1. fig1_thresholds_and_tradeoff.pdf/.png
  2. fig2_norman_vs_replogle_fragility.pdf/.png
  3. fig3_nuisance_invariance_and_honest_null.pdf/.png

Optional raw-data flags (--norman-npz, --b3-data-dir) compute the exact full 106-assay
Norman and 400-pair Replogle CCDFs in Fig. 2 on Colab; without them, Fig. 2 plots only
verified exact JSON quantiles and top-15 assays (never interpolating unrecorded points).

Usage (Colab CPU, $0 GPU):
  python3 make_q2_figures.py \
      --verified-json results/q2_paper_verified.json \
      --v2-json ../lane_b_killgates/q2_v2_colab_results.json \
      --out-dir figures
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
INK = "#1F2937"
MUTED = "#6B7280"
GRID = "#E5E7EB"


def apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D1D5DB",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def save_pair(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"[figures] Wrote {pdf_path} and {png_path}")


# ---------------------------------------------------------------------------
# Exact Theorem 1, 3, 4, 6 formulas
# ---------------------------------------------------------------------------
def q_dim(r: int) -> int:
    return r * (r + 1) // 2


def m0_global(r: int) -> int:
    return 4 if r == 1 else q_dim(r) + r + 3


def m1_global(r: int) -> int:
    if r == 1:
        return 6
    if 2 <= r <= 5:
        return q_dim(r) + r + 4
    return q_dim(r) + r + 5


def m2_global(r: int) -> int:
    if r == 1:
        return 8
    if r == 2:
        return 10
    return q_dim(r) + r + 6


def m1_fixed_v_min(r: int) -> int:
    # Theorem 3(2) at v = r + 3 (r >= 2): H matching of size <= min(floor(v/2), r - 1)
    v = r + 3
    K = v * (v - 1) // 2
    return K - min(v // 2, r - 1)


def m2_fixed_v_min(r: int) -> int:
    # Theorem 3(3) at v = r + 3 (r >= 2): G = K_{r+3}
    v = r + 3
    return v * (v - 1) // 2


# ---------------------------------------------------------------------------
# Optional raw-data CCDF helper (only runs if --norman-npz / --b3-data-dir given)
# ---------------------------------------------------------------------------
def _try_compute_raw_p_over_w(norman_npz: Path | None, b3_data_dir: Path | None):
    """Uses verify_q2_paper.py loaders if available to extract full exact p_i/w_i arrays."""
    out = {}
    if norman_npz is None and b3_data_dir is None:
        return out
    try:
        import sys
        here = Path(__file__).resolve().parent
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        import verify_q2_paper as vq
    except Exception as exc:
        print(f"[figures] Raw loader skipped ({exc}); using verified JSON stats.")
        return out

    def _p_over_w_array(edges: np.ndarray, X_low: np.ndarray) -> np.ndarray:
        uniq = sorted(set(int(u) for e in edges for u in e))
        vmap = {u: idx for idx, u in enumerate(uniq)}
        m = len(edges)
        v = len(uniq)
        r = X_low.shape[1]
        A = np.zeros((m, v), dtype=np.float64)
        iu, ju = np.triu_indices(r)
        Z = np.zeros((m, len(iu)), dtype=np.float64)
        for idx, (u, w) in enumerate(edges):
            u, w = int(u), int(w)
            A[idx, vmap[u]] = 1.0
            A[idx, vmap[w]] = 1.0
            S = np.outer(X_low[u], X_low[w]) + np.outer(X_low[w], X_low[u])
            Z[idx] = S[iu, ju]
        UA, sA, _ = np.linalg.svd(A, full_matrices=False)
        keepA = sA > 1e-10 * sA[0]
        QA = UA[:, keepA]
        Pi = np.eye(m) - QA @ QA.T
        PiZ = Pi @ Z
        U, s, _ = np.linalg.svd(PiZ, full_matrices=False)
        keep = s > 1e-10 * s[0]
        U_r = U[:, keep]
        p = np.clip(np.diag(Pi), 0.0, 1.0)
        h = np.sum(U_r * U_r, axis=1)
        w = np.clip(p - h, 0.0, 1.0)
        pos = p > 1e-10
        return p[pos] / np.maximum(w[pos], 1e-30)

    if norman_npz is not None and norman_npz.exists():
        try:
            ds = vq.load_norman_npz(norman_npz, r_dim=10)
            out["norman_all"] = np.sort(_p_over_w_array(ds["edges"], ds["X_low"]))
            print(f"[figures] Computed exact Norman p_i/w_i ({len(out['norman_all'])} positive-contrast assays)")
        except Exception as exc:
            print(f"[figures] Norman raw load failed ({exc}); using JSON top-15 + quantiles.")
    if b3_data_dir is not None and b3_data_dir.exists():
        try:
            rh = vq.load_replogle_horlbeck(b3_data_dir, r_dim=10, max_pairs_active=400, seed=42)
            out["replogle_sub400_all"] = np.sort(_p_over_w_array(rh["edges"], rh["X_low"]))
            print(f"[figures] Computed exact Replogle sub400 p_i/w_i ({len(out['replogle_sub400_all'])} assays)")
        except Exception as exc:
            print(f"[figures] Replogle sub400 raw load failed ({exc}); using JSON top-15 + quantiles.")
    return out


# ---------------------------------------------------------------------------
# Figure 1: Exact 0/1/2-erasure thresholds & precision tradeoff
# ---------------------------------------------------------------------------
def make_fig1(verified: dict, out_dir: Path) -> None:
    rs = np.arange(1, 21)
    rs2 = np.arange(2, 21)

    ex_m0 = np.array([m0_global(int(r)) - q_dim(int(r)) for r in rs])
    ex_m1 = np.array([m1_global(int(r)) - q_dim(int(r)) for r in rs])
    ex_m2 = np.array([m2_global(int(r)) - q_dim(int(r)) for r in rs])
    ex_m1_fix = np.array([m1_fixed_v_min(int(r)) - q_dim(int(r)) for r in rs2])
    ex_m2_fix = np.array([m2_fixed_v_min(int(r)) - q_dim(int(r)) for r in rs2])

    m71_sd = float(
        verified["proved_theorem_certificates"]["V7_precision_press_batch_identities"][
            "section14_m71_two_erasure_sd_lb"
        ]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35), constrained_layout=True)

    # Panel A: Excess assays m - q(r) for r = 1..20
    ax1.grid(True, axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax1.plot(rs2, ex_m2_fix, "--", color=OI_VERMILION, alpha=0.85, linewidth=1.6, marker="s", markersize=3.2,
             label=r"Fixed $v=r+3$: 2-erasure ($\binom{r+3}{2}$)")
    ax1.plot(rs2, ex_m1_fix, "--", color=OI_ORANGE, alpha=0.95, linewidth=1.6, marker="^", markersize=3.4,
             label=r"Fixed $v=r+3$: 1-erasure (Thm. 3)")
    ax1.plot(rs, ex_m2, "-", color=OI_BLUE, linewidth=2.1, marker="o", markersize=4.0,
             label=r"Global $m_2(r)$ (Thm. 6)")
    ax1.plot(rs, ex_m1, "-", color=OI_GREEN, linewidth=2.1, marker="D", markersize=3.6,
             label=r"Global $m_1(r)$ (Thm. 4)")
    ax1.plot(rs, ex_m0, "-", color=INK, linewidth=1.8, marker=".", markersize=5.0,
             label=r"Global $m_0(r)$ (Thm. 1)")

    # Phase transition r=6 vertical marker (placed in empty lower band below m_0 curve, zero legend overlap)
    ax1.axvline(6, color=MUTED, linestyle=":", linewidth=1.0, zorder=1)
    ax1.text(6.2, 2.0, r"$r=6$: $m_1$ transition" "\n" r"($q{+}r{+}4 \to q{+}r{+}5$)", fontsize=7.0, color=MUTED, va="bottom")

    # Highlight r = 10 counts
    ax1.axvline(10, color=OI_BLUE, linestyle=":", linewidth=0.9, alpha=0.5, zorder=1)
    ax1.annotate(
        "r=10 (q=55):\nGlobal: 68 / 70 / 71\nFixed v=13: 68 / 72 / 78",
        xy=(10, 71 - 55), xytext=(11.3, 6.2),
        fontsize=7.6, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F9FAFB", edgecolor="#D1D5DB", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=0.9),
    )

    ax1.set_xlim(0.6, 20.4)
    ax1.set_ylim(1, 46)
    ax1.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    ax1.set_xlabel(r"Interaction rank $r$ ($q = r(r+1)/2$)")
    ax1.set_ylabel(r"Excess assays above $q$:  $m - q(r)$")
    ax1.set_title("A. Exact 0-, 1-, and 2-erasure assay hierarchy")
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Universal precision lower bounds
    ms = np.geomspace(8, 200, 300)
    exact_floor = np.sqrt(ms / (2.0 * (1.0 - np.cos(np.pi / ms))) - 1.0)
    asymp_floor = (ms ** 1.5) / np.pi

    ax2.grid(True, which="major", color=GRID, linewidth=0.7, zorder=0)
    ax2.loglog(ms, asymp_floor, "--", color=MUTED, linewidth=1.3, label=r"Asymptotic $m^{3/2}/\pi$")
    ax2.loglog(ms, exact_floor, "-", color=OI_VERMILION, linewidth=2.2,
               label=r"Exact Thm. 9: $\sqrt{m/[2(1-\cos(\pi/m))]-1}$")
    ax2.scatter([71], [m71_sd], color=OI_BLUE, s=52, zorder=5, edgecolor="white", linewidth=0.8)
    ax2.annotate(
        rf"$m=71$ ($r=10$, $m_2$):" "\n" rf"$\geq {m71_sd:.1f}\,\sigma$",
        xy=(71, m71_sd), xytext=(78, 52),
        fontsize=8.0, color=INK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9FAFB", edgecolor="#D1D5DB", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.0),
    )

    ax2.set_xlim(8, 200)
    ax2.set_ylim(5, 1300)
    ax2.set_xlabel(r"Total assays $m$ (rank $m - 2$ design)")
    ax2.set_ylabel(r"Worst 2-assay holdout SD floor (units of $\sigma$)")
    ax2.set_title("B. Precision cost of minimal redundancy")
    ax2.legend(loc="lower right", frameon=True)

    # Clean inset for Theorem 8 trace-pigeonhole floor d/(d-q) at q=55
    inset = ax2.inset_axes([0.11, 0.56, 0.38, 0.35])
    q_ref = 55
    red = np.arange(1, 21)
    pigeon = (q_ref + red) / red
    inset.plot(red, pigeon, "-", color=OI_BLUE, linewidth=1.7)
    inset.scatter([5], [60 / 5], color=OI_VERMILION, s=28, zorder=5)
    inset.text(5.7, 13.8, "Norman\n12.0×", fontsize=6.5, color=OI_VERMILION, fontweight="bold")
    inset.set_title(r"Thm. 8 floor $d/(d-q)$ ($q=55$)", fontsize=7.0, pad=3)
    inset.set_xlabel(r"Redundancy $d-q$", fontsize=6.7, labelpad=1)
    inset.set_ylabel(r"$\max_i p_i/w_i$", fontsize=6.7, labelpad=1)
    inset.set_yscale("log")
    inset.set_xticks([1, 5, 10, 15, 20])
    inset.tick_params(labelsize=6.3)
    inset.grid(True, color=GRID, linewidth=0.5)
    inset.set_facecolor("white")

    save_pair(fig, out_dir, "fig1_thresholds_and_tradeoff")


# ---------------------------------------------------------------------------
# Figure 2: Norman 2019 vs Replogle×Horlbeck fragility & KLF1+SET paradox
# ---------------------------------------------------------------------------
def make_fig2(verified: dict, out_dir: Path, raw_arrays: dict) -> None:
    nd = verified["real_data_fragility_audits"]["norman2019"]["dropout_audit"]
    rf = verified["real_data_fragility_audits"]["replogle_horlbeck"]["full_graph_49455_audit"]
    rs = verified["real_data_fragility_audits"]["replogle_horlbeck"]["subgraph_400_audit"]
    th = verified["real_data_fragility_audits"]["replogle_horlbeck"]["controlled_norman_isomorphic_thinning_10trials"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Empirical CCDF (or exact verified top-15 + quantile markers)
    ax1.grid(True, which="major", color=GRID, linewidth=0.7, zorder=0)

    def plot_ccdf(vals: np.ndarray, color: str, label: str, lw: float = 2.0, ls: str = "-") -> None:
        sv = np.sort(vals)
        ccdf = np.arange(len(sv), 0, -1) / len(sv)
        ax1.step(sv, ccdf, where="post", color=color, linewidth=lw, linestyle=ls, label=label)

    # Norman 2019 (n=106 positive-contrast assays)
    if "norman_all" in raw_arrays:
        plot_ccdf(
            raw_arrays["norman_all"], OI_VERMILION,
            f"Norman 2019 (n={len(raw_arrays['norman_all'])}, max {raw_arrays['norman_all'][-1]:,.0f}×)", lw=2.2,
        )
    else:
        top_n = np.array([a["p_over_w"] for a in nd["top15_fragile_assays"]])
        # Plot only exact verified markers: min_pos >= 1, median, p90, and top-15 tail
        xs_tail = np.sort(top_n)
        ys_tail = np.arange(len(xs_tail), 0, -1) / nd["n_positive_contrast_rows"]
        ax1.step(xs_tail, ys_tail, where="post", color=OI_VERMILION, linewidth=2.2,
                 label="Norman 2019 top-15 tail (n=106 pos.)")
        ax1.scatter([nd["median_positive_contrast_p_over_w"], nd["p90_positive_contrast_p_over_w"]],
                    [0.5, 0.1], color=OI_VERMILION, s=42, marker="o", zorder=5,
                    label=f"Norman med. {nd['median_positive_contrast_p_over_w']:.1f}×, p90 {nd['p90_positive_contrast_p_over_w']:.1f}×")

    # Replogle sub400
    if "replogle_sub400_all" in raw_arrays:
        plot_ccdf(raw_arrays["replogle_sub400_all"], OI_BLUE, f"Replogle 400-pair (max {rs['max_p_over_w']:.2f}×)", lw=2.0)
    else:
        top_s = np.sort(np.array([a["p_over_w"] for a in rs["top15_fragile_assays"]]))
        ys_s = np.arange(len(top_s), 0, -1) / rs["n_positive_contrast_rows"]
        ax1.step(top_s, ys_s, where="post", color=OI_BLUE, linewidth=2.0, label=f"Replogle 400-pair top-15 (max {rs['max_p_over_w']:.2f}×)")
        ax1.scatter([rs["median_positive_contrast_p_over_w"], rs["p90_positive_contrast_p_over_w"]],
                    [0.5, 0.1], color=OI_BLUE, s=36, marker="s", zorder=5)

    # Replogle full 49,455 exact top-15 tail + median/p90
    top_f = np.sort(np.array([a["p_over_w"] for a in rf["top15_fragile_assays"]]))
    ys_f = np.arange(len(top_f), 0, -1) / rf["n_positive_contrast_rows"]
    ax1.step(top_f, ys_f, where="post", color=OI_GREEN, linewidth=1.8, label=f"Replogle 49,455-pair (max {rf['max_p_over_w']:.2f}×)")
    ax1.scatter([rf["median_positive_contrast_p_over_w"], rf["p90_positive_contrast_p_over_w"]],
                [0.5, 0.1], color=OI_GREEN, s=34, marker="^", zorder=5)

    # Replogle Norman-isomorphic thinning (10-trial max range & median marker)
    th_min = th["thinned_max_p_over_w_min"]
    th_max = th["thinned_max_p_over_w_max"]
    th_med = th["thinned_max_p_over_w_median"]
    th_v_med = th["thinned_principal_angle_V_exact_median"]
    k73_v_med = th.get("complete_K73_principal_angle_V_exact_median")

    ax1.axvspan(th_min, th_max, color=OI_PURPLE, alpha=0.14, zorder=1,
                label="Thinned Replogle max range (10 trials)")
    ax1.scatter([th_med], [1.0 / nd["n_positive_contrast_rows"]], color=OI_PURPLE, s=55, marker="D", zorder=6,
                edgecolor="white", linewidth=0.7,
                label=f"Thinned med. max {th_med:,.0f}×")

    # Trace-pigeonhole floor on Norman
    ax1.axvline(nd["contrast_pigeonhole_lb"], color=INK, linestyle="--", linewidth=1.0, zorder=2)
    ax1.text(nd["contrast_pigeonhole_lb"] * 1.18, 0.06,
             f"Norman Thm. 8\nLB = {nd['contrast_pigeonhole_lb']:.1f}×", fontsize=7.4, color=INK, va="top")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.95, 1.1e5)
    ax1.set_ylim(1e-5, 1.25)
    ax1.set_xlabel(r"Single-assay directional variance inflation  $p_i / w_i$  (log scale)")
    ax1.set_ylabel(r"Exceedance fraction  $P(p_i / w_i \geq x)$  (log scale)")
    ax1.set_title("A. Single-assay fragility across CRISPR screens (r=10)")
    ax1.legend(loc="lower left", fontsize=7.3, frameon=True)

    # Panel B: Basis-invariant V_exact comparison + KLF1+SET paradox box
    labels = [
        "Replogle full\n(49,455 pairs)",
        "Replogle subgraph\n(400 pairs)",
    ]
    v_vals = [
        rf["principal_angle_nuisance_inflation"]["V_exact"],
        rs["principal_angle_nuisance_inflation"]["V_exact"],
    ]
    colors = [OI_GREEN, OI_BLUE]
    if k73_v_med is not None:
        labels.append("Replogle $K_{73}$\n(2,628 pairs, med.)")
        v_vals.append(k73_v_med)
        colors.append(OI_SKY)
    labels.extend([
        "Replogle thinned\n(131 pairs, med.)",
        "Norman 2019\n(131 pairs)",
    ])
    v_vals.extend([
        th_v_med,
        nd["principal_angle_nuisance_inflation"]["V_exact"],
    ])
    colors.extend([OI_PURPLE, OI_VERMILION])
    y_pos = np.arange(len(labels))

    ax2.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
    bars = ax2.barh(y_pos, v_vals, color=colors, height=0.58, edgecolor="white", linewidth=0.8, zorder=3)
    for bar, val in zip(bars, v_vals):
        ax2.text(val * 1.18, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}×" if val >= 100 else f"{val:.1f}×",
                 va="center", ha="left", fontsize=8.1, fontweight="bold", color=INK)

    ax2.set_xscale("log")
    ax2.set_xlim(10, 1.6e6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlabel(r"Basis-invariant nuisance inflation  $\mathcal{V} = 1 / \sigma_{\min}(\Pi U_Z)^2$")
    ax2.set_title(r"B. Principal-angle inflation & KLF1+SET paradox")

    # Paradox callout inside lower-right whitespace
    klf = nd["top15_fragile_assays"][0]
    paradox_txt = (
        f"Paradox: deleting {klf['label']} (Norman)\n"
        f"• Directional var.: {klf['attainer_var_pre']:.3f} → {klf['attainer_var_post']:,.1f} ({klf['p_over_w']:,.1f}×)\n"
        f"• Projected rank: 55 → 55 (unchanged)\n"
        f"• Global $\\kappa_2(\\Pi Z)$: {nd['cond_PiZ_full']:,.1f} → {klf['direct_cond_after_delete']:,.1f} (↓)"
    )
    ax2.text(
        0.97, 0.06, paradox_txt, transform=ax2.transAxes,
        fontsize=7.3, color=INK, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF7ED", edgecolor=OI_VERMILION, linewidth=0.9),
    )

    save_pair(fig, out_dir, "fig2_norman_vs_replogle_fragility")


# ---------------------------------------------------------------------------
# Figure 3: Nuisance invariance & lambda-regularization sensitivity
# ---------------------------------------------------------------------------
def make_fig3(verified: dict, v2: dict, out_dir: Path) -> None:
    inv = verified["invariance_and_falsification_diagnostics"]
    n_lock = inv["norman2019_invariance_lambda"]["locked_grid_max_100"]
    n_ext = inv["norman2019_invariance_lambda"]["extended_grid_max_10000"]
    r_lock = inv["replogle_sub400_invariance_lambda"]["locked_grid_max_100"]
    r_ext = inv["replogle_sub400_invariance_lambda"]["extended_grid_max_10000"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.35), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Clean vs injected-nuisance contrast-projected MSE (locked <=100 vs extended <=1e4)
    groups = ["Norman\n(λ≤100)", "Norman\n(λ≤10⁴)", "Replogle-400\n(λ≤100)", "Replogle-400\n(λ≤10⁴)"]
    stats = [n_lock, n_ext, r_lock, r_ext]
    x = np.arange(len(groups))
    w = 0.20

    raw_clean = [s["mean_raw_clean_proj_mse"] for s in stats]
    raw_nuis = [s["mean_raw_nuis_proj_mse"] for s in stats]
    pi_clean = [s["mean_pi_clean_proj_mse"] for s in stats]
    pi_nuis = [s["mean_pi_nuis_proj_mse"] for s in stats]

    ax1.grid(True, axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax1.bar(x - 1.5 * w, raw_clean, w, color=OI_SKY, edgecolor="white", label="Raw Ridge (clean)", zorder=3)
    ax1.bar(x - 0.5 * w, raw_nuis, w, color=OI_VERMILION, edgecolor="white", label="Raw Ridge (+nuisance)", zorder=3)
    ax1.bar(x + 0.5 * w, pi_clean, w, color=OI_GREEN, edgecolor="white", label=r"$\Pi$-Ridge (clean)", zorder=3)
    ax1.bar(x + 1.5 * w, pi_nuis, w, color=OI_BLUE, edgecolor="white", label=r"$\Pi$-Ridge (+nuisance)", zorder=3)

    # Zero-baseline reference segments per dataset
    z_n = n_lock["mean_zero_baseline_proj_mse"]
    z_r = r_lock["mean_zero_baseline_proj_mse"]
    ax1.hlines(z_n, -0.45, 1.45, colors=INK, linestyles="--", linewidth=1.1, label=f"Zero baseline ({z_n:.2f} / {z_r:.2f})")
    ax1.hlines(z_r, 1.55, 3.45, colors=INK, linestyles="--", linewidth=1.1)

    # Annotate exact invariance diff on Norman locked bar (dynamic, zero hardcoding)
    inv_diff = float(n_lock["max_pi_nuis_invariance_diff"])
    ax1.annotate(
        rf"$\Delta \leq {inv_diff:.1e}$",
        xy=(0 + 1.0 * w, n_lock["mean_pi_nuis_proj_mse"]),
        xytext=(0.38, 6.8),
        fontsize=7.3, color=OI_BLUE, fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=0.8),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.3)
    ax1.set_ylim(0, 16.8)
    ax1.set_ylabel("Mean contrast-projected MSE (sealed test)")
    ax1.set_title("A. Exact nuisance invariance vs raw Ridge breakdown")
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, ncol=1)

    # Panel B: Lambda sensitivity p95 curve (Norman n_train=62 from q2_v2_colab_results.json)
    b62 = v2["norman2019"]["gate2_sealed_panel_v2"]["budgets"]["n_train_62"]
    pol_specs = [
        ("bilinear_V_opt", "Bilinear V-opt", OI_BLUE, "-", "o"),
        ("proj_V_opt_2stage", "Proj. V-opt (2-stage)", OI_GREEN, "-", "s"),
        ("linear_D_opt", "Linear D-opt", OI_ORANGE, "--", "^"),
        ("degree_balanced", "Degree-balanced", OI_PURPLE, "--", "D"),
        ("random", "Random", MUTED, ":", "x"),
    ]
    ax2.grid(True, which="major", color=GRID, linewidth=0.7, zorder=0)
    for key, label, col, ls, mk in pol_specs:
        if key not in b62:
            continue
        curve = b62[key]["lam_p95_curve"]
        items = sorted(curve.items(), key=lambda kv: float(kv[0]))
        lams = np.array([float(k) for k, _ in items])
        vals = np.array([float(v) for _, v in items])
        # Append inner-CV tuned lam_star p95 point
        lam_s = float(b62[key]["lam_star"])
        val_s = float(b62[key]["ridge_cv_mse_p95"])
        if lam_s > lams[-1]:
            lams_ext = np.append(lams, lam_s)
            vals_ext = np.append(vals, val_s)
        else:
            lams_ext, vals_ext = lams, vals
        ax2.loglog(lams_ext, vals_ext, linestyle=ls, color=col, linewidth=1.7, marker=mk, markersize=4.5, label=label)

    ax2.axvline(100.0, color=INK, linestyle=":", linewidth=1.0)
    ax2.text(85.0, 420.0, r"CV $\lambda^*=100$", fontsize=7.5, color=INK, ha="right", va="top")
    ax2.set_xlim(7e-4, 1.5e2)
    ax2.set_ylim(8, 600)
    ax2.set_xlabel(r"Ridge regularization $\lambda$ (log scale)")
    ax2.set_ylabel("Sealed-test p95 MSE (Norman, n=62, log scale)")
    ax2.set_title(r"B. Fixed-$\lambda$ spread collapses under CV tuning")
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True)

    save_pair(fig, out_dir, "fig3_nuisance_invariance_and_honest_null")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Q2 flagship paper figures (PDF + 300-DPI PNG)")
    here = Path(__file__).resolve().parent
    ap.add_argument("--verified-json", type=Path, default=here / "results" / "q2_paper_verified.json")
    ap.add_argument("--v2-json", type=Path, default=here.parent / "lane_b_killgates" / "q2_v2_colab_results.json")
    ap.add_argument("--norman-npz", type=Path, default=None, help="Optional raw Norman .npz for exact full-106 CCDF")
    ap.add_argument("--b3-data-dir", type=Path, default=None, help="Optional raw Replogle×Horlbeck dir for exact full-400 CCDF")
    ap.add_argument("--out-dir", type=Path, default=here / "figures")
    args = ap.parse_args()

    apply_pub_style()
    verified = json.loads(args.verified_json.read_text())
    v2 = json.loads(args.v2_json.read_text())
    raw_arrays = _try_compute_raw_p_over_w(args.norman_npz, args.b3_data_dir)

    make_fig1(verified, args.out_dir)
    make_fig2(verified, args.out_dir, raw_arrays)
    make_fig3(verified, v2, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
