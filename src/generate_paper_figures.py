"""Generate publication-grade vector PDF + 300-DPI PNG figures at exact COMPAG print widths.

All main and supplementary figures are authored natively at Elsevier double-column
width (190 mm = 7.48 in) so that every text element renders at >= 7.0 pt in print
without LaTeX downscaling distortion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

# Exact Elsevier COMPAG double-column width: 190 mm = 7.4803 inches
W_DOUBLE = 190.0 / 25.4  # 7.48 in

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 7.2,
        "figure.titlesize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    }
)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_DARK = "#222831"
C_GRAY = "#7F8C8D"
C_TEAL = "#117A65"


def _save(fig: plt.Figure, fig_dir: Path, name: str, also_copy_to: Path | None = None) -> None:
    fig.savefig(fig_dir / f"{name}.pdf")
    fig.savefig(fig_dir / f"{name}.png", dpi=300)
    if also_copy_to is not None:
        fig.savefig(also_copy_to / f"{name}.pdf")
        fig.savefig(also_copy_to / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf & .png", flush=True)


def make_fig1_variance_and_architecture(res: Path, fig_dir: Path) -> None:
    vc = json.loads((res / "stats/yield_variance_components.json").read_text(encoding="utf-8"))
    reml_e = vc["oneway_reml_anova"]["Env"]["reml_icc"] * 100.0
    reml_w = 100.0 - reml_e
    r2_e = vc["sequential_r2_decomposition"]["r2_Env_only"] * 100.0
    r2_g = vc["sequential_r2_decomposition"]["delta_G_given_E"] * 100.0
    r2_gxe = vc["sequential_r2_decomposition"]["remainder_GxE_plus_env_mean_noise"] * 100.0

    # Stacked full-width layout so both panels have ample horizontal breathing room
    fig = plt.figure(figsize=(W_DOUBLE, 4.95))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.58], hspace=0.64)

    # Panel (a): Phenotypic yield variance decomposition
    ax = fig.add_subplot(gs[0, 0])
    y_pos = [1.0, 0.2]
    bar_h = 0.50

    ax.barh(y_pos[0], reml_e, height=bar_h, color=C_BLUE, edgecolor="white", linewidth=1.0, label="Macro-Environment (E)")
    ax.barh(y_pos[0], reml_w, left=reml_e, height=bar_h, color=C_SKY, edgecolor="white", linewidth=1.0, label=r"Within-Env (G + G$\times$E + Residual)")
    ax.text(reml_e / 2, y_pos[0], f"Macro-Environment: {reml_e:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.6)
    ax.text(reml_e + reml_w / 2, y_pos[0], f"Within-Env: {reml_w:.1f}%", ha="center", va="center", color=C_DARK, fontweight="bold", fontsize=7.5)

    ax.barh(y_pos[1], r2_e, height=bar_h, color=C_BLUE, edgecolor="white", linewidth=1.0)
    ax.barh(y_pos[1], r2_g, left=r2_e, height=bar_h, color=C_GOLD, edgecolor="white", linewidth=1.0, label=r"Additive Hybrid ($\Delta R^2_{G|E}$)")
    ax.barh(y_pos[1], r2_gxe, left=r2_e + r2_g, height=bar_h, color=C_ORANGE, edgecolor="white", linewidth=1.0, label=r"G$\times$E + Residual")
    ax.text(r2_e / 2, y_pos[1], f"Environment $R^2$: {r2_e:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.6)
    ax.text(r2_e + r2_g / 2, y_pos[1], f"{r2_g:.1f}%", ha="center", va="center", color=C_DARK, fontweight="bold", fontsize=7.3)
    ax.text(r2_e + r2_g + r2_gxe / 2, y_pos[1], f"G$\\times$E + Residual: {r2_gxe:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(["Unbalanced REML\n(ICC = 0.650)", "Sequential $R^2$\n($N$ = 107,941)"], fontweight="bold", fontsize=7.6)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.22, 1.45)
    ax.set_xlabel("Share of Phenotypic Grain Yield Variance (%)")
    ax.set_title("(a) Phenotypic Yield Variance Decomposition on G2F Training Cohort (2014–2023)", loc="left", pad=6)
    ax.grid(axis="x", linestyle="--", alpha=0.28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=4, frameon=False, fontsize=7.1, handlelength=1.3, columnspacing=1.1)

    # Panel (b): Full-width Two-Stage Pipeline Schematic using crisp mathtext
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_xlim(0, 12.0)
    ax2.set_ylim(0, 4.9)
    ax2.axis("off")
    ax2.set_title("(b) Two-Stage Macro–Micro Orthogonalized TabICLv2 Pipeline", loc="left", pad=4)

    def _box(x: float, y: float, w: float, h: float, title: str, lines: list[str], fc: str, ec: str = C_DARK) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.0,
        )
        ax2.add_patch(rect)
        ax2.text(x + w / 2, y + h * 0.77, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_DARK)
        body = "\n".join(lines)
        ax2.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=7.1, color=C_DARK, linespacing=1.25)

    def _arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.1))

    _box(0.08, 1.45, 3.12, 2.25, "Fold-Safe Features", ["2,302 SNPs → 64 G PCs", "49 Wx + 28 Soil + 32 EC PCs", "191d (TS); +24d CNN (MM)"], "#EEF2F7")
    _box(3.75, 2.95, 3.55, 1.50, "Stage 1: Macro-Env FM", [r"TabICLv2 on unique Envs ($\leq$272)", r"Predicts Env yield mean $\hat{\mu}_E$"], "#D6EAF8", ec=C_BLUE)
    _box(3.75, 0.78, 3.55, 1.85, r"Stage 2: Micro-G$\times$E FM", [r"Target: $y_c = y - \bar{y}_E$ (centered)", r"Nested context $K \in \{1\mathrm{K}\ldots\mathrm{Full}\}$", r"Zero-centered ranking $\tilde{\delta}_{\mathrm{G}\times\mathrm{E}}$"], "#FDEBD0", ec=C_ORANGE)
    _box(7.88, 2.72, 4.02, 1.75, "Recombination & Stacking", [r"$\hat{y} = \hat{\mu}_E + \tilde{\delta}_{\mathrm{G}\times\mathrm{E}}$", r"Separate simplex $\mathbf{w}_E$ & $\mathbf{w}_{\mathrm{G}\times\mathrm{E}}$", "Equal-weight & cross-fitted"], "#D5F5E3", ec=C_GREEN)
    _box(7.88, 0.78, 4.02, 1.50, "Distribution-Free UQ", ["Native quantiles vs. Split CP,", "Mondrian CP & CQR (80/90/95%)"], "#F5EEF8", ec=C_PURPLE)

    _arrow(3.26, 2.95, 3.69, 3.62)
    _arrow(3.26, 2.20, 3.69, 1.75)
    _arrow(7.36, 3.70, 7.82, 3.65)
    _arrow(7.36, 1.80, 7.82, 3.20)
    _arrow(9.89, 2.66, 9.89, 2.34)

    ax2.text(
        6.0, 0.22,
        r"Stage 1 isolates 65.0% macro-environmental variance so Stage 2 dedicates full context capacity to within-environment G$\times$E ranking.",
        ha="center", va="center", fontsize=7.1, style="italic", color="#444444",
    )

    _save(fig, fig_dir, "fig1_variance_and_architecture")


def make_fig2_single_model_benchmarks(res: Path, fig_dir: Path) -> None:
    """Horizontal bar chart (zero rotated overlapping x-labels!) across LGO-5, LOYO, Prosp 2024."""
    base = pd.read_csv(res / "baselines/baseline_summary.csv")
    og = pd.read_csv(res / "ortho_gbdt/ortho_gbdt_summary.csv")
    ms = pd.read_csv(res / "multiseed/multiseed_scaling_summary.csv")

    model_specs = [
        ("mlp", "Residual MLP", C_GRAY, "base"),
        ("catboost", "CatBoost", C_GRAY, "base"),
        ("lightgbm", "LightGBM", C_SKY, "base"),
        ("egblup", "E-GBLUP", C_SKY, "base"),
        ("tabicl_full_raw", "TabICLv2-Raw (Full)", C_ORANGE, "ms"),
        ("tabicl_twostage_ortho", "TabICLv2-TS (Full, 3-seed)", C_BLUE, "ms"),
        ("tabicl_multimodal_ortho", "TabICLv2-MM (Full, 3-seed)", C_PURPLE, "ms"),
        ("ortho_lgbm", "Ortho-LGBM (Ridge S1)", C_GOLD, "og"),
        ("ortho_lgbm_s1tabicl", "Ortho-LGBM (TabICL S1)", C_GREEN, "og"),
        ("ortho_mm_lgbm", "Ortho-MM-LGBM (TabICL S1)", C_TEAL, "og"),
    ]
    benches = [
        ("lolo", "LGO-5 (Spatial, Primary)"),
        ("loyo", "LOYO (Temporal, Primary)"),
        ("prospective_2024", "Prospective 2024 (Desc.)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(W_DOUBLE, 5.55), sharey=True)
    y = np.arange(len(model_specs))[::-1]

    for col_i, (b, title) in enumerate(benches):
        r_vals, r_sds, rmse_vals, rmse_sds, colors = [], [], [], [], []
        for mkey, _, col, src in model_specs:
            colors.append(col)
            if src == "base":
                row = base[(base["benchmark"] == b) & (base["model"] == mkey)].iloc[0]
                r_vals.append(float(row["mean_env_r"]))
                r_sds.append(0.0)
                rmse_vals.append(float(row["global_rmse"]))
                rmse_sds.append(0.0)
            elif src == "og":
                row = og[(og["benchmark"] == b) & (og["model"] == mkey)].iloc[0]
                r_vals.append(float(row["mean_env_r"]))
                r_sds.append(0.0)
                rmse_vals.append(float(row["global_rmse"]))
                rmse_sds.append(0.0)
            else:
                row = ms[(ms["benchmark"] == b) & (ms["model"] == mkey) & (ms["context_label"] == "Full")].iloc[0]
                r_vals.append(float(row["mean_env_r_mean"]))
                r_sds.append(float(row["mean_env_r_sd"]))
                rmse_vals.append(float(row["global_rmse_mean"]))
                rmse_sds.append(float(row["global_rmse_sd"]))

        # Row 0: Within-Env Pearson r
        ax_r = axes[0, col_i]
        ax_r.barh(y, r_vals, xerr=r_sds, height=0.72, color=colors, edgecolor="white", linewidth=0.5, capsize=1.8, error_kw=dict(lw=0.8))
        ax_r.axhline(5.5, color="#CCCCCC", lw=0.7, ls="--")
        ax_r.axhline(2.5, color="#CCCCCC", lw=0.7, ls="--")
        ax_r.set_title(title, pad=5)
        xmax_r = max(r_vals) * 1.24
        ax_r.set_xlim(0.0, xmax_r)
        ax_r.grid(axis="x", linestyle="--", alpha=0.25)
        for yi, rv, rsd in zip(y, r_vals, r_sds):
            ax_r.text(rv + rsd + xmax_r * 0.015, yi, f"{rv:.3f}", va="center", ha="left", fontsize=7.0)
        ax_r.set_xlabel(r"Within-Env Pearson $r$ ($\uparrow$)")

        # Row 1: Global RMSE
        ax_e = axes[1, col_i]
        ax_e.barh(y, rmse_vals, xerr=rmse_sds, height=0.72, color=colors, edgecolor="white", linewidth=0.5, capsize=1.8, error_kw=dict(lw=0.8))
        ax_e.axhline(5.5, color="#CCCCCC", lw=0.7, ls="--")
        ax_e.axhline(2.5, color="#CCCCCC", lw=0.7, ls="--")
        ax_e.set_xlim(2.35, max(rmse_vals) + 0.28)
        ax_e.grid(axis="x", linestyle="--", alpha=0.25)
        for yi, ev, esd in zip(y, rmse_vals, rmse_sds):
            ax_e.text(ev + esd + 0.025, yi, f"{ev:.2f}", va="center", ha="left", fontsize=7.0)
        ax_e.set_xlabel(r"Global RMSE (Mg ha$^{-1}$, $\downarrow$)")

        if col_i == 0:
            ax_r.set_yticks(y)
            ax_r.set_yticklabels([s[1] for s in model_specs], fontsize=7.3)
            ax_e.set_yticks(y)
            ax_e.set_yticklabels([s[1] for s in model_specs], fontsize=7.3)

    fig.tight_layout(h_pad=0.95, w_pad=0.65)
    _save(fig, fig_dir, "fig2_single_model_benchmarks")


def make_fig3_context_scaling(res: Path, fig_dir: Path) -> None:
    """Dedicated 3-panel context scaling curve (split from old cramped 6-panel Fig. 3)."""
    ms = pd.read_csv(res / "multiseed/multiseed_scaling_summary.csv")
    base = pd.read_csv(res / "baselines/baseline_summary.csv")
    og = pd.read_csv(res / "ortho_gbdt/ortho_gbdt_summary.csv")

    tiers = ["1K", "3K", "10K", "25K", "50K", "Full"]
    tx = np.arange(len(tiers))

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.95), sharey=False)
    benches = [
        ("lolo", "(a) LGO-5 (Spatial, Primary)"),
        ("loyo", "(b) LOYO (Temporal, Primary)"),
        ("prospective_2024", "(c) Prospective 2024 (Desc.)"),
    ]
    handles, labels = [], []
    for ci, (b, title) in enumerate(benches):
        ax = axes[ci]
        for mkey, lbl, col, mk, ls in [
            ("tabicl_twostage_ortho", "TabICLv2-TS (3-seed)", C_BLUE, "o", "-"),
            ("tabicl_multimodal_ortho", "TabICLv2-MM (3-seed)", C_PURPLE, "s", "-"),
            ("tabicl_full_raw", "TabICLv2-Raw", C_ORANGE, "^", "--"),
        ]:
            sub = ms[(ms["benchmark"] == b) & (ms["model"] == mkey)].set_index("context_label").reindex(tiers)
            y = sub["mean_env_r_mean"].to_numpy(dtype=float)
            sd = sub["mean_env_r_sd"].to_numpy(dtype=float)
            ln, = ax.plot(tx, y, marker=mk, color=col, linestyle=ls, linewidth=1.6, markersize=4.4, label=lbl)
            if ci == 0:
                handles.append(ln)
                labels.append(lbl)
            if np.any(sd > 0):
                ax.fill_between(tx, y - sd, y + sd, color=col, alpha=0.16)

        r_lgb = float(base[(base["benchmark"] == b) & (base["model"] == "lightgbm")]["mean_env_r"].iloc[0])
        r_egb = float(base[(base["benchmark"] == b) & (base["model"] == "egblup")]["mean_env_r"].iloc[0])
        r_olg = float(og[(og["benchmark"] == b) & (og["model"] == "ortho_lgbm_s1tabicl")]["mean_env_r"].iloc[0])
        h1 = ax.axhline(r_olg, color=C_GREEN, linestyle=":", linewidth=1.25, label="Ortho-LGBM (S1-T)")
        h2 = ax.axhline(r_lgb, color=C_SKY, linestyle="-.", linewidth=1.0, alpha=0.95, label="LightGBM")
        h3 = ax.axhline(r_egb, color=C_GRAY, linestyle="--", linewidth=0.95, alpha=0.85, label="E-GBLUP")
        if ci == 0:
            handles.extend([h1, h2, h3])
            labels.extend(["Ortho-LGBM (S1-T)", "LightGBM", "E-GBLUP"])

        if ci == 2:
            ax.annotate(
                "TS drop at Full\n(0.319 → 0.263)",
                xy=(5, 0.2632),
                xytext=(2.35, 0.145),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
                fontsize=7.0,
                color=C_BLUE,
                fontweight="bold",
            )

        ax.set_xticks(tx)
        ax.set_xticklabels(tiers)
        ax.set_xlabel("Stage-2 Context Budget $K$")
        if ci == 0:
            ax.set_ylabel(r"Mean Within-Env Pearson $r$ ($\pm$SD)")
        ax.set_title(title, loc="left", pad=5)
        ax.grid(True, linestyle="--", alpha=0.26)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=6, frameon=False, fontsize=7.1, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8, rect=[0, 0.07, 1, 1])
    _save(fig, fig_dir, "fig3_context_scaling")


def make_fig4_gpu_cost_and_pareto(res: Path, fig_dir: Path) -> None:
    """Dedicated 2-panel GPU timing/VRAM + Standardized Latency Pareto figure."""
    ms = pd.read_csv(res / "multiseed/multiseed_scaling_summary.csv")
    timing = pd.read_csv(res / "stats/controlled_gpu_timing.csv")
    tiers = ["1K", "3K", "10K", "25K", "50K", "Full"]
    tx = np.arange(len(tiers))

    t2b = timing[timing["stage"] == "stage2b_tabicl_n8"].set_index("context_label").reindex(tiers)
    sec_m = t2b["total_sec_mean"].to_numpy(dtype=float)
    sec_sd = t2b["total_sec_std"].to_numpy(dtype=float)
    vram_m = t2b["peak_vram_gb_mean"].to_numpy(dtype=float)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.15))

    # Panel (a): Controlled RX 7800 XT latency & peak VRAM
    b_bar = ax_a.bar(tx - 0.17, sec_m, yerr=sec_sd, width=0.34, color=C_BLUE, capsize=2.0, label="Latency (s)", error_kw=dict(lw=0.85))
    ax_a.set_ylabel("Stage-2B Latency (s, 3 repeats)", color=C_BLUE)
    ax_a.tick_params(axis="y", labelcolor=C_BLUE)
    ax_a.set_xticks(tx)
    ax_a.set_xticklabels(tiers)
    ax_a.set_xlabel("Stage-2 Context Budget $K$")
    ax_a.set_title("(a) Idle RX 7800 XT Cost (2024 Split, 9,486 Queries)", loc="left", pad=6)
    ax_a.set_ylim(0, 960)
    ax_a.grid(axis="y", linestyle="--", alpha=0.25)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    l_vram, = ax_a2.plot(tx + 0.17, vram_m, marker="D", color=C_ORANGE, linewidth=1.6, markersize=4.4, label="Peak VRAM (GB)")
    ax_a2.set_ylabel("Peak VRAM (GB)", color=C_ORANGE)
    ax_a2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax_a2.set_ylim(0, 18.2)
    ax_a2.axhline(16.0, color=C_ORANGE, linestyle=":", alpha=0.55, linewidth=0.9)
    ax_a2.text(5.35, 16.35, "16 GB GPU ceiling", ha="right", fontsize=7.0, color=C_ORANGE, alpha=0.9)
    ax_a2.annotate(
        "Auto offload\n(7.99 GB)",
        xy=(5.14, 8.05),
        xytext=(0.70, 3.6),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95),
        fontsize=7.1,
        color=C_ORANGE,
        fontweight="bold",
    )
    ax_a.legend([b_bar, l_vram], ["Latency (s)", "Peak VRAM (GB)"], loc="upper left", frameon=True, framealpha=0.94, fontsize=7.1)

    # Panel (b): Accuracy vs Standardized Stage-2B Latency
    for b, lbl, col, mk in [("lolo", "LGO-5 (TS)", C_BLUE, "o"), ("loyo", "LOYO (TS)", C_GREEN, "s")]:
        sub = ms[(ms["benchmark"] == b) & (ms["model"] == "tabicl_twostage_ortho")].set_index("context_label").reindex(tiers)
        y = sub["mean_env_r_mean"].to_numpy(dtype=float)
        ax_b.plot(sec_m, y, marker=mk, color=col, linewidth=1.6, markersize=4.6, label=lbl)
        offsets = {
            "1K": (18, -0.004),
            "3K": (18, -0.007),
            "10K": (18, -0.006),
            "25K": (18, -0.007),
            "50K": (-26, 0.011),
            "Full": (-55, -0.022 if b == "lolo" else -0.020),
        }
        for xi, yi, tlbl in zip(sec_m, y, tiers):
            dx, dy = offsets[tlbl]
            ax_b.text(xi + dx, yi + dy, tlbl, fontsize=7.1, color=col, fontweight="bold" if tlbl in ("50K", "Full") else "normal")

    ax_b.set_xlabel("Standardized Stage-2B Latency (s, 2024 Split)")
    ax_b.set_ylabel(r"Mean Within-Env Pearson $r$")
    ax_b.set_title("(b) Accuracy vs. Standardized Latency (TS)", loc="left", pad=6)
    ax_b.set_xlim(0, 915)
    ax_b.set_ylim(0.15, 0.445)
    ax_b.grid(True, linestyle="--", alpha=0.26)
    ax_b.legend(loc="lower right", frameon=True, fontsize=7.3)

    fig.tight_layout(w_pad=1.2)
    _save(fig, fig_dir, "fig4_gpu_cost_and_pareto")


def make_fig5_compact_fusion_heatmap(res: Path, fig_dir: Path) -> None:
    """Compact 6x6 main-text fusion heatmap (full 13x9 grid moved to Supplementary Fig. S3)."""
    fg = pd.read_csv(res / "unified_fusion/unified_fusion_grid_summary.csv")
    fg = fg[fg["fusion_method"] == "cross_fitted_ortho"]

    src_order = [
        ("none", "No TabFM"),
        ("ts_10k", "TS @ 10K"),
        ("ts_25k", "TS @ 25K"),
        ("ts_50k", "TS @ 50K"),
        ("ts_full", "TS @ Full"),
        ("mm_full", "MM @ Full"),
    ]
    tgt_order = [
        ("none", "Standalone"),
        ("plus_lgbm", "+LGBM"),
        ("plus_egblup", "+E-GBLUP"),
        ("plus_all_4_baselines", "+All 4"),
        ("plus_ortho_lgbm_s1tabicl", "+O-LGBM"),
        ("plus_ortho_lgbm_egblup", "+O-LGBM+EGB"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 3.55), sharey=True)
    benches = [
        ("lolo", "(a) LGO-5 (Primary)", 0.33, 0.431),
        ("loyo", "(b) LOYO (Primary)", 0.28, 0.375),
        ("prospective_2024", "(c) Prosp. 2024 (Desc.)", 0.24, 0.372),
    ]

    for ci, (b, title, vmin, vmax) in enumerate(benches):
        ax = axes[ci]
        sub = fg[fg["benchmark"] == b].set_index(["tabfm_src", "target"])["mean_env_r_mean"]
        mat = np.full((len(src_order), len(tgt_order)), np.nan)
        for ri, (sid, _) in enumerate(src_order):
            for ti, (tid, _) in enumerate(tgt_order):
                if (sid, tid) in sub.index:
                    mat[ri, ti] = float(sub.loc[(sid, tid)])

        cmap = plt.cm.YlGnBu.copy()
        cmap.set_bad(color="#F0F0F0")
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

        best_val = np.nanmax(mat)
        for ri in range(len(src_order)):
            for ti in range(len(tgt_order)):
                v = mat[ri, ti]
                if np.isnan(v):
                    ax.text(ti, ri, "—", ha="center", va="center", color="#777777", fontsize=7.2)
                else:
                    norm_v = (v - vmin) / max(vmax - vmin, 1e-6)
                    tc = "white" if norm_v > 0.60 else "#1A1A1A"
                    fw = "bold" if v >= best_val - 0.0015 else "normal"
                    ax.text(ti, ri, f"{v:.3f}", ha="center", va="center", color=tc, fontsize=7.0, fontweight=fw)

        ax.axhline(0.5, color="black", linewidth=0.95)
        ax.axhline(4.5, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(np.arange(len(tgt_order)))
        ax.set_xticklabels([t[1] for t in tgt_order], rotation=38, ha="right", fontsize=7.0)
        ax.set_title(title, pad=6)
        if ci == 0:
            ax.set_yticks(np.arange(len(src_order)))
            ax.set_yticklabels([s[1] for s in src_order], fontsize=7.4)
        cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.30, aspect=22)
        cbar.ax.tick_params(labelsize=7.0)
        cbar.set_label(r"3-Seed Mean $r_{\mathrm{env}}$", fontsize=7.0)

    fig.tight_layout(w_pad=0.7)
    _save(fig, fig_dir, "fig5_compact_fusion_heatmap")


def make_fig6_complementarity_and_weights(res: Path, fig_dir: Path) -> None:
    """(a) Location-clustered 95% CIs; (b) Learned w_E & w_GxE for LGO-5 & LOYO ONLY (no redundant 2024 bars)."""
    st = pd.read_csv(res / "stats/rigorous_stat_tests.csv")
    weights = json.loads((res / "unified_fusion/unified_fusion_weights.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(W_DOUBLE, 3.80))
    gs = fig.add_gridspec(1, 2, left=0.275, right=0.985, top=0.90, bottom=0.18, width_ratios=[1.26, 1.0], wspace=0.24)

    ax = fig.add_subplot(gs[0, 0])
    pairs = [
        ("F1_Orthogonalization", "ts@full", "raw@full", "TS@Full vs Raw@Full"),
        ("F1_Orthogonalization", "ortho_lgbm", "lightgbm", "Ortho-LGBM vs LightGBM"),
        ("F2b_TS_vs_Controls", "ts@full", "egblup", "TS@Full vs E-GBLUP"),
        ("F2b_TS_vs_Controls", "ts@full", "lightgbm", "TS@Full vs LightGBM"),
        ("F2b_TS_vs_Controls", "ts@full", "ortho_lgbm_s1tabicl", "TS@Full vs Ortho-LGBM"),
        ("F4_Multimodal_CNN_Extension", "mm@full", "ts@full", "MM@Full vs TS@Full"),
        ("F5a_Fusion_ValueAdd", "ens::ts_full__plus_all_4_baselines__cross_fitted_ortho", "ens::none__plus_all_4_baselines__cross_fitted_ortho", "TS@Full+All4 vs All4"),
        ("F5a_Fusion_ValueAdd", "ens::ts_full__plus_ortho_lgbm_s1tabicl__cross_fitted_ortho", "ortho_lgbm_s1tabicl", "TS@Full+O-LGBM vs O-LGBM"),
        ("F5a_Fusion_ValueAdd", "ens::ts_full__plus_ortho_lgbm_egblup__cross_fitted_ortho", "ortho_lgbm_s1tabicl", "TS+O-LGBM+EGB vs O-LGBM"),
        ("F6_MultiScale_vs_MultiSeed", "ms::mm_ms_25k_50k_full__cross_fitted_ortho", "ms::mm_50k_3seed__cross_fitted_ortho", "MM Multi-Scale vs 50K×3"),
    ]
    y_idx = np.arange(len(pairs))[::-1]
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.85, alpha=0.7)

    for b, dy, col, mk, lbl in [
        ("lolo", 0.16, C_BLUE, "o", "LGO-5 (45 locations)"),
        ("loyo", -0.16, C_ORANGE, "s", "LOYO (45 locations)"),
    ]:
        for pi, (fam, ma, mb, _) in enumerate(pairs):
            row = st[(st["benchmark"] == b) & (st["family"] == fam) & (st["model_a"] == ma) & (st["model_b"] == mb)].iloc[0]
            dm = float(row["mean_delta_r"])
            lo = float(row["loc_ci95_lo"])
            hi = float(row["loc_ci95_hi"])
            ax.errorbar(
                dm, y_idx[pi] + dy, xerr=[[max(0.0, dm - lo)], [max(0.0, hi - dm)]],
                fmt=mk, color=col, markersize=3.8, elinewidth=1.25, capsize=2.0,
                label=lbl if pi == 0 else None,
            )

    ax.set_yticks(y_idx)
    ax.set_yticklabels([p[3] for p in pairs], fontsize=7.2)
    ax.set_xlabel(r"Paired $\Delta r_{\mathrm{env}}$ (45-Location 95% Bootstrap CI)")
    ax.set_title("(a) Key Hypothesis Contrasts (Primary)", loc="left", pad=6)
    ax.grid(axis="x", linestyle="--", alpha=0.26)
    ax.legend(loc="lower right", frameon=True, fontsize=7.1)

    # Panel (b): Learned w_E and w_GxE on LGO-5 & LOYO only
    ax2 = fig.add_subplot(gs[0, 1])
    w_combo = weights["ts_full__plus_all_4_baselines"]
    members = ["ts_full", "egblup", "lightgbm", "catboost", "mlp"]
    mlbls = ["TS@Full", "E-GBLUP", "LightGBM", "CatBoost", "MLP"]
    mcols = [C_BLUE, C_GOLD, C_GREEN, C_PURPLE, C_GRAY]

    bars_spec = [
        ("lolo", "w_env", "LGO-5\n$\\mathbf{w}_E$"),
        ("lolo", "w_gxe", "LGO-5\n$\\mathbf{w}_{\\mathrm{G}\\times\\mathrm{E}}$"),
        ("loyo", "w_env", "LOYO\n$\\mathbf{w}_E$"),
        ("loyo", "w_gxe", "LOYO\n$\\mathbf{w}_{\\mathrm{G}\\times\\mathrm{E}}$"),
    ]
    xb = np.arange(len(bars_spec))
    bottoms = np.zeros(len(bars_spec))
    for mem, mlbl, mcol in zip(members, mlbls, mcols):
        vals = np.array([float(w_combo[b][wk].get(mem, 0.0)) for b, wk, _ in bars_spec])
        ax2.bar(xb, vals, bottom=bottoms, color=mcol, edgecolor="white", linewidth=0.7, width=0.56, label=mlbl)
        for xi, v, bot in zip(xb, vals, bottoms):
            if v >= 0.08:
                ax2.text(xi, bot + v / 2, f"{v:.2f}", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        bottoms += vals

    ax2.set_xticks(xb)
    ax2.set_xticklabels([x[2] for x in bars_spec], fontsize=7.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Simplex Weight")
    ax2.set_title("(b) Learned Weights (TS@Full + All 4)", loc="left", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, frameon=False, fontsize=7.0, handlelength=1.1, columnspacing=0.8)

    _save(fig, fig_dir, "fig6_complementarity_and_weights")


def make_fig7_conformal_uq(res: Path, fig_dir: Path) -> None:
    uq = pd.read_csv(res / "unified_fusion/unified_conformal_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.35), gridspec_kw={"width_ratios": [1.02, 1.25]})

    ax = axes[0]
    noms = [0.80, 0.90, 0.95]
    ax.plot([0.78, 0.97], [0.78, 0.97], "k--", linewidth=0.95, label="Ideal calibration")
    curves = [
        ("lolo", "tabicl_full_raw@Full", "tabicl_native_q", "Raw@Full Native Q (LGO-5)", C_ORANGE, "^", ":"),
        ("lolo", "ts@Full", "tabicl_native_q", "TS@Full Native Q (LGO-5)", C_GOLD, "v", ":"),
        ("lolo", "ts@Full", "tabicl_cqr", "TS@Full CQR (LGO-5)", C_BLUE, "o", "-"),
        ("loyo", "ts_full__plus_all_4_baselines__cross_fitted_ortho", "split_cp", "TS+All4 Split CP (LOYO)", C_GREEN, "s", "-"),
        ("prospective_2024", "ts_full__plus_all_4_baselines__cross_fitted_ortho", "mondrian_regime_cp", "TS+All4 Mondrian (2024)", C_PURPLE, "D", "--"),
    ]
    for b, mod, meth, lbl, col, mk, ls in curves:
        sub = uq[(uq["benchmark"] == b) & (uq["model"] == mod) & (uq["uq_method"] == meth)].set_index("nominal").reindex(noms)
        ax.plot(noms, sub["picp"].to_numpy(dtype=float), marker=mk, color=col, linestyle=ls, linewidth=1.45, markersize=4.4, label=lbl)

    ax.set_xlim(0.78, 0.965)
    ax.set_ylim(0.72, 0.985)
    ax.set_xlabel(r"Nominal Coverage ($1 - \alpha$)")
    ax.set_ylabel("Empirical Coverage (PICP)")
    ax.set_title("(a) Native vs. Conformal Calibration", loc="left", pad=6)
    ax.grid(True, linestyle="--", alpha=0.26)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92)

    ax2 = axes[1]
    models_q90 = [
        ("egblup", "split_cp", "E-GBLUP\n(Split CP)"),
        ("lightgbm", "split_cp", "LightGBM\n(Split CP)"),
        ("ortho_lgbm_s1tabicl", "split_cp", "Ortho-LGBM\n(Split CP)"),
        ("tabicl_full_raw@Full", "tabicl_native_q", "Raw@Full\n(Native Q)"),
        ("ts@Full", "tabicl_cqr", "TS@Full\n(CQR)"),
        ("mm@Full", "tabicl_cqr", "MM@Full\n(CQR)"),
        ("none__plus_all_4_baselines__cross_fitted_ortho", "split_cp", "All 4 Base\n(Split CP)"),
        ("ts_full__plus_all_4_baselines__cross_fitted_ortho", "split_cp", "TS+All 4\n(Split CP)"),
    ]
    xq = np.arange(len(models_q90))
    w = 0.37
    lgo_mpiw, loyo_mpiw = [], []
    for mod, meth, _ in models_q90:
        r_lo = uq[(uq["benchmark"] == "lolo") & (uq["model"] == mod) & (uq["uq_method"] == meth) & (uq["nominal"] == 0.9)].iloc[0]
        r_ly = uq[(uq["benchmark"] == "loyo") & (uq["model"] == mod) & (uq["uq_method"] == meth) & (uq["nominal"] == 0.9)].iloc[0]
        lgo_mpiw.append(float(r_lo["mpiw"]))
        loyo_mpiw.append(float(r_ly["mpiw"]))

    ax2.bar(xq - w / 2, lgo_mpiw, width=w, color=C_BLUE, label="LGO-5 (90% MPIW)")
    ax2.bar(xq + w / 2, loyo_mpiw, width=w, color=C_GREEN, label="LOYO (90% MPIW)")
    for xi, v1, v2 in zip(xq, lgo_mpiw, loyo_mpiw):
        ax2.text(xi - w / 2, v1 + 0.08, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax2.text(xi + w / 2, v2 + 0.08, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax2.set_xticks(xq)
    ax2.set_xticklabels([m[2] for m in models_q90], rotation=32, ha="right", fontsize=7.0)
    ax2.set_ylim(7.3, 12.15)
    ax2.set_ylabel(r"90% MPIW (Mg ha$^{-1}$, $\downarrow$)")
    ax2.set_title("(b) 90% Interval Sharpness Across Paradigms", loc="left", pad=6)
    ax2.grid(axis="y", linestyle="--", alpha=0.26)
    ax2.legend(loc="upper right", fontsize=7.1, frameon=True)

    fig.tight_layout(w_pad=0.95)
    _save(fig, fig_dir, "fig7_conformal_uq")


def make_graphical_abstract(res: Path, fig_dir: Path, paper_dir: Path) -> None:
    """Clean 3-pillar COMPAG Graphical Abstract (190 x 85 mm)."""
    ms = pd.read_csv(res / "multiseed/multiseed_scaling_summary.csv")
    tiers = ["1K", "3K", "10K", "25K", "50K", "Full"]
    tx = np.arange(len(tiers))
    ts_lgo = ms[(ms["benchmark"] == "lolo") & (ms["model"] == "tabicl_twostage_ortho")].set_index("context_label").reindex(tiers)["mean_env_r_mean"].to_numpy(dtype=float)
    ts_loyo = ms[(ms["benchmark"] == "loyo") & (ms["model"] == "tabicl_twostage_ortho")].set_index("context_label").reindex(tiers)["mean_env_r_mean"].to_numpy(dtype=float)

    fig = plt.figure(figsize=(W_DOUBLE, 3.85))
    fig.patch.set_facecolor("white")

    # Banner title & subtitle with clear vertical separation from panel titles
    fig.text(
        0.5, 0.955,
        "What Do Tabular Foundation Models Add to Multi-Environment Maize Yield Prediction?",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_DARK,
    )
    fig.text(
        0.5, 0.895,
        "G2F Maize Network (2014–2024; 107,941 train + 9,486 prospective rows; 272 + 22 envs)  •  16 GB Consumer GPU (RX 7800 XT)",
        ha="center", va="center", fontsize=7.2, color="#555555",
    )

    gs = fig.add_gridspec(1, 3, left=0.075, right=0.98, top=0.73, bottom=0.24, wspace=0.27)

    # Pillar 1: Variance & Decomposition
    ax1 = fig.add_subplot(gs[0, 0])
    cats = ["Raw\nTabICLv2", "Two-Stage\nTabICLv2", "Ortho-\nLGBM"]
    lgo_v = [0.3093, 0.4104, 0.4180]
    loyo_v = [0.2529, 0.3497, 0.3639]
    x1 = np.arange(len(cats))
    ax1.bar(x1 - 0.18, lgo_v, width=0.35, color=C_BLUE, label="LGO-5")
    ax1.bar(x1 + 0.18, loyo_v, width=0.35, color=C_GREEN, label="LOYO")
    for xi, a, b in zip(x1, lgo_v, loyo_v):
        ax1.text(xi - 0.18, a + 0.008, f"{a:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
        ax1.text(xi + 0.18, b + 0.008, f"{b:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_GREEN)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=7.1)
    ax1.set_ylim(0.15, 0.485)
    ax1.set_ylabel(r"Within-Env Pearson $r$")
    ax1.set_title("1. Decomposition Is Essential\n(65.0% Macro-Env REML ICC)", fontsize=7.7, fontweight="bold", color=C_DARK, pad=6)
    ax1.grid(axis="y", linestyle="--", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.9)

    # Pillar 2: Context Scaling on 16 GB GPU
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(tx, ts_lgo, marker="o", color=C_BLUE, lw=1.7, markersize=4.4, label="TS (LGO-5)")
    ax2.plot(tx, ts_loyo, marker="s", color=C_GREEN, lw=1.7, markersize=4.4, label="TS (LOYO)")
    ax2.annotate("Full (108K):\n7.99 GB VRAM\n(auto offload)", xy=(5, ts_lgo[-1]), xytext=(0.35, 0.375),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=7.0, color=C_BLUE, fontweight="bold")
    ax2.set_xticks(tx)
    ax2.set_xticklabels(tiers, fontsize=7.0)
    ax2.set_xlabel("Stage-2 Context Budget $K$")
    ax2.set_ylim(0.15, 0.465)
    ax2.set_title("2. Monotonic Full-Context Scaling\n(3 Seeds; Retrieval Hurts)", fontsize=7.7, fontweight="bold", color=C_DARK, pad=6)
    ax2.grid(True, linestyle="--", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.9)

    # Pillar 3: Complementarity & Conformal UQ
    ax3 = fig.add_subplot(gs[0, 2])
    ens_cats = ["All 4\nBase", "Ortho-\nLGBM", "TS +\nO-LGBM", "TS+O-LG\n+EGB"]
    e_lgo = [0.3873, 0.4180, 0.4271, 0.4286]
    e_loyo = [0.3477, 0.3639, 0.3708, 0.3711]
    x3 = np.arange(len(ens_cats))
    ax3.bar(x3 - 0.18, e_lgo, width=0.35, color=C_BLUE)
    ax3.bar(x3 + 0.18, e_loyo, width=0.35, color=C_GREEN)
    for xi, a, b in zip(x3, e_lgo, e_loyo):
        ax3.text(xi - 0.18, a + 0.004, f"{a:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE, rotation=90)
        ax3.text(xi + 0.18, b + 0.004, f"{b:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_GREEN, rotation=90)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(ens_cats, fontsize=7.0)
    ax3.set_ylim(0.32, 0.468)
    ax3.set_title("3. Cross-Paradigm Fusion\n& Conformal UQ (90% Target)", fontsize=7.7, fontweight="bold", color=C_DARK, pad=6)
    ax3.grid(axis="y", linestyle="--", alpha=0.25)

    # Two-line takeaway banner cleanly inside 190 mm canvas width
    fig.text(
        0.5, 0.062,
        "Key Result: TabICLv2 + Ortho-LGBM lifts within-environment $r$ by +0.0091 (LGO-5) and +0.0069 (LOYO; $p_{\\mathrm{loc,Holm}}\\leq 0.0042$),\nwhile conformal calibration corrects native quantile miscalibration to restore 90% coverage (0.896–0.899).",
        ha="center", va="center", fontsize=7.0, color=C_DARK, linespacing=1.3,
        bbox=dict(boxstyle="round,pad=0.30", fc="#EEF7F2", ec=C_GREEN, lw=0.8),
    )

    _save(fig, fig_dir, "graphical_abstract", also_copy_to=paper_dir)


def make_figS1_retrieval_ablation(res: Path, fig_dir: Path) -> None:
    rp = pd.DataFrame(json.loads((res / "stats/retrieval_gate_probe.json").read_text(encoding="utf-8")))
    ks = [1000, 3000, 10000, 25000]
    klbls = ["1K", "3K", "10K", "25K"]
    x = np.arange(len(ks))

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.75))
    for mode, lbl, col, mk in [
        ("nested_stratified", "Nested Stratified", C_BLUE, "o"),
        ("climate_retrieval", "Climate Retrieval (6 clusters)", C_ORANGE, "s"),
    ]:
        sub = rp[rp["sampling_mode"] == mode].set_index("k").reindex(ks)
        axes[0].plot(x, sub["prosp2024_mean_env_r"], marker=mk, color=col, lw=1.6, markersize=4.4, label=lbl)
        axes[1].plot(x, sub["loyo_y2023_mean_env_r"], marker=mk, color=col, lw=1.6, markersize=4.4, label=lbl)
        axes[2].plot(x, sub["projected_full_16folds_hours_1model"], marker=mk, color=col, lw=1.6, markersize=4.4, label=lbl)

    axes[0].set_title("(a) Prospective 2024 (22 envs)", loc="left", pad=5)
    axes[0].set_ylabel(r"Within-Env Pearson $r$")
    axes[1].set_title("(b) LOYO Fold 9 (Year 2023)", loc="left", pad=5)
    axes[1].set_ylabel(r"Within-Env Pearson $r$")
    axes[2].set_title("(c) Projected 16-Fold Time", loc="left", pad=5)
    axes[2].set_ylabel("GPU Hours (RX 7800 XT)")
    axes[2].annotate(
        "4.1× slower\n(4.85 vs 1.18 h)",
        xy=(3, 4.85),
        xytext=(0.75, 3.55),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95),
        fontsize=7.1,
        color=C_ORANGE,
        fontweight="bold",
    )
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(klbls)
        ax.set_xlabel("Stage-2 Context $K$")
        ax.grid(True, linestyle="--", alpha=0.26)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.03), ncol=2, frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=0.9, rect=[0, 0.08, 1, 1])
    _save(fig, fig_dir, "figS1_retrieval_ablation")


def make_figS2_multiscale_control(res: Path, fig_dir: Path) -> None:
    """Dedicated matched-member (M=3) control moved from old cramped Fig. 3f."""
    ms_ctrl = pd.read_csv(res / "unified_fusion/multiscale_vs_multiseed_control.csv")
    m3_sub = ms_ctrl[(ms_ctrl["method"] == "cross_fitted_ortho") & (ms_ctrl["benchmark"].isin(["lolo", "loyo"]))]

    labels_f = ["25K×3\nSame-Tier", "10/25/50K\nMulti-Scale", "50K×3\nSame-Tier", "Full×3\nSame-Tier", "25/50K/Full\nMulti-Scale"]
    cids_ts = ["ts_25k_3seed", "ts_ms_10k_25k_50k", "ts_50k_3seed", "ts_full_3seed", "ts_ms_25k_50k_full"]
    cids_mm = ["mm_25k_3seed", "mm_ms_10k_25k_50k", "mm_50k_3seed", "mm_full_3seed", "mm_ms_25k_50k_full"]
    xf = np.arange(len(labels_f))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.05))
    for ax, b, title, ylim in [
        (ax1, "lolo", "(a) LGO-5 (Spatial, Primary)", (0.385, 0.428)),
        (ax2, "loyo", "(b) LOYO (Temporal, Primary)", (0.338, 0.376)),
    ]:
        v_ts = [float(m3_sub[(m3_sub["benchmark"] == b) & (m3_sub["combo_id"] == c)]["mean_env_r"].iloc[0]) for c in cids_ts]
        v_mm = [float(m3_sub[(m3_sub["benchmark"] == b) & (m3_sub["combo_id"] == c)]["mean_env_r"].iloc[0]) for c in cids_mm]
        ax.bar(xf - w / 2, v_ts, width=w, color=C_BLUE, label="TabICLv2-TS")
        ax.bar(xf + w / 2, v_mm, width=w, color=C_PURPLE, label="TabICLv2-MM")
        for xi, a, bb in zip(xf, v_ts, v_mm):
            ax.text(xi - w / 2, a + 0.0008, f"{a:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
            ax.text(xi + w / 2, bb + 0.0008, f"{bb:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax.set_xticks(xf)
        ax.set_xticklabels(labels_f, fontsize=7.2)
        ax.set_ylim(*ylim)
        ax.set_ylabel(r"Mean Within-Env Pearson $r$")
        ax.set_title(title, loc="left", pad=6)
        ax.grid(axis="y", linestyle="--", alpha=0.26)
        ax.legend(loc="upper left", frameon=True, fontsize=7.1)

    fig.tight_layout(w_pad=1.0)
    _save(fig, fig_dir, "figS2_multiscale_control")


def make_figS3_full_fusion_heatmap(res: Path, fig_dir: Path) -> None:
    """Complete 13x9 symmetric fusion grid (moved from main text to Supplement)."""
    fg = pd.read_csv(res / "unified_fusion/unified_fusion_grid_summary.csv")
    fg = fg[fg["fusion_method"] == "cross_fitted_ortho"]

    src_order = [
        ("none", "No TabFM"),
        ("ts_1k", "TS @ 1K"),
        ("ts_3k", "TS @ 3K"),
        ("ts_10k", "TS @ 10K"),
        ("ts_25k", "TS @ 25K"),
        ("ts_50k", "TS @ 50K"),
        ("ts_full", "TS @ Full"),
        ("mm_1k", "MM @ 1K"),
        ("mm_3k", "MM @ 3K"),
        ("mm_10k", "MM @ 10K"),
        ("mm_25k", "MM @ 25K"),
        ("mm_50k", "MM @ 50K"),
        ("mm_full", "MM @ Full"),
    ]
    tgt_order = [
        ("none", "Stand."),
        ("plus_lgbm", "+LGBM"),
        ("plus_egblup", "+EGB"),
        ("plus_catboost", "+CatB"),
        ("plus_mlp", "+MLP"),
        ("plus_lgbm_egblup", "+L+E"),
        ("plus_all_4_baselines", "+All4"),
        ("plus_ortho_lgbm_s1tabicl", "+O-LG"),
        ("plus_ortho_lgbm_egblup", "+O+E"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(W_DOUBLE, 9.2), sharex=True)
    benches = [
        ("lolo", "(a) LGO-5 — Spatial CV (Primary, 272 environments)", 0.25, 0.432),
        ("loyo", "(b) LOYO — Temporal CV (Primary, 272 environments)", 0.21, 0.375),
        ("prospective_2024", "(c) Prospective 2024 (Descriptive, 22 environments)", 0.18, 0.372),
    ]

    for ci, (b, title, vmin, vmax) in enumerate(benches):
        ax = axes[ci]
        sub = fg[fg["benchmark"] == b].set_index(["tabfm_src", "target"])["mean_env_r_mean"]
        mat = np.full((len(src_order), len(tgt_order)), np.nan)
        for ri, (sid, _) in enumerate(src_order):
            for ti, (tid, _) in enumerate(tgt_order):
                if (sid, tid) in sub.index:
                    mat[ri, ti] = float(sub.loc[(sid, tid)])

        cmap = plt.cm.YlGnBu.copy()
        cmap.set_bad(color="#F0F0F0")
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

        best_val = np.nanmax(mat)
        for ri in range(len(src_order)):
            for ti in range(len(tgt_order)):
                v = mat[ri, ti]
                if np.isnan(v):
                    ax.text(ti, ri, "—", ha="center", va="center", color="#777777", fontsize=7.0)
                else:
                    norm_v = (v - vmin) / max(vmax - vmin, 1e-6)
                    tc = "white" if norm_v > 0.62 else "#1A1A1A"
                    fw = "bold" if v >= best_val - 0.0015 else "normal"
                    ax.text(ti, ri, f"{v:.3f}", ha="center", va="center", color=tc, fontsize=7.0, fontweight=fw)

        ax.axhline(0.5, color="black", linewidth=0.9)
        ax.axhline(6.5, color="black", linewidth=0.9)
        ax.set_yticks(np.arange(len(src_order)))
        ax.set_yticklabels([s[1] for s in src_order], fontsize=7.2)
        ax.set_title(title, loc="left", pad=5)
        cbar = fig.colorbar(im, ax=ax, fraction=0.024, pad=0.015)
        cbar.ax.tick_params(labelsize=7.0)
        cbar.set_label(r"$r_{\mathrm{env}}$", fontsize=7.3)

    axes[-1].set_xticks(np.arange(len(tgt_order)))
    axes[-1].set_xticklabels([t[1] for t in tgt_order], fontsize=7.4)
    axes[-1].set_xlabel("Classical / Control Fusion Target")

    fig.tight_layout(h_pad=0.8)
    _save(fig, fig_dir, "figS3_full_fusion_heatmap")


def make_figS4_equal_vs_crossfitted(res: Path, fig_dir: Path) -> None:
    fg = pd.read_csv(res / "unified_fusion/unified_fusion_grid_summary.csv")
    fg = fg[fg["n_models"] >= 2]
    piv = fg.pivot(index=["benchmark", "combo_id", "tabfm_variant"], columns="fusion_method", values="mean_env_r_mean").reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.85))
    benches = [
        ("lolo", "(a) LGO-5 (Primary)"),
        ("loyo", "(b) LOYO (Primary)"),
        ("prospective_2024", "(c) Prosp. 2024 (Desc.)"),
    ]
    for ci, (b, title) in enumerate(benches):
        ax = axes[ci]
        sub = piv[piv["benchmark"] == b]
        lo = min(sub["equal"].min(), sub["cross_fitted_ortho"].min()) - 0.01
        hi = max(sub["equal"].max(), sub["cross_fitted_ortho"].max()) + 0.01
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.85, alpha=0.7)
        for var, lbl, col in [("none", "Classical only", C_GRAY), ("ts", "With TS", C_BLUE), ("mm", "With MM", C_PURPLE)]:
            sv = sub[sub["tabfm_variant"] == var]
            ax.scatter(sv["equal"], sv["cross_fitted_ortho"], s=18, alpha=0.78, color=col, label=lbl, edgecolors="white", linewidths=0.25)
        win_pct = 100.0 * float((sub["cross_fitted_ortho"] > sub["equal"]).mean())
        ax.text(
            0.05, 0.93, f"Stacked > Equal:\n{win_pct:.1f}% ({len(sub)})",
            transform=ax.transAxes, va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.92),
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(r"Equal-Weight $r_{\mathrm{env}}$")
        if ci == 0:
            ax.set_ylabel(r"Cross-Fitted Stacked $r_{\mathrm{env}}$")
        ax.set_title(title, loc="left", pad=5)
        ax.grid(True, linestyle="--", alpha=0.25)
        if ci == 2:
            ax.legend(loc="lower right", fontsize=7.0, frameon=True)

    fig.tight_layout(w_pad=0.85)
    _save(fig, fig_dir, "figS4_equal_vs_crossfitted")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate COMPAG publication figures at exact print width.")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_ROOT, help="Repository root directory.")
    args = parser.parse_args()

    res = args.project_root / "results"
    paper_dir = args.project_root / "paper"
    fig_dir = paper_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    make_fig1_variance_and_architecture(res, fig_dir)
    make_fig2_single_model_benchmarks(res, fig_dir)
    make_fig3_context_scaling(res, fig_dir)
    make_fig4_gpu_cost_and_pareto(res, fig_dir)
    make_fig5_compact_fusion_heatmap(res, fig_dir)
    make_fig6_complementarity_and_weights(res, fig_dir)
    make_fig7_conformal_uq(res, fig_dir)
    make_graphical_abstract(res, fig_dir, paper_dir)
    make_figS1_retrieval_ablation(res, fig_dir)
    make_figS2_multiscale_control(res, fig_dir)
    make_figS3_full_fusion_heatmap(res, fig_dir)
    make_figS4_equal_vs_crossfitted(res, fig_dir)
    print(f"All 12 figures saved in {fig_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
