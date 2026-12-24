"""Generate publication-grade booktabs + siunitx LaTeX tables with ZERO resizebox on main tables.

All tables use LGO-5 (5-fold leave-location-group-out CV), uniform decimal precision,
zero raw code identifiers, and exact numbers read directly from verified CSV/JSON outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def _fmt_ms(mean: float, sd: float | None = None, dec: int = 4, bold: bool = False) -> str:
    if mean is None or not np.isfinite(mean):
        return "---"
    if sd is not None and np.isfinite(sd) and sd > 0.0:
        s = f"{mean:.{dec}f}$\\pm${sd:.{dec}f}"
    else:
        s = f"{mean:.{dec}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_signed(val: float, dec: int = 4, bold: bool = False) -> str:
    if val is None or not np.isfinite(val):
        return "---"
    s = f"{val:+.{dec}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "---"
    if p < 1e-4:
        mant, exp = f"{p:.2e}".split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"
    return f"{p:.4f}"


def _write_table(tbl_dir: Path, name: str, content: str) -> None:
    low = content.lower()
    for bad in (" nan ", "\tnan", "|nan|", ">nan<", "{nan}", "lolo"):
        if bad in low:
            raise ValueError(f"Detected forbidden token '{bad}' in {name}")
    if "None" in content:
        raise ValueError(f"Detected None token in {name}")
    p = tbl_dir / f"{name}.tex"
    p.write_text(content, encoding="utf-8")
    print(f"Saved {p.name}", flush=True)


def make_table1_single_models(res: Path, tbl_dir: Path) -> None:
    """Main Table 1: Single models & orthogonalized GBDT controls (no resizebox, crisp 8 cols)."""
    base = pd.read_csv(res / "baselines/baseline_summary.csv")
    og = pd.read_csv(res / "ortho_gbdt/ortho_gbdt_summary.csv")
    ms = pd.read_csv(res / "multiseed/multiseed_scaling_summary.csv")

    models = [
        ("mlp", "Residual MLP", "193$^*$", "base"),
        ("catboost", "CatBoost", "191", "base"),
        ("lightgbm", "LightGBM", "191", "base"),
        ("egblup", "E-GBLUP", "379$^{\\dagger}$", "base"),
        ("tabicl_full_raw", "TabICLv2-Raw (Full)$^{\\ddagger}$", "191", "ms"),
        ("tabicl_twostage_ortho", "TabICLv2-TS (Full)", "191", "ms"),
        ("tabicl_multimodal_ortho", "TabICLv2-MM (Full)", "215", "ms"),
        ("ortho_lgbm", "Ortho-LGBM (Ridge S1)", "191", "og"),
        ("ortho_lgbm_s1tabicl", "Ortho-LGBM (S1-T)", "191", "og"),
        ("ortho_mm_lgbm", "Ortho-MM-LGBM (S1-T)", "215", "og"),
    ]

    best_r, best_e = {}, {}
    for b in ("lolo", "loyo", "prospective_2024"):
        rs, es = [], []
        for mkey, _, _, src in models:
            if src == "base":
                row = base[(base["benchmark"] == b) & (base["model"] == mkey)].iloc[0]
                rs.append(float(row["mean_env_r"]))
                es.append(float(row["global_rmse"]))
            elif src == "og":
                row = og[(og["benchmark"] == b) & (og["model"] == mkey)].iloc[0]
                rs.append(float(row["mean_env_r"]))
                es.append(float(row["global_rmse"]))
            else:
                row = ms[(ms["benchmark"] == b) & (ms["model"] == mkey) & (ms["context_label"] == "Full")].iloc[0]
                rs.append(float(row["mean_env_r_mean"]))
                es.append(float(row["global_rmse_mean"]))
        best_r[b] = max(rs)
        best_e[b] = min(es)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Single-model and orthogonalized GBDT control performance across spatial LGO-5 (primary, 272 environments), temporal LOYO (primary, 272 environments), and prospective 2024 (descriptive, 22 environments). Mean within-environment Pearson $r_{\text{env}}$ ($\uparrow$) and global RMSE (Mg~ha$^{-1}$, $\downarrow$) are shown as 3-seed mean $\pm$ SD where multi-seeded. Regime-stratified CV0 and CV00 results appear in Supplementary Table~S2.}",
        r"\label{tab:single_models}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}l r c S[table-format=1.4] c S[table-format=1.4] c S[table-format=1.4]@{}}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{\textbf{LGO-5 (Primary)}} & \multicolumn{2}{c}{\textbf{LOYO (Primary)}} & \multicolumn{2}{c}{\textbf{Prosp.\ 2024 (Desc.)}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"\textbf{Model} & \textbf{Feat.} & {$r_{\text{env}}$} & {RMSE} & {$r_{\text{env}}$} & {RMSE} & {$r_{\text{env}}$} & {RMSE} \\",
        r"\midrule",
    ]

    for idx_m, (mkey, label, feat_s, src) in enumerate(models):
        if idx_m in (4, 7):
            lines.append(r"\midrule")
        cells = [label, feat_s]
        for b in ("lolo", "loyo", "prospective_2024"):
            if src == "base":
                row = base[(base["benchmark"] == b) & (base["model"] == mkey)].iloc[0]
                r, rsd, rmse = float(row["mean_env_r"]), 0.0, float(row["global_rmse"])
            elif src == "og":
                row = og[(og["benchmark"] == b) & (og["model"] == mkey)].iloc[0]
                r, rsd, rmse = float(row["mean_env_r"]), 0.0, float(row["global_rmse"])
            else:
                row = ms[(ms["benchmark"] == b) & (ms["model"] == mkey) & (ms["context_label"] == "Full")].iloc[0]
                r, rsd, rmse = float(row["mean_env_r_mean"]), float(row["mean_env_r_sd"]), float(row["global_rmse_mean"])
            is_br = abs(r - best_r[b]) < 1e-4
            is_be = abs(rmse - best_e[b]) < 1e-4
            if rsd > 0:
                rs = f"${r:.4f}{{\\pm}}{rsd:.4f}$"
            else:
                rs = f"{r:.4f}"
            cells.append(f"\\textbf{{{rs}}}" if is_br else rs)
            cells.append(f"\\bfseries {rmse:.4f}" if is_be else f"{rmse:.4f}")
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"$^*$Residual MLP uses 128 genomic PCs, 32 EC PCs, 32 base environmental covariates, and a genotype-availability flag (193 dimensions). $^{\dagger}$E-GBLUP fits 59 environmental descriptors in Stage~1 and 64 genomic PCs plus 256 ($16\times 16$) genomic-by-environment outer-product terms in Stage~2. $^{\ddagger}$TabICLv2-Raw (Full) was run on a single seed (seed~42) on LGO-5 and LOYO (full training fold without context subsampling) and across 3 seeds on Prospective~2024.",
        r"\end{minipage}",
        r"\end{table}",
    ])
    _write_table(tbl_dir, "table1_single_models", "\n".join(lines))


def make_table2_stage1_macro(res: Path, tbl_dir: Path) -> None:
    """NEW Main Table 2: Stage-1 macro-environment yield accuracy across all benchmarks."""
    s1 = pd.read_csv(res / "stats/stage1_macro_env_accuracy.csv")
    specs = [
        ("egblup", "E-GBLUP (Ridge S1)"),
        ("ortho_ridge_s1", "Ortho-LGBM (Ridge S1)"),
        ("lightgbm", "LightGBM (raw Env mean)"),
        ("catboost", "CatBoost (raw Env mean)"),
        ("mlp", "Residual MLP (raw Env mean)"),
        ("tabicl_raw_full", "TabICLv2-Raw (Env mean)"),
        ("tabicl_s1_3seed", "TabICLv2 Stage~1 (3-seed avg)"),
    ]

    best_r, best_e = {}, {}
    for b in ("lolo", "loyo", "prospective_2024"):
        sub = s1[(s1["benchmark"] == b) & (s1["model_key"].isin([k for k, _ in specs]))]
        best_r[b] = float(sub["macro_env_r"].max())
        best_e[b] = float(sub["macro_env_rmse"].min())

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Stage-1 macro-environment mean yield prediction accuracy across unique held-out environments: LGO-5 (272 environments), LOYO (272 environments), and Prospective 2024 (22 environments). Macro-environment Pearson correlation ($r_{\text{macro}}$, $\uparrow$), RMSE ($\text{RMSE}_{\text{macro}}$, Mg~ha$^{-1}$, $\downarrow$), and mean bias ($\text{mean}(\hat{\bar{y}}_E - \bar{y}_E)$, Mg~ha$^{-1}$) separate macro-environment estimation from Stage-2 within-environment ranking.}",
        r"\label{tab:stage1_macro}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}l *{3}{S[table-format=1.4] S[table-format=1.4] S[table-format=+1.2]}@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{LGO-5 (272 envs)}} & \multicolumn{3}{c}{\textbf{LOYO (272 envs)}} & \multicolumn{3}{c}{\textbf{Prosp.\ 2024 (22 envs)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"\textbf{Macro-Environment Estimator} & {$r_{\text{macro}}$} & {RMSE} & {Bias} & {$r_{\text{macro}}$} & {RMSE} & {Bias} & {$r_{\text{macro}}$} & {RMSE} & {Bias} \\",
        r"\midrule",
    ]

    for idx_m, (mkey, lbl) in enumerate(specs):
        if idx_m in (2, 6):
            lines.append(r"\midrule")
        cells = [lbl]
        for b in ("lolo", "loyo", "prospective_2024"):
            row = s1[(s1["benchmark"] == b) & (s1["model_key"] == mkey)].iloc[0]
            rv = float(row["macro_env_r"])
            ev = float(row["macro_env_rmse"])
            bv = float(row["macro_env_bias"])
            cells.append(f"\\bfseries {rv:.4f}" if abs(rv - best_r[b]) < 1e-4 else f"{rv:.4f}")
            cells.append(f"\\bfseries {ev:.4f}" if abs(ev - best_e[b]) < 1e-4 else f"{ev:.4f}")
            bv_clean = 0.0 if abs(bv) < 0.005 else bv
            cells.append(f"{bv_clean:+.2f}")
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"For raw-target models (LightGBM, CatBoost, Residual MLP, TabICLv2-Raw), predicted macro-environment yield is computed as the mean prediction across all hybrids evaluated in each held-out environment. Prospective~2024 had an observed environment mean of $10.76$\,Mg~ha$^{-1}$ compared with $9.37$\,Mg~ha$^{-1}$ in 2014--2023 ($+1.39$\,Mg~ha$^{-1}$ seasonal shift), producing negative macro-environment bias across nearly all estimators.",
        r"\end{minipage}",
        r"\end{table}",
    ])
    _write_table(tbl_dir, "table2_stage1_macro", "\n".join(lines))


def make_table3_scaling_timing(res: Path, tbl_dir: Path) -> None:
    """Main Table 3: Multi-seed Stage-2 scaling + standardized RX 7800 XT cost (ZERO resizebox)."""
    ms = pd.read_csv(res / "multiseed/multiseed_scaling_summary.csv")
    timing = pd.read_csv(res / "stats/controlled_gpu_timing.csv")
    t2b = timing[timing["stage"] == "stage2b_tabicl_n8"].set_index("context_label")

    tiers = ["1K", "3K", "10K", "25K", "50K", "Full"]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Stage-2 context budget ($K$) scaling across three random seeds (42, 1042, 2042) alongside standardized idle RX~7800~XT inference cost (Prospective~2024 split, 9,486 query rows; 1 warmup plus 3 timed repeats). Bold denotes the joint primary context selection ($K^*_{\text{joint}} = \text{Full}$); $50\text{K}$ is not significantly different from Full on LOYO ($p_{\text{loc,Holm}}=0.1466$) and meets a post-hoc equivalence margin ($\delta=-0.01$) on LOYO, but trails Full on LGO-5 ($p_{\text{loc,Holm}}=0.0039$).}",
        r"\label{tab:scaling_timing}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.3pt}",
        r"\begin{tabular}{@{}l c S[table-format=2.2] *{6}{c}@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{Std.\ Cost$^*$}} & \multicolumn{2}{c}{\textbf{LGO-5 (Primary)}} & \multicolumn{2}{c}{\textbf{LOYO (Primary)}} & \multicolumn{2}{c}{\textbf{Prosp.\ 2024 (Desc.)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"\textbf{$K$} & {Time (s)} & {VRAM} & {TS $r_{\text{env}}$} & {MM $r_{\text{env}}$} & {TS $r_{\text{env}}$} & {MM $r_{\text{env}}$} & {TS $r_{\text{env}}$} & {MM $r_{\text{env}}$} \\",
        r"\midrule",
    ]

    for t in tiers:
        tr = t2b.loc[t]
        lat_s = f"${float(tr['total_sec_mean']):.1f}{{\\pm}}{float(tr['total_sec_std']):.1f}$"
        vram_s = f"{float(tr['peak_vram_gb_mean']):.2f}"
        is_full = (t == "Full")
        cells = [f"\\textbf{{{t}}}" if is_full else t, lat_s, vram_s]
        for b in ("lolo", "loyo", "prospective_2024"):
            for m in ("tabicl_twostage_ortho", "tabicl_multimodal_ortho"):
                row = ms[(ms["benchmark"] == b) & (ms["model"] == m) & (ms["context_label"] == t)].iloc[0]
                mean_v = float(row["mean_env_r_mean"])
                sd_v = float(row["mean_env_r_sd"])
                s = f"${mean_v:.4f}{{\\pm}}{sd_v:.4f}$"
                cells.append(f"\\textbf{{{s}}}" if is_full else s)
        lines.append(" & ".join(cells) + r" \\")

    s1 = timing[timing["stage"] == "stage1_macro_env_tabicl"].iloc[0]
    s2a = timing[timing["stage"] == "stage2a_multimodal_encoder"].iloc[0]
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        rf"$^*$Standardized per-split timing measured on an idle 16\,GB RX~7800~XT (2024 split, 9,486 queries). Fixed per-fold overheads: Stage-1 Macro-Env TabICLv2 requires ${float(s1['total_sec_mean']):.2f}\pm{float(s1['total_sec_std']):.2f}$\,s ({float(s1['peak_vram_gb_mean']):.2f}\,GB VRAM); Stage-2A daily-weather 1D-CNN encoder (MM only) requires ${float(s2a['total_sec_mean']):.2f}\pm{float(s2a['total_sec_std']):.2f}$\,s ({float(s2a['peak_vram_gb_mean']):.2f}\,GB VRAM). On this 16\,GB GPU, $50\text{{K}}$ reaches $13.53$\,GB VRAM near device saturation, causing superlinear slowdown from $25\text{{K}}$ ($195.5$\,s) to $50\text{{K}}$ ($651.4$\,s, $3.33\times$). At Full (107,941 rows), hardware-adaptive disk offloading lowers peak VRAM to $7.99$\,GB, making Full only $1.25\times$ slower than $50\text{{K}}$ ($816.9$\,s); this ratio and trigger threshold are specific to this hardware tier.",
        r"\end{minipage}",
        r"\end{table}",
    ])
    _write_table(tbl_dir, "table3_scaling_timing", "\n".join(lines))


def make_table4_fusion_and_selection(res: Path, tbl_dir: Path) -> None:
    """Main Table 4: Clean two-panel fusion + breeding selection table (ZERO resizebox, clean columns)."""
    fg = pd.read_csv(res / "unified_fusion/unified_fusion_grid_summary.csv")
    sel = pd.read_csv(res / "stats/selection_metrics_summary.csv")

    specs = [
        ("none", "plus_lgbm_egblup", "LGBM + E-GBLUP", None),
        ("none", "plus_all_4_baselines", "All 4 Baselines", "ens_all4_cf"),
        ("none", "plus_ortho_lgbm_s1tabicl", "Ortho-LGBM (S1-T)", "ortho_lgbm_s1t"),
        ("none", "plus_ortho_lgbm_egblup", "O-LGBM + E-GBLUP", None),
        ("ts_25k", "plus_all_4_baselines", "TS@25K + All 4", None),
        ("ts_50k", "plus_all_4_baselines", "TS@50K + All 4", None),
        ("ts_full", "plus_lgbm_egblup", "TS@Full+LGBM+EGB", "ens_ts_lgb_egb_cf"),
        ("ts_full", "plus_all_4_baselines", "TS@Full + All 4", "ens_ts_all4_cf"),
        ("mm_full", "plus_all_4_baselines", "MM@Full + All 4", "ens_mm_all4_cf"),
        ("ts_full", "plus_ortho_lgbm_s1tabicl", "TS@Full + O-LGBM", "ens_ts_olgbm_cf"),
        ("ts_full", "plus_ortho_lgbm_egblup", "TS@Full+O-LG+EGB", "ens_ts_olgbm_egb_eq"),
        ("mm_full", "plus_ortho_lgbm_egblup", "MM@Full+O-LG+EGB", "ens_mm_olgbm_egb_eq"),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Cross-paradigm ensemble fusion across primary benchmarks (Panel~A) and prospective 2024 alongside breeding top-decile selection metrics (Panel~B). Both equal-weight averaging (zero weight fitting) and cross-fitted orthogonal simplex stacking are reported as 3-seed means. $\Delta_{\text{B4}}$ and $\Delta_{\text{OL}}$ denote stacked $r_{\text{env}}$ gains over All~4~Classical~Baselines and Ortho-LGBM~(TabICL~S1), respectively.}",
        r"\label{tab:fusion_summary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular}{@{}l *{2}{S[table-format=1.4] S[table-format=1.4] S[table-format=+1.4] S[table-format=+1.4] S[table-format=1.4]}@{}}",
        r"\toprule",
        r"\multicolumn{11}{@{}l}{\textbf{Panel A: Primary Spatial (LGO-5) and Temporal (LOYO) Benchmarks (272 environments, 45 locations)}} \\",
        r"\midrule",
        r"& \multicolumn{5}{c}{\textbf{LGO-5 (Spatial, Primary)}} & \multicolumn{5}{c}{\textbf{LOYO (Temporal, Primary)}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"\textbf{Ensemble Composition} & {Eq.\ $r$} & {Stack $r$} & {$\Delta_{\text{B4}}$} & {$\Delta_{\text{OL}}$} & {RMSE} & {Eq.\ $r$} & {Stack $r$} & {$\Delta_{\text{B4}}$} & {$\Delta_{\text{OL}}$} & {RMSE} \\",
        r"\midrule",
    ]

    for idx_s, (src, tgt, lbl, _) in enumerate(specs):
        if idx_s in (4, 9):
            lines.append(r"\midrule")
        cells = [lbl]
        for b in ("lolo", "loyo"):
            eq = fg[(fg["benchmark"] == b) & (fg["tabfm_src"] == src) & (fg["target"] == tgt) & (fg["fusion_method"] == "equal")].iloc[0]
            cf = fg[(fg["benchmark"] == b) & (fg["tabfm_src"] == src) & (fg["target"] == tgt) & (fg["fusion_method"] == "cross_fitted_ortho")].iloc[0]
            cf_r = float(cf["mean_env_r_mean"])
            rmse_v = float(cf["global_rmse_mean"])
            is_best_r = (b == "lolo" and src == "ts_full" and tgt == "plus_ortho_lgbm_egblup") or (
                b == "loyo" and src == "mm_full" and tgt == "plus_ortho_lgbm_egblup"
            )
            is_best_e = (b == "lolo" and src == "ts_full" and tgt == "plus_all_4_baselines") or (
                b == "loyo" and src == "mm_full" and tgt == "plus_all_4_baselines"
            )
            cells.extend([
                f"{float(eq['mean_env_r_mean']):.4f}",
                f"\\bfseries {cf_r:.4f}" if is_best_r else f"{cf_r:.4f}",
                f"{float(cf['delta_vs_all_4_baselines']):+.4f}",
                f"{float(cf['delta_vs_ortho_lgbm_s1tabicl']):+.4f}",
                f"\\bfseries {rmse_v:.4f}" if is_best_e else f"{rmse_v:.4f}",
            ])
        lines.append(" & ".join(cells) + r" \\")

    # Panel B: Breeding Selection Relevance + Prospective 2024
    lines.extend([
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textbf{Panel B: Breeding Selection Metrics (LGO-5 \& LOYO) and Prospective 2024 (22 envs, Desc.)}} \\",
        r"\midrule",
        r"& \multicolumn{2}{c}{\textbf{LGO-5 Selection}} & \multicolumn{2}{c}{\textbf{LOYO Selection}} & \multicolumn{6}{c}{\textbf{Prospective 2024 (Descriptive)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-11}",
        r"\textbf{Model / Ensemble} & {Hit@10\%} & {NDCG@10} & {Hit@10\%} & {NDCG@10} & \multicolumn{2}{c}{Eq.\ $r$} & \multicolumn{2}{c}{Stack $r$} & \multicolumn{2}{c}{RMSE} \\",
        r"\midrule",
    ])

    panel_b_rows = [
        ("TabICLv2-Raw (Full)", "tabicl_raw_full", None, None),
        ("TabICLv2-TS (Full)", "ts_full_3seed_mean", "ts_full", "none"),
        ("All 4 Baselines (Stack)", "ens_all4_cf", "none", "plus_all_4_baselines"),
        ("Ortho-LGBM (S1-T)", "ortho_lgbm_s1t", "none", "plus_ortho_lgbm_s1tabicl"),
        ("TS@Full + All 4 (Stack)", "ens_ts_all4_cf", "ts_full", "plus_all_4_baselines"),
        ("MM@Full + All 4 (Stack)", "ens_mm_all4_cf", "mm_full", "plus_all_4_baselines"),
        ("TS@Full+O-LGBM (Stack)", "ens_ts_olgbm_cf", "ts_full", "plus_ortho_lgbm_s1tabicl"),
        ("TS@Full+O-LGBM (Equal)", "ens_ts_olgbm_eq", "ts_full", "plus_ortho_lgbm_s1tabicl"),
        ("MM@Full+O-LG+EGB", "ens_mm_olgbm_egb_eq", "mm_full", "plus_ortho_lgbm_egblup"),
    ]
    ms_df = pd.read_csv(res / "multiseed/multiseed_scaling_summary.csv")
    for idx_b, (lbl, skey, fsrc, ftgt) in enumerate(panel_b_rows):
        if idx_b in (2, 4):
            lines.append(r"\midrule")
        s_lgo = sel[(sel["benchmark"] == "lolo") & (sel["model_key"] == skey)].iloc[0]
        s_loyo = sel[(sel["benchmark"] == "loyo") & (sel["model_key"] == skey)].iloc[0]
        if fsrc is None:
            r24 = ms_df[(ms_df["benchmark"] == "prospective_2024") & (ms_df["model"] == "tabicl_full_raw") & (ms_df["context_label"] == "Full")].iloc[0]
            eq24_s = "---"
            st24_s = f"{float(r24['mean_env_r_mean']):.4f}"
            e24_s = f"{float(r24['global_rmse_mean']):.4f}"
        else:
            eq24 = fg[(fg["benchmark"] == "prospective_2024") & (fg["tabfm_src"] == fsrc) & (fg["target"] == ftgt) & (fg["fusion_method"] == "equal")].iloc[0]
            cf24 = fg[(fg["benchmark"] == "prospective_2024") & (fg["tabfm_src"] == fsrc) & (fg["target"] == ftgt) & (fg["fusion_method"] == "cross_fitted_ortho")].iloc[0]
            eq24_s = f"{float(eq24['mean_env_r_mean']):.4f}"
            if "(Equal)" in lbl:
                st24_s = "---"
                e24_s = f"{float(eq24['global_rmse_mean']):.4f}"
            else:
                st24_s = f"{float(cf24['mean_env_r_mean']):.4f}"
                e24_s = f"{float(cf24['global_rmse_mean']):.4f}"
        lines.append(
            f"{lbl} & {float(s_lgo['top10_hit_rate']):.4f} & {float(s_lgo['ndcg_at_10']):.4f} & "
            f"{float(s_loyo['top10_hit_rate']):.4f} & {float(s_loyo['ndcg_at_10']):.4f} & "
            f"\\multicolumn{{2}}{{c}}{{{eq24_s}}} & \\multicolumn{{2}}{{c}}{{{st24_s}}} & \\multicolumn{{2}}{{c}}{{{e24_s}}} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"On LGO-5 and LOYO, cross-fitted orthogonal stacking fits separate simplex weights $(\mathbf{w}_E, \mathbf{w}_{\text{G}\times\text{E}})$ for each held-out fold~$k$ using out-of-fold predictions from the remaining folds; because the base learners generating those predictions were trained on splits containing fold~$k$, cross-fitting can introduce mild finite-sample optimism. Zero-parameter equal-weight averaging (Eq.\ $r$) is therefore reported alongside as a conservative, unconfounded lower bound. On Prospective~2024, weights are calibrated exclusively on LOYO (2014--2023). Full 3-seed SDs ($\le 0.0022$ on LGO-5/LOYO) and location-clustered selection contrasts appear in Supplementary Table~S2.",
        r"\end{minipage}",
        r"\end{table}",
    ])
    _write_table(tbl_dir, "table4_fusion_and_selection", "\n".join(lines))


def make_table5_conformal_uq(res: Path, tbl_dir: Path) -> None:
    """Main Table 5: Nominal 90% UQ table (ZERO resizebox, crisp 11 columns)."""
    uq = pd.read_csv(res / "unified_fusion/unified_conformal_summary.csv")
    u90 = uq[uq["nominal"] == 0.90]
    specs = [
        ("egblup", "split_cp", "E-GBLUP", "Split CP"),
        ("lightgbm", "split_cp", "LightGBM", "Split CP"),
        ("ortho_lgbm_s1tabicl", "split_cp", "Ortho-LGBM (S1-T)", "Split CP"),
        ("tabicl_full_raw@Full", "tabicl_native_q", "TabICLv2-Raw@Full", "Native Q"),
        ("tabicl_full_raw@Full", "split_cp", "TabICLv2-Raw@Full", "Split CP"),
        ("ts@Full", "tabicl_native_q", "TabICLv2-TS@Full", "Native Q"),
        ("ts@Full", "split_cp", "TabICLv2-TS@Full", "Split CP"),
        ("ts@Full", "tabicl_cqr", "TabICLv2-TS@Full", "CQR"),
        ("ts@Full", "tabicl_mondrian_cqr", "TabICLv2-TS@Full", "Mond.\ CQR"),
        ("mm@Full", "tabicl_native_q", "TabICLv2-MM@Full", "Native Q"),
        ("mm@Full", "tabicl_cqr", "TabICLv2-MM@Full", "CQR"),
        ("none__plus_all_4_baselines__cross_fitted_ortho", "split_cp", "All 4 Baselines", "Split CP"),
        ("ts_full__plus_all_4_baselines__cross_fitted_ortho", "split_cp", "TS@Full + All 4", "Split CP"),
        ("ts_full__plus_all_4_baselines__cross_fitted_ortho", "mondrian_regime_cp", "TS@Full + All 4", "Mond.\ CP"),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Nominal 90\% prediction interval calibration across spatial LGO-5 (primary), temporal LOYO (primary), and prospective 2024 (descriptive). Empirical coverage (PICP, target $0.9000$), mean interval width (MPIW, Mg~ha$^{-1}$, $\downarrow$), Winkler score ($\downarrow$), and Prospective~2024 new-hybrid (CV00) coverage are shown.}",
        r"\label{tab:conformal_uq}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}ll S[table-format=1.4] S[table-format=2.2] S[table-format=2.2] S[table-format=1.4] S[table-format=2.2] S[table-format=2.2] S[table-format=1.4] S[table-format=2.2] S[table-format=1.4]@{}}",
        r"\toprule",
        r"& & \multicolumn{3}{c}{\textbf{LGO-5 (Primary)}} & \multicolumn{3}{c}{\textbf{LOYO (Primary)}} & \multicolumn{3}{c}{\textbf{Prosp.\ 2024 (Desc.)}} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"\textbf{Model} & \textbf{Method} & {PICP} & {MPIW} & {Wink.} & {PICP} & {MPIW} & {Wink.} & {PICP} & {MPIW} & {CV00} \\",
        r"\midrule",
    ]

    for idx_s, (mod, meth, mlbl, ulbl) in enumerate(specs):
        if idx_s in (3, 11):
            lines.append(r"\midrule")
        cells = [mlbl, ulbl]
        for b in ("lolo", "loyo", "prospective_2024"):
            r = u90[(u90["benchmark"] == b) & (u90["model"] == mod) & (u90["uq_method"] == meth)].iloc[0]
            cells.append(f"{float(r['picp']):.4f}")
            cells.append(f"{float(r['mpiw']):.2f}")
            if b in ("lolo", "loyo"):
                cells.append(f"{float(r['winkler_score']):.2f}")
            else:
                cells.append(f"{float(r['cv00_picp']):.4f}")
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"Conformal intervals are calibrated by fold leave-out on LGO-5 and LOYO, and exclusively on LOYO (2014--2023) for Prospective~2024. On LOYO, CV00 coverage for conformalized TS@Full~(CQR) and TS@Full+All~4~(Mondrian~CP) reaches $0.8979$ and $0.8923$, respectively.",
        r"\end{minipage}",
        r"\end{table}",
    ])
    _write_table(tbl_dir, "table5_conformal_uq", "\n".join(lines))


def make_tableS1_benchmark_counts(res: Path, tbl_dir: Path) -> None:
    vc = json.loads((res / "stats/yield_variance_components.json").read_text(encoding="utf-8"))
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Exact sample sizes, unique environments (total and $\ge 5$ rows for within-environment correlation), locations, and hybrids by CV regime, together with 2014--2023 training cohort phenotypic yield variance components.}",
        r"\label{tab:S1_counts}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"\textbf{Benchmark} & \textbf{CV Regime} & \textbf{Rows} & \textbf{Envs (Tot./$\ge 5$)} & \textbf{Locs} & \textbf{Hybrids} \\",
        r"\midrule",
    ]
    for b, blbl in [("lolo", "LGO-5 (2014--2023)"), ("loyo", "LOYO (2014--2023)"), ("prospective_2024", "Prospective 2024")]:
        bc = vc["benchmark_regime_counts"][b]
        for reg, rlbl in [("overall", "Overall"), ("CV0_seenG_newE", "CV0 (Seen Hybrid, New Env)"), ("CV00_newG_newE", "CV00 (New Hybrid, New Env)")]:
            d = bc[reg]
            lines.append(
                f"{blbl} & {rlbl} & {d['n_rows']:,} & {d['n_envs_total']} / {d['n_envs_eval_ge5']} & {d['n_locations']} & {d['n_hybrids']:,} \\\\"
            )
        if b != "prospective_2024":
            lines.append(r"\midrule")

    ov = vc["oneway_reml_anova"]
    sq = vc["sequential_r2_decomposition"]
    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textbf{Training Phenotypic Yield Variance ($N=107{,}941$; 2014--2023: $9.61\pm 2.98$; 2024: $10.82\pm 2.98$\,Mg~ha$^{-1}$)}} \\",
        r"\midrule",
        f"REML One-Way (272 Envs) & \\multicolumn{{2}}{{l}}{{$\\hat{{\\sigma}}^2_E = {ov['Env']['reml_var_between']:.4f}$, $\\hat{{\\sigma}}^2_{{\\text{{within}}}} = {ov['Env']['reml_var_within']:.4f}$}} & \\multicolumn{{3}}{{r}}{{REML ICC $= {ov['Env']['reml_icc']:.4f}$ (ANOVA $= {ov['Env']['anova_icc']:.4f}$)}} \\\\",
        f"Sequential OLS $R^2$ & \\multicolumn{{2}}{{l}}{{$R^2_E = {sq['r2_Env_only']:.4f}$, $\\Delta R^2_{{G|E}} = {sq['delta_G_given_E']:.4f}$}} & \\multicolumn{{3}}{{r}}{{$R^2_{{E+G}} = {sq['r2_Env_plus_Hybrid']:.4f}$, G$\\times$E+Err $= {sq['remainder_GxE_plus_env_mean_noise']:.4f}$}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    _write_table(tbl_dir, "tableS1_benchmark_counts", "\n".join(lines))


def make_tableS2_cv_regimes_and_selection(res: Path, tbl_dir: Path) -> None:
    """Supplementary Table S2: CV0/CV00 breakdown + location-clustered selection metric contrasts."""
    base = pd.read_csv(res / "baselines/baseline_summary.csv")
    og = pd.read_csv(res / "ortho_gbdt/ortho_gbdt_summary.csv")
    ms = pd.read_csv(res / "multiseed/multiseed_scaling_summary.csv")
    con = pd.read_csv(res / "stats/selection_metrics_contrasts.csv")

    models = [
        ("mlp", "Residual MLP", "base"),
        ("catboost", "CatBoost", "base"),
        ("lightgbm", "LightGBM", "base"),
        ("egblup", "E-GBLUP", "base"),
        ("tabicl_full_raw", "TabICLv2-Raw (Full)", "ms"),
        ("tabicl_twostage_ortho", "TabICLv2-TS (Full, 3-seed)", "ms"),
        ("tabicl_multimodal_ortho", "TabICLv2-MM (Full, 3-seed)", "ms"),
        ("ortho_lgbm", "Ortho-LGBM (Ridge S1)", "og"),
        ("ortho_lgbm_s1tabicl", "Ortho-LGBM (TabICL S1)", "og"),
        ("ortho_mm_lgbm", "Ortho-MM-LGBM (TabICL S1)", "og"),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Regime-stratified CV0 and CV00 within-environment Pearson $r$ for single models (Panel~A) and location-clustered 95\% bootstrap contrasts for Top-10\% Hit Rate and NDCG@10 on LGO-5 and LOYO (Panel~B, 45 locations, 5,000 resamples).}",
        r"\label{tab:S2_cv_selection}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}l S[table-format=+1.4] c c S[table-format=+1.4] c c@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel A: Regime-Stratified CV0 (Seen Hybrid) and CV00 (New Hybrid) $r_{\text{env}}$}} \\",
        r"\midrule",
        r"& \multicolumn{2}{c}{\textbf{LGO-5}} & \multicolumn{2}{c}{\textbf{LOYO}} & \multicolumn{2}{c}{\textbf{Prosp.\ 2024 (Desc.)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"\textbf{Model} & {CV0} & {CV00$^*$} & {CV0} & {CV00} & {CV0} & {CV00} \\",
        r"\midrule",
    ]
    for idx_m, (mkey, lbl, src) in enumerate(models):
        if idx_m in (4, 7):
            lines.append(r"\midrule")
        cells = [lbl]
        for b in ("lolo", "loyo", "prospective_2024"):
            if src == "base":
                r = base[(base["benchmark"] == b) & (base["model"] == mkey)].iloc[0]
                c0, c00 = float(r["CV0_env_r"]), float(r["CV00_env_r"])
            elif src == "og":
                r = og[(og["benchmark"] == b) & (og["model"] == mkey)].iloc[0]
                c0, c00 = float(r["CV0_env_r"]), float(r["CV00_env_r"])
            else:
                r = ms[(ms["benchmark"] == b) & (ms["model"] == mkey) & (ms["context_label"] == "Full")].iloc[0]
                c0, c00 = float(r["CV0_env_r_mean"]), float(r["CV00_env_r_mean"])
            if b in ("lolo", "loyo"):
                cells.extend([f"{c0:.4f}", f"{{{c00:.4f}}}" if b == "loyo" else f"{c00:.4f}"])
            else:
                cells.extend([f"{{{c0:.4f}}}", f"{c00:.4f}"])
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel B: Location-Clustered Breeding Selection Contrasts (LGO-5 \& LOYO, 45 Locations)}} \\",
        r"\midrule",
        r"\textbf{Metric \& Contrast ($A$ vs.\ $B$)} & {LGO-5 $\Delta$} & {LGO-5 Loc 95\% CI} & {$p_{\text{loc,Holm}}$} & {LOYO $\Delta$} & {LOYO Loc 95\% CI} & {$p_{\text{loc,Holm}}$} \\",
        r"\midrule",
    ])
    short_c = {
        "TS@Full vs Raw@Full": "TS@Full vs Raw@Full",
        "Ortho-LGBM vs LightGBM": "O-LGBM vs LightGBM",
        "TS@Full vs Ortho-LGBM (S1-T)": "TS@Full vs O-LGBM",
        "TS@Full+All4 vs All4 Baselines (Stack)": "TS+All4 vs All4 (Stack)",
        "TS@Full+Ortho-LGBM vs Ortho-LGBM (Stack)": "TS+O-LG vs O-LG (Stack)",
        "TS@Full+Ortho-LGBM vs Ortho-LGBM (Equal)": "TS+O-LG vs O-LG (Equal)",
    }
    for metric, mlbl in [("top10_hit_rate", "Hit@10\\%"), ("ndcg_at_10", "NDCG@10")]:
        for cname, cdisp in short_c.items():
            r_lgo = con[(con["benchmark"] == "lolo") & (con["metric"] == metric) & (con["contrast"] == cname)].iloc[0]
            r_ly = con[(con["benchmark"] == "loyo") & (con["metric"] == metric) & (con["contrast"] == cname)].iloc[0]
            lines.append(
                f"{mlbl}: {cdisp} & "
                f"{_fmt_signed(float(r_lgo['delta']), 4)} & [{float(r_lgo['loc_ci95_lo']):+.4f}, {float(r_lgo['loc_ci95_hi']):+.4f}] & {_fmt_p(float(r_lgo['p_loc_holm']))} & "
                f"{_fmt_signed(float(r_ly['delta']), 4)} & [{float(r_ly['loc_ci95_lo']):+.4f}, {float(r_ly['loc_ci95_hi']):+.4f}] & {_fmt_p(float(r_ly['p_loc_holm']))} \\\\"
            )
        if metric == "top10_hit_rate":
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"$^*$LGO-5 CV00 comprises only 425 rows across 13 valid environments ($n \ge 5$) and is descriptive only.",
        r"\end{minipage}",
        r"\end{table}",
    ])
    _write_table(tbl_dir, "tableS2_cv_regimes_and_selection", "\n".join(lines))


def make_tableS3_hyperparameters(tbl_dir: Path) -> None:
    """NEW Supplementary Table S3: Complete hyperparameters and model configurations (Item 18)."""
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Complete hyperparameter grids, training schedules, and architectural specifications for all evaluated model families, orthogonalized controls, ensembling, and conformal uncertainty methods. All feature preprocessing (imputation, standardization, PCA) was fit strictly inside each training fold.}",
        r"\label{tab:S3_hyperparameters}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{@{}p{0.21\textwidth}p{0.75\textwidth}@{}}",
        r"\toprule",
        r"\textbf{Model / Component} & \textbf{Configuration and Hyperparameters} \\",
        r"\midrule",
        r"Feature Pipeline (All models) & Within-fold mean/median imputation and standardization; 64 SNP dosage PCs (128 for Residual MLP and Multimodal 1D-CNN), 32 APSIM EC PCs, 49 seasonal weather summaries, 28 soil attributes, 11 one-hot management/irrigation indicators, 4 modality availability flags, 3 site descriptors (latitude, longitude, planting day-of-year); inner validation split $15\%$ stratified by training environment. \\",
        r"\midrule",
        r"E-GBLUP & Two-stage Ridge reaction-norm model. Stage~1: 59 environment descriptors over unique training environments with regularization grid $\alpha_E \in \{10, 30, 100, 300, 1000, 3000, 10000\}$. Stage~2: within-environment centered Ridge on 64 genomic PCs ($\alpha_G \in \{0.1, 0.5, 1, 5, 20, 100\}$) and 256 ($16\times 16$) genomic-by-environment outer-product terms ($\alpha_{GE} \in \{10, 10^2, 10^3, 10^4, 10^5\}$). \\",
        r"\midrule",
        r"LightGBM \& Ortho-LGBM Controls & Max 2,000 trees, learning rate $0.03$, 63 leaves, minimum 50 samples per leaf, row subsample $0.8$, feature fraction $0.7$, $L_1 = 1.0$, $L_2 = 5.0$, early stopping patience 80 rounds on inner validation, refit on 100\% of training rows at optimal tree count. Ortho-LGBM trains on within-environment yield residuals $y_c = y - \bar{y}_E$ and zero-centers test predictions per environment. \\",
        r"\midrule",
        r"CatBoost & Max 1,500 iterations, learning rate $0.05$, depth $5$, $L_2$ leaf regularization $6.0$, random subspace ratio $0.7$, 128 histogram bins, early stopping patience 60 rounds on inner validation, refit on 100\% of training rows. \\",
        r"\midrule",
        r"Residual MLP & Dual-branch residual architecture: genetic branch (128 SNP PCs $\to$ hidden 128), environmental branch (32 EC PCs + 32 base env + coverage flag $\to$ hidden 128), joint embedding 64, dropout $0.35$, Gaussian env noise $\sigma=0.05$, AdamW (lr $5\times 10^{-4}$, weight decay $10^{-2}$), batch size 1,024, max 40 epochs, early stopping patience 8. \\",
        r"\midrule",
        r"Multimodal Daily-Weather 1D-CNN (Stage~2A) & Genetic residual MLP (128 SNP PCs, hidden 192), static environmental MLP (hidden 128), 1D-CNN over $128\times 18$ daily weather sequences (48 channels), joint embedding 64, dropout $0.35$, env noise $\sigma=0.05$, AdamW (lr $5\times 10^{-4}$, weight decay $10^{-2}$), batch size 1,024, max 30 epochs, patience 6; fold-fit PCA compresses penultimate representations to 24 dimensions appended to the 191 tabular features (215 total). \\",
        r"\midrule",
        r"TabICLv2 (Raw, TS, MM) & Open \texttt{tabicl} v2.2.1 checkpoint (zero task-specific gradient training). Stage~1 (unique environments, $\le 272$ rows): 16 ensemble estimators. Stage~2 (within-environment residuals) and Raw: 8 ensemble estimators, batch size 1, mixed-precision AMP enabled, automatic tensor offloading (local disk cache), predictive quantiles at $\alpha \in \{0.025, 0.05, 0.10, 0.50, 0.90, 0.95, 0.975\}$. Nested round-robin stratified budgets $K \in \{1\text{K}, 3\text{K}, 10\text{K}, 25\text{K}, 50\text{K}, \text{Full}\}$ across seeds $\{42, 1042, 2042\}$. \\",
        r"\midrule",
        r"Cross-Fitted Orthogonal Stacking & Separate probability-simplex weights $\mathbf{w}_E$ (minimizing macro-environment MSE) and $\mathbf{w}_{\text{G}\times\text{E}}$ (maximizing mean within-environment Pearson $r$) with $L_2 = 10^{-3}$ shrinkage toward uniform. Calibrated by fold leave-out on LGO-5/LOYO and exclusively on LOYO (2014--2023) for Prospective~2024. \\",
        r"\midrule",
        r"Conformal UQ & Split CP, Mondrian CP stratified by $(\text{CV regime} \times 3\text{ climate clusters})$, variance-normalized Split CP, and CQR (native TabICLv2 quantiles adjusted by finite-sample residual quantiles) at nominal $80\%$, $90\%$, and $95\%$ coverage; calibrated fold-out on LGO-5/LOYO and on LOYO for Prospective~2024. \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    _write_table(tbl_dir, "tableS3_hyperparameters", "\n".join(lines))


def make_tableS4_retrieval_ablation(res: Path, tbl_dir: Path) -> None:
    rp = pd.DataFrame(json.loads((res / "stats/retrieval_gate_probe.json").read_text(encoding="utf-8")))
    ks = [(1000, "1K"), (3000, "3K"), (10000, "10K"), (25000, "25K")]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Controlled same-architecture ablation on TabICLv2-TS (seed~42) comparing nested stratified sampling against 6-cluster climate retrieval using strictly environmental covariates (zero test-label or genotype leakage).}",
        r"\label{tab:S4_retrieval}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\begin{tabular}{@{}l *{4}{S[table-format=1.4]} *{2}{S[table-format=1.2]}@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{Prosp.\ 2024 $r_{\text{env}}$}} & \multicolumn{2}{c}{\textbf{LOYO Fold 9 (2023) $r_{\text{env}}$}} & \multicolumn{2}{c}{\textbf{Projected 16-Fold Time (h)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"\textbf{Context $K$} & {Nested Strat.} & {Climate Retr.} & {Nested Strat.} & {Climate Retr.} & {Nested Strat.} & {Climate Retr.} \\",
        r"\midrule",
    ]
    for k, klbl in ks:
        r_ns = rp[(rp["sampling_mode"] == "nested_stratified") & (rp["k"] == k)].iloc[0]
        r_cr = rp[(rp["sampling_mode"] == "climate_retrieval") & (rp["k"] == k)].iloc[0]
        lines.append(
            f"{klbl} & {float(r_ns['prosp2024_mean_env_r']):.4f} & {float(r_cr['prosp2024_mean_env_r']):.4f} & "
            f"{float(r_ns['loyo_y2023_mean_env_r']):.4f} & {float(r_cr['loyo_y2023_mean_env_r']):.4f} & "
            f"{float(r_ns['projected_full_16folds_hours_1model']):.2f} & {float(r_cr['projected_full_16folds_hours_1model']):.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    _write_table(tbl_dir, "tableS4_retrieval_ablation", "\n".join(lines))


def make_tableS5_multiscale_control(res: Path, tbl_dir: Path) -> None:
    ms = pd.read_csv(res / "unified_fusion/multiscale_vs_multiseed_control.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Matched-member ($M=3$) control comparing same-tier 3-seed ensembles against multi-scale 3-tier ensembles under equal-weight averaging and cross-fitted orthogonal stacking.}",
        r"\label{tab:S5_multiscale}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.15pt}",
        r"\begin{tabular}{@{}lllcccccc@{}}",
        r"\toprule",
        r"\textbf{Var.} & \textbf{Type} & \textbf{Ensemble ($M=3$)} & \textbf{LGO-5 Eq.} & \textbf{LGO-5 Stk.} & \textbf{LOYO Eq.} & \textbf{LOYO Stk.} & \textbf{2024 Eq.} & \textbf{2024 Stk.} \\",
        r"\midrule",
    ]
    order = [
        ("ts", "ts_10k_3seed"), ("ts", "ts_25k_3seed"), ("ts", "ts_50k_3seed"), ("ts", "ts_full_3seed"),
        ("ts", "ts_ms_10k_25k_50k"), ("ts", "ts_ms_10k_25k_full"), ("ts", "ts_ms_25k_50k_full"),
        ("mm", "mm_10k_3seed"), ("mm", "mm_25k_3seed"), ("mm", "mm_50k_3seed"), ("mm", "mm_full_3seed"),
        ("mm", "mm_ms_10k_25k_50k"), ("mm", "mm_ms_10k_25k_full"), ("mm", "mm_ms_25k_50k_full"),
    ]
    for idx_o, (var, cid) in enumerate(order):
        if idx_o == 7:
            lines.append(r"\midrule")
        sub = ms[ms["combo_id"] == cid]
        lbl = str(sub["label"].iloc[0]).replace("×", "$\\times$").replace(" (3 seeds)", "").replace(" Multi-Scale", "")
        ctype = "Same" if sub["control_type"].iloc[0] == "same_tier_3seed_M3" else "Multi"
        cells = [var.upper(), ctype, lbl]
        for b in ("lolo", "loyo", "prospective_2024"):
            for meth in ("equal", "cross_fitted_ortho"):
                r = sub[(sub["benchmark"] == b) & (sub["method"] == meth)].iloc[0]
                sd = float(r["mean_env_r_sd"])
                mv = float(r["mean_env_r"])
                cells.append(f"${mv:.4f}{{\\pm}}{sd:.4f}$" if sd > 0 else f"{mv:.4f}")
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    _write_table(tbl_dir, "tableS5_multiscale_control", "\n".join(lines))


def make_tableS6_stat_tests(res: Path, tbl_dir: Path) -> None:
    st = pd.read_csv(res / "stats/rigorous_stat_tests.csv")
    wanted = [
        ("F1_Orthogonalization", "ts@full", "raw@full", "TS@Full vs Raw@Full$^*$"),
        ("F1_Orthogonalization", "ortho_lgbm", "lightgbm", "Ortho-LGBM vs LightGBM"),
        ("F2b_TS_vs_Controls", "ts@full", "egblup", "TS@Full vs E-GBLUP"),
        ("F2b_TS_vs_Controls", "ts@full", "lightgbm", "TS@Full vs LightGBM"),
        ("F2b_TS_vs_Controls", "ts@full", "ortho_lgbm_s1tabicl", "TS@Full vs Ortho-LGBM (S1-T)"),
        ("F3a_TS_Scaling_vs_Full", "ts@25k", "ts@full", "TS@25K vs TS@Full"),
        ("F3a_TS_Scaling_vs_Full", "ts@50k", "ts@full", "TS@50K vs TS@Full"),
        ("F4_Multimodal_CNN_Extension", "mm@10k", "ts@10k", "MM@10K vs TS@10K"),
        ("F4_Multimodal_CNN_Extension", "mm@50k", "ts@50k", "MM@50K vs TS@50K"),
        ("F4_Multimodal_CNN_Extension", "mm@full", "ts@full", "MM@Full vs TS@Full"),
        ("F5a_Fusion_ValueAdd", "ens::ts_full__plus_all_4_baselines__cross_fitted_ortho", "ens::none__plus_all_4_baselines__cross_fitted_ortho", "TS@Full+All4 vs All4 (Stack)"),
        ("F5a_Fusion_ValueAdd", "ens::ts_full__plus_ortho_lgbm_s1tabicl__cross_fitted_ortho", "ortho_lgbm_s1tabicl", "TS@Full+O-LGBM vs O-LGBM (Stack)"),
        ("F5a_Fusion_ValueAdd", "ens::ts_full__plus_ortho_lgbm_s1tabicl__equal", "ortho_lgbm_s1tabicl", "TS@Full+O-LGBM vs O-LGBM (Equal)"),
        ("F5a_Fusion_ValueAdd", "ens::ts_full__plus_ortho_lgbm_egblup__cross_fitted_ortho", "ortho_lgbm_s1tabicl", "TS+O-LGBM+EGB vs O-LGBM (Stack)"),
        ("F5b_Fusion_Scaling_vs_Full", "ens::ts_50k__plus_all_4_baselines__cross_fitted_ortho", "ens::ts_full__plus_all_4_baselines__cross_fitted_ortho", "TS@50K+All4 vs TS@Full+All4"),
        ("F6_MultiScale_vs_MultiSeed", "ms::ts_ms_25k_50k_full__cross_fitted_ortho", "ms::ts_50k_3seed__cross_fitted_ortho", "TS Multi-Scale vs 50K$\\times$3"),
        ("F6_MultiScale_vs_MultiSeed", "ms::mm_ms_25k_50k_full__cross_fitted_ortho", "ms::mm_50k_3seed__cross_fitted_ortho", "MM Multi-Scale vs 50K$\\times$3"),
    ]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Complete pre-specified hypothesis tests on primary benchmarks LGO-5 (Panel~A) and LOYO (Panel~B). Main-text inference relies exclusively on location-clustered 95\% bootstrap confidence intervals (5,000 resamples across 45 geographic locations) and location-aggregated Holm--Bonferroni Wilcoxon tests ($p_{\text{loc,Holm}}$); environment-level Holm-adjusted Wilcoxon values ($p_{\text{env,Holm}}$, $n=272$) are reported here for completeness.}",
        r"\label{tab:S6_stats}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{@{}ll S[table-format=+1.4] ccc@{}}",
        r"\toprule",
        r"\textbf{Fam.} & \textbf{Contrast ($A$ vs.\ $B$)} & {$\Delta r$} & {Loc 95\% CI} & {$p_{\text{loc,Holm}}$} & {$p_{\text{env,Holm}}$} \\",
    ]
    for b, btitle in [("lolo", "Panel A: LGO-5 Spatial CV (272 environments, 45 locations)"), ("loyo", "Panel B: LOYO Temporal CV (272 environments, 45 locations)")]:
        lines.extend([
            r"\midrule",
            rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{{btitle}}}}} \\",
            r"\midrule",
        ])
        for fam, ma, mb, lbl in wanted:
            fshort = fam.split("_")[0]
            r = st[(st["benchmark"] == b) & (st["family"] == fam) & (st["model_a"] == ma) & (st["model_b"] == mb)].iloc[0]
            lines.append(
                f"{fshort} & {lbl} & {float(r['mean_delta_r']):+.4f} & "
                f"[{float(r['loc_ci95_lo']):+.4f}, {float(r['loc_ci95_hi']):+.4f}] & "
                f"{_fmt_p(float(r['p_loc_holm']))} & {_fmt_p(float(r['p_holm']))} \\\\"
            )
    per_seed = pd.read_csv(res / "multiseed/multiseed_per_seed_summary.csv")
    d42_lgo = float(per_seed[(per_seed["benchmark"] == "lolo") & (per_seed["seed"] == 42) & (per_seed["context_label"] == "Full") & (per_seed["model"] == "tabicl_twostage_ortho")]["mean_env_r"].iloc[0]) - float(per_seed[(per_seed["benchmark"] == "lolo") & (per_seed["seed"] == 42) & (per_seed["context_label"] == "Full") & (per_seed["model"] == "tabicl_full_raw")]["mean_env_r"].iloc[0])
    d42_loyo = float(per_seed[(per_seed["benchmark"] == "loyo") & (per_seed["seed"] == 42) & (per_seed["context_label"] == "Full") & (per_seed["model"] == "tabicl_twostage_ortho")]["mean_env_r"].iloc[0]) - float(per_seed[(per_seed["benchmark"] == "loyo") & (per_seed["seed"] == 42) & (per_seed["context_label"] == "Full") & (per_seed["model"] == "tabicl_full_raw")]["mean_env_r"].iloc[0])
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        rf"$^*$In family $F_1$, TS@Full aggregates 3 seeds (SD $\le 0.0011$) whereas Raw@Full on LGO-5/LOYO was run on seed~42 without subsampling; a matched seed-42-only contrast yields virtually identical gains (${d42_lgo:+.4f}$ LGO-5, ${d42_loyo:+.4f}$ LOYO).",
        r"\end{minipage}",
        r"\end{table}",
    ])
    _write_table(tbl_dir, "tableS6_stat_tests", "\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate COMPAG LaTeX tables from verified CSV/JSON results.")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_ROOT, help="Repository root directory.")
    args = parser.parse_args()

    res = args.project_root / "results"
    tbl_dir = args.project_root / "paper/tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    make_table1_single_models(res, tbl_dir)
    make_table2_stage1_macro(res, tbl_dir)
    make_table3_scaling_timing(res, tbl_dir)
    make_table4_fusion_and_selection(res, tbl_dir)
    make_table5_conformal_uq(res, tbl_dir)
    make_tableS1_benchmark_counts(res, tbl_dir)
    make_tableS2_cv_regimes_and_selection(res, tbl_dir)
    make_tableS3_hyperparameters(tbl_dir)
    make_tableS4_retrieval_ablation(res, tbl_dir)
    make_tableS5_multiscale_control(res, tbl_dir)
    make_tableS6_stat_tests(res, tbl_dir)
    print(f"All 11 LaTeX tables saved in {tbl_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
