"""Biological yield variance decomposition (1-way REML, Henderson ANOVA, sparse LS R^2) & protocol audit facts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

from src.features import G2FDataStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fit_oneway_reml_anova(y: np.ndarray, groups: np.ndarray) -> dict:
    """Exact unbalanced 1-way REML and Henderson Method-I ANOVA for y_ij = mu + u_i + e_ij."""
    codes, _ = pd.factorize(groups, sort=True)
    n_i = np.bincount(codes).astype(np.float64)
    y_sum_i = np.bincount(codes, weights=y).astype(np.float64)
    y_bar_i = y_sum_i / n_i
    N = float(len(y))
    m = float(len(n_i))

    # Within-group and total sums of squares
    y_tot_mean = float(y.mean())
    ss_tot = float(np.sum((y - y_tot_mean) ** 2))
    ss_within = float(np.sum((y - y_bar_i[codes]) ** 2))
    ss_between = ss_tot - ss_within

    ms_within = ss_within / (N - m)
    ms_between = ss_between / (m - 1.0)
    n0 = (N - float(np.sum(n_i**2)) / N) / (m - 1.0)
    var_e_anova = max(0.0, (ms_between - ms_within) / n0)
    icc_anova = var_e_anova / (var_e_anova + ms_within)

    # Profile REML log-likelihood over log_lambda = log(sigma_E^2 / sigma_w^2)
    def neg_reml_ll(log_lam: float) -> float:
        lam = float(np.exp(log_lam))
        w = n_i / (1.0 + lam * n_i)
        w_sum = float(np.sum(w))
        mu_hat = float(np.sum(w * y_bar_i) / w_sum)
        q_val = ss_within + float(np.sum(w * (y_bar_i - mu_hat) ** 2))
        sigma2_w = max(q_val / (N - 1.0), 1e-12)
        logdet = float(np.sum(np.log(1.0 + lam * n_i))) + float(np.log(w_sum))
        # -2 * REML_ll up to constant: (N-1)*log(sigma2_w) + logdet
        return (N - 1.0) * float(np.log(sigma2_w)) + logdet

    opt = minimize_scalar(neg_reml_ll, bounds=(-10.0, 10.0), method="bounded")
    lam_hat = float(np.exp(opt.x))
    w_hat = n_i / (1.0 + lam_hat * n_i)
    w_sum = float(np.sum(w_hat))
    mu_reml = float(np.sum(w_hat * y_bar_i) / w_sum)
    q_reml = ss_within + float(np.sum(w_hat * (y_bar_i - mu_reml) ** 2))
    var_w_reml = q_reml / (N - 1.0)
    var_e_reml = lam_hat * var_w_reml
    icc_reml = var_e_reml / (var_e_reml + var_w_reml)

    return {
        "n_rows": int(N),
        "n_groups": int(m),
        "n0_harmonic_adj": round(n0, 4),
        "mu_reml": round(mu_reml, 4),
        "reml_var_between": round(var_e_reml, 4),
        "reml_var_within": round(var_w_reml, 4),
        "reml_total_var": round(var_e_reml + var_w_reml, 4),
        "reml_icc": round(icc_reml, 4),
        "anova_var_between": round(var_e_anova, 4),
        "anova_var_within": round(ms_within, 4),
        "anova_icc": round(icc_anova, 4),
        "r2_oneway": round(ss_between / ss_tot, 4),
    }


def _one_hot_sparse(arr: np.ndarray) -> csr_matrix:
    codes, _ = pd.factorize(arr, sort=True)
    n = len(arr)
    k = int(codes.max()) + 1
    return csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n), codes)), shape=(n, k))


def _sparse_r2(X: csr_matrix, y: np.ndarray) -> dict:
    yc = y - y.mean()
    ss_tot = float(np.sum(yc * yc))
    sol = lsqr(X, yc, atol=1e-10, btol=1e-10, iter_lim=5000)
    beta = sol[0]
    resid = yc - X @ beta
    ss_res = float(np.sum(resid * resid))
    r2 = 1.0 - ss_res / ss_tot
    return {"r2": round(r2, 4), "ss_res": round(ss_res, 2)}


def _split_regime_counts(df: pd.DataFrame, min_env_n: int = 5) -> dict:
    def _counts(sub: pd.DataFrame) -> dict:
        env_sizes = sub.groupby("Env").size()
        return {
            "n_rows": int(len(sub)),
            "n_envs_total": int(sub["Env"].nunique()),
            "n_envs_eval_ge5": int((env_sizes >= min_env_n).sum()),
            "n_locations": int(sub["Location"].nunique()) if "Location" in sub.columns else None,
            "n_hybrids": int(sub["Hybrid"].nunique()),
        }

    out = {"overall": _counts(df)}
    if "cv_regime" in df.columns:
        for reg, sub in df.groupby("cv_regime", sort=True):
            out[str(reg)] = _counts(sub)
    return out


def main() -> int:
    stats_dir = PROJECT_ROOT / "results/stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    store = G2FDataStore.load(PROJECT_ROOT / "data/processed", PROJECT_ROOT / "data/processed/splits")

    tr = store.pheno_train.reset_index(drop=True)
    y = tr["Yield_Mg_ha"].to_numpy(dtype=np.float64)
    envs = tr["Env"].astype(str).to_numpy()
    hybs = tr["Hybrid"].astype(str).to_numpy()
    locs = tr["Location"].astype(str).to_numpy()
    yrs = tr["Year"].astype(str).to_numpy()
    cells = np.array([f"{e}|||{h}" for e, h in zip(envs, hybs)], dtype=object)

    reml_env = _fit_oneway_reml_anova(y, envs)
    reml_hyb = _fit_oneway_reml_anova(y, hybs)
    reml_loc = _fit_oneway_reml_anova(y, locs)
    reml_yr = _fit_oneway_reml_anova(y, yrs)
    reml_cell_count = int(pd.Series(cells).nunique())
    has_replicated_cells = int(len(tr)) > reml_cell_count

    X_e = _one_hot_sparse(envs)
    X_g = _one_hot_sparse(hybs)
    r2_e = _sparse_r2(X_e, y)["r2"]
    r2_g = _sparse_r2(X_g, y)["r2"]
    r2_eg = _sparse_r2(hstack([X_e, X_g], format="csr"), y)["r2"]
    r2_cell = _fit_oneway_reml_anova(y, cells)["r2_oneway"] if has_replicated_cells else None

    seq_r2_e = round(r2_e, 4)
    seq_r2_g_given_e = round(max(0.0, r2_eg - r2_e), 4)
    seq_r2_gxe_and_resid = round(max(0.0, 1.0 - r2_eg), 4)
    within_frac = max(1.0 - r2_e, 1e-12)
    within_share_g = round(seq_r2_g_given_e / within_frac, 4)
    within_share_gxe_resid = round(seq_r2_gxe_and_resid / within_frac, 4)

    vc_report = {
        "training_cohort_2014_2023": {
            "n_rows": int(len(tr)),
            "n_envs": int(tr["Env"].nunique()),
            "n_locations": int(tr["Location"].nunique()),
            "n_years": int(tr["Year"].nunique()),
            "n_hybrids": int(tr["Hybrid"].nunique()),
            "n_env_hybrid_cells": reml_cell_count,
            "has_within_env_hybrid_replication": bool(has_replicated_cells),
            "yield_mean": round(float(y.mean()), 4),
            "yield_sd": round(float(y.std(ddof=1)), 4),
            "yield_var": round(float(y.var(ddof=1)), 4),
        },
        "oneway_reml_anova": {
            "Env": reml_env,
            "Hybrid": reml_hyb,
            "Location": reml_loc,
            "Year": reml_yr,
        },
        "sequential_r2_decomposition": {
            "r2_Env_only": r2_e,
            "r2_Hybrid_only": r2_g,
            "r2_Env_plus_Hybrid": r2_eg,
            "r2_Env_x_Hybrid_cell": r2_cell,
            "delta_G_given_E": seq_r2_g_given_e,
            "remainder_GxE_plus_env_mean_noise": seq_r2_gxe_and_resid,
            "within_env_decomposition_shares": {
                "G_additive_share_of_within_env_var": within_share_g,
                "GxE_plus_noise_share_of_within_env_var": within_share_gxe_resid,
            },
        },
        "benchmark_regime_counts": {
            "prospective_2024": _split_regime_counts(store.prosp_2024_tags, min_env_n=5),
            "lolo": _split_regime_counts(store.lolo_splits, min_env_n=5),
            "loyo": _split_regime_counts(store.loyo_splits, min_env_n=5),
        },
    }

    audit_facts = {
        "official_g2f_2024_metric": "Mean within-environment Pearson correlation (r) across test environments (confirmed via EvalAI competition rules).",
        "sample_global_context_original": {
            "mechanism": "Stratified uniform per-Env sampling using numpy.random.default_rng(seed) with independent rng.choice draws across max_context values.",
            "nested_across_K": False,
            "fix_applied": "Added sample_global_context_nested using deterministic within-Env permutation + round-robin ordering so 1K < 3K < 10K < 25K < 50K < Full are strictly nested per seed.",
        },
        "tabfm_two_stage_scope_of_context_budget": "In tabicl_twostage_ortho and tabicl_multimodal_ortho, Stage 1 (all unique training Envs), env-centering, and Stage 2A MultimodalGxENet always train on the full training fold; context budget K subsamples only the in-context support rows supplied to Stage 2(B) TabICLv2.",
        "ortho_neural_tabicl_differences": "Used different PCA dims (n_g_pcs=48->32, n_ec_pcs=24->24), no 1D-CNN daily weather, MegaEnvDualRetriever (n_mega_envs=4, env_sim=0.65, geno_sim=0.35), and Stage-1 LightGBM Env means (not Stage-1 TabICLv2); therefore excluded from unified scaling/fusion tables.",
        "gxe_tabfm_hybrid_weight_source": "Fixed prior hyperparameter hybrid_weight_tabicl=0.40 in configs/tabfm_config.yaml blended on top of Stage-1/2 LightGBM; excluded from unified main tables to maintain uniform protocol across all benchmarks.",
        "baseline_feature_and_tuning_protocol": {
            "identical_tabular_features_191": ["lightgbm", "catboost", "tabicl_full_raw", "tabicl_twostage_ortho"],
            "mlp_features": "128 G PCs + 32 Env PCs + 32 Env base + 1 has_genotype (dual-branch residual MLP)",
            "egblup_features": "Ridge on 59 Env descriptors (Stage 1) + within-Env centered Gram Ridge on 64 G PCs + 256 GxE Kronecker outer-product terms (Stage 2)",
            "early_stopping_and_hyperparams": "All baselines use fixed hyperparameters in configs/baseline_config.yaml; early stopping / Ridge grid search uses inner_val_mask (~15% stratified training Envs) strictly inside each training fold, followed by full-fold refit.",
        },
    }

    (stats_dir / "yield_variance_components.json").write_text(json.dumps(vc_report, indent=2), encoding="utf-8")
    (stats_dir / "audit_methodology_facts.json").write_text(json.dumps(audit_facts, indent=2), encoding="utf-8")

    print("=== Biological Yield Variance Components (2014-2023 Training Cohort) ===", flush=True)
    print(json.dumps(vc_report["oneway_reml_anova"]["Env"], indent=2), flush=True)
    print(json.dumps(vc_report["sequential_r2_decomposition"], indent=2), flush=True)
    print("=== Benchmark Regime Counts ===", flush=True)
    print(json.dumps(vc_report["benchmark_regime_counts"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
