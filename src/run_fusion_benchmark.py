"""Comprehensive leak-free multi-model fusion benchmark (Equal + Two-Stage Nested Orthogonal Simplex Stacking + Conformal UQ)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.conformal import (
    evaluate_intervals,
    fit_assign_climate_clusters,
    mondrian_regime_conformal_intervals,
    split_conformal_intervals,
)
from src.features import G2FDataStore
from src.metrics import evaluate_predictions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALPHAS = [0.20, 0.10, 0.05]

BASE_MODEL_PATHS: dict[str, tuple[str, str]] = {
    "egblup": ("baselines", "egblup"),
    "lightgbm": ("baselines", "lightgbm"),
    "catboost": ("baselines", "catboost"),
    "mlp": ("baselines", "mlp"),
    "ortho_neural_tabicl": ("tabfm", "ortho_neural_tabicl"),
    "tabicl_twostage_108k": ("long_context", "tabicl_twostage_ortho"),
    "tabicl_multimodal_108k": ("long_context", "tabicl_multimodal_ortho"),
    "tabicl_multimodal_50k": ("long_context_50k", "tabicl_multimodal_ortho"),
    "tabicl_multimodal_25k": ("long_context_25k", "tabicl_multimodal_ortho"),
    "tabicl_multimodal_10k": ("long_context_10k", "tabicl_multimodal_ortho"),
}

ENSEMBLE_SPECS: list[tuple[str, str, list[str]]] = [
    # Group A: Non-TabFM Classical Baseline Ensembles
    ("GroupA_Baseline", "ens_egblup_lgbm", ["egblup", "lightgbm"]),
    ("GroupA_Baseline", "ens_egblup_catboost", ["egblup", "catboost"]),
    ("GroupA_Baseline", "ens_lgbm_catboost", ["lightgbm", "catboost"]),
    ("GroupA_Baseline", "ens_egblup_lgbm_catboost", ["egblup", "lightgbm", "catboost"]),
    ("GroupA_Baseline", "ens_all_baselines", ["egblup", "lightgbm", "catboost", "mlp"]),
    # Group B: Pairwise TabICLv2-MM-108K + Each Paradigm
    ("GroupB_Pairwise_TabFM", "ens_tabfm108k_egblup", ["tabicl_multimodal_108k", "egblup"]),
    ("GroupB_Pairwise_TabFM", "ens_tabfm108k_lgbm", ["tabicl_multimodal_108k", "lightgbm"]),
    ("GroupB_Pairwise_TabFM", "ens_tabfm108k_catboost", ["tabicl_multimodal_108k", "catboost"]),
    ("GroupB_Pairwise_TabFM", "ens_tabfm108k_mlp", ["tabicl_multimodal_108k", "mlp"]),
    ("GroupB_Pairwise_TabFM", "ens_tabfm108k_twostage108k", ["tabicl_multimodal_108k", "tabicl_twostage_108k"]),
    # Group C: Pure Multi-Scale / Hybrid-Context TabFM Ensembles
    (
        "GroupC_Pure_TabFM",
        "ens_tabfm_multiscale_mm",
        ["tabicl_multimodal_10k", "tabicl_multimodal_25k", "tabicl_multimodal_50k", "tabicl_multimodal_108k"],
    ),
    ("GroupC_Pure_TabFM", "ens_tabfm_50k_108k_mm", ["tabicl_multimodal_50k", "tabicl_multimodal_108k"]),
    ("GroupC_Pure_TabFM", "ens_tabfm_3kretrieval_108k", ["tabicl_multimodal_108k", "ortho_neural_tabicl"]),
    # Group D: Cross-Paradigm Super-Ensembles
    ("GroupD_Super_Ensemble", "ens_tabfm108k_lgbm_egblup", ["tabicl_multimodal_108k", "lightgbm", "egblup"]),
    ("GroupD_Super_Ensemble", "ens_tabfm108k_lgbm_catboost", ["tabicl_multimodal_108k", "lightgbm", "catboost"]),
    (
        "GroupD_Super_Ensemble",
        "ens_tabfm108k_all_baselines",
        ["tabicl_multimodal_108k", "egblup", "lightgbm", "catboost", "mlp"],
    ),
    (
        "GroupD_Super_Ensemble",
        "ens_tabfm_multi_lgbm_egblup",
        ["tabicl_multimodal_108k", "tabicl_multimodal_50k", "tabicl_twostage_108k", "lightgbm", "egblup"],
    ),
    (
        "GroupD_Super_Ensemble",
        "ens_grand_all_families",
        [
            "tabicl_multimodal_108k",
            "tabicl_multimodal_50k",
            "tabicl_twostage_108k",
            "ortho_neural_tabicl",
            "egblup",
            "lightgbm",
            "catboost",
            "mlp",
        ],
    ),
]

CONFORMAL_ENSEMBLES = [
    "ens_all_baselines",
    "ens_tabfm108k_egblup",
    "ens_tabfm108k_lgbm",
    "ens_tabfm_multiscale_mm",
    "ens_tabfm108k_lgbm_egblup",
    "ens_tabfm108k_all_baselines",
    "ens_grand_all_families",
]


def _load_aligned_benchmark(results_root: Path, benchmark: str, store: G2FDataStore) -> dict:
    """Load and verify exact row alignment across all 10 base models for one benchmark."""
    ref_df: pd.DataFrame | None = None
    preds: dict[str, np.ndarray] = {}
    for model_alias, (subdir, fname) in BASE_MODEL_PATHS.items():
        p = results_root / subdir / benchmark / f"{fname}_oof_preds.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing OOF parquet for {model_alias} on {benchmark}: {p}")
        df = pd.read_parquet(p)
        if ref_df is None:
            keep = [c for c in ["Env", "Hybrid", "Year", "Location", "cv_regime", "Yield_Mg_ha"] if c in df.columns]
            ref_df = df[keep].copy()
            ref_df["Env"] = ref_df["Env"].astype(str)
            ref_df["Hybrid"] = ref_df["Hybrid"].astype(str)
            if "cv_regime" in ref_df.columns:
                ref_df["cv_regime"] = ref_df["cv_regime"].astype(str)
        else:
            if len(df) != len(ref_df):
                raise AssertionError(f"Row count mismatch for {model_alias} on {benchmark}: {len(df)} != {len(ref_df)}")
            same_env = (df["Env"].astype(str).to_numpy() == ref_df["Env"].to_numpy()).all()
            same_hyb = (df["Hybrid"].astype(str).to_numpy() == ref_df["Hybrid"].to_numpy()).all()
            if not (same_env and same_hyb):
                raise AssertionError(f"(Env, Hybrid) row-order mismatch for {model_alias} on {benchmark}")
        preds[model_alias] = df["y_pred"].to_numpy(dtype=np.float64)

    assert ref_df is not None
    if benchmark == "loyo":
        fold_key = ref_df["Year"].astype(int).to_numpy()
    elif benchmark == "lolo":
        fmap = store.lolo_splits[["Env", "Hybrid", "fold_id"]].drop_duplicates(subset=["Env", "Hybrid"])
        fmap["Env"] = fmap["Env"].astype(str)
        fmap["Hybrid"] = fmap["Hybrid"].astype(str)
        merged = ref_df[["Env", "Hybrid"]].merge(fmap, on=["Env", "Hybrid"], how="left")
        if merged["fold_id"].isna().any():
            raise AssertionError("Unmatched rows when merging lolo_splits fold_id")
        fold_key = merged["fold_id"].astype(int).to_numpy()
    else:
        fold_key = np.full(len(ref_df), 2024, dtype=int)

    # Pre-decompose each model's predictions per Env into macro mean (mu) and within-Env delta
    env_codes, env_uniques = pd.factorize(ref_df["Env"], sort=True)
    n_envs = len(env_uniques)
    n_rows = len(ref_df)
    y_true = ref_df["Yield_Mg_ha"].to_numpy(dtype=np.float64)

    env_slices = [np.flatnonzero(env_codes == e) for e in range(n_envs)]
    env_y_mean = np.array([float(y_true[idx].mean()) for idx in env_slices], dtype=np.float64)
    y_centered = y_true - env_y_mean[env_codes]

    mu_by_row: dict[str, np.ndarray] = {}
    delta_by_row: dict[str, np.ndarray] = {}
    mu_by_env: dict[str, np.ndarray] = {}
    for alias, yp in preds.items():
        m_env = np.array([float(yp[idx].mean()) for idx in env_slices], dtype=np.float64)
        mu_row = m_env[env_codes]
        mu_by_env[alias] = m_env
        mu_by_row[alias] = mu_row
        delta_by_row[alias] = yp - mu_row

    # Map each unique Env to its fold_key (note: in G2F LOYO and LOLO, every Env belongs to exactly 1 fold)
    env_fold = np.array([int(fold_key[idx[0]]) for idx in env_slices], dtype=int)
    env_len = np.array([len(idx) for idx in env_slices], dtype=int)
    env_yc_list = [y_centered[idx] for idx in env_slices]
    env_yc_ss = np.array([float(np.sum((yc - yc.mean()) ** 2)) for yc in env_yc_list], dtype=np.float64)

    return {
        "df": ref_df,
        "y_true": y_true,
        "preds": preds,
        "mu_by_row": mu_by_row,
        "delta_by_row": delta_by_row,
        "mu_by_env": mu_by_env,
        "env_codes": env_codes,
        "env_slices": env_slices,
        "env_y_mean": env_y_mean,
        "env_fold": env_fold,
        "env_len": env_len,
        "env_yc_list": env_yc_list,
        "env_yc_ss": env_yc_ss,
        "fold_key": fold_key,
    }


def _simplex_normalize(w: np.ndarray) -> np.ndarray:
    w = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    s = float(w.sum())
    if s <= 1e-12:
        return np.full(len(w), 1.0 / len(w), dtype=np.float64)
    return w / s


def _fit_ortho_simplex_weights(
    cal_data: dict,
    model_names: list[str],
    cal_env_mask: np.ndarray,
    reg_l2: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit (w_env, w_gxe) on calibration environments strictly without test leakage."""
    m = len(model_names)
    w_unif = np.full(m, 1.0 / m, dtype=np.float64)
    bounds = [(0.0, 1.0)] * m
    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    # 1. Macro-environment simplex weights minimizing Env mean MSE + L2 toward uniform
    mu_mat = np.column_stack([cal_data["mu_by_env"][name][cal_env_mask] for name in model_names])
    y_env = cal_data["env_y_mean"][cal_env_mask]

    def _env_obj(w: np.ndarray) -> float:
        diff = y_env - mu_mat @ w
        return float(np.mean(diff * diff) + reg_l2 * np.sum((w - w_unif) ** 2))

    res_env = minimize(_env_obj, w_unif, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-8})
    w_env = _simplex_normalize(res_env.x if res_env.success else w_unif)

    # 2. Within-environment GxE simplex weights maximizing mean within-Env Pearson r - L2 toward uniform
    cal_env_ids = np.flatnonzero(cal_env_mask & (cal_data["env_len"] >= 5) & (cal_data["env_yc_ss"] > 1e-12))
    if len(cal_env_ids) == 0:
        return w_env, w_unif

    yc_norms: list[np.ndarray] = []
    delta_mats: list[np.ndarray] = []
    for e_idx in cal_env_ids:
        row_idx = cal_data["env_slices"][e_idx]
        yc = cal_data["env_yc_list"][e_idx]
        yc_c = yc - yc.mean()
        yc_n = yc_c / np.sqrt(np.sum(yc_c * yc_c))
        d_mat = np.column_stack([cal_data["delta_by_row"][name][row_idx] for name in model_names])
        d_mat = d_mat - d_mat.mean(axis=0, keepdims=True)
        yc_norms.append(yc_n)
        delta_mats.append(d_mat)

    def _gxe_mean_r(w: np.ndarray) -> float:
        tot = 0.0
        for yc_n, d_mat in zip(yc_norms, delta_mats):
            comb = d_mat @ w
            denom = float(np.sqrt(np.sum(comb * comb)))
            if denom > 1e-12:
                tot += float(np.dot(yc_n, comb) / denom)
        return tot / len(yc_norms)

    def _gxe_obj(w: np.ndarray) -> float:
        return -_gxe_mean_r(w) + reg_l2 * float(np.sum((w - w_unif) ** 2))

    single_scores = [_gxe_mean_r(np.eye(m)[j]) for j in range(m)]
    best_idx = int(np.argmax(single_scores))
    starts = [w_unif, _simplex_normalize(np.eye(m)[best_idx] * 0.8 + w_unif * 0.2)]

    best_val = 1e18
    w_gxe = w_unif
    for x0 in starts:
        res_g = minimize(_gxe_obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-7})
        if res_g.fun < best_val:
            best_val = float(res_g.fun)
            w_gxe = _simplex_normalize(res_g.x)

    return w_env, w_gxe


def _combine_ortho(data: dict, model_names: list[str], row_mask: np.ndarray, w_env: np.ndarray, w_gxe: np.ndarray) -> np.ndarray:
    mu_mat = np.column_stack([data["mu_by_row"][name][row_mask] for name in model_names])
    d_mat = np.column_stack([data["delta_by_row"][name][row_mask] for name in model_names])
    return (mu_mat @ w_env + d_mat @ w_gxe).astype(np.float32)


def run_fusion_conformal(
    fusion_dir: Path,
    store: G2FDataStore,
    benchmarks: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Run leak-free Split CP and Mondrian Regime CP on key nested_ortho ensembles."""
    rows: list[dict] = []
    for benchmark in benchmarks:
        for ens_name in CONFORMAL_ENSEMBLES:
            oof_p = fusion_dir / benchmark / f"{ens_name}__nested_ortho_oof_preds.parquet"
            if not oof_p.exists():
                continue
            te_oof = pd.read_parquet(oof_p)
            te_oof["Env"] = te_oof["Env"].astype(str)
            te_oof["Hybrid"] = te_oof["Hybrid"].astype(str)
            if "cv_regime" in te_oof.columns:
                te_oof["cv_regime"] = te_oof["cv_regime"].astype(str)

            if benchmark == "prospective_2024":
                cal_p = fusion_dir / "loyo" / f"{ens_name}__nested_ortho_oof_preds.parquet"
                cal_oof = pd.read_parquet(cal_p)
                cal_oof["Env"] = cal_oof["Env"].astype(str)
                cal_oof["cv_regime"] = cal_oof["cv_regime"].astype(str)
                cal_cl, te_cl = fit_assign_climate_clusters(cal_oof, te_oof, store.env_df, n_clusters=3, seed=seed)
                y_cal, yp_cal, reg_cal = cal_oof["Yield_Mg_ha"].to_numpy(), cal_oof["y_pred"].to_numpy(), cal_oof["cv_regime"].to_numpy()
                yp_te, reg_te = te_oof["y_pred"].to_numpy(), te_oof["cv_regime"].to_numpy()
                for alpha in ALPHAS:
                    lo_s, hi_s, _ = split_conformal_intervals(y_cal, yp_cal, yp_te, alpha)
                    lo_m, hi_m = mondrian_regime_conformal_intervals(
                        y_cal, yp_cal, reg_cal, cal_cl, yp_te, reg_te, te_cl, alpha
                    )
                    for uq_name, lo, hi in [("split_cp", lo_s, hi_s), ("mondrian_regime_cp", lo_m, hi_m)]:
                        m = evaluate_intervals(te_oof, lo, hi, alpha=alpha, clusters=te_cl)
                        m.update({"benchmark": benchmark, "model": f"{ens_name}__nested_ortho", "uq_method": uq_name})
                        rows.append(m)
            else:
                df = te_oof.copy()
                if benchmark == "loyo":
                    df["_fk"] = df["Year"].astype(int)
                else:
                    fmap = store.lolo_splits[["Env", "Hybrid", "fold_id"]].drop_duplicates(subset=["Env", "Hybrid"])
                    fmap["Env"] = fmap["Env"].astype(str)
                    fmap["Hybrid"] = fmap["Hybrid"].astype(str)
                    df = df.merge(fmap, on=["Env", "Hybrid"], how="left")
                    df["_fk"] = df["fold_id"].astype(int)

                fold_vals = sorted(df["_fk"].unique().tolist())
                fold_cache = {}
                full_cl = np.empty(len(df), dtype=np.int32)
                for fk in fold_vals:
                    te_m = (df["_fk"] == fk).to_numpy()
                    cl_c, cl_t = fit_assign_climate_clusters(
                        df.loc[~te_m], df.loc[te_m], store.env_df, n_clusters=3, seed=seed + int(fk)
                    )
                    full_cl[te_m] = cl_t
                    fold_cache[fk] = (te_m, cl_c, cl_t)

                y_all = df["Yield_Mg_ha"].to_numpy()
                yp_all = df["y_pred"].to_numpy()
                reg_all = df["cv_regime"].to_numpy()

                for alpha in ALPHAS:
                    n = len(df)
                    lo_s_all, hi_s_all = np.empty(n), np.empty(n)
                    lo_m_all, hi_m_all = np.empty(n), np.empty(n)
                    for fk in fold_vals:
                        te_m, cl_c, cl_t = fold_cache[fk]
                        cal_m = ~te_m
                        lo_s, hi_s, _ = split_conformal_intervals(y_all[cal_m], yp_all[cal_m], yp_all[te_m], alpha)
                        lo_m, hi_m = mondrian_regime_conformal_intervals(
                            y_all[cal_m], yp_all[cal_m], reg_all[cal_m], cl_c, yp_all[te_m], reg_all[te_m], cl_t, alpha
                        )
                        lo_s_all[te_m], hi_s_all[te_m] = lo_s, hi_s
                        lo_m_all[te_m], hi_m_all[te_m] = lo_m, hi_m
                    for uq_name, lo, hi in [("split_cp", lo_s_all, hi_s_all), ("mondrian_regime_cp", lo_m_all, hi_m_all)]:
                        m = evaluate_intervals(df, lo, hi, alpha=alpha, clusters=full_cl)
                        m.update({"benchmark": benchmark, "model": f"{ens_name}__nested_ortho", "uq_method": uq_name})
                        rows.append(m)

    cols = [
        "benchmark",
        "model",
        "uq_method",
        "nominal",
        "picp",
        "coverage_gap",
        "mpiw",
        "winkler_score",
        "cv0_picp",
        "cv00_picp",
        "worst_cluster_picp",
        "worst_env_picp",
        "n_rows",
    ]
    df_out = pd.DataFrame(rows)
    return df_out[[c for c in cols if c in df_out.columns]]


def main() -> int:
    results_root = PROJECT_ROOT / "results"
    fusion_dir = results_root / "fusion"
    fusion_dir.mkdir(parents=True, exist_ok=True)

    store = G2FDataStore.load(PROJECT_ROOT / "data/processed", PROJECT_ROOT / "data/processed/splits")
    benchmarks = ["prospective_2024", "lolo", "loyo"]
    data_by_bench = {b: _load_aligned_benchmark(results_root, b, store) for b in benchmarks}

    summary_rows: list[dict] = []
    weights_record: dict[str, dict] = {}

    for group_name, ens_name, model_list in ENSEMBLE_SPECS:
        weights_record[ens_name] = {"group": group_name, "models": model_list, "by_benchmark": {}}

        for benchmark in benchmarks:
            bdata = data_by_bench[benchmark]
            out_bdir = fusion_dir / benchmark
            out_bdir.mkdir(parents=True, exist_ok=True)
            n_rows = len(bdata["df"])

            # 1. Equal-weight uniform average
            yp_eq = np.mean(np.column_stack([bdata["preds"][m] for m in model_list]), axis=1).astype(np.float32)

            # 2. Leak-free Two-Stage Nested Orthogonal Simplex Stacking
            yp_ortho = np.empty(n_rows, dtype=np.float32)
            fold_w_list: list[dict] = []

            if benchmark == "prospective_2024":
                loyo_data = data_by_bench["loyo"]
                all_env_mask = np.ones(len(loyo_data["env_y_mean"]), dtype=bool)
                w_env, w_gxe = _fit_ortho_simplex_weights(loyo_data, model_list, all_env_mask)
                yp_ortho[:] = _combine_ortho(bdata, model_list, np.ones(n_rows, dtype=bool), w_env, w_gxe)
                fold_w_list.append(
                    {
                        "fold": "2024_cal_on_loyo",
                        "w_env": {m: round(float(v), 4) for m, v in zip(model_list, w_env)},
                        "w_gxe": {m: round(float(v), 4) for m, v in zip(model_list, w_gxe)},
                    }
                )
            else:
                fold_vals = sorted(np.unique(bdata["fold_key"]).tolist())
                for fk in fold_vals:
                    te_row_m = bdata["fold_key"] == fk
                    cal_env_m = bdata["env_fold"] != fk
                    w_env, w_gxe = _fit_ortho_simplex_weights(bdata, model_list, cal_env_m)
                    yp_ortho[te_row_m] = _combine_ortho(bdata, model_list, te_row_m, w_env, w_gxe)
                    fold_w_list.append(
                        {
                            "fold": int(fk),
                            "w_env": {m: round(float(v), 4) for m, v in zip(model_list, w_env)},
                            "w_gxe": {m: round(float(v), 4) for m, v in zip(model_list, w_gxe)},
                        }
                    )

            mean_w_env = {
                m: round(float(np.mean([fw["w_env"][m] for fw in fold_w_list])), 4) for m in model_list
            }
            mean_w_gxe = {
                m: round(float(np.mean([fw["w_gxe"][m] for fw in fold_w_list])), 4) for m in model_list
            }
            weights_record[ens_name]["by_benchmark"][benchmark] = {
                "mean_w_env": mean_w_env,
                "mean_w_gxe": mean_w_gxe,
                "folds": fold_w_list,
            }

            for method_name, yp in [("equal", yp_eq), ("nested_ortho", yp_ortho)]:
                df_eval = bdata["df"].copy()
                df_eval["y_pred"] = yp
                summ, per_env_df = evaluate_predictions(df_eval, min_env_n=5)
                by_reg = summ.get("by_regime", {})
                rec = {
                    "benchmark": benchmark,
                    "group": group_name,
                    "ensemble": ens_name,
                    "fusion_method": method_name,
                    "n_models": len(model_list),
                    "mean_env_r": round(float(summ["mean_env_r"]), 4),
                    "std_env_r": round(float(summ["std_env_r"]), 4),
                    "mean_env_spearman": round(float(summ["mean_env_spearman"]), 4),
                    "mean_env_rmse": round(float(summ["mean_env_rmse"]), 4),
                    "global_r": round(float(summ["global_r"]), 4),
                    "global_rmse": round(float(summ["global_rmse"]), 4),
                    "ndcg_at_10": round(float(summ["mean_ndcg_at_10"]), 4),
                    "top10_hit_rate": round(float(summ["mean_top10_hit_rate"]), 4),
                    "CV0_env_r": round(float(by_reg["CV0_seenG_newE"]["mean_env_r"]), 4),
                    "CV00_env_r": round(float(by_reg["CV00_newG_newE"]["mean_env_r"]), 4),
                }
                summary_rows.append(rec)

                df_eval.to_parquet(out_bdir / f"{ens_name}__{method_name}_oof_preds.parquet", index=False)
                per_env_df.to_csv(out_bdir / f"{ens_name}__{method_name}_per_env_metrics.csv", index=False)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(fusion_dir / "fusion_summary.csv", index=False)
    (fusion_dir / "fusion_summary.json").write_text(
        json.dumps(df_sum.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    (fusion_dir / "fusion_weights.json").write_text(json.dumps(weights_record, indent=2), encoding="utf-8")

    df_conf = run_fusion_conformal(fusion_dir, store, benchmarks=benchmarks, seed=42)
    df_conf.to_csv(fusion_dir / "fusion_conformal_summary.csv", index=False)

    print(f"Saved {len(df_sum)} fusion summary rows and {len(df_conf)} conformal rows.", flush=True)
    for b in benchmarks:
        print(f"\n=== FUSION SUMMARY :: {b} (nested_ortho) ===", flush=True)
        sub = df_sum[(df_sum["benchmark"] == b) & (df_sum["fusion_method"] == "nested_ortho")].sort_values(
            "mean_env_r", ascending=False
        )
        print(
            sub[["group", "ensemble", "mean_env_r", "mean_env_rmse", "ndcg_at_10", "CV0_env_r", "CV00_env_r"]].to_string(
                index=False
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
