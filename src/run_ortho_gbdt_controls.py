"""Orthogonalized Two-Stage GBDT controls (ortho_lgbm, ortho_lgbm_s1tabicl, ortho_mm_lgbm) + Conformal UQ."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("MIOPEN_LOG_LEVEL", "1")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ""

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.conformal import (
    evaluate_intervals,
    fit_assign_climate_clusters,
    mondrian_regime_conformal_intervals,
    split_conformal_intervals,
)
from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.metrics import evaluate_predictions
from src.models.multimodal_encoder import DailyWeatherTensorBuilder, train_multimodal_within_env_encoder
from src.run_baselines import get_folds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALPHAS = [0.20, 0.10, 0.05]
MODELS = ["ortho_lgbm", "ortho_lgbm_s1tabicl", "ortho_mm_lgbm"]


def _fit_ridge_stage1(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    inner_val_mask: np.ndarray,
    builder: FoldFeatureBuilder,
    store: G2FDataStore,
    alpha_e_grid: list[float],
) -> tuple[np.ndarray, float, float]:
    uniq_e_tr = sorted(train_df["Env"].astype(str).unique().tolist())
    uniq_e_te = sorted(test_df["Env"].astype(str).unique().tolist())
    X_e_tr, _, _ = builder._transform_unique_envs(uniq_e_tr, store)
    X_e_te, _, _ = builder._transform_unique_envs(uniq_e_te, store)

    env_means = train_df.groupby("Env")["Yield_Mg_ha"].mean()
    y_e_tr = np.array([float(env_means[e]) for e in uniq_e_tr], dtype=np.float64)

    iv_envs = set(train_df.loc[inner_val_mask, "Env"].astype(str).unique().tolist())
    iv_e_mask = np.array([e in iv_envs for e in uniq_e_tr], dtype=bool)

    best_ae = float(alpha_e_grid[0])
    best_e_rmse = float("inf")
    for ae in alpha_e_grid:
        m_e = Ridge(alpha=float(ae))
        m_e.fit(X_e_tr[~iv_e_mask], y_e_tr[~iv_e_mask])
        pred_iv = m_e.predict(X_e_tr[iv_e_mask])
        rmse_e = float(np.sqrt(np.mean((y_e_tr[iv_e_mask] - pred_iv) ** 2)))
        if rmse_e < best_e_rmse:
            best_e_rmse = rmse_e
            best_ae = float(ae)

    m_full = Ridge(alpha=best_ae)
    m_full.fit(X_e_tr, y_e_tr)
    mu_map = dict(zip(uniq_e_te, m_full.predict(X_e_te).tolist()))
    mu_te = test_df["Env"].astype(str).map(mu_map).to_numpy(dtype=np.float32)
    return mu_te, best_ae, round(best_e_rmse, 4)


def _fit_within_env_lgbm(
    X_tr: np.ndarray,
    y_c: np.ndarray,
    inner_val_mask: np.ndarray,
    X_te: np.ndarray,
    te_envs: np.ndarray,
    lgb_params: dict,
    seed: int,
) -> tuple[np.ndarray, int]:
    itr_mask = ~inner_val_mask
    es_rounds = int(lgb_params.get("early_stopping_rounds", 80))
    base_kw = {
        "n_estimators": int(lgb_params.get("n_estimators", 2000)),
        "learning_rate": float(lgb_params.get("learning_rate", 0.03)),
        "num_leaves": int(lgb_params.get("num_leaves", 63)),
        "min_child_samples": int(lgb_params.get("min_child_samples", 50)),
        "subsample": float(lgb_params.get("subsample", 0.8)),
        "subsample_freq": 1,
        "colsample_bytree": float(lgb_params.get("colsample_bytree", 0.7)),
        "reg_alpha": float(lgb_params.get("reg_alpha", 1.0)),
        "reg_lambda": float(lgb_params.get("reg_lambda", 5.0)),
        "n_jobs": int(lgb_params.get("n_jobs", -1)),
        "random_state": int(seed),
        "verbose": -1,
    }
    es_m = lgb.LGBMRegressor(**base_kw)
    es_m.fit(
        X_tr[itr_mask],
        y_c[itr_mask],
        eval_set=[(X_tr[inner_val_mask], y_c[inner_val_mask])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(stopping_rounds=es_rounds, verbose=False)],
    )
    best_iter = max(50, int(es_m.best_iteration_ or base_kw["n_estimators"]))

    refit_kw = dict(base_kw)
    refit_kw["n_estimators"] = best_iter
    full_m = lgb.LGBMRegressor(**refit_kw)
    full_m.fit(X_tr, y_c)
    delta_raw = np.asarray(full_m.predict(X_te), dtype=np.float32)
    env_offset = pd.Series(delta_raw).groupby(te_envs).transform("mean").to_numpy(dtype=np.float32)
    return (delta_raw - env_offset).astype(np.float32), best_iter


def _load_or_fit_stage2a_mm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    inner_val_mask: np.ndarray,
    builder: FoldFeatureBuilder,
    store: G2FDataStore,
    wx_builder: DailyWeatherTensorBuilder,
    mcfg: dict,
    seed: int,
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, int, float, str]:
    if cache_path.exists():
        dat = np.load(cache_path, allow_pickle=False)
        return (
            dat["z_tr_pca"].astype(np.float32),
            dat["z_te_pca"].astype(np.float32),
            int(dat["best_ep"][0]),
            float(dat["ival_r"][0]),
            str(dat["enc_dev"][0]),
        )

    uniq_e_tr = sorted(train_df["Env"].astype(str).unique().tolist())
    uniq_e_te = sorted(test_df["Env"].astype(str).unique().tolist())
    env_means = train_df.groupby("Env")["Yield_Mg_ha"].mean()
    y_c = (train_df["Yield_Mg_ha"] - train_df["Env"].map(env_means)).to_numpy(dtype=np.float32)
    te_env_s = test_df["Env"].astype(str)

    wx_builder.fit(uniq_e_tr)
    wx_seq_tr_u = wx_builder.transform(uniq_e_tr)
    wx_seq_te_u = wx_builder.transform(uniq_e_te)
    tr_e_map = {e: i for i, e in enumerate(uniq_e_tr)}
    te_e_map = {e: i for i, e in enumerate(uniq_e_te)}
    row_e_tr_idx = np.array([tr_e_map[e] for e in train_df["Env"].astype(str)], dtype=np.int64)
    row_e_te_idx = np.array([te_e_map[e] for e in te_env_s], dtype=np.int64)

    X_g_tr_nn, X_es_tr_nn = builder.transform_neural(train_df, store)
    X_g_te_nn, X_es_te_nn = builder.transform_neural(test_df, store)
    z_tr, z_te, best_ep, ival_r, enc_dev = train_multimodal_within_env_encoder(
        X_g_tr=X_g_tr_nn,
        X_e_static_tr=X_es_tr_nn,
        wx_seq_tr_unique=wx_seq_tr_u,
        row_e_tr_idx=row_e_tr_idx,
        y_c_tr=y_c,
        inner_val_mask=inner_val_mask,
        tr_envs_series=train_df["Env"],
        X_g_te=X_g_te_nn,
        X_e_static_te=X_es_te_nn,
        wx_seq_te_unique=wx_seq_te_u,
        row_e_te_idx=row_e_te_idx,
        mcfg=mcfg,
        seed=seed,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    z_scaler = StandardScaler()
    z_tr_s = z_scaler.fit_transform(z_tr)
    z_te_s = z_scaler.transform(z_te)
    n_z_comp = min(int(mcfg["neural_pca_dims"]), z_tr_s.shape[0] - 1, z_tr_s.shape[1])
    z_pca = PCA(n_components=n_z_comp, random_state=seed)
    z_tr_pca = z_pca.fit_transform(z_tr_s).astype(np.float32)
    z_te_pca = z_pca.transform(z_te_s).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        z_tr_pca=z_tr_pca,
        z_te_pca=z_te_pca,
        best_ep=np.array([best_ep], dtype=np.int64),
        ival_r=np.array([ival_r], dtype=np.float64),
        enc_dev=np.array([enc_dev]),
    )
    return z_tr_pca, z_te_pca, best_ep, ival_r, enc_dev


def _run_conformal_controls(out_dir: Path, store: G2FDataStore, benchmarks: list[str], seed: int = 42) -> pd.DataFrame:
    rows: list[dict] = []
    for b in benchmarks:
        for mname in MODELS:
            te_oof = pd.read_parquet(out_dir / b / f"{mname}_oof_preds.parquet")
            te_oof["Env"] = te_oof["Env"].astype(str)
            te_oof["Hybrid"] = te_oof["Hybrid"].astype(str)
            te_oof["cv_regime"] = te_oof["cv_regime"].astype(str)

            if b == "prospective_2024":
                cal_oof = pd.read_parquet(out_dir / "loyo" / f"{mname}_oof_preds.parquet")
                cal_oof["Env"] = cal_oof["Env"].astype(str)
                cal_oof["cv_regime"] = cal_oof["cv_regime"].astype(str)
                cal_cl, te_cl = fit_assign_climate_clusters(cal_oof, te_oof, store.env_df, n_clusters=3, seed=seed)
                y_c, yp_c, reg_c = cal_oof["Yield_Mg_ha"].to_numpy(), cal_oof["y_pred"].to_numpy(), cal_oof["cv_regime"].to_numpy()
                yp_t, reg_t = te_oof["y_pred"].to_numpy(), te_oof["cv_regime"].to_numpy()
                for alpha in ALPHAS:
                    lo_s, hi_s, _ = split_conformal_intervals(y_c, yp_c, yp_t, alpha)
                    lo_m, hi_m = mondrian_regime_conformal_intervals(y_c, yp_c, reg_c, cal_cl, yp_t, reg_t, te_cl, alpha)
                    for uq_name, lo, hi in [("split_cp", lo_s, hi_s), ("mondrian_regime_cp", lo_m, hi_m)]:
                        m = evaluate_intervals(te_oof, lo, hi, alpha=alpha, clusters=te_cl)
                        m.update({"benchmark": b, "model": mname, "uq_method": uq_name})
                        rows.append(m)
            else:
                df = te_oof.copy()
                if b == "loyo":
                    df["_fk"] = df["Year"].astype(int)
                else:
                    fmap = store.lolo_splits[["Env", "Hybrid", "fold_id"]].drop_duplicates(subset=["Env", "Hybrid"])
                    df = df.merge(fmap, on=["Env", "Hybrid"], how="left")
                    df["_fk"] = df["fold_id"].astype(int)

                fold_vals = sorted(df["_fk"].unique().tolist())
                fold_cache = {}
                full_cl = np.empty(len(df), dtype=np.int32)
                for fk in fold_vals:
                    te_m = (df["_fk"] == fk).to_numpy()
                    cl_c, cl_t = fit_assign_climate_clusters(df.loc[~te_m], df.loc[te_m], store.env_df, n_clusters=3, seed=seed + int(fk))
                    full_cl[te_m] = cl_t
                    fold_cache[fk] = (te_m, cl_c, cl_t)

                y_all, yp_all, reg_all = df["Yield_Mg_ha"].to_numpy(), df["y_pred"].to_numpy(), df["cv_regime"].to_numpy()
                for alpha in ALPHAS:
                    n = len(df)
                    lo_s_all, hi_s_all = np.empty(n), np.empty(n)
                    lo_m_all, hi_m_all = np.empty(n), np.empty(n)
                    for fk in fold_vals:
                        te_m, cl_c, cl_t = fold_cache[fk]
                        cal_m = ~te_m
                        lo_s, hi_s, _ = split_conformal_intervals(y_all[cal_m], yp_all[cal_m], yp_all[te_m], alpha)
                        lo_m, hi_m = mondrian_regime_conformal_intervals(y_all[cal_m], yp_all[cal_m], reg_all[cal_m], cl_c, yp_all[te_m], reg_all[te_m], cl_t, alpha)
                        lo_s_all[te_m], hi_s_all[te_m] = lo_s, hi_s
                        lo_m_all[te_m], hi_m_all[te_m] = lo_m, hi_m
                    for uq_name, lo, hi in [("split_cp", lo_s_all, hi_s_all), ("mondrian_regime_cp", lo_m_all, hi_m_all)]:
                        m = evaluate_intervals(df, lo, hi, alpha=alpha, clusters=full_cl)
                        m.update({"benchmark": b, "model": mname, "uq_method": uq_name})
                        rows.append(m)
    cols = ["benchmark", "model", "uq_method", "nominal", "picp", "coverage_gap", "mpiw", "winkler_score", "cv0_picp", "cv00_picp", "worst_cluster_picp", "worst_env_picp", "n_rows"]
    df_out = pd.DataFrame(rows)
    return df_out[[c for c in cols if c in df_out.columns]]


def main() -> int:
    bcfg = yaml.safe_load((PROJECT_ROOT / "configs/baseline_config.yaml").read_text(encoding="utf-8"))
    lcfg = yaml.safe_load((PROJECT_ROOT / "configs/long_context_rocm_108k.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / "results/ortho_gbdt"
    cache_dir = PROJECT_ROOT / ".fold_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    store = G2FDataStore.load(PROJECT_ROOT / "data/processed", PROJECT_ROOT / "data/processed/splits")
    wx_builder = DailyWeatherTensorBuilder(
        PROJECT_ROOT / "data/processed/weather_daily_clean.parquet",
        seq_len=int(lcfg["features"]["weather_seq_len"]),
    )

    seed = int(bcfg["seed"])
    feat_cfg = bcfg["features"]
    benchmarks = ["prospective_2024", "lolo", "loyo"]
    summary_rows: list[dict] = []

    for benchmark in benchmarks:
        folds = get_folds(benchmark, store)
        ts_oof_p = PROJECT_ROOT / "results/long_context" / benchmark / "tabicl_twostage_ortho_oof_preds.parquet"
        ts_oof = pd.read_parquet(ts_oof_p)[["Env", "Hybrid", "mu_env_tabicl"]].copy()
        ts_oof["Env"] = ts_oof["Env"].astype(str)
        ts_oof["Hybrid"] = ts_oof["Hybrid"].astype(str)

        oof_parts: dict[str, list[pd.DataFrame]] = {m: [] for m in MODELS}
        fold_infos: dict[str, list[dict]] = {m: [] for m in MODELS}
        t_model_sec = {m: 0.0 for m in MODELS}

        for fold_idx, (fold_label, tr_df, te_df) in enumerate(folds):
            tr_df = tr_df.reset_index(drop=True)
            te_df = te_df.reset_index(drop=True)
            eff_seed = seed + fold_idx

            builder = FoldFeatureBuilder(
                n_g_pcs=feat_cfg["n_g_pcs"],
                n_ec_pcs=feat_cfg["n_ec_pcs"],
                gxe_g_pcs=feat_cfg["gxe_g_pcs"],
                gxe_e_pcs=feat_cfg["gxe_e_pcs"],
                seed=eff_seed,
            ).fit(tr_df, store)
            inner_val_mask = make_inner_val_mask(tr_df, val_frac=float(feat_cfg["inner_val_frac"]), seed=eff_seed)

            env_means = tr_df.groupby("Env")["Yield_Mg_ha"].mean()
            y_c = (tr_df["Yield_Mg_ha"] - tr_df["Env"].map(env_means)).to_numpy(dtype=np.float32)
            X_tr_tab, feat_names = builder.transform_tabular(tr_df, store)
            X_te_tab, _ = builder.transform_tabular(te_df, store)
            te_envs = te_df["Env"].astype(str).to_numpy()

            # Stage 1 Ridge
            t0 = time.perf_counter()
            mu_ridge, best_ae, ival_e_rmse = _fit_ridge_stage1(
                tr_df, te_df, inner_val_mask, builder, store, bcfg["egblup"]["alpha_e_grid"]
            )
            t_s1_ridge = time.perf_counter() - t0

            # Stage 1 TabICL (precomputed fold-aligned)
            te_keys = te_df[["Env", "Hybrid"]].copy()
            te_keys["Env"] = te_keys["Env"].astype(str)
            te_keys["Hybrid"] = te_keys["Hybrid"].astype(str)
            mu_tabicl = te_keys.merge(ts_oof, on=["Env", "Hybrid"], how="left")["mu_env_tabicl"].to_numpy(dtype=np.float32)
            assert np.isfinite(mu_tabicl).all(), f"NaN in mu_env_tabicl merge on {benchmark} {fold_label}"

            # Stage 2 Tabular LightGBM on y_c
            t1 = time.perf_counter()
            delta_tab, best_iter_tab = _fit_within_env_lgbm(
                X_tr_tab, y_c, inner_val_mask, X_te_tab, te_envs, bcfg["lightgbm"], seed=eff_seed
            )
            t_s2_tab = time.perf_counter() - t1

            # Stage 2A Multimodal encoder + Stage 2B Multimodal LightGBM
            t2 = time.perf_counter()
            z_tr_pca, z_te_pca, best_ep, ival_r, enc_dev = _load_or_fit_stage2a_mm(
                tr_df,
                te_df,
                inner_val_mask,
                builder,
                store,
                wx_builder,
                lcfg["multimodal_encoder"],
                seed=eff_seed,
                cache_path=cache_dir / f"stage2a_{benchmark}_{fold_label}_seed{eff_seed}.npz",
            )
            X_tr_fused = np.hstack([z_tr_pca, X_tr_tab]).astype(np.float32, copy=False)
            X_te_fused = np.hstack([z_te_pca, X_te_tab]).astype(np.float32, copy=False)
            delta_mm, best_iter_mm = _fit_within_env_lgbm(
                X_tr_fused, y_c, inner_val_mask, X_te_fused, te_envs, bcfg["lightgbm"], seed=eff_seed
            )
            t_s2_mm = time.perf_counter() - t2

            keep_cols = ["Env", "Hybrid", "Year", "Location", "cv_regime", "Yield_Mg_ha"]
            base_out = te_df[[c for c in keep_cols if c in te_df.columns]].copy()

            fold_preds = {
                "ortho_lgbm": (mu_ridge + delta_tab).astype(np.float32),
                "ortho_lgbm_s1tabicl": (mu_tabicl + delta_tab).astype(np.float32),
                "ortho_mm_lgbm": (mu_tabicl + delta_mm).astype(np.float32),
            }
            fold_secs = {
                "ortho_lgbm": t_s1_ridge + t_s2_tab,
                "ortho_lgbm_s1tabicl": t_s2_tab,
                "ortho_mm_lgbm": t_s2_mm,
            }
            meta = {
                "ortho_lgbm": {"fold": fold_label, "best_alpha_e": best_ae, "ival_env_rmse": ival_e_rmse, "best_iteration": best_iter_tab, "n_features": int(len(feat_names))},
                "ortho_lgbm_s1tabicl": {"fold": fold_label, "best_iteration": best_iter_tab, "n_features": int(len(feat_names))},
                "ortho_mm_lgbm": {"fold": fold_label, "encoder_device": enc_dev, "best_encoder_epoch": int(best_ep), "ival_within_env_r": round(ival_r, 4), "best_iteration": best_iter_mm, "n_features": int(X_tr_fused.shape[1])},
            }
            for mname in MODELS:
                df_f = base_out.copy()
                df_f["y_pred"] = fold_preds[mname]
                df_f["delta_lgbm"] = delta_mm if mname == "ortho_mm_lgbm" else delta_tab
                oof_parts[mname].append(df_f)
                t_model_sec[mname] += fold_secs[mname]
                fi = meta[mname]
                fi["fit_sec"] = round(fold_secs[mname], 2)
                fold_infos[mname].append(fi)
            print(f"  [{benchmark}] {fold_label}: ortho_lgbm={fold_secs['ortho_lgbm']:.1f}s, mm_lgbm={t_s2_mm:.1f}s (enc={enc_dev})", flush=True)

        b_out = out_dir / benchmark
        b_out.mkdir(parents=True, exist_ok=True)
        for mname in MODELS:
            oof_df = pd.concat(oof_parts[mname], ignore_index=True)
            summ, per_env = evaluate_predictions(oof_df, min_env_n=5)
            summ["benchmark"] = benchmark
            summ["model"] = mname
            summ["fit_time_sec"] = round(t_model_sec[mname], 2)
            summ["fold_details"] = fold_infos[mname]
            oof_df.to_parquet(b_out / f"{mname}_oof_preds.parquet", index=False)
            per_env.to_csv(b_out / f"{mname}_per_env_metrics.csv", index=False)
            (b_out / f"{mname}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")

            by_reg = summ.get("by_regime", {})
            summary_rows.append(
                {
                    "benchmark": benchmark,
                    "model": mname,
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
                    "fit_time_sec": round(t_model_sec[mname], 2),
                }
            )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "ortho_gbdt_summary.csv", index=False)
    (out_dir / "ortho_gbdt_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    df_conf = _run_conformal_controls(out_dir, store, benchmarks=benchmarks, seed=seed)
    df_conf.to_csv(out_dir / "ortho_gbdt_conformal_summary.csv", index=False)

    print("\n=== Orthogonalized GBDT Controls Summary ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
