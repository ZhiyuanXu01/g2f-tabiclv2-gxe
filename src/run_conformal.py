"""Run leak-free Conformal Uncertainty Quantification across all G2F models and benchmarks."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.conformal import (
    adaptive_conformal_intervals,
    evaluate_intervals,
    fit_assign_climate_clusters,
    mondrian_regime_conformal_intervals,
    split_conformal_intervals,
)
from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.run_baselines import get_folds

ALPHAS = [0.20, 0.10, 0.05]


def _discover_models(baselines_dir: Path, tabfm_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for root in (baselines_dir, tabfm_dir):
        if not root.exists():
            continue
        p2024 = root / "prospective_2024"
        if not p2024.exists():
            continue
        for f in sorted(p2024.glob("*_oof_preds.parquet")):
            model_name = f.name.replace("_oof_preds.parquet", "")
            found.append((model_name, root))
    return found


def _load_oof(root: Path, benchmark: str, model_name: str) -> pd.DataFrame | None:
    p = root / benchmark / f"{model_name}_oof_preds.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df["Env"] = df["Env"].astype(str)
    df["Hybrid"] = df["Hybrid"].astype(str)
    if "cv_regime" in df.columns:
        df["cv_regime"] = df["cv_regime"].astype(str)
    return df


def run_quantile_lgbm_benchmark(
    benchmark: str,
    store: G2FDataStore,
    alphas: list[float],
    seed: int = 42,
) -> list[dict]:
    """Native pinball-loss LightGBM quantile baseline (uncalibrated ML interval)."""
    folds = get_folds(benchmark, store)
    rows_out: list[dict] = []

    for alpha in alphas:
        q_lo = float(alpha) / 2.0
        q_hi = 1.0 - q_lo
        oof_parts: list[pd.DataFrame] = []

        for fold_idx, (_, tr_df, te_df) in enumerate(folds):
            tr_df = tr_df.reset_index(drop=True)
            te_df = te_df.reset_index(drop=True)
            builder = FoldFeatureBuilder(n_g_pcs=48, n_ec_pcs=24, gxe_g_pcs=16, gxe_e_pcs=16, seed=seed + fold_idx).fit(
                tr_df, store
            )
            X_tr, _ = builder.transform_tabular(tr_df, store)
            X_te, _ = builder.transform_tabular(te_df, store)
            y_tr = tr_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

            iv_mask = make_inner_val_mask(tr_df, val_frac=0.15, seed=seed + fold_idx)
            itr_mask = ~iv_mask

            preds = {}
            for tag, q_val in [("lo", q_lo), ("hi", q_hi)]:
                m = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q_val,
                    n_estimators=1200,
                    learning_rate=0.04,
                    num_leaves=63,
                    min_child_samples=50,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    n_jobs=-1,
                    random_state=seed + fold_idx,
                    verbose=-1,
                )
                m.fit(
                    X_tr[itr_mask],
                    y_tr[itr_mask],
                    eval_set=[(X_tr[iv_mask], y_tr[iv_mask])],
                    callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
                )
                best_iter = max(50, int(m.best_iteration_ or 600))
                m_full = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q_val,
                    n_estimators=best_iter,
                    learning_rate=0.04,
                    num_leaves=63,
                    min_child_samples=50,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    n_jobs=-1,
                    random_state=seed + fold_idx,
                    verbose=-1,
                )
                m_full.fit(X_tr, y_tr)
                preds[tag] = m_full.predict(X_te)

            lo = np.minimum(preds["lo"], preds["hi"])
            hi = np.maximum(preds["lo"], preds["hi"])
            part = te_df[["Env", "Hybrid", "cv_regime", "Yield_Mg_ha"]].copy()
            part["lower"] = lo.astype(np.float32)
            part["upper"] = hi.astype(np.float32)
            oof_parts.append(part)

        full_df = pd.concat(oof_parts, ignore_index=True)
        _, clusters = fit_assign_climate_clusters(store.pheno_train, full_df, store.env_df, n_clusters=3, seed=seed)
        metrics = evaluate_intervals(
            full_df,
            full_df["lower"].to_numpy(),
            full_df["upper"].to_numpy(),
            alpha=alpha,
            clusters=clusters,
        )
        metrics.update({"benchmark": benchmark, "model": "quantile_lgbm", "uq_method": "quantile_lgbm"})
        rows_out.append(metrics)

    return rows_out


def _build_compact_features(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    store: G2FDataStore,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    b = FoldFeatureBuilder(n_g_pcs=24, n_ec_pcs=12, gxe_g_pcs=8, gxe_e_pcs=8, seed=seed).fit(cal_df, store)
    X_cal, _ = b.transform_tabular(cal_df, store)
    X_te, _ = b.transform_tabular(test_df, store)
    return X_cal, X_te


def evaluate_conformal_for_model(
    model_name: str,
    model_root: Path,
    benchmark: str,
    store: G2FDataStore,
    alphas: list[float],
    intervals_dir: Path,
    seed: int = 42,
) -> list[dict]:
    te_oof = _load_oof(model_root, benchmark, model_name)
    if te_oof is None:
        return []

    results: list[dict] = []

    if benchmark == "prospective_2024":
        cal_oof = _load_oof(model_root, "loyo", model_name)
        if cal_oof is None:
            return []
        X_cal, X_te = _build_compact_features(cal_oof, te_oof, store, seed=seed)
        cal_clusters, te_clusters = fit_assign_climate_clusters(cal_oof, te_oof, store.env_df, n_clusters=3, seed=seed)

        for alpha in alphas:
            lo_s, hi_s, _ = split_conformal_intervals(
                cal_oof["Yield_Mg_ha"].to_numpy(), cal_oof["y_pred"].to_numpy(), te_oof["y_pred"].to_numpy(), alpha
            )
            lo_a, hi_a, _ = adaptive_conformal_intervals(
                cal_oof["Yield_Mg_ha"].to_numpy(), cal_oof["y_pred"].to_numpy(), X_cal, te_oof["y_pred"].to_numpy(), X_te, alpha
            )
            lo_m, hi_m = mondrian_regime_conformal_intervals(
                cal_oof["Yield_Mg_ha"].to_numpy(),
                cal_oof["y_pred"].to_numpy(),
                cal_oof["cv_regime"].to_numpy(),
                cal_clusters,
                te_oof["y_pred"].to_numpy(),
                te_oof["cv_regime"].to_numpy(),
                te_clusters,
                alpha,
            )

            for uq_name, lo, hi in [
                ("split_cp", lo_s, hi_s),
                ("adaptive_cp", lo_a, hi_a),
                ("mondrian_regime_cp", lo_m, hi_m),
            ]:
                m = evaluate_intervals(te_oof, lo, hi, alpha=alpha, clusters=te_clusters)
                m.update({"benchmark": benchmark, "model": model_name, "uq_method": uq_name})
                results.append(m)

            if abs(alpha - 0.10) < 1e-6:
                save_df = te_oof[["Env", "Hybrid", "Year", "cv_regime", "Yield_Mg_ha", "y_pred"]].copy()
                save_df["climate_cluster"] = te_clusters
                save_df["split_lo"], save_df["split_hi"] = lo_s.astype(np.float32), hi_s.astype(np.float32)
                save_df["adaptive_lo"], save_df["adaptive_hi"] = lo_a.astype(np.float32), hi_a.astype(np.float32)
                save_df["mondrian_lo"], save_df["mondrian_hi"] = lo_m.astype(np.float32), hi_m.astype(np.float32)
                save_df.to_parquet(intervals_dir / f"{benchmark}_{model_name}_q90.parquet", index=False)

    elif benchmark in ("loyo", "lolo"):
        df = te_oof.copy()
        if benchmark == "loyo":
            df["_fold_key"] = df["Year"].astype(int)
        else:
            fold_map = store.lolo_splits[["Env", "Hybrid", "fold_id"]].drop_duplicates(subset=["Env", "Hybrid"])
            df = df.merge(fold_map, on=["Env", "Hybrid"], how="left")
            df["_fold_key"] = df["fold_id"].astype(int)

        fold_vals = sorted(df["_fold_key"].unique().tolist())

        # Precompute leak-free per-fold features & climate clusters once across all alphas
        fold_cache = {}
        full_clusters = np.empty(len(df), dtype=np.int32)
        for fk in fold_vals:
            te_m = (df["_fold_key"] == fk).to_numpy()
            cal_sub = df.loc[~te_m]
            te_sub = df.loc[te_m]
            X_cal_f, X_te_f = _build_compact_features(cal_sub, te_sub, store, seed=seed + int(fk))
            cl_cal_f, cl_te_f = fit_assign_climate_clusters(cal_sub, te_sub, store.env_df, n_clusters=3, seed=seed + int(fk))
            full_clusters[te_m] = cl_te_f
            fold_cache[fk] = (te_m, X_cal_f, X_te_f, cl_cal_f, cl_te_f)

        for alpha in alphas:
            n = len(df)
            lo_s_all, hi_s_all = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
            lo_a_all, hi_a_all = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
            lo_m_all, hi_m_all = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)

            y_true_all = df["Yield_Mg_ha"].to_numpy()
            y_pred_all = df["y_pred"].to_numpy()
            reg_all = df["cv_regime"].to_numpy()

            for fk in fold_vals:
                te_m, X_cal_f, X_te_f, cl_cal_f, cl_te_f = fold_cache[fk]
                cal_m = ~te_m
                lo_s, hi_s, _ = split_conformal_intervals(y_true_all[cal_m], y_pred_all[cal_m], y_pred_all[te_m], alpha)
                lo_a, hi_a, _ = adaptive_conformal_intervals(
                    y_true_all[cal_m], y_pred_all[cal_m], X_cal_f, y_pred_all[te_m], X_te_f, alpha
                )
                lo_m, hi_m = mondrian_regime_conformal_intervals(
                    y_true_all[cal_m],
                    y_pred_all[cal_m],
                    reg_all[cal_m],
                    cl_cal_f,
                    y_pred_all[te_m],
                    reg_all[te_m],
                    cl_te_f,
                    alpha,
                )
                lo_s_all[te_m], hi_s_all[te_m] = lo_s, hi_s
                lo_a_all[te_m], hi_a_all[te_m] = lo_a, hi_a
                lo_m_all[te_m], hi_m_all[te_m] = lo_m, hi_m

            for uq_name, lo, hi in [
                ("split_cp", lo_s_all, hi_s_all),
                ("adaptive_cp", lo_a_all, hi_a_all),
                ("mondrian_regime_cp", lo_m_all, hi_m_all),
            ]:
                m = evaluate_intervals(df, lo, hi, alpha=alpha, clusters=full_clusters)
                m.update({"benchmark": benchmark, "model": model_name, "uq_method": uq_name})
                results.append(m)

            if abs(alpha - 0.10) < 1e-6:
                save_df = df[["Env", "Hybrid", "Year", "cv_regime", "Yield_Mg_ha", "y_pred"]].copy()
                save_df["climate_cluster"] = full_clusters
                save_df["split_lo"], save_df["split_hi"] = lo_s_all.astype(np.float32), hi_s_all.astype(np.float32)
                save_df["adaptive_lo"], save_df["adaptive_hi"] = lo_a_all.astype(np.float32), hi_a_all.astype(np.float32)
                save_df["mondrian_lo"], save_df["mondrian_hi"] = lo_m_all.astype(np.float32), hi_m_all.astype(np.float32)
                save_df.to_parquet(intervals_dir / f"{benchmark}_{model_name}_q90.parquet", index=False)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Conformal UQ evaluation across G2F models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/tabfm_config.yaml",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["prospective_2024", "loyo", "lolo"],
    )
    parser.add_argument("--skip-quantile-lgbm", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    baselines_dir = Path(cfg["paths"]["baselines_dir"])
    tabfm_dir = Path(cfg["paths"]["results_dir"])
    conformal_dir = Path(cfg["paths"]["conformal_dir"])
    intervals_dir = conformal_dir / "intervals"
    conformal_dir.mkdir(parents=True, exist_ok=True)
    intervals_dir.mkdir(parents=True, exist_ok=True)

    store = G2FDataStore.load(cfg["paths"]["processed_dir"], cfg["paths"]["splits_dir"])
    models = _discover_models(baselines_dir, tabfm_dir)
    print(f"Discovered {len(models)} models for conformal evaluation: {[m[0] for m in models]}", flush=True)

    all_rows: list[dict] = []
    t0 = time.perf_counter()

    for benchmark in args.benchmarks:
        if not args.skip_quantile_lgbm:
            print(f"\n=== [{benchmark}] Running quantile_lgbm UQ baseline ===", flush=True)
            all_rows.extend(run_quantile_lgbm_benchmark(benchmark, store, ALPHAS, seed=seed))

        for model_name, model_root in models:
            print(f"=== [{benchmark}] Evaluating conformal UQ for {model_name} ===", flush=True)
            all_rows.extend(
                evaluate_conformal_for_model(
                    model_name, model_root, benchmark, store, ALPHAS, intervals_dir, seed=seed
                )
            )

    summary_df = pd.DataFrame(all_rows)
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
    summary_df = summary_df[[c for c in cols if c in summary_df.columns]]
    summary_df.to_csv(conformal_dir / "conformal_summary.csv", index=False)
    (conformal_dir / "conformal_summary.json").write_text(
        json.dumps(summary_df.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    print(f"\nCompleted Conformal UQ in {time.perf_counter() - t0:.1f}s.", flush=True)
    print(summary_df[summary_df["nominal"] == 0.9].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
