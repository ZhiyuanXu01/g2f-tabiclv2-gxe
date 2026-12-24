"""Foundation-Model Conformal Uncertainty Quantification (Native Quantiles, CQR, Var-CP, Mondrian-CQR)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.conformal import (
    evaluate_intervals,
    finite_sample_conformal_quantile,
    fit_assign_climate_clusters,
    split_conformal_intervals,
)
from src.features import G2FDataStore
from src.models.tabicl_long import quantile_col_names
from src.run_long_context import LONG_MODEL_ORDER

ALPHAS = [0.20, 0.10, 0.05]


def _resolve_path(root: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root / p)


def _mirror_file(src_path: Path, project_root: Path, mirror_root: Path | None) -> None:
    if mirror_root is None or not src_path.exists():
        return
    rel = src_path.relative_to(project_root)
    dst = mirror_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst)


def cqr_intervals(
    y_cal_true: np.ndarray,
    q_lo_cal: np.ndarray,
    q_hi_cal: np.ndarray,
    q_lo_te: np.ndarray,
    q_hi_te: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Romano et al. (2019) Conformalized Quantile Regression."""
    y_c = np.asarray(y_cal_true, dtype=np.float64)
    ql_c = np.asarray(q_lo_cal, dtype=np.float64)
    qh_c = np.asarray(q_hi_cal, dtype=np.float64)
    scores = np.maximum(ql_c - y_c, y_c - qh_c)
    q_corr = finite_sample_conformal_quantile(scores, alpha)
    lo = np.asarray(q_lo_te, dtype=np.float64) - q_corr
    hi = np.asarray(q_hi_te, dtype=np.float64) + q_corr
    return np.minimum(lo, hi), np.maximum(lo, hi), q_corr


def var_normalized_conformal_intervals(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    y_cal_var: np.ndarray,
    y_te_pred: np.ndarray,
    y_te_var: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """TabICLv2 native predictive-variance normalized Split CP."""
    sig_c = np.sqrt(np.maximum(np.asarray(y_cal_var, dtype=np.float64), 1e-6))
    sig_t = np.sqrt(np.maximum(np.asarray(y_te_var, dtype=np.float64), 1e-6))
    scores = np.abs(np.asarray(y_cal_true, dtype=np.float64) - np.asarray(y_cal_pred, dtype=np.float64)) / sig_c
    q_norm = finite_sample_conformal_quantile(scores, alpha)
    yp = np.asarray(y_te_pred, dtype=np.float64)
    return yp - q_norm * sig_t, yp + q_norm * sig_t, q_norm


def mondrian_cqr_intervals(
    y_cal_true: np.ndarray,
    q_lo_cal: np.ndarray,
    q_hi_cal: np.ndarray,
    cal_regimes: np.ndarray,
    cal_clusters: np.ndarray,
    q_lo_te: np.ndarray,
    q_hi_te: np.ndarray,
    te_regimes: np.ndarray,
    te_clusters: np.ndarray,
    alpha: float,
    min_group_size: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Mondrian CQR grouped by (cv_regime, climate_cluster) with hierarchical backoff."""
    y_c = np.asarray(y_cal_true, dtype=np.float64)
    scores = np.maximum(np.asarray(q_lo_cal, dtype=np.float64) - y_c, y_c - np.asarray(q_hi_cal, dtype=np.float64))
    global_q = finite_sample_conformal_quantile(scores, alpha)

    regime_q: dict[str, float] = {}
    for reg in np.unique(cal_regimes):
        m = cal_regimes == reg
        regime_q[str(reg)] = (
            finite_sample_conformal_quantile(scores[m], alpha) if int(m.sum()) >= min_group_size else global_q
        )

    group_q: dict[tuple[str, int], float] = {}
    for reg in np.unique(cal_regimes):
        for cl in np.unique(cal_clusters):
            m = (cal_regimes == reg) & (cal_clusters == cl)
            group_q[(str(reg), int(cl))] = (
                finite_sample_conformal_quantile(scores[m], alpha)
                if int(m.sum()) >= min_group_size
                else regime_q[str(reg)]
            )

    corrs = np.array(
        [group_q.get((str(r), int(c)), regime_q.get(str(r), global_q)) for r, c in zip(te_regimes, te_clusters)],
        dtype=np.float64,
    )
    lo = np.asarray(q_lo_te, dtype=np.float64) - corrs
    hi = np.asarray(q_hi_te, dtype=np.float64) + corrs
    return np.minimum(lo, hi), np.maximum(lo, hi)


def _q_cols_for_alpha(alpha: float) -> tuple[str, str]:
    lo_a = float(alpha) / 2.0
    hi_a = 1.0 - lo_a
    lo_c, hi_c = quantile_col_names([lo_a, hi_a])
    return lo_c, hi_c


def _load_long_oof(results_dir: Path, benchmark: str, model_name: str) -> pd.DataFrame | None:
    p = results_dir / benchmark / f"{model_name}_oof_preds.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df["Env"] = df["Env"].astype(str)
    df["Hybrid"] = df["Hybrid"].astype(str)
    if "cv_regime" in df.columns:
        df["cv_regime"] = df["cv_regime"].astype(str)
    return df


def evaluate_long_conformal_for_model(
    model_name: str,
    results_dir: Path,
    benchmark: str,
    store: G2FDataStore,
    alphas: list[float],
    intervals_dir: Path,
    seed: int = 42,
) -> list[dict]:
    te_oof = _load_long_oof(results_dir, benchmark, model_name)
    if te_oof is None:
        return []

    rows_out: list[dict] = []

    if benchmark == "prospective_2024":
        cal_oof = _load_long_oof(results_dir, "loyo", model_name)
        if cal_oof is None:
            return []
        cal_clusters, te_clusters = fit_assign_climate_clusters(
            cal_oof, te_oof, store.env_df, n_clusters=3, seed=seed
        )
        y_cal = cal_oof["Yield_Mg_ha"].to_numpy()
        yp_cal = cal_oof["y_pred"].to_numpy()
        yv_cal = cal_oof["y_var"].to_numpy()
        reg_cal = cal_oof["cv_regime"].to_numpy()

        yp_te = te_oof["y_pred"].to_numpy()
        yv_te = te_oof["y_var"].to_numpy()
        reg_te = te_oof["cv_regime"].to_numpy()

        for alpha in alphas:
            lo_col, hi_col = _q_cols_for_alpha(alpha)
            q_lo_cal, q_hi_cal = cal_oof[lo_col].to_numpy(), cal_oof[hi_col].to_numpy()
            q_lo_te, q_hi_te = te_oof[lo_col].to_numpy(), te_oof[hi_col].to_numpy()

            lo_nat, hi_nat = np.minimum(q_lo_te, q_hi_te), np.maximum(q_lo_te, q_hi_te)
            lo_sp, hi_sp, _ = split_conformal_intervals(y_cal, yp_cal, yp_te, alpha)
            lo_cqr, hi_cqr, _ = cqr_intervals(y_cal, q_lo_cal, q_hi_cal, q_lo_te, q_hi_te, alpha)
            lo_var, hi_var, _ = var_normalized_conformal_intervals(
                y_cal, yp_cal, yv_cal, yp_te, yv_te, alpha
            )
            lo_mcqr, hi_mcqr = mondrian_cqr_intervals(
                y_cal, q_lo_cal, q_hi_cal, reg_cal, cal_clusters, q_lo_te, q_hi_te, reg_te, te_clusters, alpha
            )

            for uq_name, lo, hi in [
                ("tabicl_native_q", lo_nat, hi_nat),
                ("split_cp", lo_sp, hi_sp),
                ("tabicl_cqr", lo_cqr, hi_cqr),
                ("tabicl_var_cp", lo_var, hi_var),
                ("tabicl_mondrian_cqr", lo_mcqr, hi_mcqr),
            ]:
                m = evaluate_intervals(te_oof, lo, hi, alpha=alpha, clusters=te_clusters)
                m.update({"benchmark": benchmark, "model": model_name, "uq_method": uq_name})
                rows_out.append(m)

            if abs(alpha - 0.10) < 1e-6:
                sv = te_oof[["Env", "Hybrid", "Year", "cv_regime", "Yield_Mg_ha", "y_pred", "y_var"]].copy()
                sv["climate_cluster"] = te_clusters
                sv["native_lo"], sv["native_hi"] = lo_nat.astype(np.float32), hi_nat.astype(np.float32)
                sv["split_lo"], sv["split_hi"] = lo_sp.astype(np.float32), hi_sp.astype(np.float32)
                sv["cqr_lo"], sv["cqr_hi"] = lo_cqr.astype(np.float32), hi_cqr.astype(np.float32)
                sv["var_lo"], sv["var_hi"] = lo_var.astype(np.float32), hi_var.astype(np.float32)
                sv["mcqr_lo"], sv["mcqr_hi"] = lo_mcqr.astype(np.float32), hi_mcqr.astype(np.float32)
                sv.to_parquet(intervals_dir / f"{benchmark}_{model_name}_q90.parquet", index=False)

    elif benchmark in ("loyo", "lolo"):
        df = te_oof.copy()
        if benchmark == "loyo":
            df["_fold_key"] = df["Year"].astype(int)
        else:
            fold_map = store.lolo_splits[["Env", "Hybrid", "fold_id"]].drop_duplicates(subset=["Env", "Hybrid"])
            df = df.merge(fold_map, on=["Env", "Hybrid"], how="left")
            df["_fold_key"] = df["fold_id"].astype(int)

        fold_vals = sorted(df["_fold_key"].unique().tolist())
        fold_cache = {}
        full_clusters = np.empty(len(df), dtype=np.int32)
        for fk in fold_vals:
            te_m = (df["_fold_key"] == fk).to_numpy()
            cl_cal_f, cl_te_f = fit_assign_climate_clusters(
                df.loc[~te_m], df.loc[te_m], store.env_df, n_clusters=3, seed=seed + int(fk)
            )
            full_clusters[te_m] = cl_te_f
            fold_cache[fk] = (te_m, cl_cal_f, cl_te_f)

        y_all = df["Yield_Mg_ha"].to_numpy()
        yp_all = df["y_pred"].to_numpy()
        yv_all = df["y_var"].to_numpy()
        reg_all = df["cv_regime"].to_numpy()

        for alpha in alphas:
            lo_col, hi_col = _q_cols_for_alpha(alpha)
            q_lo_all, q_hi_all = df[lo_col].to_numpy(), df[hi_col].to_numpy()
            n = len(df)
            lo_nat_all, hi_nat_all = np.minimum(q_lo_all, q_hi_all), np.maximum(q_lo_all, q_hi_all)
            lo_sp_all, hi_sp_all = np.empty(n), np.empty(n)
            lo_cqr_all, hi_cqr_all = np.empty(n), np.empty(n)
            lo_var_all, hi_var_all = np.empty(n), np.empty(n)
            lo_mcqr_all, hi_mcqr_all = np.empty(n), np.empty(n)

            for fk in fold_vals:
                te_m, cl_cal_f, cl_te_f = fold_cache[fk]
                cal_m = ~te_m
                lo_sp, hi_sp, _ = split_conformal_intervals(y_all[cal_m], yp_all[cal_m], yp_all[te_m], alpha)
                lo_cqr, hi_cqr, _ = cqr_intervals(
                    y_all[cal_m], q_lo_all[cal_m], q_hi_all[cal_m], q_lo_all[te_m], q_hi_all[te_m], alpha
                )
                lo_var, hi_var, _ = var_normalized_conformal_intervals(
                    y_all[cal_m], yp_all[cal_m], yv_all[cal_m], yp_all[te_m], yv_all[te_m], alpha
                )
                lo_mcqr, hi_mcqr = mondrian_cqr_intervals(
                    y_all[cal_m],
                    q_lo_all[cal_m],
                    q_hi_all[cal_m],
                    reg_all[cal_m],
                    cl_cal_f,
                    q_lo_all[te_m],
                    q_hi_all[te_m],
                    reg_all[te_m],
                    cl_te_f,
                    alpha,
                )
                lo_sp_all[te_m], hi_sp_all[te_m] = lo_sp, hi_sp
                lo_cqr_all[te_m], hi_cqr_all[te_m] = lo_cqr, hi_cqr
                lo_var_all[te_m], hi_var_all[te_m] = lo_var, hi_var
                lo_mcqr_all[te_m], hi_mcqr_all[te_m] = lo_mcqr, hi_mcqr

            for uq_name, lo, hi in [
                ("tabicl_native_q", lo_nat_all, hi_nat_all),
                ("split_cp", lo_sp_all, hi_sp_all),
                ("tabicl_cqr", lo_cqr_all, hi_cqr_all),
                ("tabicl_var_cp", lo_var_all, hi_var_all),
                ("tabicl_mondrian_cqr", lo_mcqr_all, hi_mcqr_all),
            ]:
                m = evaluate_intervals(df, lo, hi, alpha=alpha, clusters=full_clusters)
                m.update({"benchmark": benchmark, "model": model_name, "uq_method": uq_name})
                rows_out.append(m)

            if abs(alpha - 0.10) < 1e-6:
                sv = df[["Env", "Hybrid", "Year", "cv_regime", "Yield_Mg_ha", "y_pred", "y_var"]].copy()
                sv["climate_cluster"] = full_clusters
                sv["native_lo"], sv["native_hi"] = lo_nat_all.astype(np.float32), hi_nat_all.astype(np.float32)
                sv["split_lo"], sv["split_hi"] = lo_sp_all.astype(np.float32), hi_sp_all.astype(np.float32)
                sv["cqr_lo"], sv["cqr_hi"] = lo_cqr_all.astype(np.float32), hi_cqr_all.astype(np.float32)
                sv["var_lo"], sv["var_hi"] = lo_var_all.astype(np.float32), hi_var_all.astype(np.float32)
                sv["mcqr_lo"], sv["mcqr_hi"] = lo_mcqr_all.astype(np.float32), hi_mcqr_all.astype(np.float32)
                sv.to_parquet(intervals_dir / f"{benchmark}_{model_name}_q90.parquet", index=False)

    return rows_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Foundation-Model Conformal UQ calibration.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--mirror-root", type=Path, default=None)
    parser.add_argument("--benchmarks", nargs="+", default=["prospective_2024", "loyo", "lolo"])
    parser.add_argument("--models", nargs="+", default=LONG_MODEL_ORDER)
    args = parser.parse_args()

    root = args.project_root.resolve()
    cfg_path = args.config if args.config else (root / "configs/long_context_config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])

    processed_dir = _resolve_path(root, cfg["paths"]["processed_dir"])
    splits_dir = _resolve_path(root, cfg["paths"]["splits_dir"])
    results_dir = _resolve_path(root, cfg["paths"]["results_dir"])
    intervals_dir = results_dir / "conformal_long_intervals"
    intervals_dir.mkdir(parents=True, exist_ok=True)

    store = G2FDataStore.load(processed_dir, splits_dir)

    all_rows: list[dict] = []
    for benchmark in args.benchmarks:
        for model_name in args.models:
            rows = evaluate_long_conformal_for_model(
                model_name, results_dir, benchmark, store, ALPHAS, intervals_dir, seed=seed
            )
            all_rows.extend(rows)

    if not all_rows:
        print("No long-context OOF files found to conformalize.", flush=True)
        return 0

    df = pd.DataFrame(all_rows)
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
    df = df[[c for c in cols if c in df.columns]]

    out_csv = results_dir / "conformal_long_summary.csv"
    out_json = results_dir / "conformal_long_summary.json"
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(df.to_dict(orient="records"), indent=2), encoding="utf-8")
    _mirror_file(out_csv, root, args.mirror_root)
    _mirror_file(out_json, root, args.mirror_root)

    print("\n=== Long-Context TabICLv2 Conformal UQ (90% Nominal) ===", flush=True)
    print(df[df["nominal"] == 0.9].to_string(index=False), flush=True)

    # Side-by-side comparison with quantile_lgbm if present
    base_conf = _resolve_path(root, cfg["paths"]["conformal_baselines_dir"]) / "conformal_summary.csv"
    if base_conf.exists():
        bdf = pd.read_csv(base_conf)
        ql = bdf[(bdf["model"] == "quantile_lgbm") & (bdf["nominal"] == 0.9)]
        if len(ql) > 0:
            print("\n=== Uncalibrated Quantile-LGBM Reference (90% Nominal) ===", flush=True)
            print(ql[[c for c in cols if c in ql.columns]].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
