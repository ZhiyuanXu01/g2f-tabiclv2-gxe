"""Uncertainty, reliability, quantile calibration, and Stage 1/Stage 2 diagnostics for Long-Context TabICLv2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from src.metrics import _safe_pearson, evaluate_predictions
from src.models.tabicl_long import quantile_col_names
from src.run_long_context import LONG_MODEL_ORDER

QUANTILE_ALPHAS = [0.025, 0.05, 0.10, 0.50, 0.90, 0.95, 0.975]


def _resolve_path(root: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root / p)


def _safe_spearman_pair(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None]:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None, None
    rho, pval = spearmanr(a, b)
    if not np.isfinite(rho):
        return None, None
    return float(rho), (float(pval) if np.isfinite(pval) else None)


def _compute_decile_bins(abs_err: np.ndarray, err: np.ndarray, pred_sd: np.ndarray) -> list[dict]:
    df_tmp = pd.DataFrame({"abs_err": abs_err, "sq_err": err**2, "pred_sd": pred_sd})
    df_tmp["decile"] = pd.qcut(df_tmp["pred_sd"], q=10, labels=False, duplicates="drop")
    bins: list[dict] = []
    for dec, grp in df_tmp.groupby("decile", sort=True):
        bins.append(
            {
                "decile": int(dec) + 1,
                "n_rows": int(len(grp)),
                "mean_pred_sd": round(float(grp["pred_sd"].mean()), 4),
                "mean_abs_err": round(float(grp["abs_err"].mean()), 4),
                "rmse": round(float(np.sqrt(grp["sq_err"].mean())), 4),
            }
        )
    return bins


def _compute_native_quantiles(df: pd.DataFrame, y_true: np.ndarray) -> tuple[list[dict], dict]:
    q_cols = quantile_col_names(QUANTILE_ALPHAS)
    marginal: list[dict] = []
    for alpha, q_col in zip(QUANTILE_ALPHAS, q_cols):
        if q_col not in df.columns:
            continue
        q_val = df[q_col].to_numpy(dtype=np.float64)
        diff = y_true - q_val
        pinball = np.maximum(alpha * diff, (alpha - 1.0) * diff)
        emp_cdf = float(np.mean(y_true <= q_val))
        marginal.append(
            {
                "alpha": float(alpha),
                "q_col": q_col,
                "empirical_cdf": round(emp_cdf, 4),
                "cdf_gap": round(emp_cdf - float(alpha), 4),
                "mean_pinball_loss": round(float(np.mean(pinball)), 4),
            }
        )

    intervals: dict = {}
    for nominal_pct, lo_a, hi_a in [(80, 0.10, 0.90), (90, 0.05, 0.95), (95, 0.025, 0.975)]:
        lo_c, hi_c = quantile_col_names([lo_a, hi_a])
        if lo_c in df.columns and hi_c in df.columns:
            lo = df[lo_c].to_numpy(dtype=np.float64)
            hi = df[hi_c].to_numpy(dtype=np.float64)
            lo_s, hi_s = np.minimum(lo, hi), np.maximum(lo, hi)
            cov = float(np.mean((y_true >= lo_s) & (y_true <= hi_s)))
            mpiw = float(np.mean(hi_s - lo_s))
            intervals[f"central_{nominal_pct}"] = {
                "nominal": round(nominal_pct / 100.0, 3),
                "picp": round(cov, 4),
                "coverage_gap": round(cov - nominal_pct / 100.0, 4),
                "mpiw": round(mpiw, 4),
            }
    return marginal, intervals


def compute_diagnostics_for_oof(df: pd.DataFrame, benchmark: str, model_name: str) -> tuple[dict, dict]:
    df = df.copy()
    df["Env"] = df["Env"].astype(str)
    y_true = df["Yield_Mg_ha"].to_numpy(dtype=np.float64)
    y_pred = df["y_pred"].to_numpy(dtype=np.float64)
    y_var = np.maximum(df["y_var"].to_numpy(dtype=np.float64), 1e-6)
    pred_sd = np.sqrt(y_var)
    err = y_true - y_pred
    abs_err = np.abs(err)

    rho_all, p_all = _safe_spearman_pair(abs_err, pred_sd)

    within_rhos: list[float] = []
    for _, grp in df.groupby("Env", sort=False):
        if len(grp) < 5:
            continue
        ae_g = np.abs(grp["Yield_Mg_ha"].to_numpy(dtype=np.float64) - grp["y_pred"].to_numpy(dtype=np.float64))
        sd_g = np.sqrt(np.maximum(grp["y_var"].to_numpy(dtype=np.float64), 1e-6))
        r_g, _ = _safe_spearman_pair(ae_g, sd_g)
        if r_g is not None:
            within_rhos.append(r_g)
    within_env_rho = float(np.mean(within_rhos)) if within_rhos else None

    cv0_rho = None
    cv00_rho = None
    if "cv_regime" in df.columns:
        reg_s = df["cv_regime"].astype(str).to_numpy()
        m0 = reg_s == "CV0_seenG_newE"
        m00 = reg_s == "CV00_newG_newE"
        if m0.sum() >= 3:
            cv0_rho, _ = _safe_spearman_pair(abs_err[m0], pred_sd[m0])
        if m00.sum() >= 3:
            cv00_rho, _ = _safe_spearman_pair(abs_err[m00], pred_sd[m00])

    deciles = _compute_decile_bins(abs_err, err, pred_sd)
    q_marginal, q_intervals = _compute_native_quantiles(df, y_true)

    decomp: dict | None = None
    if {"var_env_tabicl", "var_gxe_tabicl", "mu_env_tabicl", "delta_tabicl"}.issubset(df.columns):
        v_env = np.maximum(df["var_env_tabicl"].to_numpy(dtype=np.float64), 0.0)
        v_gxe = np.maximum(df["var_gxe_tabicl"].to_numpy(dtype=np.float64), 0.0)
        share = v_env / np.maximum(v_env + v_gxe, 1e-12)

        def _share_stats(mask: np.ndarray | None = None) -> dict | None:
            vals = share if mask is None else share[mask]
            if len(vals) == 0:
                return None
            return {
                "mean": round(float(np.mean(vals)), 4),
                "median": round(float(np.median(vals)), 4),
                "p25": round(float(np.percentile(vals, 25)), 4),
                "p75": round(float(np.percentile(vals, 75)), 4),
            }

        share_cv0 = None
        share_cv00 = None
        if "cv_regime" in df.columns:
            reg_s = df["cv_regime"].astype(str).to_numpy()
            share_cv0 = _share_stats(reg_s == "CV0_seenG_newE")
            share_cv00 = _share_stats(reg_s == "CV00_newG_newE")

        env_agg = (
            df.groupby("Env", as_index=False)
            .agg(env_true_mean=("Yield_Mg_ha", "mean"), mu_env_pred=("mu_env_tabicl", "mean"))
        )
        yt_e = env_agg["env_true_mean"].to_numpy(dtype=np.float64)
        yp_e = env_agg["mu_env_pred"].to_numpy(dtype=np.float64)
        s1_r, _ = _safe_pearson(yt_e, yp_e)
        s1_rmse = float(np.sqrt(np.mean((yt_e - yp_e) ** 2)))

        s2_sum, _ = evaluate_predictions(df, y_true_col="Yield_Mg_ha", y_pred_col="delta_tabicl", min_env_n=5)
        s2_r = float(s2_sum["mean_env_r"]) if np.isfinite(s2_sum["mean_env_r"]) else None

        decomp = {
            "mean_var_env": round(float(np.mean(v_env)), 4),
            "mean_var_gxe": round(float(np.mean(v_gxe)), 4),
            "env_var_share": _share_stats(),
            "env_var_share_CV0": share_cv0,
            "env_var_share_CV00": share_cv00,
            "stage1_n_envs": int(len(env_agg)),
            "stage1_env_mean_r": round(s1_r, 4),
            "stage1_env_mean_rmse": round(s1_rmse, 4),
            "stage2_within_env_r": round(s2_r, 4) if s2_r is not None else None,
        }

    detail = {
        "benchmark": benchmark,
        "model": model_name,
        "n_rows": int(len(df)),
        "n_envs": int(df["Env"].nunique()),
        "spearman_err_sd": round(rho_all, 4) if rho_all is not None else None,
        "spearman_p": p_all,
        "within_env_spearman_err_sd": round(within_env_rho, 4) if within_env_rho is not None else None,
        "n_envs_within_spearman": int(len(within_rhos)),
        "cv0_spearman_err_sd": round(cv0_rho, 4) if cv0_rho is not None else None,
        "cv00_spearman_err_sd": round(cv00_rho, 4) if cv00_rho is not None else None,
        "decile_reliability": deciles,
        "native_quantiles_marginal": q_marginal,
        "native_quantiles_intervals": q_intervals,
        "two_stage_decomposition": decomp,
    }

    flat = {
        "benchmark": benchmark,
        "model": model_name,
        "n_rows": int(len(df)),
        "spearman_err_sd": detail["spearman_err_sd"],
        "spearman_p": detail["spearman_p"],
        "within_env_spearman_err_sd": detail["within_env_spearman_err_sd"],
        "cv0_spearman_err_sd": detail["cv0_spearman_err_sd"],
        "cv00_spearman_err_sd": detail["cv00_spearman_err_sd"],
        "native_q90_picp": q_intervals.get("central_90", {}).get("picp"),
        "native_q90_mpiw": q_intervals.get("central_90", {}).get("mpiw"),
        "native_q80_picp": q_intervals.get("central_80", {}).get("picp"),
        "native_q95_picp": q_intervals.get("central_95", {}).get("picp"),
        "env_var_share_mean": decomp["env_var_share"]["mean"] if decomp and decomp["env_var_share"] else None,
        "env_var_share_median": decomp["env_var_share"]["median"] if decomp and decomp["env_var_share"] else None,
        "env_var_share_CV0_mean": decomp["env_var_share_CV0"]["mean"] if decomp and decomp["env_var_share_CV0"] else None,
        "env_var_share_CV00_mean": decomp["env_var_share_CV00"]["mean"] if decomp and decomp["env_var_share_CV00"] else None,
        "stage1_env_mean_r": decomp["stage1_env_mean_r"] if decomp else None,
        "stage1_env_mean_rmse": decomp["stage1_env_mean_rmse"] if decomp else None,
        "stage2_within_env_r": decomp["stage2_within_env_r"] if decomp else None,
    }
    return detail, flat


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Long-Context TabICLv2 calibration & decomposition diagnostics.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--benchmarks", nargs="+", default=["prospective_2024", "loyo", "lolo"])
    parser.add_argument("--models", nargs="+", default=LONG_MODEL_ORDER)
    args = parser.parse_args()

    root = args.project_root.resolve()
    cfg_path = args.config if args.config else (root / "configs/long_context_config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    results_dir = _resolve_path(root, cfg["paths"]["results_dir"])

    details: list[dict] = []
    flats: list[dict] = []
    for benchmark in args.benchmarks:
        for model_name in args.models:
            oof_p = results_dir / benchmark / f"{model_name}_oof_preds.parquet"
            if not oof_p.exists():
                continue
            df = pd.read_parquet(oof_p)
            detail, flat = compute_diagnostics_for_oof(df, benchmark, model_name)
            details.append(detail)
            flats.append(flat)

    if not flats:
        print("No OOF parquet files found for diagnostics.", flush=True)
        return 0

    out_json = results_dir / "diagnostics_long_context.json"
    out_csv = results_dir / "diagnostics_long_context_summary.csv"
    out_json.write_text(json.dumps(details, indent=2), encoding="utf-8")
    df_flat = pd.DataFrame(flats)
    df_flat.to_csv(out_csv, index=False)

    print("\n=== Long-Context Diagnostics Summary ===", flush=True)
    print(df_flat.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
