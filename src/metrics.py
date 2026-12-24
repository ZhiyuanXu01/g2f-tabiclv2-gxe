"""Unified G2F evaluation metrics (per-environment, ranking, global, and CV0/CV00 breakdown)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, ndcg_score, r2_score, root_mean_squared_error


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, bool]:
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0, True
    r, _ = pearsonr(y_true, y_pred)
    return (0.0, True) if not np.isfinite(r) else (float(r), False)


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    r, _ = spearmanr(y_true, y_pred)
    return 0.0 if not np.isfinite(r) else float(r)


def _env_ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 10) -> float:
    if len(y_true) < 2:
        return float("nan")
    rel = y_true - np.min(y_true) + 1e-6
    return float(ndcg_score(rel.reshape(1, -1), y_pred.reshape(1, -1), k=min(k, len(y_true))))


def _top10_hit_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = len(y_true)
    k = max(1, int(np.ceil(0.10 * n)))
    top_true = set(np.argsort(y_true)[-k:].tolist())
    top_pred = set(np.argsort(y_pred)[-k:].tolist())
    return float(len(top_true & top_pred) / k)


def _compute_group_metrics(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    min_env_n: int,
) -> tuple[dict, pd.DataFrame]:
    y_true_all = df[y_true_col].to_numpy(dtype=np.float64)
    y_pred_all = df[y_pred_col].to_numpy(dtype=np.float64)

    global_r, _ = _safe_pearson(y_true_all, y_pred_all)
    global_rmse = float(root_mean_squared_error(y_true_all, y_pred_all))
    global_mae = float(mean_absolute_error(y_true_all, y_pred_all))
    global_r2 = float(r2_score(y_true_all, y_pred_all)) if np.std(y_true_all) > 1e-12 else 0.0

    env_rows: list[dict] = []
    n_const_envs = 0
    for env, grp in df.groupby("Env", sort=True):
        if len(grp) < min_env_n:
            continue
        yt = grp[y_true_col].to_numpy(dtype=np.float64)
        yp = grp[y_pred_col].to_numpy(dtype=np.float64)
        pr, is_const = _safe_pearson(yt, yp)
        if is_const:
            n_const_envs += 1
        sr = _safe_spearman(yt, yp)
        rmse = float(root_mean_squared_error(yt, yp))
        mae = float(mean_absolute_error(yt, yp))
        ndcg10 = _env_ndcg_at_k(yt, yp, k=10)
        hit10 = _top10_hit_rate(yt, yp)
        env_rows.append(
            {
                "Env": str(env),
                "n": int(len(grp)),
                "pearson_r": pr,
                "spearman_r": sr,
                "rmse": rmse,
                "mae": mae,
                "ndcg_at_10": ndcg10,
                "top10_hit_rate": hit10,
            }
        )

    per_env_df = pd.DataFrame(env_rows)
    if len(per_env_df) > 0:
        summary = {
            "mean_env_r": float(per_env_df["pearson_r"].mean()),
            "std_env_r": float(per_env_df["pearson_r"].std(ddof=1)) if len(per_env_df) > 1 else 0.0,
            "median_env_r": float(per_env_df["pearson_r"].median()),
            "mean_env_spearman": float(per_env_df["spearman_r"].mean()),
            "mean_env_rmse": float(per_env_df["rmse"].mean()),
            "std_env_rmse": float(per_env_df["rmse"].std(ddof=1)) if len(per_env_df) > 1 else 0.0,
            "mean_ndcg_at_10": float(per_env_df["ndcg_at_10"].mean()),
            "mean_top10_hit_rate": float(per_env_df["top10_hit_rate"].mean()),
            "n_envs_eval": int(len(per_env_df)),
            "n_const_envs": int(n_const_envs),
        }
    else:
        summary = {
            "mean_env_r": float("nan"),
            "std_env_r": float("nan"),
            "median_env_r": float("nan"),
            "mean_env_spearman": float("nan"),
            "mean_env_rmse": float("nan"),
            "std_env_rmse": float("nan"),
            "mean_ndcg_at_10": float("nan"),
            "mean_top10_hit_rate": float("nan"),
            "n_envs_eval": 0,
            "n_const_envs": 0,
        }

    summary.update(
        {
            "global_r": global_r,
            "global_rmse": global_rmse,
            "global_mae": global_mae,
            "global_r2": global_r2,
            "n_rows": int(len(df)),
            "n_envs": int(df["Env"].nunique()),
        }
    )
    return summary, per_env_df


def evaluate_predictions(
    df: pd.DataFrame,
    y_true_col: str = "Yield_Mg_ha",
    y_pred_col: str = "y_pred",
    min_env_n: int = 5,
) -> tuple[dict, pd.DataFrame]:
    """Compute overall, per-environment, and (when available) CV0/CV00 breakdown metrics."""
    summary, per_env_df = _compute_group_metrics(df, y_true_col, y_pred_col, min_env_n=min_env_n)

    if "cv_regime" in df.columns:
        by_regime: dict[str, dict] = {}
        for regime, sub in df.groupby("cv_regime", sort=True):
            if len(sub) == 0:
                continue
            reg_sum, _ = _compute_group_metrics(sub, y_true_col, y_pred_col, min_env_n=min_env_n)
            by_regime[str(regime)] = reg_sum
        summary["by_regime"] = by_regime

    return summary, per_env_df
