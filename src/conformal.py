"""Distribution-free Conformal Uncertainty Quantification (Split, Adaptive, Mondrian, Quantile LGBM)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

STRESS_WEATHER_COLS = [
    "wx_tmean_mean",
    "wx_tmax_max",
    "wx_kdd30_sum",
    "wx_precip_sum",
    "wx_dry_day_frac",
    "wx_vpd_mean",
    "wx_gdd_sum",
]


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile ceil((n+1)*(1-alpha))/n."""
    scores = np.asarray(scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration score array is empty.")
    level = min(1.0, np.ceil((n + 1) * (1.0 - float(alpha))) / n)
    return float(np.quantile(scores, level, method="higher"))


def split_conformal_intervals(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    y_test_pred: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    scores = np.abs(np.asarray(y_cal_true, dtype=np.float64) - np.asarray(y_cal_pred, dtype=np.float64))
    q = finite_sample_conformal_quantile(scores, alpha)
    yp = np.asarray(y_test_pred, dtype=np.float64)
    return yp - q, yp + q, q


def adaptive_conformal_intervals(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    X_cal: np.ndarray,
    y_test_pred: np.ndarray,
    X_test: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Locally weighted Split CP: s_i = |y_i - y_hat_i| / sigma_hat(x_i)."""
    res_cal = np.abs(np.asarray(y_cal_true, dtype=np.float64) - np.asarray(y_cal_pred, dtype=np.float64))
    log_res = np.log(np.maximum(res_cal, 1e-3))

    scaler = StandardScaler()
    X_c_s = scaler.fit_transform(X_cal)
    X_t_s = scaler.transform(X_test)

    scale_model = Ridge(alpha=500.0)
    scale_model.fit(X_c_s, log_res)

    sigma_cal = np.exp(np.clip(scale_model.predict(X_c_s), -3.0, 3.0))
    sigma_test = np.exp(np.clip(scale_model.predict(X_t_s), -3.0, 3.0))

    norm_scores = res_cal / sigma_cal
    q_norm = finite_sample_conformal_quantile(norm_scores, alpha)
    half_width = q_norm * sigma_test
    yp = np.asarray(y_test_pred, dtype=np.float64)
    return yp - half_width, yp + half_width, q_norm


def fit_assign_climate_clusters(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    env_df: pd.DataFrame,
    n_clusters: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster environments strictly using calibration env weather stress features."""
    avail_cols = [c for c in STRESS_WEATHER_COLS if c in env_df.columns]
    env_lookup = env_df.set_index("Env")[avail_cols]

    cal_envs = sorted(cal_df["Env"].astype(str).unique().tolist())
    te_envs = sorted(test_df["Env"].astype(str).unique().tolist())

    X_cal_e = env_lookup.reindex(cal_envs).to_numpy(dtype=np.float64)
    X_te_e = env_lookup.reindex(te_envs).to_numpy(dtype=np.float64)

    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    X_cal_s = scaler.fit_transform(imp.fit_transform(X_cal_e))
    X_te_s = scaler.transform(imp.transform(X_te_e))

    k = min(int(n_clusters), len(cal_envs))
    km = KMeans(n_clusters=k, n_init=10, random_state=int(seed))
    cal_labels = km.fit_predict(X_cal_s)
    te_labels = km.predict(X_te_s)

    cal_map = dict(zip(cal_envs, cal_labels.tolist()))
    te_map = dict(zip(te_envs, te_labels.tolist()))

    return (
        cal_df["Env"].astype(str).map(cal_map).to_numpy(dtype=np.int32),
        test_df["Env"].astype(str).map(te_map).to_numpy(dtype=np.int32),
    )


def mondrian_regime_conformal_intervals(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    cal_regimes: np.ndarray,
    cal_clusters: np.ndarray,
    y_test_pred: np.ndarray,
    test_regimes: np.ndarray,
    test_clusters: np.ndarray,
    alpha: float,
    min_group_size: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Mondrian Split CP grouped by (cv_regime, climate_cluster) with hierarchical backoff."""
    scores = np.abs(np.asarray(y_cal_true, dtype=np.float64) - np.asarray(y_cal_pred, dtype=np.float64))
    global_q = finite_sample_conformal_quantile(scores, alpha)

    regime_q: dict[str, float] = {}
    for reg in np.unique(cal_regimes):
        mask = cal_regimes == reg
        if int(mask.sum()) >= min_group_size:
            regime_q[str(reg)] = finite_sample_conformal_quantile(scores[mask], alpha)
        else:
            regime_q[str(reg)] = global_q

    group_q: dict[tuple[str, int], float] = {}
    for reg in np.unique(cal_regimes):
        for cl in np.unique(cal_clusters):
            mask = (cal_regimes == reg) & (cal_clusters == cl)
            if int(mask.sum()) >= min_group_size:
                group_q[(str(reg), int(cl))] = finite_sample_conformal_quantile(scores[mask], alpha)
            else:
                group_q[(str(reg), int(cl))] = regime_q[str(reg)]

    half_widths = np.array(
        [
            group_q.get((str(r), int(c)), regime_q.get(str(r), global_q))
            for r, c in zip(test_regimes, test_clusters)
        ],
        dtype=np.float64,
    )
    yp = np.asarray(y_test_pred, dtype=np.float64)
    return yp - half_widths, yp + half_widths


def evaluate_intervals(
    df: pd.DataFrame,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
    clusters: np.ndarray | None = None,
) -> dict:
    """Compute PICP, coverage gap, MPIW, Winkler score, CV0/CV00 coverage, and worst-subgroup PICP."""
    y = df["Yield_Mg_ha"].to_numpy(dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)

    covered = (y >= lo) & (y <= hi)
    width = hi - lo
    picp = float(np.mean(covered))
    nominal = 1.0 - float(alpha)
    mpiw = float(np.mean(width))

    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    winkler = float(np.mean(width + (2.0 / float(alpha)) * (below + above)))

    res: dict[str, object] = {
        "nominal": round(nominal, 4),
        "picp": round(picp, 4),
        "coverage_gap": round(abs(picp - nominal), 4),
        "mpiw": round(mpiw, 4),
        "winkler_score": round(winkler, 4),
        "n_rows": int(len(df)),
    }

    if "cv_regime" in df.columns:
        reg_arr = df["cv_regime"].astype(str).to_numpy()
        for reg_name, key in [("CV0_seenG_newE", "cv0_picp"), ("CV00_newG_newE", "cv00_picp")]:
            m = reg_arr == reg_name
            res[key] = round(float(np.mean(covered[m])), 4) if m.any() else None

    if clusters is not None:
        cl_picps = [
            float(np.mean(covered[clusters == cl]))
            for cl in np.unique(clusters)
            if (clusters == cl).any()
        ]
        res["worst_cluster_picp"] = round(min(cl_picps), 4) if cl_picps else None

    env_picps = []
    for _, grp in df.assign(_cov=covered).groupby("Env"):
        if len(grp) >= 5:
            env_picps.append(float(grp["_cov"].mean()))
    res["worst_env_picp"] = round(min(env_picps), 4) if env_picps else None
    return res
