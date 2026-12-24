"""Two-stage orthogonalized E-GBLUP (Env-mean Ridge + within-Env G + GxE Ridge)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import Ridge

from src.features import FoldFeatureBuilder, G2FDataStore
from src.metrics import evaluate_predictions


def _solve_block_ridge_gram(
    XtX: np.ndarray,
    Xty: np.ndarray,
    penalty_vec: np.ndarray,
) -> np.ndarray:
    p = XtX.shape[0]
    A = XtX.copy()
    A[np.diag_indices(p)] += penalty_vec
    try:
        c, low = cho_factor(A, overwrite_a=True, check_finite=False)
        return cho_solve((c, low), Xty, check_finite=False)
    except np.linalg.LinAlgError:
        A[np.diag_indices(p)] += 1e-4
        return np.linalg.solve(A, Xty)


class EGBLUPModel:
    """Two-stage orthogonalized E-GBLUP:
    Stage 1: Env-level mean Ridge on compact environmental descriptors.
    Stage 2: Within-Env centered Ridge on additive SNP (G) + GxE outer product.
    """

    name = "egblup"

    def __init__(
        self,
        alpha_e_grid: list[float] | None = None,
        alpha_g_grid: list[float] | None = None,
        alpha_ge_grid: list[float] | None = None,
    ) -> None:
        self.alpha_e_grid = [float(a) for a in (alpha_e_grid or [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0])]
        self.alpha_g_grid = [float(a) for a in (alpha_g_grid or [0.1, 0.5, 1.0, 5.0, 20.0, 100.0])]
        self.alpha_ge_grid = [float(a) for a in (alpha_ge_grid or [10.0, 100.0, 1000.0, 10000.0, 100000.0])]

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        # --- Stage 1: Environment main effect ---
        uniq_e_tr = sorted(train_df["Env"].astype(str).unique().tolist())
        uniq_e_te = sorted(test_df["Env"].astype(str).unique().tolist())
        X_e_tr, _, _ = builder._transform_unique_envs(uniq_e_tr, store)
        X_e_te, _, _ = builder._transform_unique_envs(uniq_e_te, store)

        env_means = train_df.groupby("Env")["Yield_Mg_ha"].mean()
        y_e_tr = np.array([float(env_means[e]) for e in uniq_e_tr], dtype=np.float64)

        iv_envs = set(train_df.loc[inner_val_mask, "Env"].astype(str).unique().tolist())
        iv_e_mask = np.array([e in iv_envs for e in uniq_e_tr], dtype=bool)

        best_ae = self.alpha_e_grid[0]
        best_e_rmse = float("inf")
        for ae in self.alpha_e_grid:
            m_e_cv = Ridge(alpha=ae)
            m_e_cv.fit(X_e_tr[~iv_e_mask], y_e_tr[~iv_e_mask])
            pred_e_iv = m_e_cv.predict(X_e_tr[iv_e_mask])
            rmse_e = float(np.sqrt(np.mean((y_e_tr[iv_e_mask] - pred_e_iv) ** 2)))
            if rmse_e < best_e_rmse:
                best_e_rmse = rmse_e
                best_ae = float(ae)

        m_e_full = Ridge(alpha=best_ae)
        m_e_full.fit(X_e_tr, y_e_tr)
        mu_te_map = dict(zip(uniq_e_te, m_e_full.predict(X_e_te)))
        mu_te = test_df["Env"].astype(str).map(mu_te_map).to_numpy(dtype=np.float64)

        # --- Stage 2: Within-environment centered G + GxE Ridge ---
        X_tr_all = builder.transform_egblup(train_df, store)
        p_g, p_e, p_ge = builder.egblup_block_dims_
        idx_gge = np.r_[0:p_g, (p_g + p_e) : (p_g + p_e + p_ge)]
        X_tr_gge = X_tr_all[:, idx_gge].astype(np.float64, copy=False)
        X_te_gge = builder.transform_egblup(test_df, store)[:, idx_gge].astype(np.float64, copy=False)

        y_c = (train_df["Yield_Mg_ha"] - train_df["Env"].map(env_means)).to_numpy(dtype=np.float64)

        itr_mask = ~inner_val_mask
        X_itr = X_tr_gge[itr_mask]
        y_itr = y_c[itr_mask]
        X_ival = X_tr_gge[inner_val_mask]
        ival_df = train_df.loc[inner_val_mask, ["Env"]].copy()
        ival_df["y_c"] = y_c[inner_val_mask]

        XtX_itr = X_itr.T @ X_itr
        Xty_itr = X_itr.T @ y_itr

        best_ag = self.alpha_g_grid[0]
        best_age = self.alpha_ge_grid[0]
        best_score = (-1e9, -1e9)

        for ag in self.alpha_g_grid:
            for age in self.alpha_ge_grid:
                pen = np.concatenate(
                    [
                        np.full(p_g, ag, dtype=np.float64),
                        np.full(p_ge, age, dtype=np.float64),
                    ]
                )
                w = _solve_block_ridge_gram(XtX_itr, Xty_itr, pen)
                ival_df["y_pred"] = X_ival @ w
                summary, _ = evaluate_predictions(ival_df, y_true_col="y_c", min_env_n=5)
                mean_r = summary["mean_env_r"]
                mean_rmse = summary["mean_env_rmse"]
                if np.isnan(mean_r):
                    mean_r = -1e9
                if np.isnan(mean_rmse):
                    mean_rmse = 1e9
                score = (float(mean_r), -float(mean_rmse))
                if score > best_score:
                    best_score = score
                    best_ag = float(ag)
                    best_age = float(age)

        best_pen = np.concatenate(
            [
                np.full(p_g, best_ag, dtype=np.float64),
                np.full(p_ge, best_age, dtype=np.float64),
            ]
        )
        w_full = _solve_block_ridge_gram(X_tr_gge.T @ X_tr_gge, X_tr_gge.T @ y_c, best_pen)
        y_pred = mu_te + X_te_gge @ w_full

        info = {
            "best_alpha_e": best_ae,
            "best_alpha_g": best_ag,
            "best_alpha_ge": best_age,
            "ival_env_rmse": round(best_e_rmse, 4),
            "ival_mean_env_r": round(best_score[0], 4),
            "n_features": int(X_tr_gge.shape[1]),
            "block_dims": [int(p_g), int(p_e), int(p_ge)],
        }
        return y_pred.astype(np.float32), info
