"""LightGBM and CatBoost GBDT baseline models with inner-Env early stopping + full refit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor

from src.features import FoldFeatureBuilder, G2FDataStore


def _top_features(names: list[str], importances: np.ndarray, top_k: int = 20) -> list[dict]:
    order = np.argsort(importances)[::-1][:top_k]
    return [{"feature": names[i], "importance": float(importances[i])} for i in order]


class LightGBMModel:
    name = "lightgbm"

    def __init__(self, params: dict, seed: int = 42) -> None:
        self.params = dict(params)
        self.seed = int(seed)

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        X_tr, feat_names = builder.transform_tabular(train_df, store)
        X_te, _ = builder.transform_tabular(test_df, store)
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        itr_mask = ~inner_val_mask
        es_rounds = int(self.params.get("early_stopping_rounds", 80))

        base_kw = {
            "n_estimators": int(self.params.get("n_estimators", 2000)),
            "learning_rate": float(self.params.get("learning_rate", 0.03)),
            "num_leaves": int(self.params.get("num_leaves", 63)),
            "min_child_samples": int(self.params.get("min_child_samples", 50)),
            "subsample": float(self.params.get("subsample", 0.8)),
            "subsample_freq": 1,
            "colsample_bytree": float(self.params.get("colsample_bytree", 0.7)),
            "reg_alpha": float(self.params.get("reg_alpha", 1.0)),
            "reg_lambda": float(self.params.get("reg_lambda", 5.0)),
            "n_jobs": int(self.params.get("n_jobs", -1)),
            "random_state": self.seed,
            "verbose": -1,
        }

        es_model = lgb.LGBMRegressor(**base_kw)
        es_model.fit(
            X_tr[itr_mask],
            y_tr[itr_mask],
            eval_set=[(X_tr[inner_val_mask], y_tr[inner_val_mask])],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(stopping_rounds=es_rounds, verbose=False)],
        )
        best_iter = max(50, int(es_model.best_iteration_ or base_kw["n_estimators"]))

        # Refit on 100% of training fold using best_iter
        refit_kw = dict(base_kw)
        refit_kw["n_estimators"] = best_iter
        full_model = lgb.LGBMRegressor(**refit_kw)
        full_model.fit(X_tr, y_tr)
        y_pred = full_model.predict(X_te)

        info = {
            "best_iteration": best_iter,
            "n_features": int(X_tr.shape[1]),
            "top20_features": _top_features(feat_names, full_model.feature_importances_, top_k=20),
        }
        return np.asarray(y_pred, dtype=np.float32), info


class CatBoostModel:
    name = "catboost"

    def __init__(self, params: dict, seed: int = 42) -> None:
        self.params = dict(params)
        self.seed = int(seed)

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        X_tr, feat_names = builder.transform_tabular(train_df, store)
        X_te, _ = builder.transform_tabular(test_df, store)
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        itr_mask = ~inner_val_mask
        es_rounds = int(self.params.get("early_stopping_rounds", 80))

        base_kw = {
            "iterations": int(self.params.get("iterations", 1500)),
            "learning_rate": float(self.params.get("learning_rate", 0.05)),
            "depth": int(self.params.get("depth", 5)),
            "l2_leaf_reg": float(self.params.get("l2_leaf_reg", 6.0)),
            "rsm": float(self.params.get("rsm", 0.7)),
            "border_count": int(self.params.get("border_count", 128)),
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "thread_count": int(self.params.get("thread_count", -1)),
            "random_seed": self.seed,
            "allow_writing_files": False,
            "verbose": False,
        }

        es_model = CatBoostRegressor(**base_kw)
        es_model.fit(
            X_tr[itr_mask],
            y_tr[itr_mask],
            eval_set=(X_tr[inner_val_mask], y_tr[inner_val_mask]),
            early_stopping_rounds=es_rounds,
            verbose=False,
        )
        best_iter = max(50, int((es_model.get_best_iteration() or 0) + 1))

        refit_kw = dict(base_kw)
        refit_kw["iterations"] = best_iter
        full_model = CatBoostRegressor(**refit_kw)
        full_model.fit(X_tr, y_tr, verbose=False)
        y_pred = full_model.predict(X_te)

        info = {
            "best_iteration": best_iter,
            "n_features": int(X_tr.shape[1]),
            "top20_features": _top_features(
                feat_names, np.asarray(full_model.get_feature_importance(), dtype=np.float64), top_k=20
            ),
        }
        return np.asarray(y_pred, dtype=np.float32), info
