"""Automated verification tests for baseline pipeline, leakage safety, metrics, and OOF outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FoldFeatureBuilder, G2FDataStore
from src.metrics import evaluate_predictions

_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = _ROOT / "data/processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
RESULTS_DIR = _ROOT / "results/baselines"

MODELS = ["egblup", "lightgbm", "catboost", "mlp"]
BENCHMARKS = {
    "prospective_2024": 9486,
    "loyo": 107941,
    "lolo": 107941,
}


def test_metrics_exactness_and_regime_breakdown() -> None:
    df = pd.DataFrame(
        {
            "Env": ["E1"] * 6 + ["E2"] * 6,
            "cv_regime": ["CV0_seenG_newE"] * 6 + ["CV00_newG_newE"] * 6,
            "Yield_Mg_ha": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
            "y_pred": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        }
    )
    summary, per_env = evaluate_predictions(df, min_env_n=5)
    assert len(per_env) == 2
    assert abs(summary["mean_env_r"] - 1.0) < 1e-6
    assert abs(summary["global_rmse"]) < 1e-6
    assert abs(summary["mean_top10_hit_rate"] - 1.0) < 1e-6
    assert "by_regime" in summary
    assert set(summary["by_regime"].keys()) == {"CV0_seenG_newE", "CV00_newG_newE"}

    # Constant prediction inside an environment should not produce NaN Pearson r
    df_const = df.copy()
    df_const.loc[df_const["Env"] == "E1", "y_pred"] = 3.5
    sum_const, _ = evaluate_predictions(df_const, min_env_n=5)
    assert np.isfinite(sum_const["mean_env_r"])
    assert sum_const["n_const_envs"] == 1


def test_fold_feature_builder_no_nan_and_no_test_leakage() -> None:
    store = G2FDataStore.load(PROCESSED_DIR, SPLITS_DIR)
    tr_sub = store.pheno_train[store.pheno_train["Year"] <= 2022].head(1000).copy()
    te_sub = store.pheno_test.head(200).copy()

    b1 = FoldFeatureBuilder(n_g_pcs=16, n_ec_pcs=8, gxe_g_pcs=8, gxe_e_pcs=8, seed=42).fit(tr_sub, store)
    X_tab_1, names_1 = b1.transform_tabular(te_sub, store)
    X_eg_1 = b1.transform_egblup(te_sub, store)
    X_g_1, X_e_1 = b1.transform_neural(te_sub, store)

    for arr in (X_tab_1, X_eg_1, X_g_1, X_e_1):
        assert np.isfinite(arr).all()
    assert X_tab_1.shape[1] == len(names_1)

    # Perturb test targets and verify fitted transformer outputs remain bitwise identical
    te_sub_pert = te_sub.copy()
    te_sub_pert["Yield_Mg_ha"] = 999.0
    b2 = FoldFeatureBuilder(n_g_pcs=16, n_ec_pcs=8, gxe_g_pcs=8, gxe_e_pcs=8, seed=42).fit(tr_sub, store)
    X_tab_2, _ = b2.transform_tabular(te_sub_pert, store)
    assert np.allclose(X_tab_1, X_tab_2, atol=1e-7)


def test_all_12_baseline_oof_outputs_valid() -> None:
    summary_csv = RESULTS_DIR / "baseline_summary.csv"
    assert summary_csv.exists(), "Missing baseline_summary.csv"
    summary_df = pd.read_csv(summary_csv)
    assert len(summary_df) == len(BENCHMARKS) * len(MODELS)

    for benchmark, expected_rows in BENCHMARKS.items():
        for model in MODELS:
            oof_path = RESULTS_DIR / benchmark / f"{model}_oof_preds.parquet"
            sum_path = RESULTS_DIR / benchmark / f"{model}_summary.json"
            env_path = RESULTS_DIR / benchmark / f"{model}_per_env_metrics.csv"
            assert oof_path.exists(), f"Missing {oof_path}"
            assert sum_path.exists(), f"Missing {sum_path}"
            assert env_path.exists(), f"Missing {env_path}"

            oof = pd.read_parquet(oof_path)
            assert len(oof) == expected_rows, f"{benchmark}/{model}: {len(oof)} != {expected_rows}"
            assert np.isfinite(oof["y_pred"].to_numpy()).all(), f"{benchmark}/{model} has non-finite preds"

            metrics = json.loads(sum_path.read_text(encoding="utf-8"))
            assert metrics["mean_env_r"] > 0.15, f"{benchmark}/{model} low mean_env_r: {metrics['mean_env_r']}"
            assert metrics["global_r"] > 0.20, f"{benchmark}/{model} low global_r: {metrics['global_r']}"
            assert metrics["global_rmse"] < 3.5, f"{benchmark}/{model} high global_rmse: {metrics['global_rmse']}"
