"""Automated verification tests for TabFM retrieval, OOF outputs, and Conformal UQ."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from mapie.regression import SplitConformalRegressor
from sklearn.linear_model import Ridge

from src.conformal import split_conformal_intervals
from src.context_retrieval import MegaEnvDualRetriever, sample_global_context
from src.features import FoldFeatureBuilder, G2FDataStore
from src.models.tabfm import build_compact_tabfm_matrices

_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = _ROOT / "data/processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
TABFM_DIR = _ROOT / "results/tabfm"
BASELINES_DIR = _ROOT / "results/baselines"
CONFORMAL_DIR = _ROOT / "results/conformal"


def test_context_retrieval_deterministic_and_leak_free() -> None:
    store = G2FDataStore.load(PROCESSED_DIR, SPLITS_DIR)
    tr = store.pheno_train[store.pheno_train["Year"] <= 2022].head(3000).reset_index(drop=True)
    te = store.pheno_test.head(300).reset_index(drop=True)

    b = FoldFeatureBuilder(n_g_pcs=16, n_ec_pcs=8, gxe_g_pcs=8, gxe_e_pcs=8, seed=42).fit(tr, store)
    _, _, env_vec, hyb_vec = build_compact_tabfm_matrices(b, tr, te, store, 16, 12, 42)

    g_idx_1 = sample_global_context(tr, max_context=500, seed=42)
    g_idx_2 = sample_global_context(tr, max_context=500, seed=42)
    assert np.array_equal(g_idx_1, g_idx_2)
    assert len(g_idx_1) == 500
    assert (g_idx_1 >= 0).all() and (g_idx_1 < len(tr)).all()

    clusters = MegaEnvDualRetriever.cluster_target_envs(te, env_vec, n_mega_envs=3, seed=42)
    assert len(clusters) >= 1
    first_envs = next(iter(clusters.values()))
    te_sub = te[te["Env"].isin(first_envs)]
    c_idx_1 = MegaEnvDualRetriever.retrieve_context_indices(
        tr, te_sub, env_vec, hyb_vec, max_context=400, top_k_train_envs=10, seed=42
    )
    c_idx_2 = MegaEnvDualRetriever.retrieve_context_indices(
        tr, te_sub, env_vec, hyb_vec, max_context=400, top_k_train_envs=10, seed=42
    )
    assert np.array_equal(c_idx_1, c_idx_2)
    assert len(c_idx_1) == 400
    assert (c_idx_1 >= 0).all() and (c_idx_1 < len(tr)).all()


def test_split_conformal_matches_mapie_on_synthetic() -> None:
    rng = np.random.default_rng(123)
    X_tr = rng.normal(size=(400, 10))
    y_tr = X_tr @ np.arange(1, 11) + rng.normal(scale=1.5, size=400)
    X_cal = rng.normal(size=(300, 10))
    y_cal = X_cal @ np.arange(1, 11) + rng.normal(scale=1.5, size=300)
    X_te = rng.normal(size=(150, 10))

    reg = Ridge(alpha=1.0).fit(X_tr, y_tr)
    lo_ours, hi_ours, _ = split_conformal_intervals(
        y_cal, reg.predict(X_cal), reg.predict(X_te), alpha=0.10
    )

    mapie_reg = SplitConformalRegressor(estimator=reg, confidence_level=0.90, prefit=True)
    mapie_reg.conformalize(X_cal, y_cal)
    y_pred_m, y_int_m = mapie_reg.predict_interval(X_te)
    lo_m = y_int_m[:, 0, 0]
    hi_m = y_int_m[:, 1, 0]

    assert np.allclose(lo_ours, lo_m, atol=1e-3)
    assert np.allclose(hi_ours, hi_m, atol=1e-3)
    assert (lo_ours <= y_pred_m).all() and (y_pred_m <= hi_ours).all()


def test_tabfm_outputs_complete_and_hybrid_beats_lgbm_2024() -> None:
    expected = {
        "prospective_2024": (
            9486,
            [
                "tabicl_global",
                "tabicl_context",
                "tabpfn_context",
                "neural_tabicl",
                "ortho_neural_tabicl",
                "gxe_tabfm_hybrid",
            ],
        ),
        "loyo": (107941, ["tabicl_global", "ortho_neural_tabicl", "gxe_tabfm_hybrid"]),
        "lolo": (107941, ["tabicl_global", "ortho_neural_tabicl", "gxe_tabfm_hybrid"]),
    }

    for bench, (n_rows, models) in expected.items():
        for m in models:
            oof_p = TABFM_DIR / bench / f"{m}_oof_preds.parquet"
            sum_p = TABFM_DIR / bench / f"{m}_summary.json"
            assert oof_p.exists(), f"Missing {oof_p}"
            assert sum_p.exists(), f"Missing {sum_p}"
            df = pd.read_parquet(oof_p)
            assert len(df) == n_rows
            assert np.isfinite(df["y_pred"].to_numpy()).all()

    lgb_2024 = json.loads((BASELINES_DIR / "prospective_2024" / "lightgbm_summary.json").read_text(encoding="utf-8"))
    hyb_2024 = json.loads((TABFM_DIR / "prospective_2024" / "gxe_tabfm_hybrid_summary.json").read_text(encoding="utf-8"))
    assert hyb_2024["mean_env_r"] > lgb_2024["mean_env_r"]
    assert hyb_2024["by_regime"]["CV00_newG_newE"]["mean_env_r"] > lgb_2024["by_regime"]["CV00_newG_newE"]["mean_env_r"]


def test_conformal_outputs_valid_and_calibrated() -> None:
    sum_csv = CONFORMAL_DIR / "conformal_summary.csv"
    assert sum_csv.exists(), f"Missing {sum_csv}"
    cdf = pd.read_csv(sum_csv)
    assert len(cdf) > 0
    assert np.isfinite(cdf["picp"].to_numpy()).all()
    assert np.isfinite(cdf["mpiw"].to_numpy()).all()
    assert (cdf["mpiw"] > 0).all()

    # Check finite-sample calibration on LOYO and LOLO at 90% nominal coverage for split_cp & mondrian_regime_cp
    cp_90 = cdf[
        (cdf["benchmark"].isin(["loyo", "lolo"]))
        & (cdf["nominal"] == 0.90)
        & (cdf["uq_method"].isin(["split_cp", "mondrian_regime_cp"]))
    ]
    assert len(cp_90) > 0
    assert (cp_90["picp"] >= 0.85).all() and (cp_90["picp"] <= 0.95).all()

    # Verify saved q90 interval parquets satisfy lower <= y_pred <= upper
    for q_file in (CONFORMAL_DIR / "intervals").glob("*_q90.parquet"):
        qdf = pd.read_parquet(q_file)
        for prefix in ["split", "adaptive", "mondrian"]:
            assert (qdf[f"{prefix}_lo"] <= qdf["y_pred"] + 1e-4).all()
            assert (qdf["y_pred"] <= qdf[f"{prefix}_hi"] + 1e-4).all()
