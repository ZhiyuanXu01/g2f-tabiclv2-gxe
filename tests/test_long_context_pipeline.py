"""Local dry-run and automated verification tests for Long-Context TabICLv2 + Colab bundle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.conformal_long import (
    cqr_intervals,
    evaluate_long_conformal_for_model,
    mondrian_cqr_intervals,
    var_normalized_conformal_intervals,
)
from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.models.multimodal_encoder import DailyWeatherTensorBuilder, MultimodalGxENet
from src.models.tabicl_long import (
    TabICLFullRawModel,
    TabICLMultimodalOrthoModel,
    TabICLTwoStageOrthoModel,
    quantile_col_names,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data/processed"
SPLITS_DIR = PROCESSED_DIR / "splits"


def test_daily_weather_tensor_builder_and_multimodal_net() -> None:
    wx = DailyWeatherTensorBuilder(PROCESSED_DIR / "weather_daily_clean.parquet", seq_len=128)
    store = G2FDataStore.load(PROCESSED_DIR, SPLITS_DIR)

    tr_envs = sorted(store.pheno_train["Env"].unique().tolist())[:20]
    te_envs = ["TXH2_2015"] + sorted(store.pheno_test["Env"].unique().tolist())[:4]

    wx.fit(tr_envs)
    tr_t = wx.transform(tr_envs)
    te_t = wx.transform(te_envs)

    assert tr_t.shape == (len(tr_envs), 11, 128)
    assert te_t.shape == (len(te_envs), 11, 128)
    assert np.isfinite(tr_t).all()
    assert np.isfinite(te_t).all()
    assert np.allclose(te_t[0], 0.0)  # TXH2_2015 has no weather -> safe zeros

    net = MultimodalGxENet(g_dim=65, e_static_dim=126, wx_channels=11)
    xg = torch.randn(16, 65)
    xes = torch.randn(16, 126)
    xwx = torch.from_numpy(tr_t[:16])
    z = net.encode(xg, xes, xwx)
    y = net(xg, xes, xwx)
    assert z.shape == (16, 192)
    assert y.shape == (16,)
    assert torch.isfinite(z).all() and torch.isfinite(y).all()


def test_long_context_models_and_conformal_dry_run(tmp_path: Path) -> None:
    cfg = yaml.safe_load((ROOT / "configs/long_context_config.yaml").read_text(encoding="utf-8"))
    cfg["tabicl_long"]["n_estimators"] = 1
    cfg["tabicl_long"]["stage1_env_n_estimators"] = 1
    cfg["tabicl_long"]["use_amp"] = False
    cfg["multimodal_encoder"]["max_epochs"] = 2

    store = G2FDataStore.load(PROCESSED_DIR, SPLITS_DIR)
    wx = DailyWeatherTensorBuilder(PROCESSED_DIR / "weather_daily_clean.parquet", seq_len=128)

    # Tiny stratified subset across 6 training Envs (2022-2023) & 2 test Envs (2024)
    tr_sub = (
        store.pheno_train[store.pheno_train["Year"] >= 2022]
        .groupby("Env", group_keys=False)
        .head(45)
        .head(300)
        .reset_index(drop=True)
    )
    te_sub = (
        store.pheno_test.groupby("Env", group_keys=False)
        .head(35)
        .head(80)
        .reset_index(drop=True)
    )
    te_sub = te_sub.merge(
        store.prosp_2024_tags[["Env", "Hybrid", "cv_regime"]], on=["Env", "Hybrid"], how="left"
    )
    tr_sub["cv_regime"] = "CV0_seenG_newE"

    builder = FoldFeatureBuilder(n_g_pcs=32, n_ec_pcs=16, gxe_g_pcs=8, gxe_e_pcs=8, seed=42).fit(tr_sub, store)
    iv_mask = make_inner_val_mask(tr_sub, val_frac=0.2, seed=42)

    alphas = [float(a) for a in cfg["tabicl_long"]["quantile_alphas"]]
    q_cols = quantile_col_names(alphas)

    fake_res_dir = tmp_path / "long_res"
    (fake_res_dir / "loyo").mkdir(parents=True)
    (fake_res_dir / "prospective_2024").mkdir(parents=True)

    for cls in (TabICLFullRawModel, TabICLTwoStageOrthoModel, TabICLMultimodalOrthoModel):
        model = cls(cfg, seed=42, max_context=200)
        out = model.fit_predict(tr_sub, te_sub, iv_mask, builder, store, wx_builder=wx)
        assert out["y_pred"].shape == (len(te_sub),)
        assert out["y_var"].shape == (len(te_sub),)
        assert out["quantiles"].shape == (len(te_sub), len(alphas))
        assert np.isfinite(out["y_pred"]).all()
        assert (out["y_var"] > 0).all()
        assert np.all(np.diff(out["quantiles"], axis=1) >= -1e-6)

        if cls is TabICLTwoStageOrthoModel:
            # Verify conformal_long pipeline end-to-end on dry-run parquets
            te_oof = te_sub[["Env", "Hybrid", "Year", "cv_regime", "Yield_Mg_ha"]].copy()
            te_oof["y_pred"] = out["y_pred"]
            te_oof["y_var"] = out["y_var"]
            for j, qc in enumerate(q_cols):
                te_oof[qc] = out["quantiles"][:, j]
            te_oof.to_parquet(fake_res_dir / "prospective_2024" / "tabicl_twostage_ortho_oof_preds.parquet", index=False)

            cal_oof = tr_sub[["Env", "Hybrid", "Year", "cv_regime", "Yield_Mg_ha"]].copy()
            cal_oof["y_pred"] = tr_sub["Yield_Mg_ha"] + np.random.default_rng(0).normal(0, 1.5, len(tr_sub))
            cal_oof["y_var"] = np.full(len(tr_sub), 2.25, dtype=np.float32)
            for j, a in enumerate(alphas):
                z = (a - 0.5) * 4.0
                cal_oof[q_cols[j]] = cal_oof["y_pred"] + z
            cal_oof.to_parquet(fake_res_dir / "loyo" / "tabicl_twostage_ortho_oof_preds.parquet", index=False)

            intervals_dir = fake_res_dir / "intervals"
            intervals_dir.mkdir(parents=True, exist_ok=True)
            rows = evaluate_long_conformal_for_model(
                "tabicl_twostage_ortho", fake_res_dir, "prospective_2024", store, [0.10], intervals_dir
            )
            assert len(rows) == 5
            qdf = pd.read_parquet(intervals_dir / "prospective_2024_tabicl_twostage_ortho_q90.parquet")
            for pfx in ("native", "split", "cqr", "var", "mcqr"):
                assert (qdf[f"{pfx}_lo"] <= qdf[f"{pfx}_hi"] + 1e-5).all()


def test_cqr_var_mondrian_functions() -> None:
    rng = np.random.default_rng(7)
    y = rng.normal(10.0, 2.0, size=200)
    yp = y + rng.normal(0, 1.0, size=200)
    yv = np.full(200, 1.0)
    ql = yp - 1.2
    qh = yp + 1.2
    reg = np.array(["CV0_seenG_newE"] * 120 + ["CV00_newG_newE"] * 80)
    cl = np.array([0, 1] * 100)

    lo1, hi1, _ = cqr_intervals(y[:100], ql[:100], qh[:100], ql[100:], qh[100:], 0.10)
    lo2, hi2, _ = var_normalized_conformal_intervals(y[:100], yp[:100], yv[:100], yp[100:], yv[100:], 0.10)
    lo3, hi3 = mondrian_cqr_intervals(
        y[:100], ql[:100], qh[:100], reg[:100], cl[:100], ql[100:], qh[100:], reg[100:], cl[100:], 0.10
    )
    assert (lo1 <= hi1).all() and (lo2 <= hi2).all() and (lo3 <= hi3).all()


def test_colab_bundle_and_notebook_valid() -> None:
    nb_path = ROOT / "notebooks/g2f_long_context_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 8

    zip_path = ROOT / "colab_bundle.zip"
    assert zip_path.exists()
    assert zip_path.stat().st_size > 1_000_000
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        for req in (
            "configs/long_context_config.yaml",
            "src/run_long_context.py",
            "src/conformal_long.py",
            "src/models/tabicl_long.py",
            "src/models/multimodal_encoder.py",
            "data/processed/phenotypes_train_2014_2023.parquet",
            "data/processed/genotype_qc.npz",
            "data/processed/weather_daily_clean.parquet",
        ):
            assert req in names, f"Missing {req} in colab_bundle.zip"
