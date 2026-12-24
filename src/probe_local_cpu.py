"""Local Windows CPU ceiling probe for TabICLv2 (25K / 50K / 108K) and MultimodalGxENet."""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".hf_cache"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(__file__).resolve().parents[1] / ".hf_cache/hub"))
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".hf_cache/tabpfn"))

import numpy as np
import psutil
import yaml
from tabicl import TabICLRegressor

from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.models.multimodal_encoder import (
    DailyWeatherTensorBuilder,
    train_multimodal_within_env_encoder,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFLOAD_DIR = PROJECT_ROOT / ".tabicl_offload"
OUT_PATH = PROJECT_ROOT / "results/long_context/local_cpu_probe.json"


def _probe_tabicl_cpu(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_ctx: int,
    seed: int = 42,
) -> dict:
    proc = psutil.Process()
    idx = np.linspace(0, len(X_tr) - 1, min(n_ctx, len(X_tr)), dtype=np.int64)
    avail_before_gb = round(psutil.virtual_memory().available / (1024**3), 2)
    t0 = time.perf_counter()
    try:
        reg = TabICLRegressor(
            n_estimators=1,
            batch_size=1,
            kv_cache=False,
            use_amp=False,
            offload_mode="auto",
            disk_offload_dir=str(OFFLOAD_DIR),
            inference_config={
                "COL_CONFIG": {
                    "max_pinned_memory_mb": 0.0,
                    "disk_offload_dir": str(OFFLOAD_DIR),
                }
            },
            device="cpu",
            random_state=seed,
            verbose=False,
        )
        reg.fit(X_tr[idx], y_tr[idx])
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        out = reg.predict(
            X_te,
            output_type=["mean", "variance", "quantiles"],
            alphas=[0.05, 0.5, 0.95],
        )
        t_pred = time.perf_counter() - t1
        total_sec = t_fit + t_pred
        finite = bool(
            np.isfinite(out["mean"]).all()
            and np.isfinite(out["variance"]).all()
            and np.isfinite(out["quantiles"]).all()
        )
        rss_gb = round(proc.memory_info().rss / (1024**3), 2)
        del reg, out
        gc.collect()
        return {
            "n_ctx": int(len(idx)),
            "n_estimators": 1,
            "n_test": int(len(X_te)),
            "status": "ok",
            "fit_sec": round(t_fit, 2),
            "pred_sec": round(t_pred, 2),
            "total_sec_1est": round(total_sec, 2),
            "est_8est_fold_min": round((total_sec * 8.0) / 60.0, 2),
            "rss_gb": rss_gb,
            "sys_avail_before_gb": avail_before_gb,
            "finite": finite,
        }
    except Exception as exc:
        gc.collect()
        return {
            "n_ctx": int(len(idx)),
            "n_estimators": 1,
            "n_test": int(len(X_te)),
            "status": "oom_or_error",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "rss_gb": round(proc.memory_info().rss / (1024**3), 2),
            "sys_avail_before_gb": avail_before_gb,
            "error": repr(exc),
        }


def _probe_multimodal_encoder_cpu(
    cfg: dict,
    store: G2FDataStore,
    builder: FoldFeatureBuilder,
    tr,
    te,
) -> dict:
    seed = int(cfg["seed"])
    mcfg = cfg["multimodal_encoder"]
    wx_builder = DailyWeatherTensorBuilder(
        PROJECT_ROOT / "data/processed/weather_daily_clean.parquet",
        seq_len=int(cfg["features"]["weather_seq_len"]),
    )
    uniq_e_tr = sorted(tr["Env"].astype(str).unique().tolist())
    uniq_e_te = sorted(te["Env"].astype(str).unique().tolist())
    wx_builder.fit(uniq_e_tr)
    wx_seq_tr_u = wx_builder.transform(uniq_e_tr)
    wx_seq_te_u = wx_builder.transform(uniq_e_te)

    tr_e_map = {e: i for i, e in enumerate(uniq_e_tr)}
    te_e_map = {e: i for i, e in enumerate(uniq_e_te)}
    row_e_tr_idx = np.array([tr_e_map[e] for e in tr["Env"].astype(str)], dtype=np.int64)
    row_e_te_idx = np.array([te_e_map[e] for e in te["Env"].astype(str)], dtype=np.int64)

    env_means = tr.groupby("Env")["Yield_Mg_ha"].mean()
    y_c = (tr["Yield_Mg_ha"] - tr["Env"].map(env_means)).to_numpy(dtype=np.float32)
    inner_val_mask = make_inner_val_mask(
        tr, val_frac=float(cfg["features"]["inner_val_frac"]), seed=seed
    )
    X_g_tr_nn, X_es_tr_nn = builder.transform_neural(tr, store)
    X_g_te_nn, X_es_te_nn = builder.transform_neural(te, store)

    t0 = time.perf_counter()
    z_tr, z_te, best_ep, ival_r, enc_dev = train_multimodal_within_env_encoder(
        X_g_tr=X_g_tr_nn,
        X_e_static_tr=X_es_tr_nn,
        wx_seq_tr_unique=wx_seq_tr_u,
        row_e_tr_idx=row_e_tr_idx,
        y_c_tr=y_c,
        inner_val_mask=inner_val_mask,
        tr_envs_series=tr["Env"],
        X_g_te=X_g_te_nn,
        X_e_static_te=X_es_te_nn,
        wx_seq_te_unique=wx_seq_te_u,
        row_e_te_idx=row_e_te_idx,
        mcfg=mcfg,
        seed=seed,
    )
    sec = round(time.perf_counter() - t0, 2)
    return {
        "encoder_cpu_sec": sec,
        "best_epoch": int(best_ep),
        "ival_within_env_r": round(float(ival_r), 4),
        "device": enc_dev,
        "z_tr_shape": list(z_tr.shape),
        "z_te_shape": list(z_te.shape),
    }


def main() -> int:
    OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/long_context_config.yaml").read_text(encoding="utf-8"))
    store = G2FDataStore.load(PROJECT_ROOT / "data/processed", PROJECT_ROOT / "data/processed/splits")
    tr = store.pheno_train.reset_index(drop=True)
    te = store.prosp_2024_tags.reset_index(drop=True)
    builder = FoldFeatureBuilder(
        n_g_pcs=cfg["features"]["n_g_pcs"],
        n_ec_pcs=cfg["features"]["n_ec_pcs"],
        gxe_g_pcs=16,
        gxe_e_pcs=16,
        seed=int(cfg["seed"]),
    ).fit(tr, store)
    X_tr, _ = builder.transform_tabular(tr, store)
    X_te, _ = builder.transform_tabular(te, store)
    y_tr = tr["Yield_Mg_ha"].to_numpy(dtype=np.float32)

    results: dict = {
        "cpu_count": os.cpu_count(),
        "sys_total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "sys_avail_ram_gb_start": round(psutil.virtual_memory().available / (1024**3), 2),
        "prior_measured_1est_9486te": [
            {"n_ctx": 1000, "fit_sec": 0.63, "pred_sec": 47.71, "total_sec_1est": 48.34, "rss_gb": 0.38},
            {"n_ctx": 3000, "fit_sec": 0.62, "pred_sec": 46.87, "total_sec_1est": 47.49, "rss_gb": 0.57},
            {"n_ctx": 10000, "fit_sec": 0.52, "pred_sec": 108.93, "total_sec_1est": 109.45, "rss_gb": 0.40},
        ],
        "tabicl_probes": [],
        "multimodal_encoder_probe": None,
    }

    try:
        # 25K probe (gate < 480s to try 50K)
        p25 = _probe_tabicl_cpu(X_tr, y_tr, X_te, 25000, seed=int(cfg["seed"]))
        results["tabicl_probes"].append(p25)
        print("PROBE_25K:", p25, flush=True)
        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

        if p25.get("status") == "ok" and float(p25.get("total_sec_1est", 9999)) < 480.0:
            p50 = _probe_tabicl_cpu(X_tr, y_tr, X_te, 50000, seed=int(cfg["seed"]))
            results["tabicl_probes"].append(p50)
            print("PROBE_50K:", p50, flush=True)
            OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

            if p50.get("status") == "ok" and float(p50.get("total_sec_1est", 9999)) < 720.0:
                p108 = _probe_tabicl_cpu(X_tr, y_tr, X_te, len(tr), seed=int(cfg["seed"]))
                results["tabicl_probes"].append(p108)
                print("PROBE_108K:", p108, flush=True)
                OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

        enc_res = _probe_multimodal_encoder_cpu(cfg, store, builder, tr, te)
        results["multimodal_encoder_probe"] = enc_res
        print("ENCODER_PROBE:", enc_res, flush=True)
        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    finally:
        if OFFLOAD_DIR.exists():
            shutil.rmtree(OFFLOAD_DIR, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
