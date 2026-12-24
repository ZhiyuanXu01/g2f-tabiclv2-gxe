"""Controlled idle-GPU timing and peak-VRAM benchmark (1 warmup + 3 repeats) on prospective_2024."""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("TEMP", str(Path(__file__).resolve().parents[1] / ".tmp"))
os.environ.setdefault("TMP", str(Path(__file__).resolve().parents[1] / ".tmp"))
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".hf_cache"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(__file__).resolve().parents[1] / ".hf_cache/hub"))
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".hf_cache/tabpfn"))
os.environ.setdefault("MIOPEN_USER_DB_PATH", str(Path(__file__).resolve().parents[1] / ".miopen_cache/userdb"))
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".miopen_cache/kernels"))
os.environ["MIOPEN_LOG_LEVEL"] = "1"
os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ""

import numpy as np
import pandas as pd
import torch
import yaml
from tabicl import TabICLRegressor

from src.context_retrieval import sample_global_context_nested
from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.models.multimodal_encoder import DailyWeatherTensorBuilder, train_multimodal_within_env_encoder
from src.models.tabicl_long import build_inference_config, predict_tabicl_full

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFLOAD_DIR = PROJECT_ROOT / ".tabicl_rocm_offload"
SIZES = [1000, 3000, 10000, 25000, 50000, 107941]


def _clean_gpu_and_offload() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    if OFFLOAD_DIR.exists():
        for p in OFFLOAD_DIR.iterdir():
            try:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
            except OSError:
                pass
    OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _summarize_repeats(stage: str, context_label: str, context_rows: int, runs: list[dict], extra: dict | None = None) -> dict:
    fit_arr = np.array([r["fit_sec"] for r in runs], dtype=np.float64)
    pred_arr = np.array([r["predict_sec"] for r in runs], dtype=np.float64)
    tot_arr = np.array([r["total_sec"] for r in runs], dtype=np.float64)
    vram_arr = np.array([r["peak_vram_gb"] for r in runs], dtype=np.float64)
    rec = {
        "stage": stage,
        "context_label": context_label,
        "context_rows": int(context_rows),
        "n_repeats": int(len(runs)),
        "fit_sec_mean": round(float(fit_arr.mean()), 2),
        "fit_sec_std": round(float(fit_arr.std(ddof=1)) if len(runs) > 1 else 0.0, 2),
        "predict_sec_mean": round(float(pred_arr.mean()), 2),
        "predict_sec_std": round(float(pred_arr.std(ddof=1)) if len(runs) > 1 else 0.0, 2),
        "total_sec_mean": round(float(tot_arr.mean()), 2),
        "total_sec_std": round(float(tot_arr.std(ddof=1)) if len(runs) > 1 else 0.0, 2),
        "peak_vram_gb_mean": round(float(vram_arr.mean()), 3),
        "peak_vram_gb_std": round(float(vram_arr.std(ddof=1)) if len(runs) > 1 else 0.0, 3),
    }
    if extra:
        rec.update(extra)
    return rec


def main() -> int:
    assert torch.cuda.is_available(), "RX 7800 XT ROCm CUDA device must be available."
    gpu_name = torch.cuda.get_device_name(0)
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/long_context_rocm_108k.yaml").read_text(encoding="utf-8"))
    tcfg = cfg["tabicl_long"]
    mcfg = cfg["multimodal_encoder"]
    alphas = [float(a) for a in tcfg["quantile_alphas"]]
    inf_cfg = build_inference_config(tcfg)
    chunk_sz = int(tcfg.get("predict_chunk_size", 100000))
    seed = int(cfg["seed"])

    store = G2FDataStore.load(PROJECT_ROOT / "data/processed", PROJECT_ROOT / "data/processed/splits")
    wx_builder = DailyWeatherTensorBuilder(
        PROJECT_ROOT / "data/processed/weather_daily_clean.parquet",
        seq_len=int(cfg["features"]["weather_seq_len"]),
    )
    tr_df = store.pheno_train.reset_index(drop=True)
    te_df = store.prosp_2024_tags.reset_index(drop=True)
    builder = FoldFeatureBuilder(
        n_g_pcs=cfg["features"]["n_g_pcs"],
        n_ec_pcs=cfg["features"]["n_ec_pcs"],
        gxe_g_pcs=16,
        gxe_e_pcs=16,
        seed=seed,
    ).fit(tr_df, store)
    inner_val_mask = make_inner_val_mask(tr_df, val_frac=float(cfg["features"]["inner_val_frac"]), seed=seed)

    uniq_e_tr = sorted(tr_df["Env"].astype(str).unique().tolist())
    uniq_e_te = sorted(te_df["Env"].astype(str).unique().tolist())
    X_e_tr, _, _ = builder._transform_unique_envs(uniq_e_tr, store)
    X_e_te, _, _ = builder._transform_unique_envs(uniq_e_te, store)
    env_means = tr_df.groupby("Env")["Yield_Mg_ha"].mean()
    y_e_tr = np.array([float(env_means[e]) for e in uniq_e_tr], dtype=np.float32)
    y_c = (tr_df["Yield_Mg_ha"] - tr_df["Env"].map(env_means)).to_numpy(dtype=np.float32)

    X_tr_tab, _ = builder.transform_tabular(tr_df, store)
    X_te_tab, _ = builder.transform_tabular(te_df, store)

    # Pre-build MultimodalGxENet inputs
    wx_builder.fit(uniq_e_tr)
    wx_seq_tr_u = wx_builder.transform(uniq_e_tr)
    wx_seq_te_u = wx_builder.transform(uniq_e_te)
    tr_e_map = {e: i for i, e in enumerate(uniq_e_tr)}
    te_e_map = {e: i for i, e in enumerate(uniq_e_te)}
    row_e_tr_idx = np.array([tr_e_map[e] for e in tr_df["Env"].astype(str)], dtype=np.int64)
    row_e_te_idx = np.array([te_e_map[e] for e in te_df["Env"].astype(str)], dtype=np.int64)
    X_g_tr_nn, X_es_tr_nn = builder.transform_neural(tr_df, store)
    X_g_te_nn, X_es_te_nn = builder.transform_neural(te_df, store)

    rows_summary: list[dict] = []
    raw_runs: dict[str, list[dict]] = {}

    # 1. Stage 1 Macro-Env TabICLv2 (1 warmup + 3 repeats)
    s1_runs: list[dict] = []
    for rep in range(4):
        _clean_gpu_and_offload()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        reg_env = TabICLRegressor(
            n_estimators=int(tcfg["stage1_env_n_estimators"]),
            kv_cache=False,
            use_amp=True,
            use_fa3=False,
            device="cuda",
            random_state=seed,
            verbose=False,
        )
        reg_env.fit(X_e_tr, y_e_tr)
        torch.cuda.synchronize()
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        _ = predict_tabicl_full(reg_env, X_e_te, alphas=alphas, chunk_size=chunk_sz)
        torch.cuda.synchronize()
        t_pred = time.perf_counter() - t1
        vram = float(torch.cuda.max_memory_allocated() / (1024**3))
        del reg_env
        _clean_gpu_and_offload()
        rec = {"fit_sec": round(t_fit, 2), "predict_sec": round(t_pred, 2), "total_sec": round(t_fit + t_pred, 2), "peak_vram_gb": round(vram, 3)}
        if rep > 0:
            s1_runs.append(rec)
    rows_summary.append(_summarize_repeats("stage1_macro_env_tabicl", "272_envs", len(uniq_e_tr), s1_runs))
    raw_runs["stage1_macro_env_tabicl"] = s1_runs
    print("TIMING stage1:", rows_summary[-1], flush=True)

    # 2. Stage 2A MultimodalGxENet (1 warmup + 3 repeats)
    s2a_runs: list[dict] = []
    for rep in range(4):
        _clean_gpu_and_offload()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        _, _, best_ep, ival_r, _ = train_multimodal_within_env_encoder(
            X_g_tr=X_g_tr_nn,
            X_e_static_tr=X_es_tr_nn,
            wx_seq_tr_unique=wx_seq_tr_u,
            row_e_tr_idx=row_e_tr_idx,
            y_c_tr=y_c,
            inner_val_mask=inner_val_mask,
            tr_envs_series=tr_df["Env"],
            X_g_te=X_g_te_nn,
            X_e_static_te=X_es_te_nn,
            wx_seq_te_unique=wx_seq_te_u,
            row_e_te_idx=row_e_te_idx,
            mcfg=mcfg,
            seed=seed,
        )
        torch.cuda.synchronize()
        t_tot = time.perf_counter() - t0
        vram = float(torch.cuda.max_memory_allocated() / (1024**3))
        _clean_gpu_and_offload()
        rec = {"fit_sec": round(t_tot, 2), "predict_sec": 0.0, "total_sec": round(t_tot, 2), "peak_vram_gb": round(vram, 3), "best_epoch": int(best_ep), "ival_r": round(float(ival_r), 4)}
        if rep > 0:
            s2a_runs.append(rec)
    rows_summary.append(_summarize_repeats("stage2a_multimodal_encoder", "full_train_108k", len(tr_df), s2a_runs))
    raw_runs["stage2a_multimodal_encoder"] = s2a_runs
    print("TIMING stage2a:", rows_summary[-1], flush=True)

    # 3. Stage 2B TabICLv2 across K in {1K, 3K, 10K, 25K, 50K, Full} (1 warmup + 3 repeats)
    for sz in SIZES:
        lbl = "Full" if sz == len(tr_df) else f"{sz // 1000}K"
        ctx_idx = sample_global_context_nested(tr_df, sz, seed=seed)
        k_runs: list[dict] = []
        # Warmup once at 1K before starting K loop (above sizes already ordered 1K..Full);
        # still do rep=0..3 cleanly for each K with warmup dropped
        for rep in range(4):
            _clean_gpu_and_offload()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            reg_gxe = TabICLRegressor(
                n_estimators=int(tcfg["n_estimators"]),
                batch_size=int(tcfg["batch_size"]),
                kv_cache=bool(tcfg["kv_cache"]),
                use_amp=True,
                use_fa3=False,
                offload_mode=str(tcfg.get("offload_mode", "auto")),
                disk_offload_dir=tcfg.get("disk_offload_dir"),
                inference_config=inf_cfg,
                device="cuda",
                random_state=seed + 7,
                verbose=False,
            )
            reg_gxe.fit(X_tr_tab[ctx_idx], y_c[ctx_idx])
            torch.cuda.synchronize()
            t_fit = time.perf_counter() - t0
            t1 = time.perf_counter()
            _ = predict_tabicl_full(reg_gxe, X_te_tab, alphas=alphas, chunk_size=chunk_sz)
            torch.cuda.synchronize()
            t_pred = time.perf_counter() - t1
            vram = float(torch.cuda.max_memory_allocated() / (1024**3))
            del reg_gxe
            _clean_gpu_and_offload()
            rec = {"fit_sec": round(t_fit, 2), "predict_sec": round(t_pred, 2), "total_sec": round(t_fit + t_pred, 2), "peak_vram_gb": round(vram, 3)}
            if rep > 0:
                k_runs.append(rec)
        rows_summary.append(_summarize_repeats("stage2b_tabicl_n8", lbl, len(ctx_idx), k_runs))
        raw_runs[f"stage2b_{lbl}"] = k_runs
        print(f"TIMING stage2b {lbl}:", rows_summary[-1], flush=True)

    stats_dir = PROJECT_ROOT / "results/stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(rows_summary)
    df_out.to_csv(stats_dir / "controlled_gpu_timing.csv", index=False)
    (stats_dir / "controlled_gpu_timing.json").write_text(
        json.dumps({"device": gpu_name, "summary": rows_summary, "raw_repeats": raw_runs}, indent=2),
        encoding="utf-8",
    )
    print("\n=== Controlled GPU Timing Summary ===", flush=True)
    print(df_out.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
