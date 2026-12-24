"""Local RX 7800 XT Native Windows ROCm probe for TabICLv2 (10K / 50K / 108K) and MultimodalGxENet."""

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
os.environ.setdefault("TEMP", str(Path(__file__).resolve().parents[1] / ".tmp"))
os.environ.setdefault("TMP", str(Path(__file__).resolve().parents[1] / ".tmp"))
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import numpy as np
import torch
import yaml
from tabicl import TabICLRegressor

from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.metrics import evaluate_predictions
from src.models.multimodal_encoder import (
    DailyWeatherTensorBuilder,
    MultimodalGxENet,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFLOAD_DIR = PROJECT_ROOT / ".tabicl_rocm_offload"
OUT_PATH = PROJECT_ROOT / "results/long_context/local_rocm_probe.json"


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _probe_tabicl_rocm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    te_df,
    n_ctx: int,
    use_amp: bool,
    seed: int = 42,
) -> dict:
    idx = np.linspace(0, len(X_tr) - 1, min(n_ctx, len(X_tr)), dtype=np.int64)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        reg = TabICLRegressor(
            n_estimators=1,
            batch_size=1,
            kv_cache=False,
            use_amp=use_amp,
            use_fa3=False,
            offload_mode="auto",
            disk_offload_dir=str(OFFLOAD_DIR),
            inference_config={
                "COL_CONFIG": {
                    "max_pinned_memory_mb": 0.0,
                    "disk_offload_dir": str(OFFLOAD_DIR),
                }
            },
            device="cuda",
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
        torch.cuda.synchronize()
        t_pred = time.perf_counter() - t1
        peak_gb = float(torch.cuda.max_memory_allocated() / (1024**3))

        m = np.asarray(out["mean"], dtype=np.float32).ravel()
        v = np.asarray(out["variance"], dtype=np.float32).ravel()
        q = np.asarray(out["quantiles"], dtype=np.float32)
        finite = bool(np.isfinite(m).all() and np.isfinite(v).all() and np.isfinite(q).all())

        mean_env_r = None
        if finite:
            df_eval = te_df.copy()
            df_eval["y_pred"] = m
            summ, _ = evaluate_predictions(df_eval, min_env_n=5)
            mean_env_r = round(float(summ["mean_env_r"]), 4)

        del reg, out
        _cleanup()
        return {
            "n_ctx": int(len(idx)),
            "use_amp": bool(use_amp),
            "status": "ok" if finite else "non_finite",
            "fit_sec": round(t_fit, 2),
            "predict_sec": round(t_pred, 2),
            "total_sec_1est": round(t_fit + t_pred, 2),
            "est_8est_fold_sec": round((t_fit + t_pred) * 8.0, 2),
            "peak_vram_gb": round(peak_gb, 3),
            "finite": finite,
            "mean_env_r_1est": mean_env_r,
        }
    except Exception as exc:
        _cleanup()
        return {
            "n_ctx": int(len(idx)),
            "use_amp": bool(use_amp),
            "status": "error",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3),
            "error": repr(exc),
        }


def _probe_mm_encoder_2ep(cfg: dict, store: G2FDataStore, builder: FoldFeatureBuilder, tr) -> dict:
    try:
        wx_builder = DailyWeatherTensorBuilder(
            PROJECT_ROOT / "data/processed/weather_daily_clean.parquet",
            seq_len=int(cfg["features"]["weather_seq_len"]),
        )
        uniq_e_tr = sorted(tr["Env"].astype(str).unique().tolist())
        wx_builder.fit(uniq_e_tr)
        wx_seq = wx_builder.transform(uniq_e_tr)
        tr_e_map = {e: i for i, e in enumerate(uniq_e_tr)}
        row_e_idx = np.array([tr_e_map[e] for e in tr["Env"].astype(str)], dtype=np.int64)
        X_g, X_es = builder.transform_neural(tr, store)
        env_means = tr.groupby("Env")["Yield_Mg_ha"].mean()
        y_c = (tr["Yield_Mg_ha"] - tr["Env"].map(env_means)).to_numpy(dtype=np.float32)

        t0 = time.perf_counter()
        net = MultimodalGxENet(
            g_dim=X_g.shape[1],
            e_static_dim=X_es.shape[1],
            wx_channels=wx_seq.shape[1],
        ).to("cuda")
        opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-2)
        loss_fn = torch.nn.MSELoss()
        wx_t = torch.from_numpy(wx_seq)

        bs = 1024
        losses = []
        for ep in range(2):
            for s in range(0, len(X_g), bs):
                e = min(s + bs, len(X_g))
                bg = torch.from_numpy(X_g[s:e]).to("cuda")
                bes = torch.from_numpy(X_es[s:e]).to("cuda")
                bwx = wx_t[row_e_idx[s:e]].to("cuda")
                by = torch.from_numpy(y_c[s:e]).to("cuda")
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(bg, bes, bwx), by)
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
        torch.cuda.synchronize()
        sec = round(time.perf_counter() - t0, 2)
        del net, opt, wx_t
        _cleanup()
        return {
            "status": "ok",
            "epochs": 2,
            "sec": sec,
            "last_loss": round(losses[-1], 4),
            "finite": bool(np.isfinite(losses).all()),
        }
    except Exception as exc:
        _cleanup()
        return {"status": "error", "error": repr(exc)}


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

    props = torch.cuda.get_device_properties(0)
    report: dict = {
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "tabicl_probes": [],
        "multimodal_encoder_2ep": None,
    }

    try:
        # 0. Fast 3K sanity check
        p3_amp = _probe_tabicl_rocm(X_tr, y_tr, X_te, te, 3000, use_amp=True, seed=int(cfg["seed"]))
        report["tabicl_probes"].append(p3_amp)
        print("ROCM_3K_AMP:", p3_amp, flush=True)
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

        # 1. Test 10K with use_amp=True first, fallback to use_amp=False if needed
        p10_amp = _probe_tabicl_rocm(X_tr, y_tr, X_te, te, 10000, use_amp=True, seed=int(cfg["seed"]))
        report["tabicl_probes"].append(p10_amp)
        print("ROCM_10K_AMP:", p10_amp, flush=True)
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

        best_amp = True
        p10_ok = p10_amp["status"] == "ok" and p10_amp["finite"]
        if not p10_ok:
            p10_fp32 = _probe_tabicl_rocm(X_tr, y_tr, X_te, te, 10000, use_amp=False, seed=int(cfg["seed"]))
            report["tabicl_probes"].append(p10_fp32)
            print("ROCM_10K_FP32:", p10_fp32, flush=True)
            OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
            if p10_fp32["status"] == "ok" and p10_fp32["finite"]:
                p10_ok = True
                best_amp = False

        # 2. Test MultimodalGxENet 2 epochs on GPU
        mm_res = _probe_mm_encoder_2ep(cfg, store, builder, tr)
        report["multimodal_encoder_2ep"] = mm_res
        print("ROCM_MM_2EP:", mm_res, flush=True)
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

        # 3. If 10K passed, probe 50K and 108K
        if p10_ok:
            p50 = _probe_tabicl_rocm(X_tr, y_tr, X_te, te, 50000, use_amp=best_amp, seed=int(cfg["seed"]))
            report["tabicl_probes"].append(p50)
            print("ROCM_50K:", p50, flush=True)
            OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

            if p50["status"] == "ok" and p50["finite"]:
                p108 = _probe_tabicl_rocm(
                    X_tr, y_tr, X_te, te, len(tr), use_amp=best_amp, seed=int(cfg["seed"])
                )
                report["tabicl_probes"].append(p108)
                print("ROCM_108K:", p108, flush=True)
                OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        if OFFLOAD_DIR.exists():
            shutil.rmtree(OFFLOAD_DIR, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
