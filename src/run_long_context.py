"""Resumable Long-Context TabICLv2 benchmark, scaling-law, and GPU probe runner."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import yaml
from tabicl import TabICLRegressor

from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.metrics import evaluate_predictions
from src.models.multimodal_encoder import DailyWeatherTensorBuilder
from src.models.tabicl_long import (
    TabICLFullRawModel,
    TabICLMultimodalOrthoModel,
    TabICLTwoStageOrthoModel,
    build_inference_config,
    predict_tabicl_full,
    quantile_col_names,
    resolve_device_and_amp,
)
from src.run_baselines import get_folds

LONG_MODEL_ORDER = [
    "tabicl_full_raw",
    "tabicl_twostage_ortho",
    "tabicl_multimodal_ortho",
]


def _resolve_path(root: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root / p)


def _setup_hf_cache(hf_cache: Path) -> None:
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache / "hub")
    os.environ["TABPFN_MODEL_CACHE_DIR"] = str(hf_cache / "tabpfn")


def _cleanup_torch() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _mirror_file(src_path: Path, project_root: Path, mirror_root: Path | None) -> None:
    if mirror_root is None or not src_path.exists():
        return
    rel = src_path.relative_to(project_root)
    dst = mirror_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst)


def build_long_model(
    model_name: str,
    cfg: dict,
    seed: int,
    max_context: int = -1,
    sampling_mode: str = "stratified",
    n_retrieval_clusters: int = 6,
    fold_cache_dir: Path | None = None,
    fold_cache_key: str | None = None,
):
    kw = {
        "max_context": max_context,
        "sampling_mode": sampling_mode,
        "n_retrieval_clusters": n_retrieval_clusters,
        "fold_cache_dir": fold_cache_dir,
        "fold_cache_key": fold_cache_key,
    }
    if model_name == "tabicl_full_raw":
        return TabICLFullRawModel(cfg, seed=seed, **kw)
    if model_name == "tabicl_twostage_ortho":
        return TabICLTwoStageOrthoModel(cfg, seed=seed, **kw)
    if model_name == "tabicl_multimodal_ortho":
        return TabICLMultimodalOrthoModel(cfg, seed=seed, **kw)
    raise ValueError(f"Unknown long-context model: {model_name}")


def run_probe_gpu(
    cfg: dict, store: G2FDataStore, out_dir: Path, probe_sizes_override: list[int] | None = None
) -> None:
    tcfg = cfg["tabicl_long"]
    device, use_amp = resolve_device_and_amp(bool(tcfg.get("use_amp", True)))
    inf_cfg = build_inference_config(tcfg)
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"=== GPU Probe ({device}: {gpu_name}, use_amp={use_amp}) ===", flush=True)

    tr = store.pheno_train.reset_index(drop=True)
    te = store.prosp_2024_tags.reset_index(drop=True)
    b = FoldFeatureBuilder(
        n_g_pcs=cfg["features"]["n_g_pcs"],
        n_ec_pcs=cfg["features"]["n_ec_pcs"],
        gxe_g_pcs=16,
        gxe_e_pcs=16,
        seed=int(cfg["seed"]),
    ).fit(tr, store)
    X_tr, _ = b.transform_tabular(tr, store)
    X_te, _ = b.transform_tabular(te, store)
    y_tr = tr["Yield_Mg_ha"].to_numpy(dtype=np.float32)

    if probe_sizes_override:
        probe_sizes = [min(int(s), len(tr)) if int(s) > 0 else len(tr) for s in probe_sizes_override]
    else:
        probe_sizes = [10000, 50000, len(tr)] if device == "cuda" else [500, 1500]

    probe_path = out_dir / "gpu_probe.json"
    existing_by_ctx: dict[int, dict] = {}
    if probe_path.exists():
        for rec in json.loads(probe_path.read_text(encoding="utf-8")):
            existing_by_ctx[int(rec["n_ctx"])] = rec

    alphas = [float(a) for a in tcfg["quantile_alphas"]]
    out_dir.mkdir(parents=True, exist_ok=True)

    for n_ctx in probe_sizes:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        idx = np.linspace(0, len(tr) - 1, min(n_ctx, len(tr)), dtype=np.int64)
        t0 = time.perf_counter()
        reg = TabICLRegressor(
            n_estimators=int(tcfg["n_estimators"]),
            batch_size=int(tcfg["batch_size"]),
            kv_cache=bool(tcfg["kv_cache"]),
            use_amp=use_amp,
            offload_mode=str(tcfg.get("offload_mode", "auto")),
            disk_offload_dir=tcfg.get("disk_offload_dir"),
            inference_config=inf_cfg,
            device=device,
            random_state=int(cfg["seed"]),
            verbose=False,
        )
        reg.fit(X_tr[idx], y_tr[idx])
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        p_m, p_v, p_q = predict_tabicl_full(
            reg, X_te, alphas=alphas, chunk_size=int(tcfg.get("predict_chunk_size", 100000))
        )
        t_pred = time.perf_counter() - t1
        peak_gb = (
            float(torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
        )
        rec = {
            "device": gpu_name,
            "n_ctx": int(len(idx)),
            "n_features": int(X_tr.shape[1]),
            "n_test": int(len(X_te)),
            "fit_sec": round(t_fit, 2),
            "predict_sec": round(t_pred, 2),
            "total_sec": round(t_fit + t_pred, 2),
            "peak_vram_gb": round(peak_gb, 3),
            "finite": bool(np.isfinite(p_m).all() and np.isfinite(p_v).all() and np.isfinite(p_q).all()),
        }
        existing_by_ctx[rec["n_ctx"]] = rec
        print(f"  {rec}", flush=True)
        del reg
        _cleanup_torch()
        merged = [existing_by_ctx[k] for k in sorted(existing_by_ctx.keys())]
        probe_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")


def run_scaling_study(
    cfg: dict,
    store: G2FDataStore,
    wx_builder: DailyWeatherTensorBuilder,
    results_dir: Path,
    project_root: Path,
    mirror_root: Path | None,
    models_filter: list[str] | None = None,
    scaling_sizes_override: list[int] | None = None,
) -> None:
    print("\n=== Running Long-Context Scaling Study on prospective_2024 ===", flush=True)
    tr = store.pheno_train.reset_index(drop=True)
    te = store.prosp_2024_tags.reset_index(drop=True)
    seed = int(cfg["seed"])

    builder = FoldFeatureBuilder(
        n_g_pcs=cfg["features"]["n_g_pcs"],
        n_ec_pcs=cfg["features"]["n_ec_pcs"],
        gxe_g_pcs=16,
        gxe_e_pcs=16,
        seed=seed,
    ).fit(tr, store)
    inner_val_mask = make_inner_val_mask(tr, float(cfg["features"]["inner_val_frac"]), seed=seed)

    sc_csv = results_dir / "scaling_study_2024.csv"
    sc_json = results_dir / "scaling_study_2024.json"
    existing: dict[tuple[str, int], dict] = {}
    if sc_csv.exists():
        for rec in pd.read_csv(sc_csv).to_dict(orient="records"):
            existing[(str(rec["model"]), int(rec["max_context_cfg"]))] = rec

    ctx_list = [int(c) for c in (scaling_sizes_override if scaling_sizes_override else cfg["scaling_study"]["context_sizes"])]
    target_models = models_filter if models_filter else ["tabicl_full_raw", "tabicl_twostage_ortho"]

    for model_name in target_models:
        for n_ctx in ctx_list:
            if (model_name, n_ctx) in existing:
                print(f"  [scaling] {model_name} n_ctx={n_ctx} resumed from CSV", flush=True)
                continue
            t0 = time.perf_counter()
            model = build_long_model(model_name, cfg, seed=seed, max_context=n_ctx)
            out = model.fit_predict(tr, te, inner_val_mask, builder, store, wx_builder=wx_builder)
            sec = round(time.perf_counter() - t0, 2)

            df_eval = te.copy()
            df_eval["y_pred"] = out["y_pred"]
            summary, _ = evaluate_predictions(df_eval, min_env_n=5)
            by_reg = summary.get("by_regime", {})
            rec = {
                "model": model_name,
                "max_context_cfg": n_ctx,
                "actual_context_rows": out["info"]["context_rows"],
                "mean_env_r": round(summary["mean_env_r"], 4),
                "mean_env_rmse": round(summary["mean_env_rmse"], 4),
                "global_r": round(summary["global_r"], 4),
                "global_rmse": round(summary["global_rmse"], 4),
                "ndcg_at_10": round(summary["mean_ndcg_at_10"], 4),
                "CV0_env_r": round(by_reg["CV0_seenG_newE"]["mean_env_r"], 4),
                "CV00_env_r": round(by_reg["CV00_newG_newE"]["mean_env_r"], 4),
                "fit_sec": sec,
            }
            existing[(model_name, n_ctx)] = rec
            print(f"  [scaling] {rec}", flush=True)
            del model
            _cleanup_torch()

            ordered = [
                existing[k]
                for k in sorted(existing.keys(), key=lambda x: (x[0], x[1] if x[1] > 0 else 10**9))
            ]
            pd.DataFrame(ordered).to_csv(sc_csv, index=False)
            sc_json.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
            _mirror_file(sc_csv, project_root, mirror_root)
            _mirror_file(sc_json, project_root, mirror_root)


def run_benchmark_model(
    benchmark: str,
    model_name: str,
    cfg: dict,
    store: G2FDataStore,
    wx_builder: DailyWeatherTensorBuilder,
    results_dir: Path,
    project_root: Path,
    mirror_root: Path | None,
    max_context_override: int = -1,
    dry_run_max_rows: int = 0,
    fold_indices: list[int] | None = None,
    sampling_mode: str = "stratified",
    n_retrieval_clusters: int = 6,
    fold_cache_dir: Path | None = None,
) -> dict | None:
    feat_cfg = cfg["features"]
    seed = int(cfg["seed"])
    folds = get_folds(benchmark, store)
    selected_folds = set(fold_indices) if fold_indices else None

    out_dir = results_dir / benchmark
    folds_dir = out_dir / f"{model_name}_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    oof_parts: list[pd.DataFrame] = []
    fold_infos: list[dict] = []

    for fold_idx, (fold_label, tr_df, te_df) in enumerate(folds):
        fold_pq = folds_dir / f"fold_{fold_label}.parquet"
        fold_info_p = folds_dir / f"fold_{fold_label}_info.json"

        if fold_pq.exists() and fold_info_p.exists() and dry_run_max_rows == 0:
            print(f"  [{benchmark} | {model_name}] {fold_label} resumed from checkpoint", flush=True)
            oof_parts.append(pd.read_parquet(fold_pq))
            fold_infos.append(json.loads(fold_info_p.read_text(encoding="utf-8")))
            continue

        if selected_folds is not None and fold_idx not in selected_folds:
            continue

        tr_df = tr_df.reset_index(drop=True)
        te_df = te_df.reset_index(drop=True)
        if dry_run_max_rows > 0:
            tr_df = tr_df.head(dry_run_max_rows).reset_index(drop=True)
            te_df = te_df.head(max(40, dry_run_max_rows // 3)).reset_index(drop=True)

        builder = FoldFeatureBuilder(
            n_g_pcs=feat_cfg["n_g_pcs"],
            n_ec_pcs=feat_cfg["n_ec_pcs"],
            gxe_g_pcs=16,
            gxe_e_pcs=16,
            seed=seed + fold_idx,
        ).fit(tr_df, store)

        inner_val_mask = make_inner_val_mask(
            tr_df, val_frac=float(feat_cfg["inner_val_frac"]), seed=seed + fold_idx
        )
        eff_seed = seed + fold_idx
        model = build_long_model(
            model_name,
            cfg,
            seed=eff_seed,
            max_context=max_context_override,
            sampling_mode=sampling_mode,
            n_retrieval_clusters=n_retrieval_clusters,
            fold_cache_dir=fold_cache_dir,
            fold_cache_key=f"{benchmark}_{fold_label}_seed{eff_seed}",
        )
        f_t0 = time.perf_counter()
        out = model.fit_predict(tr_df, te_df, inner_val_mask, builder, store, wx_builder=wx_builder)
        f_sec = round(time.perf_counter() - f_t0, 2)

        f_info = dict(out["info"])
        f_info["fold"] = fold_label
        f_info["fit_sec"] = f_sec
        fold_infos.append(f_info)

        keep_cols = ["Env", "Hybrid", "Year", "Location", "cv_regime", "Yield_Mg_ha"]
        out_fold = te_df[[c for c in keep_cols if c in te_df.columns]].copy()
        out_fold["y_pred"] = out["y_pred"]
        out_fold["y_var"] = out["y_var"]
        for col_name, col_vals in out["extra_cols"].items():
            out_fold[col_name] = col_vals

        q_cols = quantile_col_names(out["alphas"])
        for j, qc in enumerate(q_cols):
            out_fold[qc] = out["quantiles"][:, j]

        out_fold.to_parquet(fold_pq, index=False)
        fold_info_p.write_text(json.dumps(f_info, indent=2), encoding="utf-8")
        _mirror_file(fold_pq, project_root, mirror_root)
        _mirror_file(fold_info_p, project_root, mirror_root)

        oof_parts.append(out_fold)
        print(
            f"  [{benchmark} | {model_name}] {fold_label} done in {f_sec:.1f}s "
            f"(ctx={f_info['context_rows']}, dev={f_info['device']})",
            flush=True,
        )
        del model
        _cleanup_torch()

    if len(oof_parts) < len(folds):
        print(
            f"  [{benchmark} | {model_name}] partial batch done ({len(oof_parts)}/{len(folds)} folds cached)",
            flush=True,
        )
        return None

    total_sec = round(sum(float(fi["fit_sec"]) for fi in fold_infos), 2)
    oof_df = pd.concat(oof_parts, ignore_index=True)

    min_n = 2 if dry_run_max_rows > 0 else 5
    summary, per_env_df = evaluate_predictions(oof_df, min_env_n=min_n)
    summary["benchmark"] = benchmark
    summary["model"] = model_name
    summary["fit_time_sec"] = total_sec
    summary["fold_details"] = fold_infos

    oof_p = out_dir / f"{model_name}_oof_preds.parquet"
    env_p = out_dir / f"{model_name}_per_env_metrics.csv"
    sum_p = out_dir / f"{model_name}_summary.json"
    oof_df.to_parquet(oof_p, index=False)
    per_env_df.to_csv(env_p, index=False)
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for p in (oof_p, env_p, sum_p):
        _mirror_file(p, project_root, mirror_root)

    by_reg = summary.get("by_regime", {})
    cv0_r = by_reg.get("CV0_seenG_newE", {}).get("mean_env_r")
    cv00_r = by_reg.get("CV00_newG_newE", {}).get("mean_env_r")

    return {
        "benchmark": benchmark,
        "model": model_name,
        "mean_env_r": round(summary["mean_env_r"], 4) if np.isfinite(summary["mean_env_r"]) else None,
        "std_env_r": round(summary["std_env_r"], 4) if np.isfinite(summary["std_env_r"]) else None,
        "mean_env_spearman": round(summary["mean_env_spearman"], 4) if np.isfinite(summary["mean_env_spearman"]) else None,
        "mean_env_rmse": round(summary["mean_env_rmse"], 4) if np.isfinite(summary["mean_env_rmse"]) else None,
        "global_r": round(summary["global_r"], 4),
        "global_rmse": round(summary["global_rmse"], 4),
        "ndcg_at_10": round(summary["mean_ndcg_at_10"], 4) if np.isfinite(summary["mean_ndcg_at_10"]) else None,
        "top10_hit_rate": round(summary["mean_top10_hit_rate"], 4) if np.isfinite(summary["mean_top10_hit_rate"]) else None,
        "CV0_env_r": round(cv0_r, 4) if cv0_r is not None and np.isfinite(cv0_r) else None,
        "CV00_env_r": round(cv00_r, 4) if cv00_r is not None and np.isfinite(cv00_r) else None,
        "fit_time_sec": total_sec,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Long-Context TabICLv2 experiments.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--mirror-root", type=Path, default=None, help="Optional Google Drive mirror root")
    parser.add_argument("--probe-gpu", action="store_true")
    parser.add_argument("--probe-sizes", nargs="+", type=int, default=None)
    parser.add_argument("--scaling-study", action="store_true")
    parser.add_argument("--scaling-sizes", nargs="+", type=int, default=None)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=[],
        choices=["prospective_2024", "loyo", "lolo"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=LONG_MODEL_ORDER,
        choices=LONG_MODEL_ORDER,
    )
    parser.add_argument("--fold-indices", nargs="*", type=int, default=None)
    parser.add_argument("--max-context-override", type=int, default=-1)
    parser.add_argument("--n-estimators-override", type=int, default=0)
    parser.add_argument("--max-epochs-override", type=int, default=0)
    parser.add_argument("--dry-run-max-rows", type=int, default=0)
    parser.add_argument("--seed-override", type=int, default=0)
    parser.add_argument(
        "--sampling-mode",
        type=str,
        default="stratified",
        choices=["stratified", "nested_stratified", "climate_retrieval"],
    )
    parser.add_argument("--n-retrieval-clusters", type=int, default=6)
    parser.add_argument("--fold-cache-dir", type=Path, default=None)
    parser.add_argument("--results-dir-override", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root.resolve()
    cfg_path = args.config if args.config else (root / "configs/long_context_config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if args.seed_override > 0:
        cfg["seed"] = int(args.seed_override)
    if args.n_estimators_override > 0:
        cfg["tabicl_long"]["n_estimators"] = int(args.n_estimators_override)
        cfg["tabicl_long"]["stage1_env_n_estimators"] = min(4, int(args.n_estimators_override))
    if args.max_epochs_override > 0:
        cfg["multimodal_encoder"]["max_epochs"] = int(args.max_epochs_override)

    hf_cache = _resolve_path(root, cfg["paths"]["hf_cache"])
    _setup_hf_cache(hf_cache)

    processed_dir = _resolve_path(root, cfg["paths"]["processed_dir"])
    splits_dir = _resolve_path(root, cfg["paths"]["splits_dir"])
    results_dir = (
        args.results_dir_override.resolve()
        if args.results_dir_override
        else _resolve_path(root, cfg["paths"]["results_dir"])
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    fold_cache_dir = (
        args.fold_cache_dir.resolve() if args.fold_cache_dir is not None else None
    )

    print(f"Loading G2FDataStore from {processed_dir}...", flush=True)
    store = G2FDataStore.load(processed_dir, splits_dir)
    wx_builder = DailyWeatherTensorBuilder(
        processed_dir / "weather_daily_clean.parquet",
        seq_len=int(cfg["features"]["weather_seq_len"]),
    )

    if args.probe_gpu:
        run_probe_gpu(cfg, store, results_dir, probe_sizes_override=args.probe_sizes)
        _mirror_file(results_dir / "gpu_probe.json", root, args.mirror_root)

    if args.scaling_study:
        models_filter = list(args.models)
        run_scaling_study(
            cfg,
            store,
            wx_builder,
            results_dir,
            root,
            args.mirror_root,
            models_filter=models_filter,
            scaling_sizes_override=args.scaling_sizes,
        )

    if args.benchmarks:
        summary_csv = results_dir / "long_context_summary.csv"
        summary_json = results_dir / "long_context_summary.json"
        existing: dict[tuple[str, str], dict] = {}
        if summary_csv.exists():
            for rec in pd.read_csv(summary_csv).to_dict(orient="records"):
                existing[(str(rec["benchmark"]), str(rec["model"]))] = rec

        for benchmark in args.benchmarks:
            for model_name in args.models:
                print(f"\n=== Running {benchmark} :: {model_name} ===", flush=True)
                rec = run_benchmark_model(
                    benchmark=benchmark,
                    model_name=model_name,
                    cfg=cfg,
                    store=store,
                    wx_builder=wx_builder,
                    results_dir=results_dir,
                    project_root=root,
                    mirror_root=args.mirror_root,
                    max_context_override=args.max_context_override,
                    dry_run_max_rows=args.dry_run_max_rows,
                    fold_indices=args.fold_indices,
                    sampling_mode=args.sampling_mode,
                    n_retrieval_clusters=args.n_retrieval_clusters,
                    fold_cache_dir=fold_cache_dir,
                )
                if rec is not None:
                    existing[(benchmark, model_name)] = rec
                    ordered = [
                        existing[k]
                        for k in sorted(
                            existing.keys(),
                            key=lambda x: (
                                x[0],
                                LONG_MODEL_ORDER.index(x[1]) if x[1] in LONG_MODEL_ORDER else 99,
                            ),
                        )
                    ]
                    pd.DataFrame(ordered).to_csv(summary_csv, index=False)
                    summary_json.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
                    _mirror_file(summary_csv, root, args.mirror_root)
                    _mirror_file(summary_json, root, args.mirror_root)

        if summary_csv.exists():
            print("\n=== Long-Context TabICLv2 Summary ===", flush=True)
            print(pd.read_csv(summary_csv).to_string(index=False), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
