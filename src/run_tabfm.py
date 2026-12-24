"""Unified TabFM benchmark runner (TabICLv2, TabPFN-v2, Ortho-Neural-TabICL, Hybrid) + leaderboard."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.metrics import evaluate_predictions
from src.models.tabfm import (
    ContextTabICLModel,
    ContextTabPFNModel,
    NeuralContextTabICLModel,
    OrthoNeuralTabICLModel,
    TabICLGlobalModel,
)
from src.run_baselines import get_folds

MODEL_ORDER = [
    "egblup",
    "lightgbm",
    "catboost",
    "mlp",
    "tabicl_global",
    "tabicl_context",
    "tabpfn_context",
    "neural_tabicl",
    "ortho_neural_tabicl",
    "gxe_tabfm_hybrid",
]


def build_tabfm_model(model_name: str, cfg: dict, seed: int):
    if model_name == "tabicl_global":
        return TabICLGlobalModel(cfg, seed=seed)
    if model_name == "tabicl_context":
        return ContextTabICLModel(cfg, seed=seed)
    if model_name == "tabpfn_context":
        return ContextTabPFNModel(cfg, seed=seed)
    if model_name == "neural_tabicl":
        return NeuralContextTabICLModel(cfg, seed=seed)
    if model_name == "ortho_neural_tabicl":
        return OrthoNeuralTabICLModel(cfg, seed=seed)
    raise ValueError(f"Unknown TabFM model: {model_name}")


def _save_model_outputs(
    oof_df: pd.DataFrame,
    benchmark: str,
    model_name: str,
    total_sec: float,
    fold_infos: list[dict],
    results_dir: Path,
) -> dict:
    summary, per_env_df = evaluate_predictions(oof_df, min_env_n=5)
    summary["benchmark"] = benchmark
    summary["model"] = model_name
    summary["fit_time_sec"] = total_sec
    summary["fold_details"] = fold_infos

    out_dir = results_dir / benchmark
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(out_dir / f"{model_name}_oof_preds.parquet", index=False)
    per_env_df.to_csv(out_dir / f"{model_name}_per_env_metrics.csv", index=False)
    (out_dir / f"{model_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    by_reg = summary.get("by_regime", {})
    cv0_r = by_reg.get("CV0_seenG_newE", {}).get("mean_env_r")
    cv00_r = by_reg.get("CV00_newG_newE", {}).get("mean_env_r")

    return {
        "benchmark": benchmark,
        "model": model_name,
        "mean_env_r": round(summary["mean_env_r"], 4),
        "std_env_r": round(summary["std_env_r"], 4),
        "mean_env_spearman": round(summary["mean_env_spearman"], 4),
        "mean_env_rmse": round(summary["mean_env_rmse"], 4),
        "global_r": round(summary["global_r"], 4),
        "global_rmse": round(summary["global_rmse"], 4),
        "ndcg_at_10": round(summary["mean_ndcg_at_10"], 4),
        "top10_hit_rate": round(summary["mean_top10_hit_rate"], 4),
        "CV0_env_r": round(cv0_r, 4) if cv0_r is not None and np.isfinite(cv0_r) else None,
        "CV00_env_r": round(cv00_r, 4) if cv00_r is not None and np.isfinite(cv00_r) else None,
        "fit_time_sec": total_sec,
    }


def run_benchmark_model(
    benchmark: str,
    model_name: str,
    cfg: dict,
    store: G2FDataStore,
    results_dir: Path,
) -> list[dict]:
    feat_cfg = cfg["features"]
    seed = int(cfg["seed"])
    folds = get_folds(benchmark, store)

    oof_parts: list[pd.DataFrame] = []
    fold_infos: list[dict] = []
    t0 = time.perf_counter()

    for fold_idx, (fold_label, tr_df, te_df) in enumerate(folds):
        tr_df = tr_df.reset_index(drop=True)
        te_df = te_df.reset_index(drop=True)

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
        model = build_tabfm_model(model_name, cfg, seed=seed + fold_idx)
        f_t0 = time.perf_counter()
        y_out, f_info = model.fit_predict(tr_df, te_df, inner_val_mask, builder, store)
        f_sec = round(time.perf_counter() - f_t0, 2)

        f_info["fold"] = fold_label
        f_info["fit_sec"] = f_sec
        fold_infos.append(f_info)

        keep_cols = ["Env", "Hybrid", "Year", "Location", "cv_regime", "Yield_Mg_ha"]
        out_fold = te_df[[c for c in keep_cols if c in te_df.columns]].copy()
        if model_name == "ortho_neural_tabicl":
            out_fold["delta_tabicl"] = y_out
        else:
            out_fold["y_pred"] = y_out
        oof_parts.append(out_fold)
        print(f"  [{benchmark} | {model_name}] {fold_label} done in {f_sec:.1f}s", flush=True)

    total_sec = round(time.perf_counter() - t0, 2)
    oof_df = pd.concat(oof_parts, ignore_index=True)

    if model_name != "ortho_neural_tabicl":
        return [_save_model_outputs(oof_df, benchmark, model_name, total_sec, fold_infos, results_dir)]

    # Decompose with fold-aligned Stage-1 LightGBM macro-environment + within-env GBDT baseline
    lgb_path = Path(cfg["paths"]["baselines_dir"]) / benchmark / "lightgbm_oof_preds.parquet"
    lgb_df = pd.read_parquet(lgb_path)[["Env", "Hybrid", "y_pred"]].rename(columns={"y_pred": "_lgb_pred"})
    lgb_df["Env"] = lgb_df["Env"].astype(str)
    lgb_df["Hybrid"] = lgb_df["Hybrid"].astype(str)
    oof_df["Env"] = oof_df["Env"].astype(str)
    oof_df["Hybrid"] = oof_df["Hybrid"].astype(str)

    merged = oof_df.merge(lgb_df, on=["Env", "Hybrid"], how="left")
    assert merged["_lgb_pred"].isna().sum() == 0, f"Missing LightGBM alignment rows in {benchmark}"

    lgb_env_mu = merged.groupby("Env")["_lgb_pred"].transform("mean").to_numpy(dtype=np.float32)
    lgb_within = (merged["_lgb_pred"].to_numpy(dtype=np.float32) - lgb_env_mu)
    delta_zero = merged["delta_tabicl"].to_numpy(dtype=np.float32)

    ortho_df = merged.drop(columns=["_lgb_pred"]).copy()
    ortho_df["y_pred"] = (lgb_env_mu + delta_zero).astype(np.float32)

    w = float(cfg["ortho_neural_tabicl"]["hybrid_weight_tabicl"])
    hybrid_df = merged.drop(columns=["_lgb_pred"]).copy()
    hybrid_df["y_pred"] = (lgb_env_mu + (1.0 - w) * lgb_within + w * delta_zero).astype(np.float32)

    rec_ortho = _save_model_outputs(ortho_df, benchmark, "ortho_neural_tabicl", total_sec, fold_infos, results_dir)
    rec_hybrid = _save_model_outputs(hybrid_df, benchmark, "gxe_tabfm_hybrid", total_sec, fold_infos, results_dir)
    return [rec_ortho, rec_hybrid]


def merge_all_summaries(baselines_dir: Path, tabfm_dir: Path, out_csv: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for p in [baselines_dir / "baseline_summary.csv", tabfm_dir / "tabfm_summary.csv"]:
        if p.exists():
            rows.extend(pd.read_csv(p).to_dict(orient="records"))
    dedup = {(str(r["benchmark"]), str(r["model"])): r for r in rows}
    ordered = [
        dedup[k]
        for k in sorted(
            dedup.keys(),
            key=lambda x: (x[0], MODEL_ORDER.index(x[1]) if x[1] in MODEL_ORDER else 99),
        )
    ]
    df = pd.DataFrame(ordered)
    df.to_csv(out_csv, index=False)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run G2F Maize GxE Tabular Foundation Models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/tabfm_config.yaml",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tabicl_global", "tabicl_context", "tabpfn_context", "neural_tabicl", "ortho_neural_tabicl"],
        choices=["tabicl_global", "tabicl_context", "tabpfn_context", "neural_tabicl", "ortho_neural_tabicl"],
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["prospective_2024"],
        choices=["prospective_2024", "loyo", "lolo"],
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    hf_cache = cfg["paths"]["hf_cache"]
    os.environ["HF_HOME"] = hf_cache
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(Path(hf_cache) / "hub")
    os.environ["TABPFN_MODEL_CACHE_DIR"] = str(Path(hf_cache) / "tabpfn")

    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading G2FDataStore...", flush=True)
    store = G2FDataStore.load(cfg["paths"]["processed_dir"], cfg["paths"]["splits_dir"])

    summary_csv = results_dir / "tabfm_summary.csv"
    existing: dict[tuple[str, str], dict] = {}
    if summary_csv.exists():
        for rec in pd.read_csv(summary_csv).to_dict(orient="records"):
            existing[(str(rec["benchmark"]), str(rec["model"]))] = rec

    for benchmark in args.benchmarks:
        for model_name in args.models:
            print(f"\n=== Running {benchmark} :: {model_name} ===", flush=True)
            recs = run_benchmark_model(benchmark, model_name, cfg, store, results_dir)
            for rec in recs:
                existing[(str(rec["benchmark"]), str(rec["model"]))] = rec

            ordered_rows = [
                existing[k]
                for k in sorted(
                    existing.keys(),
                    key=lambda x: (x[0], MODEL_ORDER.index(x[1]) if x[1] in MODEL_ORDER else 99),
                )
            ]
            pd.DataFrame(ordered_rows).to_csv(summary_csv, index=False)
            (results_dir / "tabfm_summary.json").write_text(
                json.dumps(ordered_rows, indent=2), encoding="utf-8"
            )

    merged_df = merge_all_summaries(
        Path(cfg["paths"]["baselines_dir"]),
        results_dir,
        Path(__file__).resolve().parents[1] / "results/all_models_summary.csv",
    )
    print("\n=== Combined Leaderboard (Baselines + TabFM) ===", flush=True)
    print(merged_df.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
